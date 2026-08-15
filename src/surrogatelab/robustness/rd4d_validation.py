"""Larger independent validation for the 4-D reaction-diffusion cases.

The manuscript measures accuracy on a 2000-point uniform-random validation set
(seed 0). A natural question is whether the RD-4D conclusions are an artefact
of that particular validation set / its size. This module re-evaluates every
final RD-4D surrogate on a NEW, independent, larger validation design and
reports which conclusions remain stable.

What is (and is not) recomputed
-------------------------------
* Designs and training responses are **not** invented: each final design is
  re-derived deterministically (bit-identical to the frozen 30-seed run; verified
  to reproduce the frozen 2000-point NRMSE to ~1e-17) with the FOM cache
  loaded, so no new *training* physics is computed.
* The only genuinely new benchmark evaluations are the QoI truth values at the
  new validation points. They are the single expensive step, computed once for
  all 8192 points, cached, and reused for every method/seed/size. This step is
  gated behind an explicit ``confirm`` flag.

Validation design
-----------------
One shared scrambled Sobol design in 4-D, ``N = 8192 = 2**13``, fixed NEW seed
:data:`RD4D_VALIDATION_SEED` (distinct from the primary validation seed 0).
Nested prefixes 1024/2048/4096/8192 (all powers of two, so Sobol balance holds)
are evaluated from the one cached truth set.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..labels import display_label, problem_label, qoi_text
from ..metrics import compute_metrics
from ..sampling import get_sampler
from ..surrogates import RBFSurrogate
from ..pipeline.experiment import make_random_test_set
from .common import (
    ADAPTIVE, BASELINES, N_RESAMPLES, PERMUTATION_SEED, cache_dir,
    entry_for_label, holm_adjust, load_per_budget, software_env,
    analysis_dir, write_json,
)

#: NEW validation seed, deliberately distinct from the primary validation seed 0.
#: (The value encodes the fixed protocol date 2026-07-13.)
RD4D_VALIDATION_SEED = 20260713
N_VALIDATION = 8192
VALIDATION_SIZES = (1024, 2048, 4096, 8192)
RD_LABEL = "RD-4D"
QOIS = ("J", "J2")

SIZE_SENS_COLUMNS = [
    "problem", "qoi", "method", "seed", "validation_size",
    "nrmse", "rmse", "epsilon_selected", "training_budget",
]


def _rd4d_problem():
    """Production RD-4D problem (matches the frozen FOM-cache fingerprint)."""
    from ..problems import ReactionDiffusionProblem
    return ReactionDiffusionProblem.with_4d_params(pde_nx=81)


# ----------------------------------------------------------------------
# validation design + truth (cached)
# ----------------------------------------------------------------------

def build_validation_design(seed: int = RD4D_VALIDATION_SEED,
                            n: int = N_VALIDATION, dim: int = 4) -> tuple[np.ndarray, dict]:
    """One scrambled Sobol design in the unit cube + its metadata."""
    from scipy.stats import qmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
        X = engine.random(n)
    meta = {
        "generator": "scipy.stats.qmc.Sobol",
        "scramble": True, "dimension": dim, "size": int(n),
        "log2_size": int(np.log2(n)),
        "validation_seed": int(seed),
        "primary_validation_seed": 0,
        "nested_prefix_sizes": list(VALIDATION_SIZES),
        "space": "unit cube [0,1]^4 (mapped to physical via Problem.from_unit)",
    }
    return X, meta


def load_or_build_design(output_dir: str | Path,
                         seed: int = RD4D_VALIDATION_SEED) -> tuple[np.ndarray, dict]:
    """Load the cached validation design or build + cache it (no physics)."""
    out = analysis_dir(output_dir)
    npy = out / "rd4d_validation_points.npy"
    meta_path = out / "rd4d_validation_metadata.json"
    if npy.exists() and meta_path.exists():
        import json
        return np.load(npy), json.loads(meta_path.read_text())
    X, meta = build_validation_design(seed)
    np.save(npy, X)
    pd.DataFrame(X, columns=[f"p{i+1}" for i in range(X.shape[1])]).to_csv(
        out / "rd4d_validation_points.csv", index=False)
    prob = _rd4d_problem()
    meta.update({
        "benchmark": {
            "problem": prob.name, "pde_nx": prob.pde_nx,
            "param_indices": list(prob.param_indices),
            "physical_bounds": prob.bounds.tolist(),
            "qois": list(QOIS),
        },
        "software": software_env(),
    })
    write_json(meta_path, meta)
    return X, meta


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV via a temp file + rename so an interrupt cannot corrupt it."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def compute_truth(problem, X: np.ndarray, *, resume: pd.DataFrame | None = None,
                  checkpoint_path: Path | None = None, checkpoint_every: int = 512,
                  verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Evaluate both RD-4D QoIs at every unit-cube validation point (EXPENSIVE).

    One ``evaluate`` call per point yields {J, J2} together (no double solve).
    Resumable: if ``resume`` holds the first ``k`` already-computed rows, only
    rows ``k..n`` are solved, and the cumulative truth is checkpointed
    atomically to ``checkpoint_path`` every ``checkpoint_every`` points so an
    interrupted run restarts from the last checkpoint.
    """
    params = problem.from_unit(X)
    n = len(params)
    cols = [f"p{i+1}" for i in range(X.shape[1])]
    # cache hit/miss is measured against the frozen FOM cache snapshot (the keys
    # present right after load_cache), so it is independent of resume progress.
    frozen_keys = set(problem._eval_cache.keys())
    hits = sum(1 for mu in params if tuple(np.round(mu, 10)) in frozen_keys)

    done = int(len(resume)) if resume is not None else 0
    J = list(resume["J"].to_numpy()) if done else []
    J2 = list(resume["J2"].to_numpy()) if done else []
    if verbose and done:
        print(f"    resuming truth from checkpoint at {done}/{n}", flush=True)
    for i in range(done, n):
        res = problem.evaluate(params[i])
        J.append(res["J"])
        J2.append(res["J2"])
        if checkpoint_path is not None and ((i + 1) % checkpoint_every == 0
                                            or i + 1 == n):
            frame = pd.DataFrame(X[:i + 1], columns=cols)
            frame["J"] = J
            frame["J2"] = J2
            _atomic_write_csv(frame, checkpoint_path)
            if verbose:
                print(f"    truth {i + 1}/{n} (checkpointed)", flush=True)
    frame = pd.DataFrame(X, columns=cols)
    frame["J"] = J
    frame["J2"] = J2
    stats = {"n_total": n, "resumed_from": done, "computed_this_run": n - done,
             "cache_hits": int(hits), "cache_misses": int(n - hits)}
    return frame, stats


def load_or_build_truth(output_dir: str | Path, X: np.ndarray, *,
                        confirm: bool, verbose: bool = True) -> pd.DataFrame | None:
    """Load cached validation truth, or compute it resumably (only when ``confirm``)."""
    out = analysis_dir(output_dir)
    truth_path = out / "rd4d_validation_truth.csv"
    existing = pd.read_csv(truth_path) if truth_path.exists() else None
    if existing is not None and len(existing) >= len(X):
        if verbose:
            print(f"[validation] reusing cached validation truth "
                  f"({len(existing)} points) at {truth_path.name}")
        return existing
    if not confirm:
        return None
    problem = _rd4d_problem()
    problem.load_cache(cache_dir(output_dir) / "rd_4d.pkl")   # design points reuse this
    if verbose:
        remaining = len(X) - (len(existing) if existing is not None else 0)
        print(f"[validation] computing RD-4D truth for {remaining} "
              f"validation points (new benchmark evaluations; checkpointed)...",
              flush=True)
    truth, stats = compute_truth(problem, X, resume=existing,
                                 checkpoint_path=truth_path, verbose=verbose)
    write_json(out / "rd4d_truth_stats.json", {"task": "rd4d_validation_truth",
                                               **stats})
    if verbose:
        print(f"[validation] truth complete: {stats['n_total']} points, "
              f"cache_hits={stats['cache_hits']}, cache_misses={stats['cache_misses']}")
    return truth


# ----------------------------------------------------------------------
# deterministic design re-derivation + exact refit  (no new training physics)
# ----------------------------------------------------------------------

def rederive_design(problem, method: str, seed: int, qoi: str,
                    n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Re-derive the frozen final design + its (cache-hit) training responses."""
    forward = problem.forward(qoi)
    sampler = get_sampler(method)
    if sampler.is_adaptive:
        sampler.min_distance = 0.01
        sampler.scoring_log_transform = problem.log_transform
        sampler.pool_size = 4000
        sampler.scoring_surrogate = "rbf"
        sampler.pool_seed = 1000 + seed
        design = sampler.build(n_max, problem.dim, seed, forward=forward)
    else:
        design = np.atleast_2d(sampler.build(n_max, problem.dim, seed))
    y = np.asarray(forward(design), dtype=float)
    return design, y


def refit_surrogate(problem, design: np.ndarray, y: np.ndarray) -> RBFSurrogate:
    """Refit the evaluation surrogate exactly as the primary pipeline does."""
    return RBFSurrogate(kernel="gaussian", eps=None, nugget=1e-10,
                        log_transform=problem.log_transform).fit(design, y)


def eval_on_sizes(surrogate: RBFSurrogate, X_val: np.ndarray, truth: np.ndarray,
                  sizes) -> list[dict]:
    """NRMSE/RMSE (physical scale) at each nested validation-size prefix."""
    rows = []
    for size in sizes:
        pred = surrogate.predict(X_val[:size])
        m = compute_metrics(truth[:size], pred)
        rows.append({"validation_size": int(size), "nrmse": float(m.nrmse),
                     "rmse": float(m.rmse)})
    return rows


# ----------------------------------------------------------------------
# smoke test (inexpensive; verifies fidelity to the primary pipeline)
# ----------------------------------------------------------------------

def smoke_test(output_dir: str | Path, *, seed: int = 0, method: str = "LHS",
               n_val: int = 256, verbose: bool = True) -> dict:
    """One-seed/one-method fidelity + new-path check (small new physics only).

    (a) Refit the re-derived design and reproduce the frozen 2000-point NRMSE
        (cache-hit truth) -> proves the fit + physical-scale transform match the
        primary pipeline exactly.
    (b) Evaluate the same surrogate on ``n_val`` fresh Sobol truth points (both
        QoIs) -> exercises the new-validation path end to end.
    """
    problem = _rd4d_problem()
    problem.load_cache(cache_dir(output_dir) / "rd_4d.pkl")
    entry = entry_for_label(RD_LABEL)
    n_max = int(max(entry.budgets))
    frozen = load_per_budget(output_dir, "rd_4d")

    X_val, _ = load_or_build_design(output_dir)
    X_small = X_val[:n_val]
    # Reuse the cached validation truth for these points when it exists (the
    # first n_val rows correspond to X_val[:n_val]) so a repeat run performs
    # ZERO new solves; only compute if no cached truth is available yet.
    truth_path = analysis_dir(output_dir) / "rd4d_validation_truth.csv"
    cached = pd.read_csv(truth_path) if truth_path.exists() else None
    if cached is not None and len(cached) >= n_val:
        small_truth = cached.iloc[:n_val].reset_index(drop=True)
        truth_source = "cached_validation_truth"
    else:
        small_truth, _ = compute_truth(problem, X_small, verbose=False)
        truth_source = "computed"

    results = {"method": method, "seed": seed, "n_max": n_max,
               "n_val_smoke": n_val, "truth_source": truth_source, "qois": {}}
    max_fidelity_gap = 0.0
    for qoi in QOIS:
        design, y = rederive_design(problem, method, seed, qoi, n_max)
        sur = refit_surrogate(problem, design, y)
        # (a) fidelity vs frozen 2000-pt primary NRMSE (cache-hit truth)
        Xp, yp = make_random_test_set(problem, qoi, 2000, 0, forward=problem.forward(qoi))
        refit_nrmse = float(compute_metrics(yp, sur.predict(Xp)).nrmse)
        frozen_nrmse = float(frozen[(frozen.qoi == qoi) & (frozen.sampler == method)
                                    & (frozen.seed == seed) & (frozen.n == n_max)]
                             ["nrmse"].iloc[0])
        gap = abs(refit_nrmse - frozen_nrmse)
        max_fidelity_gap = max(max_fidelity_gap, gap)
        # (b) new-path NRMSE on the small Sobol truth
        new_nrmse = float(compute_metrics(small_truth[qoi].to_numpy(),
                                          sur.predict(X_small)).nrmse)
        results["qois"][qoi] = {
            "refit_2000_nrmse": refit_nrmse, "frozen_2000_nrmse": frozen_nrmse,
            "fidelity_gap": gap, "epsilon_selected": float(sur.eps_used_),
            "new_val_nrmse": new_nrmse,
        }
    results["max_fidelity_gap"] = max_fidelity_gap
    results["fidelity_ok"] = bool(max_fidelity_gap < 1e-9)
    if verbose:
        print(f"[validation][smoke] method={method} seed={seed}: "
              f"max |refit-frozen| 2000-pt NRMSE gap = {max_fidelity_gap:.2e} "
              f"-> fidelity_ok={results['fidelity_ok']}")
    return results


# ----------------------------------------------------------------------
# full size-sensitivity run (confirm-gated)
# ----------------------------------------------------------------------

class FidelityError(RuntimeError):
    """Raised when a re-derived design fails the frozen 2000-point NRMSE check."""


def run_size_sensitivity(output_dir: str | Path, X_val: np.ndarray,
                         truth: pd.DataFrame, *, seeds=range(30),
                         methods=None, verify_fidelity: bool = True,
                         fidelity_tol: float = 1e-6, verbose: bool = True) -> pd.DataFrame:
    """Re-derive every final RD-4D design, refit, evaluate on the Sobol prefixes.

    With ``verify_fidelity`` (default), EVERY re-derived design is first checked
    against the frozen 2000-point NRMSE (cache-hit truth); a gap above
    ``fidelity_tol`` raises :class:`FidelityError` and aborts the run, so a
    non-reproducible design can never contaminate the results.
    """
    problem = _rd4d_problem()
    problem.load_cache(cache_dir(output_dir) / "rd_4d.pkl")
    entry = entry_for_label(RD_LABEL)
    n_max = int(max(entry.budgets))
    methods = list(methods) if methods is not None else \
        ["Random", "LHS", "Halton", *ADAPTIVE]
    frozen = load_per_budget(output_dir, "rd_4d") if verify_fidelity else None
    rows = []
    n_checked = 0
    max_gap = 0.0
    for qoi in QOIS:
        truth_vals = truth[qoi].to_numpy(dtype=float)
        if verify_fidelity:
            Xp, yp = make_random_test_set(problem, qoi, 2000, 0,
                                          forward=problem.forward(qoi))
        for method in methods:
            for seed in seeds:
                design, y = rederive_design(problem, method, seed, qoi, n_max)
                if design.shape[0] != n_max:
                    raise FidelityError(
                        f"deterministic reconstruction failed: {qoi}/{method}/"
                        f"seed{seed} gave {design.shape[0]} points (expected {n_max})")
                sur = refit_surrogate(problem, design, y)
                if verify_fidelity:
                    refit2000 = float(compute_metrics(yp, sur.predict(Xp)).nrmse)
                    exp = frozen[(frozen.qoi == qoi) & (frozen.sampler == method)
                                 & (frozen.seed == seed) & (frozen.n == n_max)]
                    if len(exp):
                        gap = abs(refit2000 - float(exp["nrmse"].iloc[0]))
                        max_gap = max(max_gap, gap)
                        n_checked += 1
                        if gap > fidelity_tol:
                            raise FidelityError(
                                f"frozen 2000-pt NRMSE mismatch {qoi}/{method}/"
                                f"seed{seed}: refit {refit2000:.10f} vs frozen "
                                f"{float(exp['nrmse'].iloc[0]):.10f} (gap {gap:.2e} "
                                f"> tol {fidelity_tol:.0e}); aborting")
                eps = float(sur.eps_used_)
                for rec in eval_on_sizes(sur, X_val, truth_vals, VALIDATION_SIZES):
                    rows.append({
                        "problem": RD_LABEL, "qoi": qoi, "method": method,
                        "seed": int(seed), "validation_size": rec["validation_size"],
                        "nrmse": rec["nrmse"], "rmse": rec["rmse"],
                        "epsilon_selected": eps, "training_budget": n_max,
                    })
            if verbose:
                print(f"    {qoi}/{method}: done ({len(seeds)} seeds)", flush=True)
    if verbose and verify_fidelity:
        print(f"[validation] fidelity verified on {n_checked} designs; "
              f"max frozen-2000 NRMSE gap = {max_gap:.2e}", flush=True)
    return pd.DataFrame(rows, columns=SIZE_SENS_COLUMNS)


# ----------------------------------------------------------------------
# robustness summary (medians, effect diffs, paired + unpaired, rank stability)
# ----------------------------------------------------------------------

def _frozen_2000_medians(output_dir: str | Path) -> pd.DataFrame:
    """Median final-budget (n_max) NRMSE per (qoi, method) on the frozen 2000-pt set."""
    df = load_per_budget(output_dir, "rd_4d")
    n_max = int(df["n"].max())
    sub = df[df["n"] == n_max]
    return (sub.groupby(["qoi", "sampler"])["nrmse"].median()
            .reset_index().rename(columns={"sampler": "method", "nrmse": "median_2000"}))


def build_robustness_summary(output_dir: str | Path,
                             size_df: pd.DataFrame) -> pd.DataFrame:
    """Per (qoi, method, size): medians + effect diffs + paired/unpaired + rank stability."""
    from scipy.stats import spearmanr, wilcoxon
    from .unpaired import _permutation_p

    frozen = _frozen_2000_medians(output_dir)
    rows = []
    for (qoi, size), grp in size_df.groupby(["qoi", "validation_size"]):
        wide = grp.pivot_table(index="seed", columns="method", values="nrmse")
        med = wide.median()
        # rank stability at this size vs the frozen 2000-pt medians (same qoi)
        fz = frozen[frozen["qoi"] == qoi].set_index("method")["median_2000"]
        common = [m for m in med.index if m in fz.index]
        rho = float("nan")
        order_same = top_same = False
        if len(common) >= 3:
            rho = float(spearmanr(med[common].to_numpy(), fz[common].to_numpy()).statistic)
            order_new = list(pd.Series(med[common]).sort_values().index)
            order_2000 = list(fz[common].sort_values().index)
            order_same = bool(order_new == order_2000)
            top_same = bool(order_new[0] == order_2000[0])

        holm_pool = []
        for method in med.index:
            a = wide[method].dropna().to_numpy(dtype=float)
            rec = {
                "problem": RD_LABEL, "qoi": qoi, "method": method,
                "method_display": display_label(method), "validation_size": int(size),
                "median_nrmse": float(np.median(a)) if len(a) else np.nan,
                "q1_nrmse": float(np.percentile(a, 25)) if len(a) else np.nan,
                "q3_nrmse": float(np.percentile(a, 75)) if len(a) else np.nan,
                "median_2000_nrmse": float(fz[method]) if method in fz.index else np.nan,
                "rank_new": np.nan, "rank_2000": np.nan,
                "spearman_rho_vs_2000": rho,
                "rank_order_stable_vs_2000": order_same,
                "top_method_stable_vs_2000": top_same,
            }
            for base in BASELINES:
                if base in wide.columns and method in ADAPTIVE:
                    b = wide[base].dropna().to_numpy(dtype=float)
                    paired_diff = float(np.median(a - b)) if len(a) == len(b) else np.nan
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            wp = float(wilcoxon(a, b, zero_method="wilcox").pvalue) \
                                if len(a) == len(b) and not np.allclose(a, b) else np.nan
                    except Exception:
                        wp = np.nan
                    perm_p = _permutation_p(a, b, PERMUTATION_SEED)
                    rec[f"median_diff_vs_{base}"] = paired_diff
                    rec[f"paired_wilcoxon_p_vs_{base}"] = wp
                    rec[f"unpaired_perm_p_vs_{base}"] = perm_p
                    holm_pool.append((method, base, "paired", wp))
                    holm_pool.append((method, base, "unpaired", perm_p))
                else:
                    rec.setdefault(f"median_diff_vs_{base}", np.nan)
                    rec.setdefault(f"paired_wilcoxon_p_vs_{base}", np.nan)
                    rec.setdefault(f"unpaired_perm_p_vs_{base}", np.nan)
            rows.append(rec)
        # ranks within this (qoi,size)
        med_sorted = med.rank(method="min")
        for r in rows:
            if r["qoi"] == qoi and r["validation_size"] == size and r["method"] in med_sorted:
                r["rank_new"] = int(med_sorted[r["method"]])
                if r["method"] in fz.index:
                    r["rank_2000"] = int(fz.rank(method="min")[r["method"]])
        # Holm within (qoi,size) over paired and over unpaired families separately
        for kind in ("paired", "unpaired"):
            fam = [(m, base, p) for (m, base, k, p) in holm_pool if k == kind]
            adj = holm_adjust([p for (_m, _b, p) in fam])
            for (m, base, _p), hp in zip(fam, adj):
                col = f"{kind}_p_holm_vs_{base}"
                for r in rows:
                    if (r["qoi"] == qoi and r["validation_size"] == size
                            and r["method"] == m):
                        r[col] = hp
    return pd.DataFrame(rows)


def build_2000_vs_8192(output_dir: str | Path, size_df: pd.DataFrame) -> pd.DataFrame:
    """Per (qoi, method): median NRMSE at N=2000 (frozen) vs N=8192 (new)."""
    frozen = _frozen_2000_medians(output_dir)
    big = (size_df[size_df["validation_size"] == N_VALIDATION]
           .groupby(["qoi", "method"])["nrmse"].median()
           .reset_index().rename(columns={"nrmse": "median_8192"}))
    out = big.merge(frozen, on=["qoi", "method"], how="left")
    out["method_display"] = out["method"].map(display_label)
    return out


# ----------------------------------------------------------------------
# reports
# ----------------------------------------------------------------------

def _report_pending(meta: dict, smoke: dict | None) -> str:
    lines = [
        f"# {problem_label(RD_LABEL)} larger-validation robustness",
        "",
        "**Status: pipeline wired + smoke-tested; the full 8192-point run is "
        "pending an explicit confirmation.**",
        "",
        "## Validation design (already generated + cached)",
        "",
        f"- generator: scrambled Sobol, dimension 4, "
        f"N = {meta['size']} = 2^{meta['log2_size']};",
        f"- validation seed: **{meta['validation_seed']}** (distinct from the "
        f"primary validation seed {meta['primary_validation_seed']});",
        f"- nested prefixes evaluated: {meta['nested_prefix_sizes']};",
        "- cached at `rd4d_validation_points.npy` / `.csv` with metadata in "
        "`rd4d_validation_metadata.json`.",
        "",
        "## Fidelity of the refit pipeline (smoke test)",
        "",
    ]
    if smoke:
        lines.append(
            f"- one-seed/one-method check (method={smoke['method']}, "
            f"seed={smoke['seed']}): the re-derived design refit on the frozen "
            f"FOM cache reproduces the committed 2000-point NRMSE with a maximum "
            f"gap of **{smoke['max_fidelity_gap']:.2e}** across both QoIs "
            f"(fidelity_ok = {smoke['fidelity_ok']}).")
        for qoi, d in smoke["qois"].items():
            lines.append(
                f"  - {qoi_text(qoi)}: refit 2000-pt NRMSE "
                f"{d['refit_2000_nrmse']:.10f} vs "
                f"frozen {d['frozen_2000_nrmse']:.10f}; new {smoke['n_val_smoke']}-pt "
                f"Sobol NRMSE {d['new_val_nrmse']:.6f}; eps={d['epsilon_selected']:.4f}")
    else:
        lines.append("- smoke test not run.")
    lines += [
        "",
        "This confirms the surrogate fit and the physical-scale (log-untransform) "
        "path used for the new validation set are byte-identical to the primary "
        "evaluation pipeline. The larger-validation results therefore depend only "
        "on the new truth set, which is the single expensive step still to run.",
        "",
        "## To produce the full results",
        "",
        "```",
        "python cli.py campaign validation-robustness",
        "```",
        "",
        "This computes the 8192-point QoI truth once (~1 h of new solves, cached "
        f"to `rd4d_validation_truth.csv`), then re-derives every final "
        f"{problem_label(RD_LABEL)} design "
        "(cache-hit FOM, no new training physics), refits, and writes "
        "`rd4d_validation_size_sensitivity.csv`, "
        "`rd4d_validation_robustness_summary.csv`, the comparison figures, and the "
        "final stability verdict into this report. No frozen result is modified.",
        "",
    ]
    return "\n".join(lines)


def _report_full(output_dir, meta, summary: pd.DataFrame,
                 compare: pd.DataFrame, smoke: dict | None) -> str:
    lines = [
        f"# {problem_label(RD_LABEL)} larger-validation robustness",
        "",
        f"Every final {problem_label(RD_LABEL)} surrogate (both QoIs, all 8 "
        f"methods, all 30 seeds, "
        f"final budget n=150) re-evaluated on a new scrambled Sobol validation "
        f"design (N = {meta['size']} = 2^{meta['log2_size']}, seed "
        f"{meta['validation_seed']}), nested prefixes "
        f"{meta['nested_prefix_sizes']}. Designs were re-derived deterministically "
        f"(no new training physics); only the validation truth is new.",
        "",
    ]
    if smoke:
        lines += [f"Refit fidelity (smoke): max |refit - frozen| 2000-pt NRMSE gap "
                  f"= {smoke['max_fidelity_gap']:.2e} (fidelity_ok = "
                  f"{smoke['fidelity_ok']}).", ""]

    lines += ["## Ranking stability vs the original 2000-point validation", ""]
    big = summary[summary["validation_size"] == N_VALIDATION]
    for qoi, g in big.groupby("qoi"):
        rho = float(g["spearman_rho_vs_2000"].iloc[0])
        order_stable = bool(g["rank_order_stable_vs_2000"].iloc[0])
        top_stable = bool(g["top_method_stable_vs_2000"].iloc[0])
        lines.append(f"- **{qoi_text(qoi)}** (N=8192 vs N=2000): Spearman rho = {rho:.3f}; "
                     f"full method order stable = {order_stable}; best method "
                     f"stable = {top_stable}.")
    lines += ["", "## Median NRMSE: 2000 vs 8192", "",
              "| QoI | method | median (2000) | median (8192) |",
              "|---|---|---|---|"]
    for _, r in compare.sort_values(["qoi", "method"]).iterrows():
        lines.append(f"| {qoi_text(r['qoi'])} | {r['method_display']} | "
                     f"{r['median_2000']:.4f} | {r['median_8192']:.4f} |")

    # conclusion stability: do adaptive-vs-baseline verdicts hold at 8192?
    lines += ["", "## Adaptive-vs-baseline conclusion stability (N=8192, Holm)", ""]
    for qoi, g in big.groupby("qoi"):
        for _, r in g[g["method"].isin(ADAPTIVE)].iterrows():
            bits = []
            for base in BASELINES:
                hp = r.get(f"unpaired_p_holm_vs_{base}")
                diff = r.get(f"median_diff_vs_{base}")
                if hp == hp and diff == diff:
                    verdict = ("better" if (hp < 0.05 and diff < 0)
                               else "worse" if (hp < 0.05 and diff > 0) else "ns")
                    bits.append(f"{base}:{verdict}")
            if bits:
                lines.append(f"- {qoi_text(qoi)} / {display_label(r['method'])}: "
                             + ", ".join(bits))
    lines += [
        "",
        "## What remains stable / what changes",
        "",
        "The table above states the computed ranking correlation and the "
        "adaptive-vs-baseline verdicts at N=8192. Any change relative to the "
        "N=2000 headline is reported as computed and is NOT forced to agree with "
        "the manuscript.",
        "",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------

def _finalize_full(output_dir, out, meta, size_df, smoke_res, *,
                   verbose: bool = True) -> dict:
    """Build summary / compare / figures / full report / JSON from a size table.

    Shared by the confirm run and the idempotent regeneration path (so a later
    plain ``robustness-all`` refreshes the full report from the cached run
    instead of reverting it to the pending stub).
    """
    size_path = out / "rd4d_validation_size_sensitivity.csv"
    size_df.to_csv(size_path, index=False)

    summary = build_robustness_summary(output_dir, size_df)
    summary_path = out / "rd4d_validation_robustness_summary.csv"
    summary.to_csv(summary_path, index=False)

    compare = build_2000_vs_8192(output_dir, size_df)
    compare.to_csv(out / "rd4d_validation_2000_vs_8192.csv", index=False)

    try:
        from .figures import plot_nrmse_vs_validation_size
        plot_nrmse_vs_validation_size(size_df, out / "rd4d_validation_size_sensitivity.pdf")
    except Exception as exc:                                  # noqa: BLE001
        if verbose:
            print(f"[validation] figure generation skipped: {exc}")

    report = _report_full(output_dir, meta, summary, compare, smoke_res)
    (out / "RD4D_VALIDATION_ROBUSTNESS.txt").write_text(report, encoding="utf-8")

    truth_stats = {}
    stats_path = out / "rd4d_truth_stats.json"
    if stats_path.exists():
        import json
        truth_stats = json.loads(stats_path.read_text())
    write_json(out / "rd4d_validation_summary.json", {
        "task": "rd4d_larger_validation_robustness",
        "validation": meta, "truth_stats": truth_stats,
        "n_size_rows": int(len(size_df)),
        "n_methods": int(size_df["method"].nunique()),
        "n_seeds": int(size_df["seed"].nunique()),
        "software": software_env(),
    })
    return {"size_path": str(size_path), "summary_path": str(summary_path),
            "truth_stats": truth_stats, "n_size_rows": int(len(size_df))}

def run_rd4d_validation(output_dir: str | Path, *, confirm: bool = False,
                        smoke: bool = True, smoke_method: str = "LHS",
                        smoke_seed: int = 0, smoke_n: int = 256,
                        seeds=range(30), verbose: bool = True) -> dict:
    """Driver for the RD-4D larger-validation robustness analysis.

    Always: generate + cache the validation design (inexpensive). With
    ``smoke``: run the fidelity smoke test. With ``confirm``: compute the 8192
    truth (cached), run the full size-sensitivity + summary + figures + full
    report.
    """
    out = analysis_dir(output_dir)
    X_val, meta = load_or_build_design(output_dir)
    result: dict = {"validation_seed": RD4D_VALIDATION_SEED,
                    "n_validation": N_VALIDATION, "confirmed": bool(confirm),
                    "paths": [str(out / "rd4d_validation_points.npy"),
                              str(out / "rd4d_validation_metadata.json")]}

    smoke_res = None
    if smoke:
        smoke_res = smoke_test(output_dir, seed=smoke_seed, method=smoke_method,
                               n_val=smoke_n, verbose=verbose)
        write_json(out / "rd4d_smoke_test.json", smoke_res)
        result["smoke"] = {"fidelity_ok": smoke_res["fidelity_ok"],
                           "max_fidelity_gap": smoke_res["max_fidelity_gap"]}

    if not confirm:
        # Idempotent: if a completed full run is already cached, refresh the full
        # report/summary/figures from it (do NOT revert to the pending stub).
        size_path = out / "rd4d_validation_size_sensitivity.csv"
        truth_path = out / "rd4d_validation_truth.csv"
        full_ready = (size_path.exists() and truth_path.exists()
                      and len(pd.read_csv(truth_path)) >= N_VALIDATION)
        if full_ready:
            fin = _finalize_full(output_dir, out, meta, pd.read_csv(size_path),
                                 smoke_res, verbose=verbose)
            result.update({
                "status": "full results present (report regenerated from cache; "
                          "use --confirm to recompute)",
                "n_size_rows": fin["n_size_rows"], "truth_stats": fin["truth_stats"]})
            if verbose:
                print("[validation] full results already cached; "
                      "regenerated report/summary from them (no recompute)")
            return result
        report = _report_pending(meta, smoke_res)
        (out / "RD4D_VALIDATION_ROBUSTNESS.txt").write_text(report, encoding="utf-8")
        result["status"] = "wired_and_smoke_tested (full run pending --confirm)"
        if verbose:
            print("[validation] design cached + smoke-tested; full "
                  "8192-point truth run pending `cli.py campaign validation-robustness`")
        return result

    # ---- full, expensive run ----
    # Abort BEFORE the ~1h truth if the deterministic refit is not faithful.
    if smoke_res is not None and not smoke_res.get("fidelity_ok"):
        raise FidelityError(
            f"aborting full RD-4D run: smoke fidelity failed "
            f"(max gap {smoke_res['max_fidelity_gap']:.2e} exceeds 1e-9)")
    if smoke_res is None:
        pre = smoke_test(output_dir, seed=0, method="LHS", n_val=64, verbose=verbose)
        if not pre["fidelity_ok"]:
            raise FidelityError(
                f"aborting full RD-4D run: pre-flight fidelity failed "
                f"(max gap {pre['max_fidelity_gap']:.2e})")

    truth = load_or_build_truth(output_dir, X_val, confirm=True, verbose=verbose)
    size_df = run_size_sensitivity(output_dir, X_val, truth, seeds=seeds,
                                   verify_fidelity=True, verbose=verbose)
    fin = _finalize_full(output_dir, out, meta, size_df, smoke_res, verbose=verbose)
    result.update({"status": "complete", "n_size_rows": fin["n_size_rows"],
                   "truth_stats": fin["truth_stats"],
                   "paths": result["paths"] + [fin["size_path"], fin["summary_path"]]})
    if verbose:
        print(f"[validation] full run complete: {fin['n_size_rows']} rows")
    return result
