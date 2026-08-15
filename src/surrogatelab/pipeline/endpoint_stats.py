"""Endpoint statistics for the paper's inferential tables.

Every table here is derived from the frozen replicate-level random-validation
results (``{slug}_surrogate_results.csv``); nothing is re-solved and no
result number is typed by hand.

  * :func:`final_nrmse_seed_level` - per-seed NRMSE at the final budget.
  * :func:`final_nrmse_pairwise_stats` - the paired (seed-index) Wilcoxon
    analysis behind Table A.1: median paired difference, percentile-bootstrap
    95% CI over 9999 resamples, raw and Holm-adjusted p-values, Cliff's delta.
  * :func:`final_budget_error_reduction` - the best-method-versus-LHS endpoint
    ratios behind Table 6.2.

The Holm family is the ten adaptive-versus-baseline comparisons (five adaptive
methods against LHS and Random) within each problem/QoI.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .protocol import production_problems

ADAPTIVE = ["P-greedy", "f-greedy", "β-greedy(β=0.5)", "MEPE", "EIGF"]
BASELINES = ["LHS", "Random"]


# ----------------------------------------------------------------------
# shared loaders
# ----------------------------------------------------------------------

def _entries():
    return {e.slug: e for e in production_problems()}


def _results(tab: Path, slug: str) -> pd.DataFrame | None:
    p = tab / f"{slug}_surrogate_results.csv"
    return pd.read_csv(p) if p.exists() else None


# ----------------------------------------------------------------------
# Part 1 -- seed-level final-budget NRMSE + paired pairwise statistics
# ----------------------------------------------------------------------

def final_nrmse_seed_level(tab: Path) -> pd.DataFrame:
    """Per-seed NRMSE at the maximum budget, long format."""
    rows = []
    for slug, e in _entries().items():
        df = _results(tab, slug)
        if df is None:
            continue
        n_max = int(df["n"].max())
        sub = df[df["n"] == n_max]
        for _, r in sub.iterrows():
            rows.append({
                "problem": e.label, "qoi": r["qoi"], "method": r["sampler"],
                "seed": int(r["seed"]), "n_max": n_max, "nrmse": float(r["nrmse"]),
            })
    return pd.DataFrame(rows)


def _cliffs_delta(better: np.ndarray, baseline: np.ndarray) -> float:
    """Cliff's delta with sign convention: positive = `better` has LOWER NRMSE.

    delta = (#better<baseline - #better>baseline) / (n_a * n_b), so a method that
    is consistently more accurate (smaller NRMSE) than the baseline gives a
    positive delta.
    """
    a = better[:, None]
    b = baseline[None, :]
    lt = int(np.sum(a < b))
    gt = int(np.sum(a > b))
    return (lt - gt) / (a.shape[0] * b.shape[1])


def _cliff_magnitude(delta: float) -> str:
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.330:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def _holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN entries pass through as NaN)."""
    idx = [i for i, p in enumerate(pvals) if p == p]          # non-NaN
    p = np.array([pvals[i] for i in idx], dtype=float)
    adj = np.full(len(pvals), np.nan)
    if len(p) == 0:
        return list(adj)
    order = np.argsort(p)
    m = len(p)
    running = 0.0
    out = np.empty(m)
    for rank, j in enumerate(order):
        running = max(running, (m - rank) * p[j])
        out[j] = min(running, 1.0)
    for k, i in enumerate(idx):
        adj[i] = out[k]
    return list(adj)


def final_nrmse_pairwise_stats(seed_level: pd.DataFrame) -> pd.DataFrame:
    """Paired adaptive-vs-baseline comparison of final-budget NRMSE per problem/QoI.

    Paired by seed; difference = NRMSE(adaptive) - NRMSE(baseline) (negative means
    the adaptive method is more accurate). Reports the median difference, a
    bootstrap 95% CI for that median, the Wilcoxon signed-rank p-value, Cliff's
    delta (+ a paired robust standardized median difference), and Holm-adjusted
    p-values within each (problem, QoI). Thirty paired seeds per comparison.
    """
    from scipy.stats import bootstrap, wilcoxon

    rows = []
    for (problem, qoi), grp in seed_level.groupby(["problem", "qoi"]):
        wide = grp.pivot_table(index="seed", columns="method", values="nrmse")
        group_rows = []
        for adaptive in ADAPTIVE:
            if adaptive not in wide.columns:
                continue
            for base in BASELINES:
                if base not in wide.columns:
                    continue
                pair = wide[[adaptive, base]].dropna()
                a = pair[adaptive].to_numpy(dtype=float)
                b = pair[base].to_numpy(dtype=float)
                n = len(a)
                diff = a - b
                med = float(np.median(diff)) if n else np.nan
                # bootstrap 95% CI of the median difference
                ci_lo = ci_hi = np.nan
                if n >= 3 and not np.allclose(diff, diff[0]):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            res = bootstrap((diff,), np.median, n_resamples=9999,
                                            confidence_level=0.95, method="percentile",
                                            random_state=0)
                            ci_lo = float(res.confidence_interval.low)
                            ci_hi = float(res.confidence_interval.high)
                        except Exception:
                            pass
                # Wilcoxon signed-rank (paired); NaN if all ties / too few pairs
                pval = np.nan
                if n >= 6 and not np.allclose(diff, 0.0):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            pval = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
                        except Exception:
                            pval = np.nan
                delta = _cliffs_delta(a, b) if n else np.nan
                mad = float(np.median(np.abs(diff - med))) if n else np.nan
                std_med = (med / (1.4826 * mad)) if (mad and mad > 0) else np.nan
                group_rows.append({
                    "problem": problem, "qoi": qoi, "method": adaptive,
                    "baseline": base, "n_pairs": n,
                    "median_nrmse_method": float(np.median(a)) if n else np.nan,
                    "median_nrmse_baseline": float(np.median(b)) if n else np.nan,
                    "median_diff": med, "diff_ci95_low": ci_lo, "diff_ci95_high": ci_hi,
                    "wilcoxon_p": pval,
                    "cliffs_delta": delta, "cliffs_magnitude": _cliff_magnitude(delta)
                    if delta == delta else "n/a",
                    "paired_std_median_diff": std_med,
                    "method_better": bool(med < 0) if med == med else False,
                    "exploratory": True,
                })
        holm = _holm([r["wilcoxon_p"] for r in group_rows])
        for r, hp in zip(group_rows, holm):
            r["wilcoxon_p_holm"] = hp
            r["significant_holm_0.05"] = bool(hp == hp and hp < 0.05)
        rows.extend(group_rows)
    cols = ["problem", "qoi", "method", "baseline", "n_pairs",
            "median_nrmse_method", "median_nrmse_baseline", "median_diff",
            "diff_ci95_low", "diff_ci95_high", "wilcoxon_p", "wilcoxon_p_holm",
            "significant_holm_0.05", "cliffs_delta", "cliffs_magnitude",
            "paired_std_median_diff", "method_better", "exploratory"]
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------
# Part 1b -- final-budget error reduction relative to LHS
# ----------------------------------------------------------------------

def final_budget_error_reduction(seed_level: pd.DataFrame,
                                  pairwise: pd.DataFrame) -> pd.DataFrame:
    """Per-(problem, QoI) final-budget accuracy summary relative to LHS.

    For each problem/QoI it finds the method with the LOWEST median final-budget
    random-validation NRMSE and reports the final-error reduction relative to LHS
    at the same fixed final budget::

        ratio_of_medians = median NRMSE(LHS) / median NRMSE(best)

    This ratio is a FINAL-ERROR REDUCTION at a fixed budget, **not a speed-up**
    (it does not say the adaptive design reaches a tolerance in fewer samples; it
    says the final-budget surrogate is this many times more accurate in median).

    Paired statistics versus LHS (median difference, bootstrap 95% CI, Holm-
    adjusted Wilcoxon p-value) are pulled verbatim from the supplied pairwise
    table when the best method is an adaptive method with a paired LHS row; they
    are left blank otherwise (e.g. when LHS itself has the lowest median -- a
    floor tie -- in which case there is no error reduction and ``ratio==1``).
    A row is labelled ``statistically_supported`` only when the best method is
    Holm-significant versus LHS; everything else is
    ``descriptive_only``. No value is invented: medians/IQRs come from the
    seed-level table, paired stats from the pairwise table.
    """
    def _iqr(a) -> float:
        a = np.asarray(a, dtype=float)
        return float(np.nanpercentile(a, 75) - np.nanpercentile(a, 25))

    rows = []
    keys = seed_level[["problem", "qoi"]].drop_duplicates().itertuples(index=False)
    for problem, qoi in keys:
        grp = seed_level[(seed_level["problem"] == problem)
                         & (seed_level["qoi"] == qoi)]
        medians = {m: float(np.median(g["nrmse"].to_numpy(dtype=float)))
                   for m, g in grp.groupby("method")}
        # lowest median NRMSE; deterministic tie-break by method name
        best = min(medians, key=lambda m: (medians[m], m))
        best_vals = grp[grp["method"] == best]["nrmse"].to_numpy(dtype=float)
        lhs_vals = grp[grp["method"] == "LHS"]["nrmse"].to_numpy(dtype=float)
        med_best = float(np.median(best_vals))
        med_lhs = float(np.median(lhs_vals)) if len(lhs_vals) else np.nan
        ratio = (med_lhs / med_best) if (med_best and med_best > 0) else np.nan

        pr = pairwise[(pairwise["problem"] == problem)
                      & (pairwise["qoi"] == qoi)
                      & (pairwise["method"] == best)
                      & (pairwise["baseline"] == "LHS")]
        if len(pr):
            r = pr.iloc[0]
            diff = float(r["median_diff"])
            ci_lo = float(r["diff_ci95_low"])
            ci_hi = float(r["diff_ci95_high"])
            holm = float(r["wilcoxon_p_holm"])
            sig = bool(r["significant_holm_0.05"])
            label = "statistically_supported" if sig else "descriptive_only"
            note = ("paired Wilcoxon vs LHS, Holm-adjusted "
                    "within this problem/QoI")
        else:
            diff = ci_lo = ci_hi = holm = np.nan
            sig = False
            label = "descriptive_only"
            if best == "LHS":
                note = ("best method is LHS itself (floor tie): no method has a "
                        "lower median final-budget NRMSE than LHS, so there is no "
                        "final-error reduction (ratio=1.00) and no paired test "
                        "applies")
            else:
                note = ("best method is a space-filling baseline; no paired "
                        "adaptive-vs-LHS row exists in the pairwise table")
        rows.append({
            "problem": problem, "qoi": qoi,
            "best_method": best,
            "median_nrmse_best": med_best,
            "iqr_best": _iqr(best_vals),
            "median_nrmse_lhs": med_lhs,
            "iqr_lhs": _iqr(lhs_vals),
            "ratio_of_medians": ratio,
            "ratio_meaning": ("median NRMSE(LHS) / median NRMSE(best) = "
                              "final-error reduction at fixed final budget vs LHS "
                              "(NOT a speed-up)"),
            "paired_median_diff_vs_lhs": diff,
            "diff_ci95_low_vs_lhs": ci_lo,
            "diff_ci95_high_vs_lhs": ci_hi,
            "holm_p_vs_lhs": holm,
            "significant_holm_0.05": sig,
            "n_seeds": int(len(best_vals)),
            "label": label,
            "note": note,
        })
    cols = ["problem", "qoi", "best_method", "median_nrmse_best", "iqr_best",
            "median_nrmse_lhs", "iqr_lhs", "ratio_of_medians", "ratio_meaning",
            "paired_median_diff_vs_lhs", "diff_ci95_low_vs_lhs",
            "diff_ci95_high_vs_lhs", "holm_p_vs_lhs", "significant_holm_0.05",
            "n_seeds", "label", "note"]
    return pd.DataFrame(rows, columns=cols)
