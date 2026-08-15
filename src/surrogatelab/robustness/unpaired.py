"""Independent two-sample endpoint statistics (the unpaired analysis).

The headline adaptive-versus-baseline comparison is PAIRED (Wilcoxon
signed-rank, paired by seed index). Because the static and adaptive training
designs are not fully coupled within a replicate, the paper also reports an
independent two-sample permutation analysis over the SAME family of 10
adaptive-versus-baseline comparisons per (problem, QoI), on the identical
stored final-budget NRMSE replicates, and records where the two analyses
disagree (Table A.2).

Unpaired location contrast (documented):
  * statistic = median(method) - median(baseline)   (negative => adaptive lower NRMSE)
  * two-sample independent PERMUTATION test on that statistic (label shuffle),
    two-sided, ``N_RESAMPLES`` permutations, fixed seed;
  * two-sample independent percentile BOOTSTRAP 95% CI for the median difference
    (each group resampled with replacement independently), ``N_RESAMPLES``
    resamples, fixed seed;
  * Holm step-down over the same 10 comparisons within each (problem, QoI).

Nothing is recomputed from designs: the inputs are the per-seed endpoint
replicates and the paired-statistics table.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..labels import display_label, problem_label, qoi_text
from .common import (
    ADAPTIVE,
    BASELINES,
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    N_RESAMPLES,
    PERMUTATION_SEED,
    holm_adjust,
    load_pairwise,
    load_seed_level,
)

FULL_COLUMNS = [
    "problem", "qoi", "method", "baseline", "n_method", "n_baseline",
    "median_method", "median_baseline", "median_difference",
    "permutation_p_raw", "permutation_p_holm",
    "bootstrap_ci_low", "bootstrap_ci_high",
    "paired_p_raw", "paired_p_holm", "paired_supported", "unpaired_supported",
    "conclusion_agrees",
    # extra transparency columns (beyond the required minimum)
    "contrast", "n_resamples", "paired_conclusion", "unpaired_conclusion",
    "method_display",
]


def _median_diff(x, y, axis=-1):
    """Difference of medians statistic (vectorised over ``axis``)."""
    return np.median(x, axis=axis) - np.median(y, axis=axis)


def _permutation_p(a: np.ndarray, b: np.ndarray, seed: int) -> float:
    """Two-sided independent two-sample permutation p for the median difference."""
    from scipy.stats import permutation_test

    if len(a) == 0 or len(b) == 0:
        return float("nan")
    if np.allclose(np.concatenate([a, b]), a[0]):
        return 1.0                                   # degenerate: no signal
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = permutation_test(
            (a, b), _median_diff, permutation_type="independent",
            vectorized=True, n_resamples=N_RESAMPLES, alternative="two-sided",
            random_state=seed,
        )
    return float(res.pvalue)


def _bootstrap_ci(a: np.ndarray, b: np.ndarray, seed: int) -> tuple[float, float]:
    """Independent two-sample percentile bootstrap CI for the median difference."""
    from scipy.stats import bootstrap

    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    if np.allclose(a, a[0]) and np.allclose(b, b[0]):
        diff = float(np.median(a) - np.median(b))
        return diff, diff
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = bootstrap(
                (a, b), _median_diff, vectorized=True, paired=False,
                n_resamples=N_RESAMPLES, confidence_level=CONFIDENCE_LEVEL,
                method="percentile", random_state=seed,
            )
        except Exception:
            return float("nan"), float("nan")
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def _signed_conclusion(diff: float, significant: bool) -> str:
    """Signed three-level conclusion from a location difference + significance."""
    if diff != diff:                                 # NaN
        return "n/a"
    if not significant:
        return "ns"
    return "method_better" if diff < 0 else "baseline_better"


def compute_unpaired_sensitivity(output_dir: str | Path) -> pd.DataFrame:
    """Compute the full per-comparison unpaired robustness table."""
    seed_level = load_seed_level(output_dir)
    paired = load_pairwise(output_dir)
    rows: list[dict] = []

    for (problem, qoi), grp in seed_level.groupby(["problem", "qoi"]):
        wide = grp.pivot_table(index="seed", columns="method", values="nrmse")
        family: list[dict] = []
        for method in ADAPTIVE:
            if method not in wide.columns:
                continue
            a = wide[method].dropna().to_numpy(dtype=float)
            for baseline in BASELINES:
                if baseline not in wide.columns:
                    continue
                b = wide[baseline].dropna().to_numpy(dtype=float)
                med_a = float(np.median(a)) if len(a) else float("nan")
                med_b = float(np.median(b)) if len(b) else float("nan")
                diff = med_a - med_b
                perm_p = _permutation_p(a, b, PERMUTATION_SEED)
                ci_lo, ci_hi = _bootstrap_ci(a, b, BOOTSTRAP_SEED)

                paired_p = paired_holm = float("nan")
                paired_diff = float("nan")
                paired_sig = False
                if paired is not None:
                    pr = paired[(paired["problem"] == problem) & (paired["qoi"] == qoi)
                                & (paired["method"] == method)
                                & (paired["baseline"] == baseline)]
                    if len(pr):
                        r = pr.iloc[0]
                        paired_p = float(r["wilcoxon_p"])
                        paired_holm = float(r["wilcoxon_p_holm"])
                        paired_sig = bool(r["significant_holm_0.05"])
                        paired_diff = float(r["median_diff"])

                family.append({
                    "problem": problem, "qoi": qoi, "method": method,
                    "baseline": baseline,
                    "n_method": int(len(a)), "n_baseline": int(len(b)),
                    "median_method": med_a, "median_baseline": med_b,
                    "median_difference": diff,
                    "permutation_p_raw": perm_p,
                    "bootstrap_ci_low": ci_lo, "bootstrap_ci_high": ci_hi,
                    "paired_p_raw": paired_p, "paired_p_holm": paired_holm,
                    "_paired_sig": paired_sig, "_paired_diff": paired_diff,
                    "contrast": "median(method)-median(baseline)",
                    "n_resamples": N_RESAMPLES,
                    "method_display": display_label(method),
                })
        # Holm over the 10 unpaired permutation p-values within this problem/QoI
        holm = holm_adjust([r["permutation_p_raw"] for r in family])
        for r, hp in zip(family, holm):
            r["permutation_p_holm"] = hp
            unp_sig = bool(hp == hp and hp < 0.05)
            unp_concl = _signed_conclusion(r["median_difference"], unp_sig)
            # paired conclusion from the paired median-of-differences + Holm sig
            pr_concl = _signed_conclusion(r.pop("_paired_diff"), r.pop("_paired_sig"))
            r["unpaired_conclusion"] = unp_concl
            r["paired_conclusion"] = pr_concl
            r["unpaired_supported"] = bool(unp_concl == "method_better")
            r["paired_supported"] = bool(pr_concl == "method_better")
            r["conclusion_agrees"] = bool(unp_concl == pr_concl)
        rows.extend(family)

    return pd.DataFrame(rows, columns=FULL_COLUMNS)


def build_compact_table(full: pd.DataFrame) -> pd.DataFrame:
    """Compact publication-style comparison table (display labels applied)."""
    def fmt(x, nd=4):
        return "" if (x != x) else f"{x:.{nd}f}"

    def fmt_p(x):
        if x != x:
            return ""
        return "<1e-3" if x < 1e-3 else f"{x:.3f}"

    rows = []
    for _, r in full.iterrows():
        rows.append({
            "problem": problem_label(r["problem"]), "qoi": qoi_text(r["qoi"]),
            "method": r["method_display"], "baseline": r["baseline"],
            "median_method": fmt(r["median_method"]),
            "median_baseline": fmt(r["median_baseline"]),
            "median_difference": fmt(r["median_difference"]),
            "bootstrap_ci95": f"[{fmt(r['bootstrap_ci_low'])}, {fmt(r['bootstrap_ci_high'])}]",
            "permutation_p_holm": fmt_p(r["permutation_p_holm"]),
            "paired_p_holm": fmt_p(r["paired_p_holm"]),
            "unpaired": r["unpaired_conclusion"],
            "paired": r["paired_conclusion"],
            "agrees": "yes" if r["conclusion_agrees"] else "NO",
        })
    return pd.DataFrame(rows)
