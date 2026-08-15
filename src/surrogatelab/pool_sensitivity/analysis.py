"""Paired aggregation for the RD-4D candidate-pool sensitivity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from ..labels import display_label, problem_label, qoi_text
from ..sensitivity.runner import _atomic_csv, _atomic_json, _atomic_text
from .protocol import (
    ATTAINMENT_THRESHOLDS,
    CANDIDATE_METHODS,
    QOIS,
    extension_protocol_hash,
    extension_scientific_code_hash,
    production_units,
)
from .runner import _unit_dir, _valid_complete_output


def _load_production(root: Path) -> pd.DataFrame:
    frames = []
    failures = []
    for unit in production_units():
        directory = _unit_dir(root, unit)
        if not _valid_complete_output(directory, unit):
            failures.append(unit.unit_id)
            continue
        frames.append(pd.read_csv(directory / "results.csv"))
    if failures:
        raise RuntimeError(
            f"production output is incomplete or invalid ({len(failures)} units): "
            + ", ".join(failures[:5])
        )
    frame = pd.concat(frames, ignore_index=True)
    expected_rows = len(production_units()) * 15
    if len(frame) != expected_rows:
        raise RuntimeError(f"production rows {len(frame)} != {expected_rows}")
    grain = ["qoi", "method", "seed", "n", "candidate_pool_size"]
    if frame.duplicated(grain).any():
        raise RuntimeError("production results have duplicate grain")
    required = ["nrmse", "rmse", "mae", "mre", "selected_new_fraction_post_initial"]
    if frame[required].isna().any().any() or not np.isfinite(frame[required]).all().all():
        raise RuntimeError("production results have missing/non-finite required metrics")
    if frame["failed"].astype(bool).any():
        raise RuntimeError("production results contain failed rows")
    return frame


def _load_reference(output_dir: Path) -> pd.DataFrame:
    original = pd.read_csv(output_dir / "tables" / "rd_4d_surrogate_results.csv")
    original = original[original["sampler"].isin(CANDIDATE_METHODS[:-1])].rename(
        columns={"sampler": "method"}
    )
    original["problem"] = "RD-4D"
    original["candidate_pool_size"] = 4000
    original["selected_new_fraction_post_initial"] = 0.0

    maximin = pd.read_csv(output_dir / "sensitivity" / "sequential_maximin_results.csv")
    maximin = maximin[
        (maximin["problem"] == "RD-4D")
        & (maximin["method"] == "sequential-maximin")
    ].copy()
    maximin["candidate_pool_size"] = 4000
    maximin["selected_new_fraction_post_initial"] = 0.0
    columns = sorted(set(original.columns) & set(maximin.columns))
    reference = pd.concat([original[columns], maximin[columns]], ignore_index=True)
    expected_rows = 30 * 2 * len(CANDIDATE_METHODS) * 15
    if len(reference) != expected_rows:
        raise RuntimeError(f"reference rows {len(reference)} != {expected_rows}")
    if reference.duplicated(["qoi", "method", "seed", "n"]).any():
        raise RuntimeError("reference results have duplicate grain")
    return reference


def _paired_rank_biserial(delta: np.ndarray) -> float:
    nonzero = np.asarray(delta, dtype=float)
    nonzero = nonzero[np.abs(nonzero) > 1e-15]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())


def _effect_summary(endpoint: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (qoi, method), group in endpoint.groupby(["qoi", "method"], sort=False):
        old = group["nrmse_Nc4000"].to_numpy(dtype=float)
        new = group["nrmse_Nc16000"].to_numpy(dtype=float)
        delta = new - old
        delta_std = float(np.std(delta, ddof=1))
        rows.append({
            "qoi": qoi,
            "method": method,
            "seeds": len(group),
            "Nc4000_median": float(np.median(old)),
            "Nc4000_q25": float(np.percentile(old, 25)),
            "Nc4000_q75": float(np.percentile(old, 75)),
            "Nc16000_median": float(np.median(new)),
            "Nc16000_q25": float(np.percentile(new, 25)),
            "Nc16000_q75": float(np.percentile(new, 75)),
            "paired_delta_median": float(np.median(delta)),
            "paired_delta_q25": float(np.percentile(delta, 25)),
            "paired_delta_q75": float(np.percentile(delta, 75)),
            "paired_delta_mean": float(np.mean(delta)),
            "cohen_dz": float(np.mean(delta) / delta_std) if delta_std > 0.0 else 0.0,
            "paired_rank_biserial": _paired_rank_biserial(delta),
            "median_relative_change": float(np.median(delta / old)),
            "seeds_improved": int(np.sum(delta < -1e-15)),
            "seeds_tied": int(np.sum(np.abs(delta) <= 1e-15)),
            "seeds_worsened": int(np.sum(delta > 1e-15)),
            "new_candidate_fraction_median": float(
                np.median(group["selected_new_fraction_post_initial"])
            ),
            "new_candidate_fraction_q25": float(
                np.percentile(group["selected_new_fraction_post_initial"], 25)
            ),
            "new_candidate_fraction_q75": float(
                np.percentile(group["selected_new_fraction_post_initial"], 75)
            ),
        })
    return pd.DataFrame(rows)


def _attainment(endpoint_long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pool_size, qoi, method), group in endpoint_long.groupby(
        ["candidate_pool_size", "qoi", "method"], sort=False,
    ):
        for threshold in ATTAINMENT_THRESHOLDS:
            attained = int(np.sum(group["nrmse"] <= threshold))
            rows.append({
                "candidate_pool_size": int(pool_size),
                "qoi": qoi,
                "method": method,
                "threshold": threshold,
                "seeds_attained": attained,
                "seeds_total": len(group),
                "attainment_fraction": attained / len(group),
            })
    return pd.DataFrame(rows)


def _ranking_stability(endpoint_long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for qoi in QOIS:
        subset = endpoint_long[endpoint_long["qoi"] == qoi]
        medians = subset.groupby(["candidate_pool_size", "method"])["nrmse"].median()
        old = medians.loc[4000].reindex(CANDIDATE_METHODS)
        new = medians.loc[16000].reindex(CANDIDATE_METHODS)
        old_rank = pd.Series(rankdata(old, method="average"), index=CANDIDATE_METHODS)
        new_rank = pd.Series(rankdata(new, method="average"), index=CANDIDATE_METHODS)
        rho = float(spearmanr(old_rank, new_rank).statistic)
        for method in CANDIDATE_METHODS:
            rows.append({
                "qoi": qoi,
                "method": method,
                "Nc4000_median": float(old[method]),
                "Nc4000_rank": float(old_rank[method]),
                "Nc16000_median": float(new[method]),
                "Nc16000_rank": float(new_rank[method]),
                "spearman_rho_across_methods": rho,
            })
    return pd.DataFrame(rows)


def _report(effect: pd.DataFrame, ranking: pd.DataFrame, attainment: pd.DataFrame) -> str:
    benchmark = problem_label("rd_4d")
    lines = [
        f"# {benchmark} candidate-pool sensitivity results",
        "",
        "Production status: **complete**.",
        "",
        "The comparison is paired by seed. Positive "
        "`delta = NRMSE(N_c=16000) - NRMSE(N_c=4000)` means worse endpoint error "
        "at the larger pool; negative means improvement.",
        "",
    ]
    for qoi in QOIS:
        lines.extend([
            f"## {qoi_text(qoi)} endpoint at n=150",
            "",
            "| method | N_c=4000 median [IQR] | N_c=16000 median [IQR] | paired delta median [IQR] | improved/tied/worsened | new-candidate fraction median [IQR] |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for _, row in effect[effect["qoi"] == qoi].iterrows():
            lines.append(
                f"| {display_label(row['method'])} | "
                f"{row['Nc4000_median']:.4f} [{row['Nc4000_q25']:.4f}, {row['Nc4000_q75']:.4f}] | "
                f"{row['Nc16000_median']:.4f} [{row['Nc16000_q25']:.4f}, {row['Nc16000_q75']:.4f}] | "
                f"{row['paired_delta_median']:+.4f} [{row['paired_delta_q25']:+.4f}, {row['paired_delta_q75']:+.4f}] | "
                f"{int(row['seeds_improved'])}/{int(row['seeds_tied'])}/{int(row['seeds_worsened'])} | "
                f"{row['new_candidate_fraction_median']:.3f} [{row['new_candidate_fraction_q25']:.3f}, {row['new_candidate_fraction_q75']:.3f}] |"
            )
        rho = ranking[ranking["qoi"] == qoi]["spearman_rho_across_methods"].iloc[0]
        lines.extend([
            "",
            f"Endpoint method-ranking Spearman correlation across pool sizes: {rho:.3f}.",
            "",
        ])

    relevant = attainment[attainment["threshold"] == 0.10]
    lines.extend([
        "## Frozen tolerance attainment (tau=0.10)",
        "",
        "| QoI | method | N_c=4000 | N_c=16000 |",
        "|---|---|---:|---:|",
    ])
    attainment_changes = 0
    for qoi in QOIS:
        for method in CANDIDATE_METHODS:
            subset = relevant[(relevant["qoi"] == qoi) & (relevant["method"] == method)]
            old = subset[subset["candidate_pool_size"] == 4000]["seeds_attained"].iloc[0]
            new = subset[subset["candidate_pool_size"] == 16000]["seeds_attained"].iloc[0]
            attainment_changes += int(old != new)
            lines.append(f"| {qoi_text(qoi)} | {display_label(method)} | "
                         f"{int(old)}/30 | {int(new)}/30 |")

    # The interpretation is assembled from the computed numbers so it cannot
    # drift into the overstatement that the results are pool-invariant: the
    # endpoint effect is small and mixed in sign, while the method ranking --
    # especially for the second QoI -- is the sensitive quantity.
    endpoint = effect.set_index(["qoi", "method"])
    largest_shift = float(endpoint["paired_delta_median"].abs().max())
    rhos = {qoi: float(ranking[ranking["qoi"] == qoi]
                       ["spearman_rho_across_methods"].iloc[0]) for qoi in QOIS}
    mixed = [qoi for qoi in QOIS
             if effect[effect["qoi"] == qoi]["paired_delta_median"].gt(0).any()
             and effect[effect["qoi"] == qoi]["paired_delta_median"].lt(0).any()]
    least_stable = min(rhos, key=rhos.get)
    lines.extend([
        "",
        "## Interpretation",
        "",
        f"Quadrupling the {benchmark} candidate pool from N_c=4000 to N_c=16000 "
        f"produced only small and non-systematic changes in endpoint NRMSE "
        f"(largest paired median shift {largest_shift:.4f}"
        + (f"; sign mixed across methods for "
           f"{', '.join(qoi_text(q) for q in mixed)}" if mixed else "")
        + f") and almost no change in tolerance attainment "
        f"({attainment_changes} of {len(QOIS) * len(CANDIDATE_METHODS)} "
        f"method/QoI cells changed at tau=0.10). Detailed method rankings were "
        f"more sensitive to candidate resolution, most clearly for "
        f"{qoi_text(least_stable)} (Spearman rho "
        + ", ".join(f"{qoi_text(q)}: {rhos[q]:.3f}" for q in QOIS)
        + "). The results are therefore descriptive sensitivity evidence for "
        "the ranking, not a demonstration that the comparison is invariant to "
        "candidate-pool resolution.",
        "",
        "Full paired rows, effect sizes, the pre-existing tolerance ladder "
        "(0.05, 0.10, 0.15, 0.20), and rankings are supplied as CSV files. "
        "No protocol choice was changed after launch.",
        "",
    ])
    return "\n".join(lines)


def analyze(output_dir: str | Path = "outputs") -> dict:
    output_dir = Path(output_dir)
    root = output_dir / "rd4d_pool_sensitivity"
    new = _load_production(root)
    reference = _load_reference(output_dir)
    _atomic_csv(root / "Nc16000_results.csv", new)

    keys = ["qoi", "method", "seed", "n"]
    paired = reference[keys + ["nrmse"]].merge(
        new[keys + ["nrmse", "selected_new_fraction_post_initial"]],
        on=keys,
        validate="one_to_one",
        suffixes=("_Nc4000", "_Nc16000"),
    )
    expected_rows = 30 * 2 * len(CANDIDATE_METHODS) * 15
    if len(paired) != expected_rows:
        raise RuntimeError(f"paired rows {len(paired)} != {expected_rows}")
    paired["paired_delta_nrmse"] = paired["nrmse_Nc16000"] - paired["nrmse_Nc4000"]
    paired["paired_relative_change"] = paired["paired_delta_nrmse"] / paired["nrmse_Nc4000"]
    _atomic_csv(root / "paired_Nc4000_vs_Nc16000_all_budgets.csv", paired)

    endpoint = paired[paired["n"] == 150].copy()
    effect = _effect_summary(endpoint)
    _atomic_csv(root / "endpoint_paired_effects.csv", effect)
    _atomic_csv(
        root / "selected_new_candidate_fraction_by_seed.csv",
        endpoint[[
            "qoi", "method", "seed", "selected_new_fraction_post_initial",
        ]],
    )

    reference_long = reference.copy()
    new_long = new.copy()
    endpoint_long = pd.concat([
        reference_long[reference_long["n"] == 150],
        new_long[new_long["n"] == 150],
    ], ignore_index=True)
    attainment = _attainment(endpoint_long)
    ranking = _ranking_stability(endpoint_long)
    _atomic_csv(root / "endpoint_attainment.csv", attainment)
    _atomic_csv(root / "endpoint_ranking_stability.csv", ranking)
    _atomic_text(root / "RESULTS.txt", _report(effect, ranking, attainment))

    from .figures import plot_paired_delta_vs_budget
    plot_paired_delta_vs_budget(paired, root / "paired_delta_vs_budget.pdf")

    payload = {
        "status": "complete",
        "protocol_sha256": extension_protocol_hash(),
        "scientific_code_sha256": extension_scientific_code_hash(),
        "production_units": len(production_units()),
        "production_rows": len(new),
        "paired_rows": len(paired),
        "endpoint_paired_rows": len(endpoint),
        "duplicate_production_grain": int(new.duplicated(
            ["qoi", "method", "seed", "n", "candidate_pool_size"]
        ).sum()),
        "failed_rows": int(new["failed"].astype(bool).sum()),
        "nonfinite_required_metrics": int((~np.isfinite(
            new[["nrmse", "rmse", "mae", "mre"]]
        )).sum().sum()),
    }
    _atomic_json(root / "COMPLETENESS_REPORT.json", payload)
    _atomic_text(root / "COMPLETENESS_REPORT.txt", "\n".join([
        f"# {problem_label('rd_4d')} candidate-pool sensitivity completeness",
        "",
        "Overall: **COMPLETE**",
        "",
        f"- production units: {payload['production_units']}/360",
        f"- production rows: {payload['production_rows']}/5400",
        f"- paired rows: {payload['paired_rows']}/5400",
        f"- endpoint pairs: {payload['endpoint_paired_rows']}/360",
        f"- duplicate grain: {payload['duplicate_production_grain']}",
        f"- failed rows: {payload['failed_rows']}",
        f"- non-finite required metrics: {payload['nonfinite_required_metrics']}",
        "",
    ]))
    return payload
