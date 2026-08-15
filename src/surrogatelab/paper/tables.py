"""``analyze``: every numbered table of the paper, from the stored CSVs.

Pure post-processing -- no forward model is solved and no design is rebuilt.
Each table is written as one tidy CSV under ``results/tables/`` and rendered
into ``results/tables/paper_tables.txt`` in the paper's own layout so the two
can be compared cell by cell.

    Table 6.1  final-budget random-validation NRMSE, nine strategies
    Table 6.2  best final-budget error reduction relative to LHS
    Table 6.3  tolerance attainment and conditional first attaining budget
    Table 6.4  Heat final-budget attainment at three thresholds
    Table 6.5  candidate-pool geometry in two and four parameters
    Table 6.6  final-budget grid-stress NRMSE
    Table 6.7  ten-seed RBF/Kriging backbone comparison
    Table A.1  paired (seed-index) endpoint statistics versus LHS
    Table A.2  endpoint conclusions that differ between the two analyses

Intermediate replicate-level statistics (per-seed endpoints, the paired
Wilcoxon family, the independent permutation family, attainment by budget) are
written alongside them because the tables above are read off those files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..labels import display_label, problem_label, qoi_text
from ..pipeline.endpoint_stats import (
    final_budget_error_reduction,
    final_nrmse_pairwise_stats,
    final_nrmse_seed_level,
)
from ..pipeline.protocol import production_problems
from ..robustness.attainment import (
    attainment_by_budget,
    first_evaluated_budget_summary,
)
from ..robustness.unpaired import compute_unpaired_sensitivity
from .naming import (
    ADAPTIVE_STRATEGIES,
    EIGHT_STRATEGIES,
    NINE_STRATEGIES,
    SLUG,
)
from .workspace import stage

#: the seven (problem, QoI) columns, in the order every wide table uses
COLUMNS: tuple[tuple[str, str], ...] = (
    ("Branin", "f"), ("Heat", "q"), ("Graetz", "q"),
    ("RD-2D", "J"), ("RD-2D", "J2"), ("RD-4D", "J"), ("RD-4D", "J2"),
)

#: Heat final-budget attainment thresholds (Table 6.4)
HEAT_THRESHOLDS: tuple[float, ...] = (0.10, 0.12, 0.15)

#: candidate-pool geometry probe protocol (Table 6.5)
GEOMETRY_PROBE_SIZE = 20_000
GEOMETRY_PROBE_SEED = 20_260_812
GEOMETRY_POOL_SEEDS = 30
GEOMETRY_POOL_SIZE = 4000
GEOMETRY_BLOCKING_RADIUS = 0.01

#: the Kriging backbone diagnostic is a ten-seed comparison (Table 6.7)
BACKBONE_SEEDS = 10
BACKBONE_METHODS: tuple[str, ...] = ("LHS",) + ADAPTIVE_STRATEGIES


# --- helpers ----------------------------------------------------------------


def _entries() -> dict:
    return {e.label: e for e in production_problems()}


def _endpoint(frame: pd.DataFrame, qoi: str, n_max: int) -> pd.DataFrame:
    return frame[(frame["qoi"] == qoi) & (frame["n"] == n_max)]


def _band(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    return (float(np.median(values)),
            float(np.percentile(values, 25)),
            float(np.percentile(values, 75)))


def _maximin(sensitivity_dir: Path) -> pd.DataFrame:
    """Sequential-maximin replicate rows, renamed onto the primary schema."""
    frame = pd.read_csv(sensitivity_dir / "sequential_maximin_results.csv")
    return frame.rename(columns={"method": "sampler"})


def _cell(median: float, q25: float, q75: float) -> str:
    return f"{median:.4f} [{q25:.4f}, {q75:.4f}]"


# --- Table 6.1 --------------------------------------------------------------


def table_6_1(tables: Path, sensitivity: Path, unpaired: pd.DataFrame) -> pd.DataFrame:
    """Final-budget random-validation NRMSE over thirty seeds, nine strategies.

    ``supported_vs_lhs`` marks the paper's dagger: an improvement over LHS that
    both Holm-adjusted analyses support. Sequential maximin was not part of
    those original Holm families, so its cells are never daggered.
    """
    entries = _entries()
    maximin = _maximin(sensitivity)
    supported = {
        (r["problem"], r["qoi"], r["method"])
        for _, r in unpaired.iterrows()
        if r["baseline"] == "LHS"
        and r["paired_conclusion"] == "method_better"
        and r["unpaired_conclusion"] == "method_better"
    }
    rows = []
    for label, qoi in COLUMNS:
        entry = entries[label]
        n_max = entry.budgets[-1]
        primary = pd.read_csv(tables / f"{SLUG[label]}_surrogate_results.csv")
        for method in NINE_STRATEGIES:
            if method == "sequential-maximin":
                source = maximin[maximin["problem"] == label]
            else:
                source = primary
            values = _endpoint(source, qoi, n_max)
            values = values[values["sampler"] == method]["nrmse"].to_numpy(dtype=float)
            if not len(values):
                continue
            median, q25, q75 = _band(values)
            rows.append({
                "problem": problem_label(label), "qoi": qoi_text(qoi),
                "method": display_label(method), "internal_method": method,
                "n_max": n_max, "n_seeds": int(len(values)),
                "median_nrmse": median, "q25": q25, "q75": q75,
                "supported_vs_lhs": (label, qoi, method) in supported,
            })
    frame = pd.DataFrame(rows)
    lowest = frame.loc[frame.groupby(["problem", "qoi"])["median_nrmse"].idxmin()]
    lowest_keys = set(zip(lowest["problem"], lowest["qoi"], lowest["method"]))
    frame["lowest_median_in_column"] = [
        (p, q, m) in lowest_keys
        for p, q, m in zip(frame["problem"], frame["qoi"], frame["method"])
    ]
    return frame


# --- Table 6.2 --------------------------------------------------------------


def table_6_2(seed_level: pd.DataFrame, pairwise: pd.DataFrame,
              unpaired: pd.DataFrame) -> pd.DataFrame:
    """Best final-budget error reduction relative to LHS (eight-method family).

    Sequential maximin is excluded, matching the paper: the ratios and their
    Holm-adjusted support come from the original eight-method comparison.
    """
    eight = seed_level[seed_level["method"].isin(EIGHT_STRATEGIES)]
    reduction = final_budget_error_reduction(eight, pairwise)
    unpaired_p = {
        (r["problem"], r["qoi"], r["method"]): r["permutation_p_holm"]
        for _, r in unpaired.iterrows() if r["baseline"] == "LHS"
    }
    rows = []
    for _, r in reduction.iterrows():
        key = (r["problem"], r["qoi"], r["best_method"])
        rows.append({
            "problem": problem_label(r["problem"]), "qoi": qoi_text(r["qoi"]),
            "lowest_median_method": display_label(r["best_method"]),
            "median_nrmse_best": r["median_nrmse_best"],
            "iqr_best": r["iqr_best"],
            "median_nrmse_lhs": r["median_nrmse_lhs"],
            "iqr_lhs": r["iqr_lhs"],
            "ratio_of_medians": r["ratio_of_medians"],
            "holm_p_paired": r["holm_p_vs_lhs"],
            "holm_p_unpaired": unpaired_p.get(key, np.nan),
            "label": ("robust" if r["label"] == "statistically_supported"
                      else "descriptive"),
        })
    return pd.DataFrame(rows)


# --- Table 6.3 --------------------------------------------------------------


def _first_budget_rows(frame: pd.DataFrame, label: str, qoi: str, method: str,
                       tol: float) -> dict:
    subset = frame[(frame["qoi"] == qoi) & (frame["sampler"] == method)]
    firsts = []
    for _seed, group in subset.groupby("seed"):
        ordered = group.sort_values("n")
        hit = ordered[ordered["nrmse"] <= tol]
        if len(hit):
            firsts.append(int(hit["n"].iloc[0]))
    n_total = int(subset["seed"].nunique())
    values = np.array(firsts, dtype=float)
    return {
        "problem": problem_label(label), "qoi": qoi_text(qoi),
        "method": display_label(method), "internal_method": method, "tau": tol,
        "n_attained": len(firsts), "n_total": n_total,
        "conditional_median_budget": float(np.median(values)) if len(firsts) else np.nan,
        "conditional_q1": float(np.percentile(values, 25)) if len(firsts) else np.nan,
        "conditional_q3": float(np.percentile(values, 75)) if len(firsts) else np.nan,
    }


def table_6_3(tables: Path, sensitivity: Path, summary: pd.DataFrame) -> pd.DataFrame:
    """Attainment count and conditional first attaining budget, nine strategies."""
    entries = _entries()
    maximin = _maximin(sensitivity)
    indexed = {
        (r["problem"], r["qoi"], r["method"]): r for _, r in summary.iterrows()
    }
    rows = []
    for label, qoi in COLUMNS:
        entry = entries[label]
        tol = float(entry.tolerance)
        for method in NINE_STRATEGIES:
            if method == "sequential-maximin":
                row = _first_budget_rows(
                    maximin[maximin["problem"] == label], label, qoi, method, tol)
                row["trajectory_type"] = "nested_adaptive"
            else:
                source = indexed[(label, qoi, method)]
                row = {
                    "problem": problem_label(label), "qoi": qoi_text(qoi),
                    "method": display_label(method), "internal_method": method,
                    "tau": tol,
                    "n_attained": int(source["n_attained"]),
                    "n_total": int(source["n_total"]),
                    "conditional_median_budget": source["conditional_median_budget"],
                    "conditional_q1": source["conditional_q1"],
                    "conditional_q3": source["conditional_q3"],
                    "trajectory_type": source["trajectory_type"],
                }
            row["cell"] = _attainment_cell(row)
            rows.append(row)
    return pd.DataFrame(rows)


def _attainment_cell(row: dict) -> str:
    reach = f"{int(row['n_attained'])}/{int(row['n_total'])}"
    median = row["conditional_median_budget"]
    if not row["n_attained"] or median != median:
        return f"{reach}; --"
    return (f"{reach}; {median:g} "
            f"[{row['conditional_q1']:g}--{row['conditional_q3']:g}]")


# --- Table 6.4 --------------------------------------------------------------


def table_6_4(tables: Path, sensitivity: Path) -> pd.DataFrame:
    """Heat final-budget attainment counts at three physical-scale thresholds."""
    heat = pd.read_csv(tables / "heat_surrogate_results.csv")
    maximin = _maximin(sensitivity)
    endpoint = heat[heat["n"] == 120]
    maximin_heat = maximin[(maximin["problem"] == "Heat") & (maximin["n"] == 120)]
    rows = []
    for method in NINE_STRATEGIES:
        source = maximin_heat if method == "sequential-maximin" else endpoint
        values = source[source["sampler"] == method]["nrmse"].to_numpy(dtype=float)
        if not len(values):
            continue
        for threshold in HEAT_THRESHOLDS:
            attained = int(np.sum(values <= threshold))
            rows.append({
                "problem": "Heat", "budget": 120,
                "method": display_label(method), "internal_method": method,
                "threshold": threshold,
                "n_attained": attained, "n_total": int(len(values)),
                "attainment_probability": attained / len(values),
            })
    return pd.DataFrame(rows)


# --- Table 6.5 --------------------------------------------------------------


def table_6_5() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Geometry of the production candidate pools in two and four parameters.

    A response-free diagnostic: for each of the thirty production pool seeds it
    draws independent probe points and measures their distance to the nearest
    candidate, plus the fraction of pool points whose nearest neighbour lies
    inside the blocking radius. No forward model is solved.
    """
    by_seed: list[dict] = []
    summary: list[dict] = []
    for dimension in (2, 4):
        probe_distances = []
        neighbour_distances = []
        for seed in range(GEOMETRY_POOL_SEEDS):
            pool_seed = 1000 + seed
            pool = np.random.default_rng(pool_seed).uniform(
                0.0, 1.0, (GEOMETRY_POOL_SIZE, dimension))
            probe_seed = GEOMETRY_PROBE_SEED + 1000 * dimension + seed
            probes = np.random.default_rng(probe_seed).uniform(
                0.0, 1.0, (GEOMETRY_PROBE_SIZE, dimension))
            tree = cKDTree(pool)
            probe_distance = tree.query(probes, k=1, workers=1)[0]
            nearest_other = tree.query(pool, k=2, workers=1)[0][:, 1]
            probe_distances.append(probe_distance)
            neighbour_distances.append(nearest_other)
            by_seed.append({
                "dimension": dimension, "pool_seed": pool_seed,
                "probe_seed": probe_seed,
                "candidate_pool_size": GEOMETRY_POOL_SIZE,
                "probe_size": GEOMETRY_PROBE_SIZE,
                "blocking_radius": GEOMETRY_BLOCKING_RADIUS,
                "probe_distance_median": float(np.median(probe_distance)),
                "probe_distance_p95": float(np.percentile(probe_distance, 95)),
                "probe_distance_max": float(probe_distance.max()),
                "blocking_active_fraction": float(
                    np.mean(nearest_other < GEOMETRY_BLOCKING_RADIUS)),
            })
        probe_all = np.concatenate(probe_distances)
        subset = [r for r in by_seed if r["dimension"] == dimension]
        summary.append({
            "n_params": dimension,
            "candidate_pool_size": GEOMETRY_POOL_SIZE,
            "pool_seeds": GEOMETRY_POOL_SEEDS,
            "probe_points_total": int(len(probe_all)),
            "probe_distance_median": float(np.median(probe_all)),
            "probe_distance_p95": float(np.percentile(probe_all, 95)),
            "probe_distance_approx_max": float(probe_all.max()),
            "blocking_active_fraction": float(
                np.mean([r["blocking_active_fraction"] for r in subset])),
        })
    return pd.DataFrame(summary), pd.DataFrame(by_seed)


# --- Table 6.6 --------------------------------------------------------------


def table_6_6(tables: Path) -> pd.DataFrame:
    """Final-budget grid-stress NRMSE for the two boundary-layer problems."""
    entries = _entries()
    rows = []
    for label in ("Heat", "Graetz"):
        entry = entries[label]
        path = tables / f"{SLUG[label]}_grid_stress_results.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        n_max = entry.budgets[-1]
        for method in EIGHT_STRATEGIES:
            values = _endpoint(frame, "q", n_max)
            values = values[values["sampler"] == method]["nrmse"].to_numpy(dtype=float)
            if not len(values):
                continue
            median, q25, q75 = _band(values)
            rows.append({
                "problem": problem_label(label), "qoi": qoi_text("q"),
                "method": display_label(method), "internal_method": method,
                "n_max": n_max, "n_seeds": int(len(values)),
                "grid_tolerance": entry.grid_tolerance,
                "median_nrmse": median, "q25": q25, "q75": q75,
            })
    return pd.DataFrame(rows)


# --- Table 6.7 --------------------------------------------------------------


def table_6_7(tables: Path) -> pd.DataFrame:
    """Ten-seed final-budget median NRMSE on the RBF and Kriging backbones."""
    entries = _entries()
    rows = []
    for label, qoi in COLUMNS:
        entry = entries[label]
        n_max = entry.budgets[-1]
        rbf = pd.read_csv(tables / f"{SLUG[label]}_surrogate_results.csv")
        kriging_path = tables / f"{SLUG[label]}_kriging_surrogate_results.csv"
        if not kriging_path.exists():
            continue
        kriging = pd.read_csv(kriging_path)
        rbf = rbf[rbf["seed"] < BACKBONE_SEEDS]
        for method in BACKBONE_METHODS:
            rbf_values = _endpoint(rbf, qoi, n_max)
            rbf_values = rbf_values[rbf_values["sampler"] == method]["nrmse"]
            kriging_values = _endpoint(kriging, qoi, n_max)
            kriging_values = kriging_values[kriging_values["sampler"] == method]["nrmse"]
            if not len(rbf_values) or not len(kriging_values):
                continue
            rows.append({
                "problem": problem_label(label), "qoi": qoi_text(qoi),
                "method": display_label(method), "internal_method": method,
                "n_max": n_max, "n_seeds": int(len(rbf_values)),
                "rbf_median_nrmse": float(rbf_values.median()),
                "kriging_median_nrmse": float(kriging_values.median()),
            })
    return pd.DataFrame(rows)


# --- Appendix tables --------------------------------------------------------


def table_a1(pairwise: pd.DataFrame) -> pd.DataFrame:
    """Thirty-seed paired endpoint statistics for adaptive methods versus LHS."""
    versus_lhs = pairwise[pairwise["baseline"] == "LHS"]
    order = {label: i for i, (label, _) in enumerate(COLUMNS)}
    rows = []
    for _, r in versus_lhs.iterrows():
        rows.append({
            "problem": problem_label(r["problem"]), "qoi": qoi_text(r["qoi"]),
            "method": display_label(r["method"]),
            "n_pairs": int(r["n_pairs"]),
            "median_difference": r["median_diff"],
            "ci95_low": r["diff_ci95_low"], "ci95_high": r["diff_ci95_high"],
            "wilcoxon_p_raw": r["wilcoxon_p"],
            "wilcoxon_p_holm": r["wilcoxon_p_holm"],
            "cliffs_delta": r["cliffs_delta"],
            "_order": (order.get(r["problem"], 99), r["qoi"]),
        })
    frame = pd.DataFrame(rows).sort_values("_order", kind="stable")
    return frame.drop(columns="_order").reset_index(drop=True)


def table_a2(unpaired: pd.DataFrame) -> pd.DataFrame:
    """Endpoint conclusions that differ between the two endpoint analyses."""
    disagree = unpaired[~unpaired["conclusion_agrees"].astype(bool)]
    rows = []
    for _, r in disagree.iterrows():
        rows.append({
            "problem": problem_label(r["problem"]), "qoi": qoi_text(r["qoi"]),
            "method": display_label(r["method"]), "baseline": r["baseline"],
            "median_difference": r["median_difference"],
            "paired_conclusion": r["paired_conclusion"],
            "unpaired_conclusion": r["unpaired_conclusion"],
            "paired_p_holm": r["paired_p_holm"],
            "unpaired_p_holm": r["permutation_p_holm"],
        })
    return pd.DataFrame(rows)


# --- rendering --------------------------------------------------------------


def _render(title: str, frame: pd.DataFrame, formatters: dict | None = None) -> str:
    shown = frame.copy()
    for column, fmt in (formatters or {}).items():
        if column in shown.columns:
            shown[column] = [fmt(v) for v in shown[column]]
    body = shown.to_string(index=False, max_colwidth=40)
    return f"{title}\n{'-' * len(title)}\n{body}\n"


def _wide(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    order = [f"{problem_label(p)} / {qoi_text(q)}" for p, q in COLUMNS]
    wide = frame.copy()
    wide["column"] = [f"{p} / {q}" for p, q in zip(wide["problem"], wide["qoi"])]
    pivot = wide.pivot_table(index="method", columns="column", values=value,
                             aggfunc="first")
    methods = [display_label(m) for m in NINE_STRATEGIES]
    pivot = pivot.reindex([m for m in methods if m in pivot.index])
    return pivot.reindex(columns=[c for c in order if c in pivot.columns])


# --- driver -----------------------------------------------------------------


def run_analysis(results_dir: Path | str | None = None, *,
                 verbose: bool = True) -> dict:
    """Write every numbered table plus its replicate-level inputs."""
    results = Path(stage(results_dir=results_dir))
    tables = results / "tables"
    sensitivity = results / "sensitivity"
    tables.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    log("[analyze] replicate-level endpoint statistics")
    seed_level = final_nrmse_seed_level(tables)
    seed_level.to_csv(tables / "final_nrmse_seed_level.csv", index=False)
    pairwise = final_nrmse_pairwise_stats(seed_level)
    pairwise.to_csv(tables / "final_nrmse_pairwise_stats.csv", index=False)

    log("[analyze] independent two-sample permutation analysis "
        "(9999 permutations, seed 0)")
    unpaired = compute_unpaired_sensitivity(results)
    (results / "robustness").mkdir(parents=True, exist_ok=True)
    unpaired.to_csv(results / "robustness" / "final_nrmse_unpaired_sensitivity.csv",
                    index=False)

    log("[analyze] tolerance attainment")
    by_budget = attainment_by_budget(results)
    by_budget.to_csv(results / "robustness" / "attainment_by_budget.csv", index=False)
    summary = first_evaluated_budget_summary(results)
    summary.to_csv(results / "robustness" / "first_evaluated_budget_summary.csv",
                   index=False)

    log("[analyze] paper tables")
    built = {
        "6.1": ("table_6_1_endpoint_nrmse.csv",
                table_6_1(tables, sensitivity, unpaired)),
        "6.2": ("table_6_2_error_reduction_vs_lhs.csv",
                table_6_2(seed_level, pairwise, unpaired)),
        "6.3": ("table_6_3_attainment.csv", table_6_3(tables, sensitivity, summary)),
        "6.4": ("table_6_4_heat_attainment_thresholds.csv",
                table_6_4(tables, sensitivity)),
        "6.6": ("table_6_6_grid_stress_endpoint.csv", table_6_6(tables)),
        "6.7": ("table_6_7_backbone_comparison.csv", table_6_7(tables)),
        "A.1": ("table_A1_paired_endpoint_statistics.csv", table_a1(pairwise)),
        "A.2": ("table_A2_paired_unpaired_disagreements.csv", table_a2(unpaired)),
    }
    geometry, geometry_by_seed = table_6_5()
    built["6.5"] = ("table_6_5_candidate_pool_geometry.csv", geometry)
    geometry_by_seed.to_csv(
        tables / "candidate_pool_geometry_by_seed.csv", index=False)

    written = {}
    for number in sorted(built, key=lambda k: (len(k), k)):
        name, frame = built[number]
        frame.to_csv(tables / name, index=False)
        written[number] = f"tables/{name}"
        log(f"  Table {number:<4} -> tables/{name}  ({len(frame)} rows)")

    text = _render_all(built)
    (tables / "paper_tables.txt").write_text(text, encoding="utf-8")
    log("[analyze] rendered all tables to tables/paper_tables.txt")
    if verbose:
        print()
        print(text)
    return {"tables": written, "rendered": "tables/paper_tables.txt"}


def _render_all(built: dict) -> str:
    t61 = built["6.1"][1].copy()
    t61["cell"] = [
        _cell(m, a, b) + ("+" if d else "")
        for m, a, b, d in zip(t61["median_nrmse"], t61["q25"], t61["q75"],
                              t61["supported_vs_lhs"])
    ]
    t66 = built["6.6"][1].copy()
    t66["cell"] = [_cell(m, a, b) for m, a, b in
                   zip(t66["median_nrmse"], t66["q25"], t66["q75"])]
    t67 = built["6.7"][1].copy()
    t67["cell"] = [f"{r:.4f}/{k:.4f}" for r, k in
                   zip(t67["rbf_median_nrmse"], t67["kriging_median_nrmse"])]
    t64 = built["6.4"][1].copy()
    t64["cell"] = [f"{a}/{n}" for a, n in zip(t64["n_attained"], t64["n_total"])]
    t64_wide = t64.pivot_table(index="method", columns="threshold", values="cell",
                               aggfunc="first")
    t64_wide = t64_wide.reindex(
        [display_label(m) for m in NINE_STRATEGIES
         if display_label(m) in t64_wide.index])

    parts = [
        "Paper tables regenerated from the stored replicate-level records.",
        "Cells marked + in Table 6.1 are improvements over LHS supported by both",
        "Holm-adjusted analyses (the paper prints a dagger).",
        "",
        _render("Table 6.1  Final-budget random-validation NRMSE "
                "(median [Q1, Q3], 30 seeds)", _wide(t61, "cell").reset_index()),
        _render("Table 6.2  Best final-budget error reduction relative to LHS",
                built["6.2"][1],
                {"ratio_of_medians": lambda v: f"{v:.2f}x",
                 "median_nrmse_best": lambda v: f"{v:.4f}",
                 "median_nrmse_lhs": lambda v: f"{v:.4f}",
                 "iqr_best": lambda v: f"{v:.4f}",
                 "iqr_lhs": lambda v: f"{v:.4f}",
                 "holm_p_paired": _p, "holm_p_unpaired": _p}),
        _render("Table 6.3  Tolerance attainment; conditional first evaluated "
                "budget [Q1--Q3]", _wide(built["6.3"][1], "cell").reset_index()),
        _render("Table 6.4  Heat final-budget (n=120) attainment counts",
                t64_wide.reset_index()),
        _render("Table 6.5  Candidate-pool geometry (Nc=4000, 30 pool seeds)",
                built["6.5"][1]),
        _render("Table 6.6  Final-budget grid-stress NRMSE (median [Q1, Q3])",
                t66.pivot_table(index="method", columns="problem", values="cell",
                                aggfunc="first")
                .reindex([display_label(m) for m in EIGHT_STRATEGIES])
                .reset_index()),
        _render("Table 6.7  Ten-seed final-budget median NRMSE (RBF/Kriging)",
                _wide(t67, "cell").reset_index()),
        _render("Table A.1  Thirty-seed paired endpoint statistics versus LHS",
                built["A.1"][1],
                {"median_difference": _num, "ci95_low": _num,
                 "ci95_high": _num,
                 "wilcoxon_p_raw": _p, "wilcoxon_p_holm": _p,
                 "cliffs_delta": lambda v: f"{v:.2f}"}),
        _render("Table A.2  Endpoint conclusions that differ between the two "
                "analyses", built["A.2"][1],
                {"median_difference": _num,
                 "paired_p_holm": _p, "unpaired_p_holm": _p}),
    ]
    return "\n".join(parts)


def _num(value) -> str:
    """Four decimals, or three significant digits for very small magnitudes."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "--"
    if value != value:
        return "--"
    return f"{value:.3g}" if 0.0 < abs(value) < 1e-3 else f"{value:.4f}"


def _p(value) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "--"
    if value != value:
        return "--"
    if value < 1e-6:
        return "<1e-6"
    if value < 1e-4:
        return "<1e-4"
    return f"{value:.4f}"
