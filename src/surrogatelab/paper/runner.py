"""``run``: one problem x QoI x strategy of the frozen equal-budget protocol.

The protocol constants are the ones in :class:`~surrogatelab.pipeline.spec.RunSpec`
and in the :class:`~surrogatelab.problems.base.Problem` classes; the command
line only selects which slice of that protocol to execute. Because every
design depends on nothing but ``(strategy, seed)`` and the fixed candidate
pool, running one slice reproduces exactly the rows the full campaign wrote
for that slice.

Each invocation writes ``results/runs/<problem>_<qoi>_<strategy>/results.csv``
and, for the two boundary-layer problems, the secondary grid-stress rescoring
of the *same* designs. When a frozen record for the slice is present the run
is compared against it cell by cell and the agreement is reported in
significant digits.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..pipeline.experiment import ExperimentConfig, rescore_designs, run_comparison
from ..pipeline.protocol import production_problems
from ..pipeline.spec import RunSpec
from .naming import PROBLEM, QOI, RESULTS, ROOT, SLUG, STRATEGY, resolve_qoi
from .workspace import stage


def _relative(path: Path) -> str:
    """Repository-relative path string, so no absolute path is ever recorded."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _significant_digits(reference: float, value: float) -> float:
    """Matching significant decimal digits between two floats."""
    if reference == value:
        return math.inf
    if reference == 0.0:
        return 0.0
    relative = abs(value - reference) / abs(reference)
    if relative <= 0.0:
        return math.inf
    return -math.log10(relative)


def _frozen_slice(data_tables: Path, sensitivity_dir: Path, label: str, qoi: str,
                  sampler: str, seeds: tuple[int, ...]) -> pd.DataFrame | None:
    """The frozen replicate rows for this slice, or ``None`` if not shipped.

    Parsed with ``float_precision="round_trip"`` so the comparison reflects the
    decimal string actually stored rather than pandas' faster, not
    correctly-rounded default parser.
    """
    if sampler == "sequential-maximin":
        path = sensitivity_dir / "sequential_maximin_results.csv"
        if not path.exists():
            return None
        frame = pd.read_csv(path, float_precision="round_trip")
        frame = frame[frame["problem"] == label].rename(columns={"method": "sampler"})
    else:
        path = data_tables / f"{SLUG[label]}_surrogate_results.csv"
        if not path.exists():
            return None
        frame = pd.read_csv(path, float_precision="round_trip")
    frame = frame[(frame["qoi"] == qoi) & (frame["sampler"] == sampler)
                  & (frame["seed"].isin(seeds))]
    return frame[["seed", "n", "nrmse"]].sort_values(["seed", "n"]) if len(frame) else None


def compare_with_frozen(fresh: pd.DataFrame, frozen: pd.DataFrame) -> dict:
    """Cell-by-cell agreement between a fresh run and the frozen record."""
    merged = frozen.merge(
        fresh[["seed", "n", "nrmse"]], on=["seed", "n"],
        how="inner", suffixes=("_frozen", "_rerun"),
    )
    if merged.empty:
        return {"compared_cells": 0}
    digits = [
        _significant_digits(float(a), float(b))
        for a, b in zip(merged["nrmse_frozen"], merged["nrmse_rerun"])
    ]
    finite = [d for d in digits if math.isfinite(d)]
    worst_index = int(np.argmin(digits)) if finite else 0
    return {
        "compared_cells": int(len(merged)),
        "exact_bitwise_matches": int(sum(1 for d in digits if math.isinf(d))),
        "min_matching_significant_digits": (min(finite) if finite else math.inf),
        "max_absolute_difference": float(
            (merged["nrmse_rerun"] - merged["nrmse_frozen"]).abs().max()
        ),
        "worst_cell": {
            "seed": int(merged["seed"].iloc[worst_index]),
            "n": int(merged["n"].iloc[worst_index]),
            "frozen": float(merged["nrmse_frozen"].iloc[worst_index]),
            "rerun": float(merged["nrmse_rerun"].iloc[worst_index]),
        },
    }


def run_slice(problem_cli: str, qoi_cli: str, strategy_cli: str,
              seeds: tuple[int, ...], *, results_dir: Path | str | None = None,
              use_cache: bool = True, verbose: bool = True) -> dict:
    """Run one slice of the protocol and return the run record."""
    label = PROBLEM[problem_cli]
    qoi = resolve_qoi(problem_cli, qoi_cli)
    sampler = STRATEGY[strategy_cli]

    results = Path(results_dir) if results_dir is not None else RESULTS
    stage(results_dir=results)
    spec = RunSpec(seeds=seeds)
    entry = {e.label: e for e in production_problems(spec)}[label]

    cfg = ExperimentConfig.from_spec(
        spec, budgets=entry.budgets, log_transform=entry.log_transform,
        dim=entry.problem.dim, test_set="random",
    )
    if verbose:
        print(f"[run] {label} / {qoi} / {sampler}")
        print(f"[run] seeds={list(seeds)} budgets={list(entry.budgets)} "
              f"tau={entry.tolerance} log_transform={entry.log_transform}")
        print(f"[run] validation: {spec.random_test_size} uniform-random points, "
              f"seed {spec.random_test_seed}")

    cache_path = None
    if use_cache and hasattr(entry.problem, "load_cache"):
        # the reaction-diffusion forward model costs ~0.5 s a solve, so its
        # evaluations are cached between commands; the cache is fingerprinted
        # by the problem identity, so a stale file is rejected, not reused
        (results / "cache").mkdir(parents=True, exist_ok=True)
        cache_path = results / "cache" / f"{entry.slug}.pkl"
        loaded = entry.problem.load_cache(cache_path)
        if verbose and loaded:
            print(f"[run] loaded {loaded} cached forward evaluations")

    started = time.perf_counter()
    fresh, designs = run_comparison(entry.problem, [qoi], [sampler], cfg)
    fresh.insert(0, "problem", label)
    elapsed = time.perf_counter() - started

    out_dir = results / "runs" / f"{SLUG[label]}_{qoi_cli}_{strategy_cli}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(out_dir / "results.csv", index=False)

    grid_path = None
    if entry.grid_stress:
        cfg_grid = ExperimentConfig.from_spec(
            spec, budgets=entry.budgets, log_transform=entry.log_transform,
            dim=entry.problem.dim, test_set="grid",
        )
        grid = rescore_designs(entry.problem, [qoi], designs, cfg_grid)
        grid.insert(0, "problem", label)
        grid_path = out_dir / "grid_stress_results.csv"
        grid.to_csv(grid_path, index=False)

    if cache_path is not None:
        entry.problem.save_cache(cache_path)

    record = {
        "problem": problem_cli,
        "qoi": qoi_cli,
        "strategy": strategy_cli,
        "internal": {"problem": label, "qoi": qoi, "sampler": sampler},
        "seeds": list(seeds),
        "budgets": list(entry.budgets),
        "tolerance": entry.tolerance,
        "validation": {"size": spec.random_test_size, "seed": spec.random_test_seed},
        "candidate_pool": {"size": spec.candidate_pool_size,
                           "seed_rule": "1000 + design seed"},
        "wall_clock_seconds": round(elapsed, 2),
        "forward_model_solves": int(getattr(entry.problem, "n_solver_calls", 0)),
        "results_csv": _relative(out_dir / "results.csv"),
        "grid_stress_csv": _relative(grid_path) if grid_path else None,
    }

    frozen = _frozen_slice(results / "tables", results / "sensitivity",
                           label, qoi, sampler, seeds)
    if frozen is not None:
        record["comparison_with_frozen_record"] = compare_with_frozen(fresh, frozen)

    with (out_dir / "run.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False, default=str)

    if verbose:
        endpoint = fresh[fresh["n"] == entry.budgets[-1]]
        print(f"[run] done in {elapsed:.1f}s; wrote {_relative(out_dir / 'results.csv')}")
        print(f"[run] endpoint NRMSE at n={entry.budgets[-1]}:")
        for _, row in endpoint.iterrows():
            print(f"        seed {int(row['seed']):2d}  {row['nrmse']!r}")
        _print_comparison(record.get("comparison_with_frozen_record"))
    return record


def _print_comparison(comparison: dict | None) -> None:
    if not comparison or not comparison.get("compared_cells"):
        print("[run] no frozen record shipped for this slice; nothing to compare")
        return
    digits = comparison["min_matching_significant_digits"]
    shown = "exact (bitwise)" if math.isinf(digits) else f"{digits:.1f}"
    print(f"[run] compared {comparison['compared_cells']} cells against the "
          f"frozen record")
    print(f"[run]   bitwise-identical cells : "
          f"{comparison['exact_bitwise_matches']}/{comparison['compared_cells']}")
    print(f"[run]   worst agreement         : {shown} significant digits")
    print(f"[run]   max absolute difference : "
          f"{comparison['max_absolute_difference']:.3e}")
    ok = math.isinf(digits) or digits >= 10.0
    print(f"[run]   verdict                 : "
          f"{'MATCH' if ok else 'MISMATCH (<10 significant digits)'}")


# --- the complete primary comparison ----------------------------------------


def full_sequence() -> list[tuple[str, str, str]]:
    """All 63 (problem, QoI, strategy) slices, in the paper's order."""
    slices: list[tuple[str, str, str]] = []
    for problem_cli, label in PROBLEM.items():
        for qoi_cli in QOI[label]:
            for strategy_cli in STRATEGY:
                slices.append((problem_cli, qoi_cli, strategy_cli))
    return slices


def _slice_completed(results: Path, label: str, qoi_cli: str, strategy_cli: str,
                     seeds: tuple[int, ...], budgets: tuple[int, ...]) -> bool:
    """True when a previous run already covers every requested seed and budget.

    ``run.json`` is written last by :func:`run_slice` (after the results CSV
    and, for the boundary-layer problems, the grid-stress rescoring), so its
    presence is the completion marker; the CSV alone could belong to an
    interrupted invocation.
    """
    slice_dir = results / "runs" / f"{SLUG[label]}_{qoi_cli}_{strategy_cli}"
    path = slice_dir / "results.csv"
    if not path.exists() or not (slice_dir / "run.json").exists():
        return False
    try:
        frame = pd.read_csv(path, usecols=["seed", "n"])
    except (OSError, ValueError):
        return False
    budgets_per_seed = frame.groupby("seed")["n"].apply(set)
    required = set(budgets)
    return all(required <= budgets_per_seed.get(seed, set()) for seed in seeds)


def run_full(seeds: tuple[int, ...], *, results_dir: Path | str | None = None,
             use_cache: bool = True, verbose: bool = True) -> dict:
    """Run the complete primary comparison, slice by slice, resumably.

    Every (problem, QoI, strategy) slice is executed through
    :func:`run_slice`, so each one is compared against its frozen record as
    it completes. Slices whose stored output already covers the requested
    seeds are skipped, which makes the command safe to interrupt and re-run.
    """
    from ..pipeline.protocol import production_problems

    results = Path(results_dir) if results_dir is not None else RESULTS
    stage(results_dir=results)
    entries = {e.label: e for e in production_problems(RunSpec(seeds=seeds))}
    slices = full_sequence()

    if verbose:
        print("[run-all] complete primary comparison: "
              f"{len(slices)} slices = 7 problem-QoI combinations x 9 strategies, "
              f"seeds {list(seeds)}")
        print("[run-all] WARNING: this is a long computation. With all 30 seeds "
              "expect on the order of a day on one core; the two "
              "reaction-diffusion problems dominate (Branin, Heat and Graetz "
              "together finish within about an hour). Completed slices are "
              "skipped on re-run, so the command can be interrupted and "
              "resumed at any time.")

    records: list[dict] = []
    skipped: list[str] = []
    for index, (problem_cli, qoi_cli, strategy_cli) in enumerate(slices, start=1):
        label = PROBLEM[problem_cli]
        entry = entries[label]
        name = f"{SLUG[label]}_{qoi_cli}_{strategy_cli}"
        if _slice_completed(results, label, qoi_cli, strategy_cli,
                            seeds, entry.budgets):
            skipped.append(name)
            if verbose:
                print(f"[run-all] {index:2d}/{len(slices)} {name}: already "
                      "complete, skipped")
            continue
        if verbose:
            print(f"[run-all] {index:2d}/{len(slices)} {name}")
        records.append(run_slice(problem_cli, qoi_cli, strategy_cli, seeds,
                                 results_dir=results, use_cache=use_cache,
                                 verbose=verbose))

    # Aggregate over this invocation AND the slices skipped as complete, whose
    # comparisons persist in their run.json records, so a resumed run reports
    # the same totals as an uninterrupted one.
    pairs = [(r["internal"], r["comparison_with_frozen_record"])
             for r in records
             if r.get("comparison_with_frozen_record", {}).get("compared_cells")]
    for name in skipped:
        record_path = results / "runs" / name / "run.json"
        try:
            with record_path.open(encoding="utf-8") as handle:
                stored = json.load(handle)
        except (OSError, ValueError):
            continue
        comparison = stored.get("comparison_with_frozen_record") or {}
        if comparison.get("compared_cells"):
            pairs.append((stored.get("internal", {"slice": name}), comparison))
    total_cells = sum(c["compared_cells"] for _i, c in pairs)
    worst = min((float(c["min_matching_significant_digits"])
                 for _i, c in pairs), default=math.inf)
    mismatches = [
        internal for internal, c in pairs
        if not (math.isinf(float(c["min_matching_significant_digits"]))
                or float(c["min_matching_significant_digits"]) >= 10.0)
    ]
    summary = {
        "seeds": list(seeds),
        "slices_total": len(slices),
        "slices_run": len(records),
        "slices_skipped_as_complete": skipped,
        "cells_compared_against_frozen_records": total_cells,
        "worst_agreement_significant_digits": (
            None if total_cells == 0
            else "exact" if math.isinf(worst) else round(worst, 2)),
        "slices_below_10_significant_digits": mismatches,
        "wall_clock_seconds": round(sum(r["wall_clock_seconds"]
                                        for r in records), 1),
    }
    summary_path = results / "runs" / "full_run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, default=str)
    if verbose:
        shown = summary["worst_agreement_significant_digits"]
        print(f"[run-all] finished: {len(records)} slices run, "
              f"{len(skipped)} skipped as complete")
        print(f"[run-all] {total_cells} cells compared against the frozen "
              f"records; worst agreement {shown} significant digits; "
              f"{len(mismatches)} slice(s) below 10")
        print(f"[run-all] summary written to {_relative(summary_path)}")
    return summary
