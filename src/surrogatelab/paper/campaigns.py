"""``campaign``: the four sensitivity campaigns reported in Section 6.

    epsilon-sensitivity    Heat, scoring shape parameter in {0.5, 1, 2}
    transform-sensitivity  Heat, fitted target g = psi versus g = log psi
    pool-sensitivity       2S-RD-4P, candidate pool expanded to Nc = 16000
    validation-robustness  2S-RD-4P, independent 8192-point scrambled Sobol

Each campaign is additive: it writes only inside its own subdirectory of
``results/`` and reads the frozen primary records read-only. Production does
not start until the campaign's protocol audit and its isolated smoke gate both
pass against the active scientific code -- for the two Heat campaigns the
smoke gate reproduces frozen replicate NRMSE values to 1e-12, so a campaign
cannot silently run on drifted code.

The Heat campaigns are checkpointed per unit and resumable: re-running the
command continues where it stopped, and a completed unit is skipped only after
its checksums and protocol hashes revalidate.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from ..pool_sensitivity.analysis import analyze as analyze_pool
from ..pool_sensitivity.audit import (
    run_protocol_audit as pool_audit,
    run_smoke_tests as pool_smoke,
)
from ..pool_sensitivity.runner import run_campaign as run_pool_campaign
from ..robustness.rd4d_validation import run_rd4d_validation
from ..sensitivity.analysis import (
    _completed_production_frames,
    _epsilon_tables,
    _transform_tables,
)
from ..sensitivity.audit import run_protocol_audit, run_smoke_tests
from ..sensitivity.runner import run_production_campaign
from .naming import DATA
from .workspace import stage

#: campaign name -> (description, expected number of experimental units)
CAMPAIGNS: dict[str, tuple[str, str]] = {
    "epsilon-sensitivity": (
        "Heat, scoring shape parameter eps_score in {0.5, 1, 2}", "300 units"),
    "transform-sensitivity": (
        "Heat, fitted target g = psi versus g = log psi", "240 units"),
    "pool-sensitivity": (
        "2S-RD-4P, candidate pool expanded from Nc = 4000 to Nc = 16000",
        "360 units"),
    "validation-robustness": (
        "2S-RD-4P, independent 8192-point scrambled-Sobol validation",
        "8192 forward solves + 30 seeds x 2 QoIs x 9 methods"),
}

#: campaign -> the frozen record its aggregate output is compared against
_FROZEN = {
    "epsilon-sensitivity": ("sensitivity/epsilon_sensitivity_results.csv",
                            "sensitivity", "epsilon_sensitivity_results.csv"),
    "transform-sensitivity": ("sensitivity/transform_sensitivity_results.csv",
                              "sensitivity", "transform_sensitivity_results.csv"),
    "pool-sensitivity": ("pool_sensitivity/Nc16000_results.csv",
                         "rd4d_pool_sensitivity", "Nc16000_results.csv"),
    "validation-robustness": (
        "validation/rd4d_validation_size_sensitivity.csv",
        "robustness", "rd4d_validation_size_sensitivity.csv"),
}


def _compare_with_frozen(name: str, results: Path, key: list[str],
                         value: str = "nrmse") -> dict | None:
    """Largest absolute difference between a fresh aggregate and the frozen one."""
    frozen_rel, results_sub, filename = _FROZEN[name]
    frozen_path = DATA / frozen_rel
    fresh_path = results / results_sub / filename
    if not (frozen_path.exists() and fresh_path.exists()):
        return None
    frozen = pd.read_csv(frozen_path, float_precision="round_trip")
    fresh = pd.read_csv(fresh_path, float_precision="round_trip")
    if not set(key + [value]).issubset(set(frozen.columns) & set(fresh.columns)):
        return None
    merged = frozen[key + [value]].merge(
        fresh[key + [value]], on=key, how="inner", suffixes=("_frozen", "_rerun"))
    if merged.empty:
        return {"compared_cells": 0}
    difference = (merged[f"{value}_rerun"] - merged[f"{value}_frozen"]).abs()
    return {
        "compared_cells": int(len(merged)),
        "max_absolute_difference": float(difference.max()),
        "cells_bitwise_identical": int((difference == 0.0).sum()),
    }


def _heat_campaign(experiment: str, results: Path, max_units: int | None,
                   verbose: bool) -> dict:
    run_protocol_audit(results, verbose=verbose)
    run_smoke_tests(results, verbose=verbose)
    progress = run_production_campaign(
        results, experiment=experiment, max_units=max_units, verbose=verbose)
    production, completeness = _completed_production_frames(results)
    campaign_root = results / "sensitivity"
    if len(production):
        if experiment == "epsilon_sensitivity":
            _epsilon_tables(results, production, campaign_root)
        else:
            _transform_tables(results, production, campaign_root)
    return {"progress": progress, "completeness": completeness[experiment]}


def run_campaign(name: str, *, results_dir: Path | str | None = None,
                 max_units: int | None = None, verbose: bool = True) -> dict:
    """Run (or resume) one campaign and report its agreement with the record."""
    if name not in CAMPAIGNS:
        raise SystemExit(
            f"unknown campaign {name!r}; choose from {', '.join(CAMPAIGNS)}")
    results = Path(stage(results_dir=results_dir))
    if verbose:
        description, size = CAMPAIGNS[name]
        print(f"[campaign] {name}: {description} ({size})")

    if name == "epsilon-sensitivity":
        payload = _heat_campaign("epsilon_sensitivity", results, max_units, verbose)
        comparison = _compare_with_frozen(
            name, results, ["method", "seed", "n", "epsilon_score"])
    elif name == "transform-sensitivity":
        payload = _heat_campaign("transform_sensitivity", results, max_units, verbose)
        comparison = _compare_with_frozen(
            name, results, ["method", "seed", "n", "log_transform"])
    elif name == "pool-sensitivity":
        pool_audit(results, verbose=verbose)
        pool_smoke(results, verbose=verbose)
        payload = {"progress": run_pool_campaign(results, max_units=max_units)}
        try:
            payload["analysis"] = analyze_pool(results)
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            # the aggregate needs all 360 units; a partial resume stops here
            payload["analysis"] = {"status": "incomplete", "reason": str(exc)}
        comparison = _compare_with_frozen(name, results, ["qoi", "method", "seed", "n"])
    else:
        payload = run_rd4d_validation(results, confirm=True, smoke=True,
                                      verbose=verbose)
        comparison = _compare_with_frozen(
            name, results, ["qoi", "method", "seed", "validation_size"])

    payload["recomputed_record"] = _keep_recomputed(name, results)
    payload["comparison_with_frozen_record"] = comparison
    if verbose:
        if payload["recomputed_record"]:
            print(f"[campaign] recomputed record kept at "
                  f"{payload['recomputed_record']}")
        if comparison and comparison.get("compared_cells"):
            print(f"[campaign] compared {comparison['compared_cells']} cells "
                  f"against the frozen record; max absolute difference "
                  f"{comparison['max_absolute_difference']:.3e}")
    return payload


def _keep_recomputed(name: str, results: Path) -> str | None:
    """Copy a campaign's aggregate somewhere the frozen staging never reaches.

    Every command refreshes ``results/`` from ``data/``, so the campaign's own
    aggregate would be overwritten by the shipped record on the next
    invocation. A copy under ``results/recomputed/`` keeps it available for
    inspection without ever displacing the record the figures are drawn from.
    """
    frozen_rel, results_sub, filename = _FROZEN[name]
    source = results / results_sub / filename
    frozen = DATA / frozen_rel
    if not source.exists():
        return None
    if frozen.exists() and source.read_bytes() == frozen.read_bytes():
        return None                       # nothing was recomputed this run
    target = results / "recomputed" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return str(target)
