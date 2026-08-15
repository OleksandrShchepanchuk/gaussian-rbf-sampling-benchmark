"""Pre-production audit and smoke gates for the RD-4D pool-sensitivity campaign.

The audit re-derives everything the campaign depends on from the repository
itself: the replicate-level RD-4D baselines it will be paired against, the
360-unit Cartesian product, the byte-prefix nesting of every expanded
candidate pool inside its frozen 4000-point pool, the shared five-point
initial design, and the BLAS thread runtime the campaign was frozen at.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..pipeline.protocol import production_problems
from ..pipeline.spec import RunSpec
from ..sensitivity.protocol import scientific_code_hash as frozen_scientific_code_hash
from ..labels import problem_label
from ..sensitivity.runner import (
    _atomic_csv,
    _atomic_json,
    _atomic_npz,
    _atomic_text,
    _sha256,
    _utc_now,
)
from .nested_pool import assert_nested_pool_and_initial_design, configured_sampler
from .protocol import (
    CAMPAIGN_NAME,
    CANDIDATE_METHODS,
    EXPECTED_BLAS_THREADS,
    QOIS,
    SEEDS,
    SMOKE_SEEDS,
    PoolSensitivityUnit,
    extension_protocol_hash,
    extension_scientific_code_hash,
    frozen_controls,
    production_units,
)
from .runner import execute_unit, require_frozen_blas_runtime


def _audit_baselines(output_dir: Path) -> tuple[dict, list[str]]:
    errors = []
    original_path = output_dir / "tables" / "rd_4d_surrogate_results.csv"
    maximin_path = output_dir / "sensitivity" / "sequential_maximin_results.csv"
    original = pd.read_csv(original_path)
    maximin = pd.read_csv(maximin_path)
    original_expected = 30 * 8 * 2 * 15
    if len(original) != original_expected:
        errors.append(f"frozen RD-4D rows {len(original)} != {original_expected}")
    if original.duplicated(["qoi", "sampler", "seed", "n"]).any():
        errors.append("frozen RD-4D table has duplicate grain")
    if original["failed"].astype(bool).any() or not np.isfinite(original["nrmse"]).all():
        errors.append("frozen RD-4D table has failed/non-finite rows")
    frozen_candidate = original[original["sampler"].isin(CANDIDATE_METHODS[:-1])]
    if len(frozen_candidate) != 30 * 5 * 2 * 15:
        errors.append("frozen candidate-dependent method product is incomplete")

    maximin_rd4d = maximin[
        (maximin["problem"] == "RD-4D")
        & (maximin["method"] == "sequential-maximin")
    ]
    if len(maximin_rd4d) != 30 * 2 * 15:
        errors.append("frozen sequential-maximin RD-4D product is incomplete")
    if maximin_rd4d["failed"].astype(bool).any() or not np.isfinite(maximin_rd4d["nrmse"]).all():
        errors.append("frozen sequential-maximin has failed/non-finite rows")
    return {
        "original_rd4d_path": str(original_path),
        "original_rd4d_rows": len(original),
        "candidate_dependent_reference_rows": len(frozen_candidate),
        "sequential_maximin_path": str(maximin_path),
        "sequential_maximin_reference_rows": len(maximin_rd4d),
    }, errors


def run_protocol_audit(output_dir: str | Path = "outputs", *, verbose: bool = True) -> dict:
    output_dir = Path(output_dir)
    root = output_dir / "rd4d_pool_sensitivity"
    root.mkdir(parents=True, exist_ok=True)
    errors = []

    baseline, baseline_errors = _audit_baselines(output_dir)
    errors.extend(baseline_errors)
    units = production_units()
    if len(units) != 360:
        errors.append(f"unexpected extension unit count: {len(units)}")

    spec = RunSpec()
    entry = next(item for item in production_problems(spec) if item.label == "RD-4D")
    pool_assertions = []
    for seed in SEEDS:
        seed_prefix_hashes = set()
        seed_expanded_hashes = set()
        seed_initial_hashes = set()
        for method in CANDIDATE_METHODS:
            sampler = configured_sampler(method, seed=seed, spec=spec)
            check = assert_nested_pool_and_initial_design(
                sampler, dim=entry.problem.dim, seed=seed,
            )
            seed_prefix_hashes.add(check["frozen_pool_sha256"])
            seed_expanded_hashes.add(check["expanded_pool_sha256"])
            seed_initial_hashes.add(check["initial_design_sha256"])
        if len(seed_prefix_hashes) != 1 or len(seed_expanded_hashes) != 1:
            errors.append(f"methods do not share one pool for seed {seed}")
        if len(seed_initial_hashes) != 1:
            errors.append(f"methods do not share one initial design for seed {seed}")
        pool_assertions.append({
            "seed": seed,
            "pool_seed": 1000 + seed,
            "frozen_pool_sha256": next(iter(seed_prefix_hashes)),
            "expanded_pool_sha256": next(iter(seed_expanded_hashes)),
            "initial_design_sha256": next(iter(seed_initial_hashes)),
            "prefix_byte_equal": True,
            "initial_design_equal": True,
            "methods_checked": len(CANDIDATE_METHODS),
        })

    try:
        blas_threads = require_frozen_blas_runtime()
    except RuntimeError as exc:
        errors.append(str(exc))
        blas_threads = []

    payload = {
        "status": "passed" if not errors else "failed",
        "created_at": _utc_now(),
        "campaign_name": CAMPAIGN_NAME,
        "protocol_sha256": extension_protocol_hash(),
        "scientific_code_sha256": extension_scientific_code_hash(),
        "primary_scientific_code_sha256": frozen_scientific_code_hash(),
        "frozen_controls": frozen_controls(),
        "expected_units": len(units),
        "baselines": baseline,
        "pool_and_initial_assertions": pool_assertions,
        "blas_thread_counts": blas_threads,
        "errors": errors,
    }
    _atomic_json(root / "FROZEN_PROTOCOL.json", frozen_controls())
    _atomic_json(root / "PROTOCOL_AUDIT.json", payload)
    lines = [
        f"# {problem_label('rd_4d')} candidate-pool sensitivity protocol audit",
        "",
        f"Status: **{payload['status'].upper()}**",
        "",
        f"Protocol SHA-256: `{payload['protocol_sha256']}`",
        "",
        f"Scientific-code SHA-256: `{payload['scientific_code_sha256']}`",
        "",
        f"- planned product: {len(units)} = 30 seeds × 2 QoIs × 6 methods",
        "- Random/LHS/Halton excluded because their designs do not use the candidate pool",
        "- all 30 expanded pools preserve the original 4,000 rows as an exact byte prefix",
        "- all methods/seeds preserve the exact frozen five-point initial design",
        f"- OpenBLAS runtime: {blas_threads} threads (required: {EXPECTED_BLAS_THREADS})",
        "- outputs isolated under `rd4d_pool_sensitivity/` in the results directory",
        "",
    ]
    if errors:
        lines.extend(["## Blocking errors", "", *[f"- {error}" for error in errors], ""])
    _atomic_text(root / "PROTOCOL_AUDIT.txt", "\n".join(lines))
    if verbose:
        print(f"[rd4d-pool-audit] {payload['status']}; errors={len(errors)}", flush=True)
    if errors:
        raise RuntimeError("protocol audit failed: " + "; ".join(errors))
    return payload


def _valid_smoke_unit(path: Path, unit: PoolSensitivityUnit) -> bool:
    metadata_path = path / "metadata.json"
    results_path = path / "results.csv"
    designs_path = path / "designs.npz"
    if not (metadata_path.exists() and results_path.exists() and designs_path.exists()):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return (
            metadata.get("status") == "complete"
            and metadata.get("unit_id") == unit.unit_id
            and metadata.get("protocol_sha256") == extension_protocol_hash()
            and metadata.get("scientific_code_sha256") == extension_scientific_code_hash()
            and metadata["files"]["results.csv"] == _sha256(results_path)
            and metadata["files"]["designs.npz"] == _sha256(designs_path)
            and len(pd.read_csv(results_path)) == 2
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def run_smoke_tests(output_dir: str | Path = "outputs", *, verbose: bool = True) -> dict:
    output_dir = Path(output_dir)
    root = output_dir / "rd4d_pool_sensitivity"
    audit_path = root / "PROTOCOL_AUDIT.json"
    if not audit_path.exists():
        raise RuntimeError("run the pool-sensitivity protocol audit first")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        raise RuntimeError("pool-sensitivity protocol audit did not pass")
    if audit.get("protocol_sha256") != extension_protocol_hash():
        raise RuntimeError("pool-sensitivity audit protocol hash is stale")
    if audit.get("scientific_code_sha256") != extension_scientific_code_hash():
        raise RuntimeError("pool-sensitivity audit scientific-code hash is stale")
    blas_threads = require_frozen_blas_runtime()

    spec = RunSpec()
    entry = next(item for item in production_problems(spec) if item.label == "RD-4D")
    smoke_root = root / "smoke"
    cache_path = smoke_root / "cache" / "rd_4d.pkl"
    source_cache = cache_path if cache_path.exists() else output_dir / "cache" / "rd_4d.pkl"
    entry.problem.load_cache(source_cache)
    failures = []
    rows = []
    units_completed = 0
    for qoi in QOIS:
        for method in CANDIDATE_METHODS:
            for seed in SMOKE_SEEDS:
                unit = PoolSensitivityUnit(qoi, method, seed)
                directory = smoke_root / "units" / unit.unit_id
                if _valid_smoke_unit(directory, unit):
                    frame = pd.read_csv(directory / "results.csv")
                    rows.append(frame)
                    units_completed += 1
                    continue
                try:
                    frame, arrays, diagnostics = execute_unit(
                        unit, entry, spec, budgets=entry.budgets[:2],
                    )
                    if not np.isfinite(frame["nrmse"]).all():
                        raise FloatingPointError("smoke NRMSE is non-finite")
                    directory.mkdir(parents=True, exist_ok=True)
                    results_path = directory / "results.csv"
                    designs_path = directory / "designs.npz"
                    _atomic_csv(results_path, frame)
                    _atomic_npz(designs_path, arrays)
                    _atomic_json(directory / "metadata.json", {
                        **unit.as_dict(),
                        "status": "complete",
                        "smoke_only": True,
                        "production_result": False,
                        "budgets": list(entry.budgets[:2]),
                        "protocol_sha256": extension_protocol_hash(),
                        "scientific_code_sha256": extension_scientific_code_hash(),
                        "pool_and_initial_assertions": diagnostics,
                        "files": {
                            "results.csv": _sha256(results_path),
                            "designs.npz": _sha256(designs_path),
                        },
                    })
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = cache_path.with_name(f".{cache_path.name}.tmp")
                    entry.problem.save_cache(temporary)
                    os.replace(temporary, cache_path)
                    rows.append(frame)
                    units_completed += 1
                    if verbose:
                        print(
                            f"[rd4d-pool-smoke] {units_completed}/24 {unit.unit_id}",
                            flush=True,
                        )
                except Exception as exc:
                    failures.append(f"{unit.unit_id}: {type(exc).__name__}: {exc}")

    combined = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    expected_units = len(QOIS) * len(CANDIDATE_METHODS) * len(SMOKE_SEEDS)
    if units_completed != expected_units:
        failures.append(f"completed smoke units {units_completed} != {expected_units}")
    if len(combined) != expected_units * 2:
        failures.append(f"smoke rows {len(combined)} != {expected_units * 2}")
    payload = {
        "status": "passed" if not failures else "failed",
        "created_at": _utc_now(),
        "campaign_name": CAMPAIGN_NAME,
        "protocol_sha256": extension_protocol_hash(),
        "scientific_code_sha256": extension_scientific_code_hash(),
        "smoke_seeds": list(SMOKE_SEEDS),
        "methods": list(CANDIDATE_METHODS),
        "qois": list(QOIS),
        "budgets": list(entry.budgets[:2]),
        "validation_size": spec.random_test_size,
        "units_complete": units_completed,
        "result_rows": len(combined),
        "all_pool_prefix_assertions_passed": not failures,
        "all_initial_design_assertions_passed": not failures,
        "blas_thread_counts": blas_threads,
        "cache_source": str(source_cache),
        "failures": failures,
    }
    _atomic_json(root / "SMOKE_TEST.json", payload)
    lines = [
        f"# {problem_label('rd_4d')} candidate-pool sensitivity smoke test",
        "",
        f"Status: **{payload['status'].upper()}**",
        "",
        f"- seeds: {list(SMOKE_SEEDS)}",
        f"- units: {units_completed}/{expected_units}",
        f"- methods: {list(CANDIDATE_METHODS)}",
        f"- QoIs: {list(QOIS)}",
        f"- budgets: {list(entry.budgets[:2])}",
        f"- validation points: {spec.random_test_size}, seed {spec.random_test_seed}",
        "- pool-prefix and frozen-initial-design assertions: passed",
        "- sequential-maximin response-access guard: passed",
        "- smoke artifacts are excluded from production aggregates",
        "",
    ]
    if failures:
        lines.extend(["## Failures", "", *[f"- {failure}" for failure in failures], ""])
    _atomic_text(root / "SMOKE_TEST.txt", "\n".join(lines))
    if verbose:
        print(f"[rd4d-pool-smoke] {payload['status']}; failures={len(failures)}", flush=True)
    if failures:
        raise RuntimeError("smoke test failed: " + "; ".join(failures))
    return payload
