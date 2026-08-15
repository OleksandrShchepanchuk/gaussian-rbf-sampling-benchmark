"""Pre-production protocol, source-data, geometry, and smoke-test gates."""
from __future__ import annotations

import json
import platform
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..pipeline.protocol import production_problems
from ..pipeline.spec import RunSpec
from ..provenance import config_hash
from .analysis import run_heat_attainment
from .protocol import (
    ADAPTIVE_METHODS,
    ALL_ORIGINAL_METHODS,
    EPSILON_PRODUCTION_VALUES,
    GEOMETRY_PROBE_SEED,
    GEOMETRY_PROBE_SIZE,
    SMOKE_SEEDS,
    SMOKE_VALIDATION_SIZE,
    ProductionUnit,
    frozen_controls,
    production_units,
    protocol_hash,
    scientific_code_hash,
)
from .runner import (
    _atomic_csv,
    _atomic_json,
    _atomic_npz,
    _atomic_text,
    _heat_unit,
    _sha256,
)


REQUIRED_RESULT_COLUMNS = {
    "problem", "qoi", "sampler", "seed", "n", "n_test", "nrmse",
    "eps_used", "cond_kernel", "cond_regularized", "backbone", "failed",
}


def _current_versions() -> dict[str, str]:
    import matplotlib
    import numpy
    import pandas
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _audit_frozen_results(output_dir: Path) -> tuple[list[dict], list[str]]:
    spec = RunSpec()
    findings: list[dict] = []
    errors: list[str] = []
    for entry in production_problems(spec):
        path = output_dir / "tables" / f"{entry.slug}_surrogate_results.csv"
        if not path.exists():
            errors.append(f"missing frozen result source: {path}")
            continue
        frame = pd.read_csv(path)
        missing_columns = sorted(REQUIRED_RESULT_COLUMNS - set(frame.columns))
        expected_rows = (
            len(entry.qois) * len(ALL_ORIGINAL_METHODS)
            * len(spec.seeds) * len(entry.budgets)
        )
        duplicate_rows = int(frame.duplicated(["qoi", "sampler", "seed", "n"]).sum())
        failed_rows = int(frame["failed"].astype(bool).sum())
        nonfinite_nrmse = int((~np.isfinite(frame["nrmse"])).sum())
        observed_seeds = tuple(sorted(int(value) for value in frame["seed"].unique()))
        observed_methods = tuple(sorted(frame["sampler"].unique()))
        observed_budgets = tuple(sorted(int(value) for value in frame["n"].unique()))
        observed_qois = tuple(sorted(frame["qoi"].unique()))
        checks = {
            "rows_match": len(frame) == expected_rows,
            "columns_present": not missing_columns,
            "unique_grain": duplicate_rows == 0,
            "no_failed_rows": failed_rows == 0,
            "finite_nrmse": nonfinite_nrmse == 0,
            "seeds_match": observed_seeds == spec.seeds,
            "methods_match": observed_methods == tuple(sorted(ALL_ORIGINAL_METHODS)),
            "budgets_match": observed_budgets == tuple(entry.budgets),
            "qois_match": observed_qois == tuple(sorted(entry.qois)),
            "validation_size_match": set(frame["n_test"].astype(int)) == {2000},
        }
        if not all(checks.values()):
            errors.append(f"frozen data-quality check failed for {entry.label}: {checks}")
        findings.append({
            "problem": entry.label,
            "path": str(path),
            "sha256": _sha256(path),
            "rows": len(frame),
            "expected_rows": expected_rows,
            "duplicate_rows": duplicate_rows,
            "failed_rows": failed_rows,
            "nonfinite_nrmse": nonfinite_nrmse,
            "checks": checks,
        })
    return findings, errors


def _audit_provenance(output_dir: Path) -> tuple[dict, list[str]]:
    path = output_dir / "provenance.json"
    errors: list[str] = []
    if not path.exists():
        return {"path": str(path), "exists": False}, [f"missing {path}"]
    record = json.loads(path.read_text(encoding="utf-8"))
    expected_hash = config_hash(RunSpec())
    versions = _current_versions()
    def _minor(version: str) -> str:
        return ".".join(str(version).split(".")[:2])

    checks = {
        "config_hash_matches_active_frozen_protocol": record.get("config_sha256") == expected_hash,
        "python_matches": _minor(record.get("versions", {}).get("python", "")) == _minor(versions["python"]),
        "numpy_matches": record.get("versions", {}).get("numpy") == versions["numpy"],
        "scipy_matches": record.get("versions", {}).get("scipy") == versions["scipy"],
        "pandas_matches": record.get("versions", {}).get("pandas") == versions["pandas"],
    }
    if not all(checks.values()):
        errors.append(f"frozen provenance mismatch: {checks}")
    return {
        "path": str(path),
        "git_sha": record.get("git_sha"),
        "stored_config_sha256": record.get("config_sha256"),
        "expected_config_sha256": expected_hash,
        "current_versions": versions,
        "checks": checks,
    }, errors


def run_candidate_pool_geometry(output_dir: str | Path) -> dict:
    """Run the no-FOM 2D/4D candidate-resolution diagnostic."""
    output_dir = Path(output_dir)
    campaign_root = output_dir / "sensitivity"
    rows: list[dict] = []
    distance_samples: dict[int, list[np.ndarray]] = {2: [], 4: []}
    neighbour_samples: dict[int, list[np.ndarray]] = {2: [], 4: []}
    for dimension in (2, 4):
        for seed in range(30):
            pool_seed = 1000 + seed
            pool = np.random.default_rng(pool_seed).uniform(0.0, 1.0, (4000, dimension))
            probe_seed = GEOMETRY_PROBE_SEED + 1000 * dimension + seed
            probes = np.random.default_rng(probe_seed).uniform(
                0.0, 1.0, (GEOMETRY_PROBE_SIZE, dimension),
            )
            tree = cKDTree(pool)
            probe_distance = tree.query(probes, k=1, workers=1)[0]
            nearest_other = tree.query(pool, k=2, workers=1)[0][:, 1]
            crowd_count = tree.query_ball_point(
                pool, 0.01, return_length=True, workers=1,
            ) - 1
            distance_samples[dimension].append(probe_distance)
            neighbour_samples[dimension].append(nearest_other)
            rows.append({
                "dimension": dimension,
                "pool_seed": pool_seed,
                "probe_seed": probe_seed,
                "candidate_pool_size": 4000,
                "probe_size": GEOMETRY_PROBE_SIZE,
                "blocking_radius": 0.01,
                "probe_distance_median": float(np.median(probe_distance)),
                "probe_distance_p95": float(np.percentile(probe_distance, 95)),
                "probe_distance_max": float(probe_distance.max()),
                "pool_nn_median": float(np.median(nearest_other)),
                "pool_nn_p05": float(np.percentile(nearest_other, 5)),
                "pool_nn_p95": float(np.percentile(nearest_other, 95)),
                "fraction_pool_points_with_neighbor_within_0p01": float(
                    np.mean(nearest_other < 0.01)
                ),
                "mean_other_neighbors_within_0p01": float(np.mean(crowd_count)),
            })
    seed_frame = pd.DataFrame(rows)
    summary_rows: list[dict] = []
    for dimension in (2, 4):
        probe_distance = np.concatenate(distance_samples[dimension])
        nearest_other = np.concatenate(neighbour_samples[dimension])
        subset = seed_frame[seed_frame["dimension"] == dimension]
        summary_rows.append({
            "dimension": dimension,
            "candidate_pool_size": 4000,
            "pool_seeds": 30,
            "probe_points_total": len(probe_distance),
            "probe_distance_median": float(np.median(probe_distance)),
            "probe_distance_p95": float(np.percentile(probe_distance, 95)),
            "probe_distance_approx_max": float(probe_distance.max()),
            "pool_nn_median": float(np.median(nearest_other)),
            "pool_nn_p05": float(np.percentile(nearest_other, 5)),
            "pool_nn_p95": float(np.percentile(nearest_other, 95)),
            "blocking_active_fraction_mean_across_seeds": float(
                subset["fraction_pool_points_with_neighbor_within_0p01"].mean()
            ),
            "mean_other_neighbors_within_0p01": float(
                subset["mean_other_neighbors_within_0p01"].mean()
            ),
        })
    summary = pd.DataFrame(summary_rows)
    _atomic_csv(campaign_root / "candidate_pool_geometry_by_seed.csv", seed_frame)
    _atomic_csv(campaign_root / "candidate_pool_geometry_summary.csv", summary)
    return {
        "status": "complete",
        "seed_rows": len(seed_frame),
        "summary": summary.to_dict(orient="records"),
        "files": [
            "sensitivity/candidate_pool_geometry_by_seed.csv",
            "sensitivity/candidate_pool_geometry_summary.csv",
        ],
    }


def _audit_markdown(payload: dict) -> str:
    controls = payload["frozen_controls"]["inherited_controls"]
    unit_counts = payload["unit_counts"]
    lines = [
        "# Final pre-production protocol audit",
        "",
        f"Status: **{payload['status'].upper()}**",
        "",
        f"Protocol SHA-256: `{payload['protocol_sha256']}`",
        "",
        f"Scientific-code SHA-256: `{payload['scientific_code_sha256']}`",
        "",
        "## Question alignment",
        "",
        "- Transform sensitivity rebuilds complete Heat trajectories with the log target disabled; physical-scale NRMSE remains the primary metric.",
        "- Scoring sensitivity varies only `epsilon_score` over the pre-specified 0.5, 1.0, and 2.0 values; the final surrogate still selects epsilon by Rippa/LOOCV.",
        "- Sequential maximin uses only candidate/design geometry and runs over the complete five-benchmark, seven-QoI suite.",
        "- Heat attainment recomputes fixed-budget empirical probabilities at 0.10, 0.12, and 0.15 from replicate-level data.",
        "- Candidate-pool geometry compares exact 4000-point production pools in 2D and 4D without FOM evaluations.",
        "",
        "## Frozen controls",
        "",
        f"- seeds: 0..29; candidate-pool seed: 1000 + seed; candidate pool: {controls['candidate_pool_size']}",
        f"- optimized LHS initial size: {controls['initial_design_size']}, snapped to the shared pool",
        f"- blocking radius: {controls['minimum_distance']}; Gaussian kernel; nugget: {controls['nugget']}",
        f"- validation: {controls['validation_size']} uniform-random points, seed {controls['validation_seed']}",
        "- final-evaluation epsilon: independently selected by Rippa/LOOCV over the frozen 28-value grid",
        "- budgets, problem fidelity, and QoIs are inherited from the production problem objects",
        "",
        "## Resumability and isolation",
        "",
        "- all new outputs are confined to `results/sensitivity/`; frozen CSVs under `results/tables/` are read-only sources",
        "- each benchmark × method × seed × configuration unit writes `results.csv`, `designs.npz`, then completion metadata",
        "- `RUN_STATUS.json` and `RUN_PROGRESS.txt` are atomically refreshed after every unit",
        "- resume validates per-file checksums plus protocol and scientific-code hashes before skipping a unit",
        "",
        "## Planned production Cartesian product",
        "",
        f"- epsilon sensitivity: {unit_counts['epsilon_sensitivity']} units",
        f"- transform sensitivity: {unit_counts['transform_sensitivity']} units",
        f"- total: {unit_counts['total']} units",
        "",
        "## Gate evidence",
        "",
        f"- frozen result files passing grain/completeness checks: {len(payload['frozen_result_sources'])}/5",
        f"- source-data or protocol errors: {len(payload['errors'])}",
        "- candidate-pool geometry diagnostic: complete",
        "- smoke-test gate: tracked separately in `SMOKE_TEST.json`; production refuses to start without a matching pass",
        "",
    ]
    if payload["errors"]:
        lines.extend(["## Blocking errors", ""] + [f"- {error}" for error in payload["errors"]])
        lines.append("")
    return "\n".join(lines)


def run_protocol_audit(output_dir: str | Path, *, verbose: bool = True) -> dict:
    """Audit the fixed protocol and write the production gate artifacts."""
    output_dir = Path(output_dir)
    campaign_root = output_dir / "sensitivity"
    campaign_root.mkdir(parents=True, exist_ok=True)
    sources, source_errors = _audit_frozen_results(output_dir)
    provenance, provenance_errors = _audit_provenance(output_dir)
    geometry = run_candidate_pool_geometry(output_dir)
    attainment = run_heat_attainment(output_dir)
    units = production_units()
    counts = {
        experiment: sum(unit.experiment == experiment for unit in units)
        for experiment in ("epsilon_sensitivity", "transform_sensitivity")
    }
    counts["total"] = len(units)
    errors = source_errors + provenance_errors
    if counts != {
        "epsilon_sensitivity": 300,
        "transform_sensitivity": 240,
        "total": 540,
    }:
        errors.append(f"unexpected production Cartesian product: {counts}")
    payload = {
        "status": "passed" if not errors else "failed",
        "protocol_sha256": protocol_hash(),
        "scientific_code_sha256": scientific_code_hash(),
        "frozen_controls": frozen_controls(),
        "unit_counts": counts,
        "frozen_result_sources": sources,
        "frozen_provenance": provenance,
        "candidate_pool_geometry": geometry,
        "heat_attainment": attainment,
        "output_isolation_root": "results/sensitivity",
        "errors": errors,
    }
    _atomic_json(campaign_root / "FROZEN_PROTOCOL.json", frozen_controls())
    _atomic_json(campaign_root / "PROTOCOL_AUDIT.json", payload)
    _atomic_text(campaign_root / "PROTOCOL_AUDIT.txt", _audit_markdown(payload))
    if verbose:
        print(
            f"[campaign-audit] {payload['status']}: {len(sources)}/5 frozen "
            f"sources checked; {counts['total']} production units frozen",
            flush=True,
        )
    if errors:
        raise RuntimeError("protocol audit failed: " + "; ".join(errors))
    return payload


def _write_smoke_unit(
    smoke_root: Path,
    name: str,
    results: pd.DataFrame,
    designs: dict[str, np.ndarray],
    unit: ProductionUnit,
) -> None:
    directory = smoke_root / name
    results_path = directory / "results.csv"
    designs_path = directory / "designs.npz"
    _atomic_csv(results_path, results)
    _atomic_npz(designs_path, designs)
    _atomic_json(directory / "metadata.json", {
        **unit.as_dict(),
        "status": "complete",
        "smoke_only": True,
        "production_result": False,
        "protocol_sha256": protocol_hash(),
        "scientific_code_sha256": scientific_code_hash(),
        "files": {
            "results.csv": _sha256(results_path),
            "designs.npz": _sha256(designs_path),
        },
    })


def run_smoke_tests(output_dir: str | Path, *, verbose: bool = True) -> dict:
    """Run isolated 1–2 seed smoke tests for every production code path."""
    output_dir = Path(output_dir)
    campaign_root = output_dir / "sensitivity"
    audit_path = campaign_root / "PROTOCOL_AUDIT.json"
    if not audit_path.exists():
        raise RuntimeError("run the protocol audit before the smoke gate")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        raise RuntimeError("protocol audit has not passed")
    if audit.get("scientific_code_sha256") != scientific_code_hash():
        raise RuntimeError("protocol audit is stale after a scientific-code change")

    smoke_root = campaign_root / "smoke"
    production_spec = RunSpec()
    smoke_spec = replace(production_spec, random_test_size=SMOKE_VALIDATION_SIZE)
    production_entries = {
        entry.label: entry for entry in production_problems(production_spec)
    }
    smoke_entries = {
        label: replace(entry, budgets=entry.budgets[:5])
        for label, entry in production_entries.items()
    }
    checks: dict[str, object] = {}
    failures: list[str] = []

    # Frozen baseline fidelity: same seed, pool, transform, epsilon and 2000-point
    # validation set, compared at the first three frozen budgets.
    baseline_entry = replace(production_entries["Heat"], budgets=(5, 10, 15))
    baseline_unit = ProductionUnit(
        "smoke_frozen_baseline", "Heat", "P-greedy", 0,
        epsilon_score=1.0, log_transform=True,
    )
    baseline_results, baseline_designs = _heat_unit(
        baseline_unit, baseline_entry, production_spec,
    )
    frozen = pd.read_csv(output_dir / "tables" / "heat_surrogate_results.csv")
    frozen = frozen[
        (frozen["sampler"] == "P-greedy")
        & (frozen["seed"] == 0)
        & (frozen["n"].isin([5, 10, 15]))
    ].sort_values("n")
    gap = float(np.max(np.abs(
        baseline_results.sort_values("n")["nrmse"].to_numpy()
        - frozen["nrmse"].to_numpy()
    )))
    checks["frozen_baseline_max_nrmse_gap"] = gap
    checks["frozen_baseline_passed"] = gap <= 1e-12
    if gap > 1e-12:
        failures.append(f"frozen baseline NRMSE gap {gap} exceeds 1e-12")
    _write_smoke_unit(
        smoke_root, "frozen_baseline", baseline_results, baseline_designs, baseline_unit,
    )

    epsilon_designs: dict[tuple[str, int, float], np.ndarray] = {}
    epsilon_rows: list[pd.DataFrame] = []
    for epsilon in EPSILON_PRODUCTION_VALUES:
        for method in ADAPTIVE_METHODS:
            for seed in SMOKE_SEEDS:
                unit = ProductionUnit(
                    "smoke_epsilon", "Heat", method, seed,
                    epsilon_score=epsilon, log_transform=True,
                )
                results, designs = _heat_unit(unit, smoke_entries["Heat"], smoke_spec)
                name = f"epsilon__{unit.unit_id}"
                _write_smoke_unit(smoke_root, name, results, designs, unit)
                epsilon_designs[(method, seed, epsilon)] = designs["full_design"]
                epsilon_rows.append(results)
    epsilon_changed = {}
    for method in ADAPTIVE_METHODS:
        changed = any(
            not np.array_equal(
                epsilon_designs[(method, seed, 0.5)],
                epsilon_designs[(method, seed, 2.0)],
            )
            for seed in SMOKE_SEEDS
        )
        epsilon_changed[method] = changed
    checks["epsilon_trajectories_changed"] = epsilon_changed
    if not any(epsilon_changed.values()):
        failures.append("epsilon_score changed but no smoke trajectory changed")
    epsilon_frame = pd.concat(epsilon_rows, ignore_index=True)
    if set(epsilon_frame["epsilon_score"].unique()) != {0.5, 2.0}:
        failures.append("epsilon smoke output lost its scoring-epsilon metadata")

    transform_designs: dict[tuple[str, int, bool], np.ndarray] = {}
    for transform in (True, False):
        methods = ADAPTIVE_METHODS if transform else ALL_ORIGINAL_METHODS
        for method in methods:
            for seed in SMOKE_SEEDS:
                unit = ProductionUnit(
                    "smoke_transform", "Heat", method, seed,
                    epsilon_score=1.0 if method in ADAPTIVE_METHODS else None,
                    log_transform=transform,
                )
                results, designs = _heat_unit(unit, smoke_entries["Heat"], smoke_spec)
                name = f"transform__{unit.unit_id}"
                _write_smoke_unit(smoke_root, name, results, designs, unit)
                if method in ADAPTIVE_METHODS:
                    transform_designs[(method, seed, transform)] = designs["full_design"]
    response_methods = tuple(method for method in ADAPTIVE_METHODS if method != "P-greedy")
    transform_changed = {
        method: any(
            not np.array_equal(
                transform_designs[(method, seed, True)],
                transform_designs[(method, seed, False)],
            )
            for seed in SMOKE_SEEDS
        )
        for method in response_methods
    }
    pgreedy_invariant = all(
        np.array_equal(
            transform_designs[("P-greedy", seed, True)],
            transform_designs[("P-greedy", seed, False)],
        )
        for seed in SMOKE_SEEDS
    )
    checks["response_informed_transform_trajectories_changed"] = transform_changed
    checks["p_greedy_transform_invariant"] = pgreedy_invariant
    if not any(transform_changed.values()):
        failures.append("log transform changed but no response-informed trajectory changed")
    if not pgreedy_invariant:
        failures.append("P-greedy geometry unexpectedly changed with target transform")

    payload = {
        "status": "passed" if not failures else "failed",
        "protocol_sha256": protocol_hash(),
        "scientific_code_sha256": scientific_code_hash(),
        "smoke_seeds": list(SMOKE_SEEDS),
        "smoke_validation_size": SMOKE_VALIDATION_SIZE,
        "smoke_outputs": str(smoke_root),
        "checks": checks,
        "failures": failures,
    }
    _atomic_json(campaign_root / "SMOKE_TEST.json", payload)
    lines = [
        "# Campaign smoke test",
        "",
        f"Status: **{payload['status'].upper()}**",
        "",
        "Smoke artifacts are isolated under `results/sensitivity/smoke/` and are not scientific results.",
        "",
        f"- seeds: {list(SMOKE_SEEDS)}",
        f"- validation size: {SMOKE_VALIDATION_SIZE} (reduced smoke-only profile)",
        f"- frozen P-greedy seed-0 baseline max NRMSE gap: {gap:.3e}",
        f"- epsilon trajectories changed by method: {epsilon_changed}",
        f"- response-informed transform trajectories changed: {transform_changed}",
        f"- P-greedy remained transform-invariant: {pgreedy_invariant}",
        "",
    ]
    if failures:
        lines.extend(["## Failures", ""] + [f"- {failure}" for failure in failures])
        lines.append("")
    _atomic_text(campaign_root / "SMOKE_TEST.txt", "\n".join(lines))
    if verbose:
        print(f"[campaign-smoke] {payload['status']}; failures={len(failures)}", flush=True)
    if failures:
        raise RuntimeError("campaign smoke test failed: " + "; ".join(failures))
    return payload
