"""Resumable runner for the isolated RD-4D Nc=16000 campaign."""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from ..pipeline.experiment import make_random_test_set
from ..pipeline.protocol import ProblemRun, production_problems
from ..pipeline.spec import RunSpec
from ..sensitivity.runner import (
    _atomic_csv,
    _atomic_json,
    _atomic_npz,
    _atomic_text,
    _check_design,
    _git_revision,
    _score_design,
    _sha256,
    _utc_now,
)
from .nested_pool import (
    EXPANDED_POOL_SIZE,
    FROZEN_POOL_SIZE,
    array_sha256,
    assert_nested_pool_and_initial_design,
    configured_sampler,
    selected_pool_indices,
)
from .protocol import (
    CAMPAIGN_NAME,
    EXPECTED_BLAS_THREADS,
    PoolSensitivityUnit,
    extension_protocol_hash,
    extension_scientific_code_hash,
    frozen_controls,
    production_units,
)


class RunManifest:
    """Atomic status manifest for the 360 experimental units."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "RUN_STATUS.json"
        expected = {unit.unit_id: unit for unit in production_units()}
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("campaign_name") != CAMPAIGN_NAME:
                raise RuntimeError("existing manifest belongs to another campaign")
            if payload.get("protocol_sha256") != extension_protocol_hash():
                raise RuntimeError("existing manifest protocol hash is stale")
            if payload.get("scientific_code_sha256") != extension_scientific_code_hash():
                raise RuntimeError("existing manifest scientific-code hash is stale")
            if set(payload.get("units", {})) != set(expected):
                raise RuntimeError("existing manifest unit product is not the frozen product")
            self.payload = payload
        else:
            now = _utc_now()
            self.payload = {
                "campaign_name": CAMPAIGN_NAME,
                "protocol_sha256": extension_protocol_hash(),
                "scientific_code_sha256": extension_scientific_code_hash(),
                "git_revision_at_freeze": _git_revision(),
                "created_at": now,
                "updated_at": now,
                "worker_count": 1,
                "units": {
                    unit.unit_id: {
                        **unit.as_dict(),
                        "status": "pending",
                        "attempts": 0,
                        "start_time": None,
                        "completion_time": None,
                        "output_path": None,
                        "failure_message": None,
                    }
                    for unit in expected.values()
                },
            }
            self.write()

    def write(self) -> None:
        self.payload["updated_at"] = _utc_now()
        _atomic_json(self.path, self.payload)
        self.write_progress()

    def set_status(self, unit: PoolSensitivityUnit, status: str, **updates) -> None:
        record = self.payload["units"][unit.unit_id]
        record.update(status=status, **updates)
        self.write()

    def counts(self) -> dict[str, int]:
        counts = {name: 0 for name in ("completed", "running", "failed", "pending")}
        for record in self.payload["units"].values():
            status = record["status"]
            counts["completed" if status == "complete" else status] += 1
        return counts

    def write_progress(self) -> None:
        counts = self.counts()
        total = len(self.payload["units"])
        running = [
            record["unit_id"]
            for record in self.payload["units"].values()
            if record["status"] == "running"
        ]
        failed = [
            record
            for record in self.payload["units"].values()
            if record["status"] == "failed"
        ]
        lines = [
            "# RD-4D candidate-pool sensitivity status",
            "",
            f"Last update: {self.payload.get('updated_at', _utc_now())}",
            "",
            f"Completed: {counts['completed']} / {total}",
            f"Running: {counts['running']}",
            f"Failed: {counts['failed']}",
            f"Pending: {counts['pending']}",
            "",
            "## Current unit",
            "",
            *([f"- {unit_id}" for unit_id in running] or ["None."]),
            "",
            "## Recent failures",
            "",
            *(
                [
                    f"- {record['unit_id']}: {record.get('failure_message', 'unknown')}"
                    for record in failed[-10:]
                ]
                or ["None."]
            ),
            "",
        ]
        _atomic_text(self.root / "RUN_PROGRESS.txt", "\n".join(lines))


def _unit_dir(root: Path, unit: PoolSensitivityUnit) -> Path:
    return root / "raw" / unit.unit_id


def _blas_thread_counts() -> list[int]:
    np.linalg.solve(np.eye(2), np.ones(2))
    return sorted({
        int(item["num_threads"])
        for item in threadpool_info()
        if item.get("user_api") == "blas"
    })


def require_frozen_blas_runtime() -> list[int]:
    counts = _blas_thread_counts()
    if not counts or counts != [EXPECTED_BLAS_THREADS]:
        raise RuntimeError(
            f"BLAS thread runtime {counts} does not match frozen "
            f"[{EXPECTED_BLAS_THREADS}]"
        )
    return counts


def _valid_complete_output(path: Path, unit: PoolSensitivityUnit) -> bool:
    metadata_path = path / "metadata.json"
    results_path = path / "results.csv"
    designs_path = path / "designs.npz"
    if not (metadata_path.exists() and results_path.exists() and designs_path.exists()):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete" or metadata.get("unit_id") != unit.unit_id:
            return False
        if metadata.get("protocol_sha256") != extension_protocol_hash():
            return False
        if metadata.get("scientific_code_sha256") != extension_scientific_code_hash():
            return False
        if metadata.get("candidate_pool_size") != EXPANDED_POOL_SIZE:
            return False
        if metadata["files"]["results.csv"] != _sha256(results_path):
            return False
        if metadata["files"]["designs.npz"] != _sha256(designs_path):
            return False
        frame = pd.read_csv(results_path)
        if len(frame) != int(metadata["result_rows"]) or len(frame) != 15:
            return False
        with np.load(designs_path) as arrays:
            design = arrays["full_design"]
            indices = arrays["selected_pool_indices"]
        return design.shape == (150, 4) and indices.shape == (150,)
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def execute_unit(
    unit: PoolSensitivityUnit,
    entry: ProblemRun,
    spec: RunSpec,
    *,
    budgets: tuple[int, ...] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """Execute one qoi/method/seed unit without writing it."""
    if entry.label != "RD-4D" or entry.problem.dim != 4:
        raise ValueError("pool sensitivity is defined only for production RD-4D")
    budgets = tuple(entry.budgets if budgets is None else budgets)
    sampler = configured_sampler(unit.method, seed=unit.seed, spec=spec)
    nesting = assert_nested_pool_and_initial_design(
        sampler,
        dim=entry.problem.dim,
        seed=unit.seed,
    )
    forward = entry.problem.forward(unit.qoi)
    X_test, y_test = make_random_test_set(
        entry.problem,
        unit.qoi,
        spec.random_test_size,
        spec.random_test_seed,
        forward,
    )

    if unit.method == "sequential-maximin":
        def forbidden_forward(_points):
            raise AssertionError("sequential maximin attempted to access FOM responses")

        full_design = sampler.build(
            budgets[-1], entry.problem.dim, unit.seed, forward=forbidden_forward,
        )
        full_values = forward(full_design)
    else:
        full_design = sampler.build(
            budgets[-1], entry.problem.dim, unit.seed, forward=forward,
        )
        full_values = forward(full_design)

    _check_design(full_design, nested=True)
    if not np.array_equal(full_design[:5], nesting["frozen_initial"]):
        raise AssertionError("executed design does not preserve frozen initial design")
    pool = nesting["expanded_pool"]
    indices = selected_pool_indices(full_design, pool)
    if np.any(indices[:5] >= FROZEN_POOL_SIZE):
        raise AssertionError("an initial point came from the added pool rows")

    rows = []
    for n in budgets:
        design = full_design[:n]
        record = _score_design(
            design,
            full_values[:n],
            X_test,
            y_test,
            log_transform=entry.log_transform,
            spec=spec,
        )
        added_indices = indices[5:n]
        rows.append({
            "experiment": unit.experiment,
            "problem": entry.label,
            "qoi": unit.qoi,
            "method": unit.method,
            "seed": unit.seed,
            "n": n,
            "n_test": spec.random_test_size,
            "epsilon_score": np.nan if unit.method == "sequential-maximin" else 1.0,
            "log_transform": entry.log_transform,
            "candidate_pool_seed": 1000 + unit.seed,
            "candidate_pool_size": EXPANDED_POOL_SIZE,
            "frozen_pool_prefix_size": FROZEN_POOL_SIZE,
            "minimum_distance": spec.min_distance,
            "pool_prefix_byte_equal": True,
            "initial_design_equal": True,
            "selected_new_count_post_initial": int(np.sum(added_indices >= FROZEN_POOL_SIZE)),
            "selected_new_fraction_post_initial": float(
                np.mean(added_indices >= FROZEN_POOL_SIZE)
            ),
            "design_sha256": array_sha256(design),
            **record,
        })

    diagnostics = {
        key: value
        for key, value in nesting.items()
        if key not in {"frozen_initial", "expanded_pool"}
    }
    diagnostics.update({
        "selected_new_count_post_initial": int(np.sum(indices[5:] >= FROZEN_POOL_SIZE)),
        "selected_new_fraction_post_initial": float(
            np.mean(indices[5:] >= FROZEN_POOL_SIZE)
        ),
    })
    arrays = {
        "full_design": full_design,
        "selected_pool_indices": indices,
    }
    return pd.DataFrame(rows), arrays, diagnostics


def _write_unit(
    root: Path,
    unit: PoolSensitivityUnit,
    results: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    diagnostics: dict,
    started_at: str,
) -> Path:
    directory = _unit_dir(root, unit)
    directory.mkdir(parents=True, exist_ok=True)
    results_path = directory / "results.csv"
    designs_path = directory / "designs.npz"
    _atomic_csv(results_path, results)
    _atomic_npz(designs_path, arrays)
    metadata = {
        **unit.as_dict(),
        "campaign_name": CAMPAIGN_NAME,
        "status": "complete",
        "start_time": started_at,
        "completion_time": _utc_now(),
        "protocol_sha256": extension_protocol_hash(),
        "scientific_code_sha256": extension_scientific_code_hash(),
        "git_revision": _git_revision(),
        "result_rows": len(results),
        "configuration": frozen_controls(),
        "pool_and_initial_assertions": diagnostics,
        "files": {
            "results.csv": _sha256(results_path),
            "designs.npz": _sha256(designs_path),
        },
    }
    _atomic_json(directory / "metadata.json", metadata)
    failure_path = directory / "failure.json"
    if failure_path.exists():
        failure_path.unlink()
    return directory


def _write_failure(path: Path, unit: PoolSensitivityUnit, exc: Exception) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _atomic_json(path / "failure.json", {
        **unit.as_dict(),
        "status": "failed",
        "time": _utc_now(),
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    })


def _load_cache(problem, output_dir: Path, root: Path) -> Path | None:
    candidates = (
        root / "cache" / "rd_4d.pkl",
        root / "smoke" / "cache" / "rd_4d.pkl",
        output_dir / "cache" / "rd_4d.pkl",
    )
    for source in candidates:
        if source.exists():
            problem.load_cache(source)
            return source
    return None


def _save_cache(problem, root: Path) -> None:
    target = root / "cache" / "rd_4d.pkl"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    problem.save_cache(temporary)
    os.replace(temporary, target)


def _require_gate(root: Path, filename: str) -> None:
    path = root / filename
    if not path.exists():
        raise RuntimeError(f"production gate missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "passed":
        raise RuntimeError(f"production gate did not pass: {path}")
    if payload.get("protocol_sha256") != extension_protocol_hash():
        raise RuntimeError(f"production gate protocol hash is stale: {path}")
    if payload.get("scientific_code_sha256") != extension_scientific_code_hash():
        raise RuntimeError(f"production gate scientific-code hash is stale: {path}")


def run_campaign(
    output_dir: str | Path = "outputs",
    *,
    max_units: int | None = None,
    verbose: bool = True,
) -> dict:
    """Run or resume the frozen 360-unit sensitivity campaign."""
    output_dir = Path(output_dir)
    root = output_dir / "rd4d_pool_sensitivity"
    _require_gate(root, "PROTOCOL_AUDIT.json")
    _require_gate(root, "SMOKE_TEST.json")
    blas_threads = require_frozen_blas_runtime()
    manifest = RunManifest(root)
    spec = RunSpec()
    entry = next(item for item in production_problems(spec) if item.label == "RD-4D")
    cache_source = _load_cache(entry.problem, output_dir, root)

    processed = 0
    consecutive_signature = None
    consecutive_count = 0
    started = time.perf_counter()
    for unit in production_units():
        record = manifest.payload["units"][unit.unit_id]
        directory = _unit_dir(root, unit)
        if record["status"] == "complete" and _valid_complete_output(directory, unit):
            continue
        if record["status"] == "complete":
            manifest.set_status(
                unit,
                "pending",
                completion_time=None,
                output_path=None,
                failure_message="completed output failed integrity validation",
            )
        if record["status"] == "failed" and int(record.get("attempts", 0)) >= 2:
            continue
        if max_units is not None and processed >= max_units:
            break

        started_at = _utc_now()
        attempts = int(record.get("attempts", 0)) + 1
        manifest.set_status(
            unit,
            "running",
            attempts=attempts,
            start_time=started_at,
            completion_time=None,
            failure_message=None,
        )
        try:
            results, arrays, diagnostics = execute_unit(unit, entry, spec)
            directory = _write_unit(
                root, unit, results, arrays, diagnostics, started_at,
            )
            _save_cache(entry.problem, root)
            manifest.set_status(
                unit,
                "complete",
                completion_time=_utc_now(),
                output_path=str(directory.relative_to(output_dir)),
                failure_message=None,
            )
            consecutive_signature = None
            consecutive_count = 0
        except Exception as exc:
            _write_failure(directory, unit, exc)
            message = f"{type(exc).__name__}: {exc}"
            manifest.set_status(
                unit,
                "failed",
                completion_time=_utc_now(),
                output_path=str(directory.relative_to(output_dir)),
                failure_message=message,
            )
            signature = (type(exc).__name__, str(exc)[:160])
            if signature == consecutive_signature:
                consecutive_count += 1
            else:
                consecutive_signature = signature
                consecutive_count = 1
            if consecutive_count >= 3:
                raise RuntimeError(
                    "stopped after three consecutive like failures: "
                    f"{signature}"
                ) from exc
        processed += 1
        if verbose:
            counts = manifest.counts()
            print(
                f"[rd4d-pool] {_utc_now()} | {unit.unit_id} | "
                f"{counts['completed']}/360 complete | failed={counts['failed']}",
                flush=True,
            )

    return {
        "processed_this_invocation": processed,
        "elapsed_seconds": time.perf_counter() - started,
        "counts": manifest.counts(),
        "manifest": str(manifest.path),
        "cache_source": None if cache_source is None else str(cache_source),
        "blas_thread_counts": blas_threads,
    }
