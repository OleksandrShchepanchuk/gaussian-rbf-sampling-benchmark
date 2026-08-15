"""Resumable, unit-checkpointed execution for protocol-sensitivity experiments."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import compute_metrics
from ..pipeline.experiment import make_random_test_set
from ..pipeline.protocol import ProblemRun, production_problems
from ..pipeline.spec import RunSpec
from ..sampling import get_sampler
from ..surrogates import RBFSurrogate, pairwise_distances
from .protocol import (
    ADAPTIVE_METHODS,
    CAMPAIGN_NAME,
    ProductionUnit,
    frozen_controls,
    production_units,
    protocol_hash,
    scientific_code_hash,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict) -> None:
    _atomic_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _manifest_template() -> dict:
    now = _utc_now()
    return {
        "campaign_name": CAMPAIGN_NAME,
        "protocol_sha256": protocol_hash(),
        "scientific_code_sha256": scientific_code_hash(),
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
            for unit in production_units()
        },
    }


class RunManifest:
    """Atomic execution record for the fixed 540-unit campaign."""

    def __init__(self, campaign_root: Path):
        self.root = campaign_root
        self.path = campaign_root / "RUN_STATUS.json"
        if self.path.exists():
            self.payload = json.loads(self.path.read_text(encoding="utf-8"))
            self._validate_frozen_state()
        else:
            self.payload = _manifest_template()
            self.save()

    def _validate_frozen_state(self) -> None:
        if self.payload.get("protocol_sha256") != protocol_hash():
            raise RuntimeError(
                "campaign protocol differs from RUN_STATUS.json; completed and "
                "new outputs must not be mixed"
            )
        if self.payload.get("scientific_code_sha256") != scientific_code_hash():
            raise RuntimeError(
                "scientific code differs from the production freeze recorded in "
                "RUN_STATUS.json; archive/invalidate affected outputs before restart"
            )
        expected = {unit.unit_id for unit in production_units()}
        actual = set(self.payload.get("units", {}))
        if actual != expected:
            raise RuntimeError("RUN_STATUS.json unit Cartesian product is incomplete")

    def save(self) -> None:
        self.payload["updated_at"] = _utc_now()
        _atomic_json(self.path, self.payload)
        self.write_progress()

    def set_status(self, unit: ProductionUnit, status: str, **changes) -> None:
        record = self.payload["units"][unit.unit_id]
        record["status"] = status
        record.update(changes)
        self.save()

    def counts(self) -> dict[str, int]:
        counts = {name: 0 for name in ("completed", "running", "failed", "pending")}
        for record in self.payload["units"].values():
            status = record["status"]
            if status == "complete":
                counts["completed"] += 1
            elif status in counts:
                counts[status] += 1
        return counts

    def write_progress(self) -> None:
        counts = self.counts()
        total = len(self.payload["units"])
        running = [
            record["unit_id"] for record in self.payload["units"].values()
            if record["status"] == "running"
        ]
        failed = [
            record for record in self.payload["units"].values()
            if record["status"] == "failed"
        ]
        lines = [
            "# Campaign run status",
            "",
            f"Last update: {self.payload.get('updated_at', _utc_now())}",
            "",
            "## Overall",
            "",
            f"Completed: {counts['completed']} / {total} experimental units",
            f"Running: {counts['running']}",
            f"Failed: {counts['failed']}",
            f"Pending: {counts['pending']}",
            "",
            "## Current work",
            "",
        ]
        lines.extend([f"- {unit_id}" for unit_id in running] or ["None."])
        lines.extend(["", "## Problems", ""])
        if failed:
            lines.extend(
                f"- {record['unit_id']}: {record.get('failure_message', 'unknown')}"
                for record in failed[-10:]
            )
        else:
            lines.append("None.")
        lines.extend([
            "",
            "## Estimated workload",
            "",
            f"{counts['pending']} units remain; no wall-clock completion estimate is asserted.",
            "",
        ])
        _atomic_text(self.root / "RUN_PROGRESS.txt", "\n".join(lines))


def _unit_dir(campaign_root: Path, unit: ProductionUnit) -> Path:
    return campaign_root / "raw" / unit.experiment / unit.unit_id


def _valid_complete_output(path: Path, unit: ProductionUnit) -> bool:
    metadata_path = path / "metadata.json"
    results_path = path / "results.csv"
    designs_path = path / "designs.npz"
    if not (metadata_path.exists() and results_path.exists() and designs_path.exists()):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete" or metadata.get("unit_id") != unit.unit_id:
            return False
        if metadata.get("protocol_sha256") != protocol_hash():
            return False
        if metadata.get("scientific_code_sha256") != scientific_code_hash():
            return False
        if metadata["files"]["results.csv"] != _sha256(results_path):
            return False
        if metadata["files"]["designs.npz"] != _sha256(designs_path):
            return False
        frame = pd.read_csv(results_path)
        return len(frame) == int(metadata["result_rows"]) and not frame.empty
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def _configure_sampler(sampler, unit: ProductionUnit, spec: RunSpec) -> None:
    sampler.pool_size = spec.candidate_pool_size
    sampler.pool_seed = 1000 + unit.seed
    sampler.min_distance = spec.min_distance
    sampler.nugget = spec.nugget
    sampler.scoring_kernel = spec.kernel
    if unit.epsilon_score is not None:
        sampler.scoring_eps = float(unit.epsilon_score)
    if unit.log_transform is not None:
        sampler.scoring_log_transform = bool(unit.log_transform)


def _check_design(design: np.ndarray, *, nested: bool) -> None:
    if design.ndim != 2 or design.shape[0] == 0:
        raise ValueError("empty or malformed design")
    if not np.all(np.isfinite(design)):
        raise ValueError("design contains NaN/Inf")
    if design.min() < 0.0 or design.max() > 1.0:
        raise ValueError("design leaves the unit cube")
    if len(np.unique(np.round(design, 12), axis=0)) != len(design):
        raise ValueError("design contains duplicate points")
    if nested and len(design) > 5:
        for index in range(5, len(design)):
            distance = pairwise_distances(design[index:index + 1], design[:index]).min()
            if distance < 0.01 - 1e-12:
                raise ValueError(
                    f"blocking-radius violation at point {index}: distance={distance}"
                )


def _score_design(
    design: np.ndarray,
    values: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    log_transform: bool,
    spec: RunSpec,
) -> dict:
    surrogate = RBFSurrogate(
        kernel=spec.kernel,
        eps=None,
        nugget=spec.nugget,
        log_transform=log_transform,
    ).fit(design, values)
    prediction = surrogate.predict(X_test)
    metrics = compute_metrics(y_test, prediction).as_dict()
    if not np.all(np.isfinite([metrics["nrmse"], prediction.min(), prediction.max()])):
        raise FloatingPointError("non-finite evaluation metric or prediction")
    log_nrmse = float("nan")
    if np.all(y_test > 0.0) and np.all(prediction > 0.0):
        log_truth = np.log(y_test)
        log_prediction = np.log(prediction)
        log_nrmse = float(
            np.sqrt(np.mean((log_truth - log_prediction) ** 2)) / np.std(log_truth)
        )
    return {
        **metrics,
        "log_nrmse": log_nrmse,
        "eps_used": float(surrogate.eps_used_),
        "cond_kernel": float(surrogate.condition_number),
        "cond_regularized": float(surrogate.condition_number_regularized),
        "failed": False,
    }


def _heat_unit(
    unit: ProductionUnit,
    entry: ProblemRun,
    spec: RunSpec,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    problem = entry.problem
    forward = problem.forward("q")
    X_test, y_test = make_random_test_set(
        problem, "q", spec.random_test_size, spec.random_test_seed, forward,
    )
    sampler = get_sampler(unit.method)
    _configure_sampler(sampler, unit, spec)
    arrays: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    adaptive = unit.method in ADAPTIVE_METHODS
    if adaptive:
        full_design = sampler.build(entry.budgets[-1], problem.dim, unit.seed, forward=forward)
        _check_design(full_design, nested=True)
        full_values = forward(full_design)
        arrays["full_design"] = full_design
        designs = {n: full_design[:n] for n in entry.budgets}
        values = {n: full_values[:n] for n in entry.budgets}
    else:
        designs = {}
        values = {}
        for n in entry.budgets:
            design = sampler.build(n, problem.dim, unit.seed)
            _check_design(design, nested=False)
            designs[n] = design
            values[n] = forward(design)
            arrays[f"design_n{n}"] = design

    for n in entry.budgets:
        record = _score_design(
            designs[n], values[n], X_test, y_test,
            log_transform=bool(unit.log_transform), spec=spec,
        )
        rows.append({
            "experiment": unit.experiment,
            "problem": entry.label,
            "qoi": "q",
            "method": unit.method,
            "seed": unit.seed,
            "n": n,
            "n_test": spec.random_test_size,
            "epsilon_score": unit.epsilon_score,
            "log_transform": bool(unit.log_transform),
            "candidate_pool_seed": 1000 + unit.seed if adaptive else np.nan,
            "candidate_pool_size": spec.candidate_pool_size if adaptive else np.nan,
            "minimum_distance": spec.min_distance if adaptive else np.nan,
            "design_sha256": hashlib.sha256(designs[n].tobytes()).hexdigest(),
            **record,
        })
    return pd.DataFrame(rows), arrays


def _write_unit(
    campaign_root: Path,
    unit: ProductionUnit,
    results: pd.DataFrame,
    designs: dict[str, np.ndarray],
    started_at: str,
) -> Path:
    directory = _unit_dir(campaign_root, unit)
    directory.mkdir(parents=True, exist_ok=True)
    results_path = directory / "results.csv"
    designs_path = directory / "designs.npz"
    _atomic_csv(results_path, results)
    _atomic_npz(designs_path, designs)
    metadata = {
        **unit.as_dict(),
        "campaign_name": CAMPAIGN_NAME,
        "status": "complete",
        "start_time": started_at,
        "completion_time": _utc_now(),
        "protocol_sha256": protocol_hash(),
        "scientific_code_sha256": scientific_code_hash(),
        "git_revision": _git_revision(),
        "result_rows": len(results),
        "configuration": frozen_controls()["inherited_controls"],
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


def _write_failure(path: Path, unit: ProductionUnit, exc: Exception) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _atomic_json(path / "failure.json", {
        **unit.as_dict(),
        "status": "failed",
        "time": _utc_now(),
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    })


def _load_campaign_cache(entry: ProblemRun, output_dir: Path, campaign_root: Path) -> None:
    problem = entry.problem
    if not hasattr(problem, "load_cache"):
        return
    campaign_cache = campaign_root / "cache" / f"{entry.slug}.pkl"
    original_cache = output_dir / "cache" / f"{entry.slug}.pkl"
    source = campaign_cache if campaign_cache.exists() else original_cache
    problem.load_cache(source)


def _save_campaign_cache(entry: ProblemRun, campaign_root: Path) -> None:
    problem = entry.problem
    if not hasattr(problem, "save_cache"):
        return
    target = campaign_root / "cache" / f"{entry.slug}.pkl"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    problem.save_cache(temporary)
    os.replace(temporary, target)


def _require_gate(campaign_root: Path, filename: str) -> None:
    path = campaign_root / filename
    if not path.exists():
        raise RuntimeError(f"production gate missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "passed":
        raise RuntimeError(f"production gate did not pass: {path}")
    if payload.get("protocol_sha256") != protocol_hash():
        raise RuntimeError(f"production gate protocol hash is stale: {path}")
    if payload.get("scientific_code_sha256") != scientific_code_hash():
        raise RuntimeError(f"production gate scientific-code hash is stale: {path}")


def run_production_campaign(
    output_dir: str | Path,
    *,
    experiment: str | None = None,
    max_units: int | None = None,
    verbose: bool = True,
) -> dict:
    """Run or resume the fixed production campaign after audit/smoke gates.

    ``max_units`` limits work in one invocation without changing the planned
    Cartesian product.  It is an operational checkpointing control, not a
    scientific configuration parameter.
    """
    output_dir = Path(output_dir)
    campaign_root = output_dir / "sensitivity"
    _require_gate(campaign_root, "PROTOCOL_AUDIT.json")
    _require_gate(campaign_root, "SMOKE_TEST.json")
    manifest = RunManifest(campaign_root)
    spec = RunSpec()
    entries = {entry.label: entry for entry in production_problems(spec)}
    for entry in entries.values():
        _load_campaign_cache(entry, output_dir, campaign_root)

    selected = [
        unit for unit in production_units()
        if experiment is None or unit.experiment == experiment
    ]
    if experiment is not None and not selected:
        raise ValueError(f"unknown campaign experiment: {experiment}")

    processed = 0
    consecutive_signature: tuple[str, str, str] | None = None
    consecutive_count = 0
    started = time.perf_counter()
    for unit in selected:
        record = manifest.payload["units"][unit.unit_id]
        directory = _unit_dir(campaign_root, unit)
        if record["status"] == "complete" and _valid_complete_output(directory, unit):
            continue
        if record["status"] == "complete":
            manifest.set_status(
                unit, "pending", completion_time=None, output_path=None,
                failure_message="completed output failed integrity validation",
            )
        if record["status"] == "failed" and int(record.get("attempts", 0)) >= 2:
            continue
        if max_units is not None and processed >= max_units:
            break

        started_at = _utc_now()
        attempts = int(record.get("attempts", 0)) + 1
        manifest.set_status(
            unit, "running", attempts=attempts, start_time=started_at,
            completion_time=None, failure_message=None,
        )
        try:
            entry = entries[unit.benchmark]
            results, designs = _heat_unit(unit, entry, spec)
            directory = _write_unit(
                campaign_root, unit, results, designs, started_at,
            )
            _save_campaign_cache(entry, campaign_root)
            manifest.set_status(
                unit, "complete", completion_time=_utc_now(),
                output_path=str(directory.relative_to(output_dir)),
                failure_message=None,
            )
            consecutive_signature = None
            consecutive_count = 0
        except Exception as exc:  # preserve campaign progress across isolated failures
            _write_failure(directory, unit, exc)
            message = f"{type(exc).__name__}: {exc}"
            manifest.set_status(
                unit, "failed", completion_time=_utc_now(),
                output_path=str(directory.relative_to(output_dir)),
                failure_message=message,
            )
            signature = (unit.experiment, type(exc).__name__, str(exc)[:160])
            if signature == consecutive_signature:
                consecutive_count += 1
            else:
                consecutive_signature = signature
                consecutive_count = 1
            if consecutive_count >= 3:
                raise RuntimeError(
                    "stopped experiment family after three consecutive like "
                    f"failures: {signature}"
                ) from exc
        processed += 1
        if verbose:
            counts = manifest.counts()
            print(
                f"[campaign] {_utc_now()} | {unit.experiment} | "
                f"{counts['completed']}/540 units complete | "
                f"failures={counts['failed']}",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    counts = manifest.counts()
    return {
        "processed_this_invocation": processed,
        "elapsed_seconds": elapsed,
        "counts": counts,
        "manifest": str(manifest.path),
    }
