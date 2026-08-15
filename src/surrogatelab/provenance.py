"""Reproducibility provenance: capture the git SHA, library versions and a
hash of the active configuration, and verify it later.

``capture(spec)`` returns a JSON-serialisable record; ``write_provenance``
saves it as ``provenance.json`` in the output directory and
``verify_provenance`` recomputes
the configuration hash from the *current* code and the run spec stored in
that file, flagging any drift in the run-level knobs or the per-problem
budgets/tolerances since the run was recorded.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path

from .pipeline.protocol import PRODUCTION_SAMPLERS, production_problems
from .pipeline.spec import RunSpec

PROVENANCE_FILENAME = "provenance.json"


def runspec_to_dict(spec: RunSpec) -> dict:
    """A JSON-friendly, order-stable view of a RunSpec."""
    return {
        "seeds": list(spec.seeds),
        "kernel": spec.kernel,
        "nugget": spec.nugget,
        "min_distance": spec.min_distance,
        "candidate_pool_size": spec.candidate_pool_size,
        "grid_test_per_dim_2d": spec.grid_test_per_dim_2d,
        "grid_test_per_dim_4d": spec.grid_test_per_dim_4d,
        "random_test_size": spec.random_test_size,
        "random_test_seed": spec.random_test_seed,
    }


def runspec_from_dict(data: dict) -> RunSpec:
    """Rebuild a RunSpec from :func:`runspec_to_dict` output."""
    return RunSpec(
        seeds=tuple(data["seeds"]),
        kernel=data["kernel"],
        nugget=data["nugget"],
        min_distance=data["min_distance"],
        candidate_pool_size=data["candidate_pool_size"],
        grid_test_per_dim_2d=data["grid_test_per_dim_2d"],
        grid_test_per_dim_4d=data["grid_test_per_dim_4d"],
        random_test_size=data["random_test_size"],
        random_test_seed=data["random_test_seed"],
    )


def config_fingerprint(spec: RunSpec) -> dict:
    """Canonical record of every parameter that defines a run.

    Constructing the suite does not solve any forward model; it only reads
    the per-problem budgets/tolerances off the Problem classes.
    """
    suite = production_problems(spec)
    return {
        "runspec": runspec_to_dict(spec),
        "samplers": list(PRODUCTION_SAMPLERS),
        "problems": {
            entry.label: {
                "qois": list(entry.qois),
                "budgets": list(entry.budgets),
                "tolerance": entry.tolerance,           # PRIMARY (random) tolerance
                "grid_tolerance": entry.grid_tolerance,  # grid_stress tolerance
                "grid_stress": entry.grid_stress,
                "log_transform": entry.log_transform,
            }
            for entry in suite
        },
    }


def config_hash(spec: RunSpec) -> str:
    """SHA-256 of the canonical, sorted configuration fingerprint."""
    payload = json.dumps(
        config_fingerprint(spec), sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def _git_dirty() -> bool:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return bool(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return False


def _versions() -> dict:
    # Record only libraries the numerical stack actually uses. The Kriging
    # surrogate is the hand-written DACE model (no scikit-learn), so sklearn
    # is intentionally not logged here.
    import numpy
    import pandas
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
    }


def capture(spec: RunSpec, *, iso_timestamp: str | None = None) -> dict:
    """Build the provenance record for a run.

    ``iso_timestamp`` must be supplied by the caller (the library never reads
    the wall clock implicitly); when omitted it is recorded as ``None``.
    """
    return {
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "iso_timestamp": iso_timestamp,
        "versions": _versions(),
        "config_sha256": config_hash(spec),
        "config": config_fingerprint(spec),
    }


def write_provenance(
    spec: RunSpec,
    output_dir: Path | str,
    *,
    iso_timestamp: str | None = None,
) -> Path:
    """Write ``provenance.json`` into ``output_dir`` and return its path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = capture(spec, iso_timestamp=iso_timestamp)
    path = out / PROVENANCE_FILENAME
    with path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    return path


def verify_provenance(output_dir: Path | str) -> tuple[bool, str]:
    """Recompute the config hash from current code and compare it.

    Returns ``(ok, message)``. The run spec is taken from the stored
    record, so this detects whether the per-problem budgets/tolerances
    (or any run-level knob) drifted since capture.
    """
    path = Path(output_dir) / PROVENANCE_FILENAME
    if not path.exists():
        return False, f"no provenance file at {path}"
    with path.open(encoding="utf-8") as handle:
        record = json.load(handle)

    stored_hash = record.get("config_sha256")
    config = record.get("config", {})
    try:
        spec = runspec_from_dict(config["runspec"])
    except (KeyError, TypeError) as exc:
        return False, f"provenance file is missing config fields: {exc}"

    recomputed = config_hash(spec)
    if recomputed == stored_hash:
        return True, f"config hash matches ({recomputed[:12]}...)"
    return (
        False,
        "config hash MISMATCH: stored "
        f"{stored_hash[:12]}... != recomputed {recomputed[:12]}...; "
        "the active configuration changed since provenance was captured.",
    )
