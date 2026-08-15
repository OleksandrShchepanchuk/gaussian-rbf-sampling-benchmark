"""Stage the frozen ``data/`` tree into the writable ``results/`` tree.

``data/`` holds the replicate-level records the paper was written from and is
never written to. The analysis and figure code reads and writes one directory
tree, so before anything runs the frozen records are copied into ``results/``
under the names that code expects:

    data/primary/*            ->  results/tables/*
    data/primary/provenance.json -> results/provenance.json
    data/sensitivity/*        ->  results/sensitivity/*
    data/pool_sensitivity/*   ->  results/rd4d_pool_sensitivity/*
    data/validation/*         ->  results/robustness/*
    data/diagnostics/*        ->  results/diagnostics/*

The copy is refreshed at the start of every command, so ``results/`` always
starts from the shipped state; per-unit campaign checkpoints live outside the
staged paths and therefore survive, and ``data/`` is never written to.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .naming import DATA, RESULTS

#: frozen source directory -> destination directory inside ``results/``
STAGE_MAP: dict[str, str] = {
    "primary": "tables",
    "sensitivity": "sensitivity",
    "pool_sensitivity": "rd4d_pool_sensitivity",
    "validation": "robustness",
    "diagnostics": "diagnostics",
}


def _refresh(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def stage(data_dir: Path | str | None = None,
          results_dir: Path | str | None = None,
          *, verbose: bool = False) -> Path:
    """Mirror the frozen records into ``results/`` and return that directory."""
    data = Path(data_dir) if data_dir is not None else DATA
    results = Path(results_dir) if results_dir is not None else RESULTS
    if not data.exists():
        raise SystemExit(
            f"frozen data directory not found: {data}\n"
            "Run the command from the repository root, or pass --data-dir."
        )
    copied = 0
    for source_name, target_name in STAGE_MAP.items():
        source_dir = data / source_name
        if not source_dir.is_dir():
            continue
        for source in sorted(source_dir.iterdir()):
            if not source.is_file():
                continue
            if source.name == "provenance.json":
                target = results / "provenance.json"
            else:
                target = results / target_name / source.name
            _refresh(source, target)
            copied += 1
    (results / "figures").mkdir(parents=True, exist_ok=True)
    (results / "tables").mkdir(parents=True, exist_ok=True)
    if verbose and copied:
        print(f"[workspace] staged {copied} frozen record(s) into {results}")
    return results


def tables_dir(results: Path | str | None = None) -> Path:
    """The staged primary replicate records inside ``results/``."""
    return Path(results or RESULTS) / "tables"
