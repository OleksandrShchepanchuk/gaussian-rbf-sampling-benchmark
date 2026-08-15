"""Shared helpers for the robustness-analysis package.

Every artifact is written under ``<output_dir>/robustness/``; nothing here
mutates the frozen ground-truth CSVs under ``<output_dir>/tables/``. Loaders
are strictly read-only on those paths.

Determinism: permutation and bootstrap procedures use fixed integer seeds
(:data:`PERMUTATION_SEED`, :data:`BOOTSTRAP_SEED`) and at least
:data:`N_RESAMPLES` resamples, matching the repository's existing bootstrap
standard (``scipy.stats.bootstrap(..., n_resamples=9999, random_state=0)`` in
:mod:`surrogatelab.pipeline.endpoint_stats`).
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from ..pipeline.protocol import production_problems, slugify
from ..pipeline.spec import RunSpec

#: output subdirectory (relative to the run output dir, e.g. ``results``).
ANALYSIS_DIRNAME = "robustness"

#: Adaptive methods and space-filling baselines, matching
#: :mod:`surrogatelab.pipeline.endpoint_stats` so the family is the SAME
#: 10 adaptive-vs-baseline comparisons per (problem, QoI).
ADAPTIVE: tuple[str, ...] = ("P-greedy", "f-greedy", "β-greedy(β=0.5)", "MEPE", "EIGF")
BASELINES: tuple[str, ...] = ("LHS", "Random")

#: A-priori tolerance ladder (shared with experiment.TOLERANCE_LADDER).
TOLERANCE_LADDER: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)

#: Resampling standard (>= the manuscript's 9999) and fixed seeds.
N_RESAMPLES = 9999
PERMUTATION_SEED = 0
BOOTSTRAP_SEED = 0
CONFIDENCE_LEVEL = 0.95


def analysis_dir(output_dir: str | Path, *, create: bool = True) -> Path:
    """Return ``<output_dir>/robustness`` (created by default)."""
    path = Path(output_dir) / ANALYSIS_DIRNAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def tables_dir(output_dir: str | Path) -> Path:
    """Return the frozen primary-results directory (read-only for this package)."""
    return Path(output_dir) / "tables"


def cache_dir(output_dir: str | Path) -> Path:
    """Return the FOM-cache directory."""
    return Path(output_dir) / "cache"


def production_entries(spec: RunSpec | None = None) -> dict:
    """Map slug -> :class:`ProblemRun` for the production suite (30-seed spec)."""
    spec = spec or RunSpec()
    return {entry.slug: entry for entry in production_problems(spec)}


def entry_for_label(label: str, spec: RunSpec | None = None):
    """Return the :class:`ProblemRun` for a display label (e.g. ``"RD-4D"``)."""
    return production_entries(spec)[slugify(label)]


def load_per_budget(output_dir: str | Path, slug: str) -> pd.DataFrame | None:
    """Read a frozen ``{slug}_surrogate_results.csv`` (per qoi/sampler/seed/n)."""
    path = tables_dir(output_dir) / f"{slug}_surrogate_results.csv"
    return pd.read_csv(path) if path.exists() else None


def load_seed_level(output_dir: str | Path) -> pd.DataFrame:
    """Load the frozen per-seed final-budget NRMSE table.

    Prefers the frozen ``final_nrmse_seed_level.csv``; if absent, rebuilds it
    read-only from the per-slug results via the existing pipeline function (no
    solves, no writes to the frozen tree).
    """
    path = tables_dir(output_dir) / "final_nrmse_seed_level.csv"
    if path.exists():
        return pd.read_csv(path)
    from ..pipeline.endpoint_stats import final_nrmse_seed_level
    return final_nrmse_seed_level(tables_dir(output_dir))


def load_pairwise(output_dir: str | Path) -> pd.DataFrame | None:
    """Load the frozen paired-statistics table (Wilcoxon + Holm reference)."""
    path = tables_dir(output_dir) / "final_nrmse_pairwise_stats.csv"
    return pd.read_csv(path) if path.exists() else None


def software_env() -> dict:
    """Software-environment record for JSON metadata (versions only, no paths)."""
    import scipy
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }


def write_json(path: str | Path, payload: dict) -> Path:
    """Write a pretty, deterministic JSON summary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")
    return path


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f"not JSON-serialisable: {type(value)!r}")


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values; NaN entries pass through as NaN.

    Byte-for-byte the same procedure as
    :func:`surrogatelab.pipeline.endpoint_stats._holm`, re-implemented here so the
    unpaired family uses an identical Holm construction over the same 10
    adaptive-vs-baseline comparisons per (problem, QoI).
    """
    idx = [i for i, p in enumerate(pvals) if p == p]          # non-NaN
    p = np.array([pvals[i] for i in idx], dtype=float)
    adj = [float("nan")] * len(pvals)
    if len(p) == 0:
        return adj
    order = np.argsort(p)
    m = len(p)
    running = 0.0
    out = np.empty(m)
    for rank, j in enumerate(order):
        running = max(running, (m - rank) * p[j])
        out[j] = min(running, 1.0)
    for k, i in enumerate(idx):
        adj[i] = float(out[k])
    return adj
