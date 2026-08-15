"""Frozen configuration for the protocol-sensitivity experiment campaign.

The constants in this module were fixed before any campaign outcome was
inspected. They deliberately reference, rather than redefine, the original
study's ``RunSpec`` and per-problem budget grids.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..pipeline.protocol import production_problems
from ..pipeline.spec import RunSpec
from ..surrogates.rbf import DEFAULT_EPS_GRID


CAMPAIGN_NAME = "heat_sensitivity_campaign"
ADAPTIVE_METHODS = (
    "P-greedy",
    "f-greedy",
    "β-greedy(β=0.5)",
    "MEPE",
    "EIGF",
)
STATIC_METHODS = ("Random", "LHS", "Halton")
ALL_ORIGINAL_METHODS = STATIC_METHODS + ADAPTIVE_METHODS
EPSILON_SENSITIVITY_VALUES = (0.5, 1.0, 2.0)
EPSILON_PRODUCTION_VALUES = (0.5, 2.0)
TRANSFORM_VALUES = (True, False)
ATTAINMENT_THRESHOLDS = (0.10, 0.12, 0.15)
GEOMETRY_PROBE_SIZE = 20_000
GEOMETRY_PROBE_SEED = 20_260_812
SMOKE_SEEDS = (0, 1)
SMOKE_VALIDATION_SIZE = 128

ROOT = Path(__file__).resolve().parents[3]

# Only files capable of changing scientific outputs are included.  Reports,
# tests, and presentation code may evolve without invalidating completed units.
SCIENTIFIC_SOURCE_FILES = (
    "src/surrogatelab/sensitivity/protocol.py",
    "src/surrogatelab/sensitivity/runner.py",
    "src/surrogatelab/pipeline/experiment.py",
    "src/surrogatelab/pipeline/protocol.py",
    "src/surrogatelab/pipeline/spec.py",
    "src/surrogatelab/problems/base.py",
    "src/surrogatelab/problems/analytic.py",
    "src/surrogatelab/problems/pde.py",
    "src/surrogatelab/sampling/base.py",
    "src/surrogatelab/sampling/greedy.py",
    "src/surrogatelab/sampling/spacefilling.py",
    "src/surrogatelab/surrogates/rbf.py",
    "src/surrogatelab/metrics.py",
    "src/surrogatelab/fem.py",
)


@dataclass(frozen=True)
class ProductionUnit:
    """Smallest checkpointed scientific unit in the production campaign."""

    experiment: str
    benchmark: str
    method: str
    seed: int
    epsilon_score: float | None = None
    log_transform: bool | None = None

    @property
    def unit_id(self) -> str:
        parts = [self.experiment, self.benchmark.lower().replace("-", "_"), self.method]
        if self.epsilon_score is not None:
            parts.append(f"eps_{self.epsilon_score:g}")
        if self.log_transform is not None:
            parts.append(f"log_{str(self.log_transform).lower()}")
        parts.append(f"seed_{self.seed:02d}")
        safe = "__".join(parts)
        return (
            safe.replace("β", "beta")
            .replace("=", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(" ", "_")
            .replace("/", "_")
        )

    def as_dict(self) -> dict:
        return {**asdict(self), "unit_id": self.unit_id}


def production_units() -> tuple[ProductionUnit, ...]:
    """Return the frozen 540-unit Cartesian product of the two Heat families."""
    units: list[ProductionUnit] = []
    for epsilon in EPSILON_PRODUCTION_VALUES:
        for method in ADAPTIVE_METHODS:
            for seed in range(30):
                units.append(ProductionUnit(
                    "epsilon_sensitivity", "Heat", method, seed,
                    epsilon_score=epsilon, log_transform=True,
                ))
    for method in ALL_ORIGINAL_METHODS:
        for seed in range(30):
            units.append(ProductionUnit(
                "transform_sensitivity", "Heat", method, seed,
                epsilon_score=1.0 if method in ADAPTIVE_METHODS else None,
                log_transform=False,
            ))
    assert len(units) == 540
    assert len({unit.unit_id for unit in units}) == len(units)
    return tuple(units)


def frozen_controls() -> dict:
    """Canonical campaign protocol with inherited original-study controls."""
    spec = RunSpec()
    suite = production_problems(spec)
    return {
        "campaign_name": CAMPAIGN_NAME,
        "pre_registration_date": "2026-08-12",
        "sensitivity_experiments": {
            "transform_sensitivity": {
                "question": (
                    "Does rebuilding Heat trajectories on the physical target "
                    "change physical-scale NRMSE conclusions relative to the "
                    "frozen log-target protocol?"
                ),
                "benchmark": "Heat",
                "methods": list(ALL_ORIGINAL_METHODS),
                "reference_log_transform": True,
                "sensitivity_log_transform": False,
            },
            "epsilon_sensitivity": {
                "question": (
                    "Are Heat adaptive-method conclusions robust to the fixed "
                    "scoring-RBF shape parameter?"
                ),
                "benchmark": "Heat",
                "methods": list(ADAPTIVE_METHODS),
                "epsilon_score": list(EPSILON_SENSITIVITY_VALUES),
                "production_values": list(EPSILON_PRODUCTION_VALUES),
                "reference_value_reused_from_frozen": 1.0,
            },
            "heat_attainment": {
                "question": "How robust is final-budget Heat attainment to tau?",
                "budget": 120,
                "thresholds": list(ATTAINMENT_THRESHOLDS),
            },
            "candidate_pool_geometry": {
                "question": (
                    "How much does finite candidate resolution differ between "
                    "the production 2D and 4D pools?"
                ),
                "dimensions": [2, 4],
                "probe_size": GEOMETRY_PROBE_SIZE,
                "probe_seed_rule": (
                    f"{GEOMETRY_PROBE_SEED} + 1000 * dimension + pool_seed_index"
                ),
            },
        },
        "inherited_controls": {
            "seeds": list(spec.seeds),
            "candidate_pool_seed_rule": "1000 + design_seed",
            "candidate_pool_size": spec.candidate_pool_size,
            "initial_design": "optimized LHS (random-cd), snapped to candidate pool",
            "initial_design_size": 5,
            "minimum_distance": spec.min_distance,
            "kernel": spec.kernel,
            "nugget": spec.nugget,
            "validation_size": spec.random_test_size,
            "validation_seed": spec.random_test_seed,
            "evaluation_epsilon": "Rippa/LOOCV selected independently at every fit",
            "evaluation_epsilon_grid": [float(value) for value in DEFAULT_EPS_GRID],
            "metric": "physical-scale NRMSE = RMSE / std(y_validation)",
            "problems": {
                entry.label: {
                    "dimension": entry.problem.dim,
                    "qois": list(entry.qois),
                    "budgets": list(entry.budgets),
                    "frozen_log_transform": entry.log_transform,
                    "pde_nx": getattr(entry.problem, "pde_nx", None),
                }
                for entry in suite
            },
        },
        "execution": {
            "experimental_unit": "benchmark x method x seed x configuration",
            "expected_production_units": len(production_units()),
            "worker_count": 1,
            "resume": True,
            "unit_metadata_written_last": True,
            "failure_policy": "record and continue; stop family after 3 like failures",
        },
    }


def canonical_json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def protocol_hash() -> str:
    return hashlib.sha256(canonical_json(frozen_controls()).encode()).hexdigest()


def scientific_code_hash(root: Path = ROOT) -> str:
    digest = hashlib.sha256()
    for relative in SCIENTIFIC_SOURCE_FILES:
        path = root / relative
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
