"""Frozen protocol for the isolated RD-4D candidate-pool sensitivity."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..pipeline.protocol import production_problems
from ..pipeline.spec import RunSpec
from ..sensitivity.protocol import SCIENTIFIC_SOURCE_FILES
from ..surrogates.rbf import DEFAULT_EPS_GRID
from .nested_pool import EXPANDED_POOL_SIZE, FROZEN_POOL_SIZE


CAMPAIGN_NAME = "rd4d_candidate_pool_sensitivity_2026_08"
CANDIDATE_METHODS = (
    "P-greedy",
    "f-greedy",
    "β-greedy(β=0.5)",
    "MEPE",
    "EIGF",
    "sequential-maximin",
)
QOIS = ("J", "J2")
SEEDS = tuple(range(30))
SMOKE_SEEDS = (0, 1)
ATTAINMENT_THRESHOLDS = (0.05, 0.10, 0.15, 0.20)
EXPECTED_BLAS_THREADS = 4
ROOT = Path(__file__).resolve().parents[3]

EXTENSION_SCIENTIFIC_SOURCE_FILES = tuple(SCIENTIFIC_SOURCE_FILES) + (
    "src/surrogatelab/pool_sensitivity/nested_pool.py",
    "src/surrogatelab/pool_sensitivity/protocol.py",
    "src/surrogatelab/pool_sensitivity/runner.py",
)


@dataclass(frozen=True)
class PoolSensitivityUnit:
    qoi: str
    method: str
    seed: int
    candidate_pool_size: int = EXPANDED_POOL_SIZE

    @property
    def experiment(self) -> str:
        return "rd4d_candidate_pool_sensitivity"

    @property
    def unit_id(self) -> str:
        safe_method = (
            self.method.replace("β", "beta")
            .replace("=", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(" ", "_")
            .replace("/", "_")
        )
        return (
            f"rd4d__{self.qoi.lower()}__{safe_method}__"
            f"Nc_{self.candidate_pool_size}__seed_{self.seed:02d}"
        )

    def as_dict(self) -> dict:
        return {**asdict(self), "experiment": self.experiment, "unit_id": self.unit_id}


def production_units() -> tuple[PoolSensitivityUnit, ...]:
    units = tuple(
        PoolSensitivityUnit(qoi, method, seed)
        for qoi in QOIS
        for method in CANDIDATE_METHODS
        for seed in SEEDS
    )
    assert len(units) == 360
    assert len({unit.unit_id for unit in units}) == len(units)
    return units


def frozen_controls() -> dict:
    spec = RunSpec()
    entry = next(item for item in production_problems(spec) if item.label == "RD-4D")
    return {
        "campaign_name": CAMPAIGN_NAME,
        "question": (
            "How sensitive are RD-4D candidate-pool-dependent method results "
            "to expanding the deterministic pool from Nc=4000 to Nc=16000?"
        ),
        "comparison": {
            "reference_candidate_pool_size": FROZEN_POOL_SIZE,
            "sensitivity_candidate_pool_size": EXPANDED_POOL_SIZE,
            "expanded_pool_construction": (
                "default_rng(1000 + seed).uniform rows; exact Nc=4000 pool is rows 0:4000"
            ),
            "initial_design": (
                "same optimized five-point LHS snapped only to the frozen 4000-row prefix"
            ),
            "methods": list(CANDIDATE_METHODS),
            "excluded_methods": ["Random", "LHS", "Halton"],
            "qois": list(QOIS),
            "seeds": list(SEEDS),
            "expected_units": len(production_units()),
        },
        "inherited_controls": {
            "benchmark": entry.label,
            "dimension": entry.problem.dim,
            "qois": list(entry.qois),
            "budgets": list(entry.budgets),
            "pde_nx": entry.problem.pde_nx,
            "mass": entry.problem.mass,
            "candidate_pool_seed_rule": "1000 + design_seed",
            "minimum_distance": spec.min_distance,
            "kernel": spec.kernel,
            "nugget": spec.nugget,
            "scoring_epsilon": 1.0,
            "log_transform": entry.log_transform,
            "validation_size": spec.random_test_size,
            "validation_seed": spec.random_test_seed,
            "evaluation_epsilon": "Rippa/LOOCV independently selected at every fit",
            "evaluation_epsilon_grid": [float(value) for value in DEFAULT_EPS_GRID],
            "metric": "physical-scale NRMSE = RMSE / std(y_validation)",
            "attainment_thresholds": list(ATTAINMENT_THRESHOLDS),
            "blas_threads": EXPECTED_BLAS_THREADS,
        },
        "execution": {
            "experimental_unit": "qoi x method x seed at Nc=16000",
            "worker_count": 1,
            "resume": True,
            "unit_outputs": ["results.csv", "designs.npz", "metadata.json"],
            "output_root": "outputs/rd4d_pool_sensitivity",
            "failure_policy": "record and continue; stop after 3 consecutive like failures",
        },
    }


def _canonical_json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def extension_protocol_hash() -> str:
    return hashlib.sha256(_canonical_json(frozen_controls()).encode()).hexdigest()


def extension_scientific_code_hash(root: Path = ROOT) -> str:
    digest = hashlib.sha256()
    for relative in EXTENSION_SCIENTIFIC_SOURCE_FILES:
        path = root / relative
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
