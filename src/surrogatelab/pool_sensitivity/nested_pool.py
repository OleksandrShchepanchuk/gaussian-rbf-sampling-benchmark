"""Candidate-pool expansion with the frozen 4,000-row initial-design prefix."""
from __future__ import annotations

import hashlib

import numpy as np

from ..pipeline.spec import RunSpec
from ..sampling.base import GreedySampler
from ..sampling.greedy import (
    BetaGreedySampler,
    EIGFSampler,
    FGreedySampler,
    MEPESampler,
    PGreedySampler,
    SequentialMaximinSampler,
)


FROZEN_POOL_SIZE = 4_000
EXPANDED_POOL_SIZE = 16_000


class _FrozenPrefixInitialDesign:
    """Snap the initial LHS only against the exact frozen pool prefix."""

    frozen_initial_pool_size = FROZEN_POOL_SIZE

    def _snap_to_pool(self, design: np.ndarray, pool: np.ndarray) -> np.ndarray:
        if pool.shape[0] < self.frozen_initial_pool_size:
            raise ValueError("candidate pool is smaller than its frozen prefix")
        return GreedySampler._snap_to_pool(
            design,
            pool[: self.frozen_initial_pool_size],
        )


class NestedPoolPGreedy(_FrozenPrefixInitialDesign, PGreedySampler):
    pass


class NestedPoolFGreedy(_FrozenPrefixInitialDesign, FGreedySampler):
    pass


class NestedPoolBetaGreedy(_FrozenPrefixInitialDesign, BetaGreedySampler):
    pass


class NestedPoolMEPE(_FrozenPrefixInitialDesign, MEPESampler):
    pass


class NestedPoolEIGF(_FrozenPrefixInitialDesign, EIGFSampler):
    pass


class NestedPoolSequentialMaximin(_FrozenPrefixInitialDesign, SequentialMaximinSampler):
    pass


_SAMPLERS = {
    "P-greedy": NestedPoolPGreedy,
    "f-greedy": NestedPoolFGreedy,
    "β-greedy(β=0.5)": NestedPoolBetaGreedy,
    "MEPE": NestedPoolMEPE,
    "EIGF": NestedPoolEIGF,
    "sequential-maximin": NestedPoolSequentialMaximin,
}


def candidate_pool(*, dim: int, pool_seed: int, size: int) -> np.ndarray:
    """Generate the production pool in its exact NumPy row order."""
    return np.random.default_rng(pool_seed).uniform(0.0, 1.0, size=(size, dim))


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array).tobytes(order="C")).hexdigest()


def configured_sampler(method: str, *, seed: int, spec: RunSpec):
    """Instantiate one unchanged acquisition rule with an expanded pool."""
    if method not in _SAMPLERS:
        raise KeyError(f"unsupported candidate-pool method: {method}")
    sampler = _SAMPLERS[method]()
    sampler.pool_size = EXPANDED_POOL_SIZE
    sampler.pool_seed = 1000 + seed
    sampler.min_distance = spec.min_distance
    sampler.nugget = spec.nugget
    sampler.scoring_kernel = spec.kernel
    sampler.scoring_eps = 1.0
    sampler.scoring_log_transform = True
    return sampler


def assert_nested_pool_and_initial_design(
    sampler,
    *,
    dim: int,
    seed: int,
) -> dict:
    """Assert the exact 4,000-row prefix and frozen five-point start."""
    pool_seed = 1000 + seed
    frozen_pool = candidate_pool(dim=dim, pool_seed=pool_seed, size=FROZEN_POOL_SIZE)
    expanded_pool = candidate_pool(dim=dim, pool_seed=pool_seed, size=EXPANDED_POOL_SIZE)
    if expanded_pool[:FROZEN_POOL_SIZE].tobytes() != frozen_pool.tobytes():
        raise AssertionError(f"expanded pool lost frozen prefix for seed {seed}")

    initial_lhs = sampler._initial_design(dim, seed)
    frozen_initial = GreedySampler._snap_to_pool(initial_lhs, frozen_pool)
    expanded_initial = sampler._snap_to_pool(initial_lhs, expanded_pool)
    if not np.array_equal(frozen_initial, expanded_initial):
        raise AssertionError(f"expanded pool changed initial design for seed {seed}")
    return {
        "pool_seed": pool_seed,
        "frozen_pool_sha256": array_sha256(frozen_pool),
        "expanded_pool_sha256": array_sha256(expanded_pool),
        "prefix_byte_equal": True,
        "initial_design_sha256": array_sha256(frozen_initial),
        "initial_design_equal": True,
        "frozen_initial": frozen_initial,
        "expanded_pool": expanded_pool,
    }


def selected_pool_indices(design: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Map exact selected rows back to their deterministic pool indices."""
    lookup = {row.tobytes(): index for index, row in enumerate(pool)}
    try:
        indices = np.array([lookup[row.tobytes()] for row in design], dtype=np.int64)
    except KeyError as exc:
        raise AssertionError("selected design contains a point outside the pool") from exc
    if not np.array_equal(pool[indices], design):
        raise AssertionError("selected-pool index round trip failed")
    return indices
