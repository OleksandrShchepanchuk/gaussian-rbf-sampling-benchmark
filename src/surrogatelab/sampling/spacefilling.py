"""Static, non-adaptive space-filling designs on the unit cube.

One-shot samplers that draw a fresh design without consulting a
surrogate: :class:`RandomSampler`, :class:`LHSSampler`,
:class:`HaltonSampler`.
"""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable

import numpy as np
from scipy.stats import qmc

from .base import Sampler, register_sampler


class SpaceFillingSampler(Sampler):
    """Base class for static, non-adaptive designs."""

    is_adaptive = False

    def build(
        self,
        n_points: int,
        dim: int,
        seed: int,
        *,
        forward: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Draw a fresh space-filling design."""
        return np.atleast_2d(self._design(n_points, dim, seed))

    @abstractmethod
    def _design(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        ...


@register_sampler
class RandomSampler(SpaceFillingSampler):
    """Uniform independent random points."""

    name = "Random"

    def _design(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        return np.random.default_rng(seed).uniform(0.0, 1.0, size=(n_points, dim))


@register_sampler
class LHSSampler(SpaceFillingSampler):
    """Latin hypercube design."""

    name = "LHS"

    def _design(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        engine = qmc.LatinHypercube(
            d=dim,
            scramble=True,
            optimization="random-cd",
            rng=seed,
        )
        return engine.random(n_points)


@register_sampler
class HaltonSampler(SpaceFillingSampler):
    """Scrambled Halton sequence."""

    name = "Halton"

    def _design(self, n_points: int, dim: int, seed: int) -> np.ndarray:
        return qmc.Halton(d=dim, scramble=True, rng=seed).random(n_points)
