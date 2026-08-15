"""Sampler interface, registry and the greedy base class.

Defines the :class:`Sampler` ABC, the name-keyed :data:`SAMPLER_REGISTRY`
(populated by the ``@register_sampler`` decorator on the concrete
samplers), :class:`GreedyContext` and the :class:`GreedySampler` base that
drives the sequential build loop. Space-filling samplers live in
:mod:`.spacefilling`; the adaptive acquisition rules in :mod:`.greedy`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..surrogates import KrigingSurrogate, RBFSurrogate, Surrogate, pairwise_distances


SAMPLER_REGISTRY: dict[str, type] = {}


def register_sampler(cls: type) -> type:
    """Register a sampler class by its name."""
    if not getattr(cls, "name", None):
        raise ValueError(f"{cls.__name__} must define a non-empty 'name'")
    SAMPLER_REGISTRY[cls.name] = cls
    return cls


def get_sampler(name: str, **overrides) -> "Sampler":
    """Instantiate a registered sampler."""
    from .greedy import BetaGreedySampler

    if name not in SAMPLER_REGISTRY and name.startswith("β-greedy"):
        sampler = BetaGreedySampler(beta=_parse_beta(name, overrides.pop("beta", 0.5)))
        for key, value in overrides.items():
            setattr(sampler, key, value)
        return sampler
    if name not in SAMPLER_REGISTRY:
        raise KeyError(f"unknown sampler '{name}'. Available: {sorted(SAMPLER_REGISTRY)}")
    sampler_cls = SAMPLER_REGISTRY[name]
    if sampler_cls.__name__ == "BetaGreedySampler" and "beta" in overrides:
        sampler = sampler_cls(beta=overrides.pop("beta"))
    else:
        sampler = sampler_cls()
    for key, value in overrides.items():
        setattr(sampler, key, value)
    return sampler


def list_samplers() -> dict[str, bool]:
    """Return sampler names mapped to their adaptive flag."""
    return {name: cls.is_adaptive for name, cls in sorted(SAMPLER_REGISTRY.items())}


class Sampler(ABC):
    """Abstract design sampler on the unit cube."""

    name: str = "abstract"
    is_adaptive: bool = False

    @abstractmethod
    def build(
        self,
        n_points: int,
        dim: int,
        seed: int,
        *,
        forward: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Return an (n_points, dim) design in [0, 1]^d."""

    def __repr__(self) -> str:
        kind = "adaptive" if self.is_adaptive else "space-filling"
        return f"<Sampler {self.name!r} ({kind})>"


@dataclass
class GreedyContext:
    """State passed to an adaptive acquisition rule."""

    pool: np.ndarray
    available: np.ndarray
    X: np.ndarray
    y: np.ndarray
    surrogate: Surrogate
    iteration: int
    state: dict


class GreedySampler(Sampler):
    """Base class for sequential greedy samplers."""

    is_adaptive = True
    pool_size: int = 4000
    pool_seed: int = 999
    initial_size: int = 5
    scoring_kernel: str = "gaussian"
    scoring_eps: float = 1.0
    nugget: float = 1e-10
    scoring_log_transform: bool = True
    # Scoring backbone: "rbf" (default) or "kriging". With "kriging" the
    # adaptive criteria run on the DACE ordinary-Kriging model, whose
    # power_function() is the BLUP posterior std and whose loo_residuals()
    # are the Kriging LOO residuals -- exactly what the criteria consume.
    scoring_surrogate: str = "rbf"
    # Kriging is refit every greedy step, so the full 15-restart MLE is
    # prohibitive; a few restarts suffice for the acquisition (the criterion
    # is robust to approximate hyperparameters). Only used when kriging.
    scoring_kriging_restarts: int = 4
    min_distance: float = 0.01

    def build(
        self,
        n_points: int,
        dim: int,
        seed: int,
        *,
        forward: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Build a nested adaptive design."""
        if forward is None:
            raise ValueError(f"adaptive sampler '{self.name}' needs a forward callable")
        if n_points < self.initial_size:
            raise ValueError("n_points below initial design size")

        pool = self._make_pool(dim)
        design = self._snap_to_pool(self._initial_design(dim, seed), pool)
        values = np.asarray(forward(design), dtype=float).ravel()
        available = ~_membership_mask(pool, design)
        self._block_neighbours(pool, design, available)
        state: dict = {}

        while design.shape[0] < n_points:
            surrogate = self._make_scoring_surrogate(design, values)
            context = GreedyContext(
                pool=pool,
                available=available,
                X=design,
                y=values,
                surrogate=surrogate,
                iteration=design.shape[0],
                state=state,
            )
            scores = np.asarray(self.score(context), dtype=float).ravel()
            scores = np.where(available, scores, -np.inf)
            if not np.any(np.isfinite(scores)):
                raise RuntimeError(
                    f"adaptive sampler '{self.name}' exhausted its candidate pool "
                    f"at n={design.shape[0]} of {n_points} requested points: no "
                    f"finite-score candidate remains (pool_size={self.pool_size}, "
                    f"min_distance={self.min_distance}). Increase pool_size or lower "
                    f"min_distance."
                )

            selected = int(np.argmax(scores))
            new_point = pool[selected:selected + 1]
            new_value = np.asarray(forward(new_point), dtype=float).ravel()
            self.after_select(context, selected, float(new_value[0]))

            design = np.vstack([design, new_point])
            values = np.append(values, new_value)
            available[selected] = False
            self._block_neighbours(pool, new_point, available)

        return design

    def _make_scoring_surrogate(self, design: np.ndarray, values: np.ndarray) -> Surrogate:
        """Fit the scoring surrogate the acquisition criterion runs on.

        ``scoring_surrogate == "rbf"`` (default) uses the RBF interpolant with
        the RBF-specific ``scoring_*`` parameters; ``"kriging"`` uses the DACE
        ordinary-Kriging model, which fits its own MLE hyperparameters (the
        RBF-specific ``scoring_kernel``/``scoring_eps`` do not apply). The
        ``score()`` methods call ``power_function``/``loo_residuals``
        polymorphically, so they are backbone-agnostic.
        """
        if self.scoring_surrogate == "kriging":
            return KrigingSurrogate(
                nugget=self.nugget,
                log_transform=self.scoring_log_transform,
                n_restarts=self.scoring_kriging_restarts,
                random_state=0,
            ).fit(design, values)
        return RBFSurrogate(
            kernel=self.scoring_kernel,
            eps=self.scoring_eps,
            nugget=self.nugget,
            log_transform=self.scoring_log_transform,
        ).fit(design, values)

    @abstractmethod
    def score(self, context: GreedyContext) -> np.ndarray:
        """Acquisition score for every pool candidate."""

    def after_select(
        self,
        context: GreedyContext,
        selected: int,
        y_new: float,
    ) -> None:
        """Hook called after an adaptive point is selected."""
        return None

    def _block_neighbours(
        self,
        pool: np.ndarray,
        points: np.ndarray,
        available: np.ndarray,
    ) -> None:
        if self.min_distance <= 0.0:
            return
        distances = pairwise_distances(pool, np.atleast_2d(points))
        available[distances.min(axis=1) < self.min_distance] = False

    def _make_pool(self, dim: int) -> np.ndarray:
        rng = np.random.default_rng(self.pool_seed)
        return rng.uniform(0.0, 1.0, size=(self.pool_size, dim))

    def _initial_design(self, dim: int, seed: int) -> np.ndarray:
        from scipy.stats import qmc

        engine = qmc.LatinHypercube(
            d=dim,
            scramble=True,
            optimization="random-cd",
            rng=seed,
        )
        return engine.random(self.initial_size)

    @staticmethod
    def _snap_to_pool(design: np.ndarray, pool: np.ndarray) -> np.ndarray:
        distances = pairwise_distances(design, pool)
        return pool[np.argmin(distances, axis=1)]


def _nearest_index(pool: np.ndarray, design: np.ndarray) -> np.ndarray:
    return np.argmin(pairwise_distances(pool, design), axis=1)


def _parse_beta(name: str, default: float) -> float:
    marker = "β="
    if marker not in name:
        return float(default)
    tail = name.split(marker, 1)[1].rstrip(")")
    return float(tail)


def _membership_mask(
    pool: np.ndarray,
    design: np.ndarray,
    tol: float = 1e-12,
) -> np.ndarray:
    if design.size == 0:
        return np.zeros(pool.shape[0], dtype=bool)
    return pairwise_distances(pool, design).min(axis=1) < tol
