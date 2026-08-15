"""Greedy adaptive acquisition rules.

Each sampler extends an existing design one point at a time, refitting the
RBF surrogate at every step and scoring the candidate pool through the
surrogate's uncertainty / residual hooks:

  * :class:`PGreedySampler`  - max kernel power function
  * :class:`FGreedySampler`  - max nearest leave-one-out residual
  * :class:`BetaGreedySampler` (beta in [0, 1]) - convex blend of the two
  * :class:`MEPESampler`     - LOOCV-weighted blend with an alpha update
  * :class:`EIGFSampler`     - expected improvement for global fit
  * :class:`SequentialMaximinSampler` - nested response-independent
    farthest-point design.
"""
from __future__ import annotations

import numpy as np

from .base import GreedyContext, GreedySampler, _nearest_index, register_sampler
from ..surrogates import pairwise_distances


def _max_normalize(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Scale a non-negative acquisition term to [0, 1] by its maximum over
    the currently available candidates.

    The maximum is taken only over finite values at available candidates so
    that already-selected / blocked pool points cannot inflate the scale.
    Guards the degenerate case: if that maximum is zero or non-finite the
    term contributes nothing (returns all zeros).
    """
    values = np.asarray(values, dtype=float)
    mask = np.asarray(available, dtype=bool)
    candidates = values[mask]
    candidates = candidates[np.isfinite(candidates)]
    maximum = float(candidates.max()) if candidates.size else 0.0
    if not np.isfinite(maximum) or maximum <= 0.0:
        return np.zeros_like(values)
    return values / maximum


@register_sampler
class PGreedySampler(GreedySampler):
    """P-greedy acquisition based on the kernel power function."""

    name = "P-greedy"

    def score(self, context: GreedyContext) -> np.ndarray:
        """Score candidates by squared power function."""
        power = context.surrogate.power_function(context.pool)
        return power * power


@register_sampler
class FGreedySampler(GreedySampler):
    """f-greedy acquisition based on leave-one-out residuals."""

    name = "f-greedy"

    def score(self, context: GreedyContext) -> np.ndarray:
        """Score candidates by nearest-neighbour squared LOO residual."""
        residuals = context.surrogate.loo_residuals()
        nearest = _nearest_index(context.pool, context.X)
        return (residuals * residuals)[nearest]


@register_sampler
class BetaGreedySampler(GreedySampler):
    """β-greedy family from Wenzel-Santin-Haasdonk 2023.

    Score: |r_n(x)|^β * P_Xn(x)^(1-β), β in [0, 1].
    β=0 gives P-greedy, β=1 gives f-greedy, and β=0.5 balances both
    terms without dividing by the power function.
    """

    name = "β-greedy(β=0.5)"

    def __init__(self, beta: float = 0.5, **kwargs):
        super().__init__()
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        self.beta = float(beta)
        self.name = f"β-greedy(β={beta:g})"
        for key, value in kwargs.items():
            setattr(self, key, value)

    def score(self, context: GreedyContext) -> np.ndarray:
        """Rank candidates by log β-greedy score."""
        residuals = context.surrogate.loo_residuals()
        nearest = _nearest_index(context.pool, context.X)
        residual_abs = np.abs(residuals)[nearest]
        power = context.surrogate.power_function(context.pool)
        eps_log = 1e-300
        return (
            self.beta * np.log(residual_abs + eps_log)
            + (1.0 - self.beta) * np.log(power + eps_log)
        )


@register_sampler
class MEPESampler(GreedySampler):
    """Maximum expected prediction error acquisition."""

    name = "MEPE"

    def score(self, context: GreedyContext) -> np.ndarray:
        r"""MEPE acquisition, matching the manuscript equation.

        The score is the convex blend

        .. math::
            s(x) = \alpha_n \,\widehat{e}_{\mathrm{LOO}}^2(x)
                 + (1-\alpha_n)\,\widehat{P}^2(x),

        where the LOO-residual term :math:`e_{\mathrm{LOO}}^2` (squared
        nearest leave-one-out residual) and the power-function term
        :math:`P^2` are each max-normalized over the available candidates
        before combining, so the balance parameter :math:`\alpha_n` weights
        two commensurable quantities in ``[0, 1]``. The balance update
        :math:`\alpha_n = 0.99\,\min(\tfrac12\, e_{\mathrm{true}}^2 /
        e_{\mathrm{LOO}}^2, 1)` is unchanged and uses the *raw* LOO term.
        """
        state = context.state
        if "pending" in state:
            true_error_sq, loo_error_sq = state.pop("pending")
            if loo_error_sq > 1e-300:
                state["alpha"] = 0.99 * min(0.5 * true_error_sq / loo_error_sq, 1.0)
        alpha = state.setdefault("alpha", 0.5)

        residuals = context.surrogate.loo_residuals()
        nearest = _nearest_index(context.pool, context.X)
        loo_term = (residuals * residuals)[nearest]
        power = context.surrogate.power_function(context.pool)
        power_term = power * power

        # Raw LOO term feeds the alpha update; the score blends the
        # max-normalized terms (manuscript form).
        state["_loo_term"] = loo_term
        loo_normalized = _max_normalize(loo_term, context.available)
        power_normalized = _max_normalize(power_term, context.available)
        return alpha * loo_normalized + (1.0 - alpha) * power_normalized

    def after_select(
        self,
        context: GreedyContext,
        selected: int,
        y_new: float,
    ) -> None:
        """Store the MEPE alpha update for the next iteration."""
        surrogate = context.surrogate
        new_point = context.pool[selected:selected + 1]
        predicted = float(surrogate.latent(new_point)[0])
        observed = float(surrogate.standardize_target(np.array([y_new]))[0])
        true_error_sq = (predicted - observed) ** 2
        loo_error_sq = float(context.state["_loo_term"][selected])
        context.state["pending"] = (true_error_sq, loo_error_sq)


@register_sampler
class EIGFSampler(GreedySampler):
    """Expected improvement for global fit acquisition."""

    name = "EIGF"

    def score(self, context: GreedyContext) -> np.ndarray:
        r"""EIGF acquisition, matching the manuscript equation.

        The score sums the exploitation term (squared discrepancy between
        the prediction and the nearest observed value -- the local-residual
        analogue) and the power-function term (predictive variance), each
        max-normalized over the available candidates before combining:

        .. math::
            s(x) = \widehat{\big(\hat f(x) - y_{\mathrm{near}}\big)^2}
                 + \widehat{P^2(x)} .
        """
        prediction = context.surrogate.latent(context.pool)
        target = context.surrogate.standardize_target(context.y)
        nearest = _nearest_index(context.pool, context.X)
        exploitation = (prediction - target[nearest]) ** 2
        power = context.surrogate.power_function(context.pool)
        exploitation_normalized = _max_normalize(exploitation, context.available)
        power_normalized = _max_normalize(power * power, context.available)
        return exploitation_normalized + power_normalized


@register_sampler
class SequentialMaximinSampler(GreedySampler):
    """Nested response-independent farthest-point design.

    The initial optimized LHS is snapped to the same seeded candidate pool as
    the response-informed greedy methods.  Every subsequent point maximizes
    its minimum Euclidean distance to the existing design, subject to the
    shared blocking radius.  ``build`` deliberately never calls ``forward``
    and never constructs a surrogate.
    """

    name = "sequential-maximin"
    response_independent = True

    def build(
        self,
        n_points: int,
        dim: int,
        seed: int,
        *,
        forward=None,
    ) -> np.ndarray:
        if n_points < self.initial_size:
            raise ValueError("n_points below initial design size")

        pool = self._make_pool(dim)
        design = self._snap_to_pool(self._initial_design(dim, seed), pool)
        available = ~self._membership_mask(pool, design)
        self._block_neighbours(pool, design, available)
        min_distances = pairwise_distances(pool, design).min(axis=1)

        while design.shape[0] < n_points:
            scores = np.where(available, min_distances, -np.inf)
            if not np.any(np.isfinite(scores)):
                raise RuntimeError(
                    "sequential-maximin exhausted its candidate pool at "
                    f"n={design.shape[0]} of {n_points} requested points "
                    f"(pool_size={self.pool_size}, "
                    f"min_distance={self.min_distance})"
                )
            selected = int(np.argmax(scores))
            new_point = pool[selected:selected + 1]
            design = np.vstack([design, new_point])
            available[selected] = False
            self._block_neighbours(pool, new_point, available)
            min_distances = np.minimum(
                min_distances,
                pairwise_distances(pool, new_point).ravel(),
            )
        return design

    def score(self, context: GreedyContext) -> np.ndarray:
        """Return the geometric maximin score without reading responses."""
        return pairwise_distances(context.pool, context.X).min(axis=1)

    @staticmethod
    def _membership_mask(pool: np.ndarray, design: np.ndarray) -> np.ndarray:
        return pairwise_distances(pool, design).min(axis=1) < 1e-12
