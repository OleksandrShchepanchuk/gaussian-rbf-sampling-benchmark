"""Common :class:`Problem` interface for every parametric forward model.

Subclasses define `bounds` (physical parameter box, shape ``(d, 2)``),
`qoi_names` (ordered scalar outputs), and `evaluate(mu)` (returning a
``{qoi_name: value}`` dict for one physical parameter point). The base
class adds domain helpers (`dim`, `to_unit`, `from_unit`), batched
evaluation in unit-cube coordinates, and the cached vectorised
:meth:`forward` callable used by the samplers and surrogate fits.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np


class Problem(ABC):
    """Common interface for every parametric forward model.

    Subclasses must expose `bounds` (physical parameter box, shape
    ``(d, 2)``), `qoi_names` (ordered scalar outputs), and `evaluate(mu)`
    (returning a ``{qoi_name: value}`` dict for one physical parameter
    point). The base class adds:
      * `dim`, `to_unit`, `from_unit`: domain helpers,
      * `evaluate_unit`: batched evaluation in unit-cube coordinates,
      * `forward(qoi)`: cached vectorised callable used by the samplers
        and surrogate fits.
    """

    name: str = "abstract"
    param_names: list[str] = []
    bounds: np.ndarray = np.zeros((0, 2))
    qoi_names: list[str] = []

    # --- Per-problem experiment defaults (domain knowledge, overridden per
    # subclass). These are the single definition site for each problem's
    # tolerance and budget grid; nothing else may redefine them. ---

    #: NRMSE acceptance tolerance tau used by samples-to-tolerance.
    default_tolerance: float = 0.10
    #: Forward-model budget grid appropriate to this problem's cost/dimension.
    default_budgets: tuple[int, ...] = tuple(range(5, 61, 5))
    #: Whether the QoI is strictly positive and spans several orders of
    #: magnitude (so surrogate fits use a log target). Domain knowledge.
    qoi_positive_multiscale: bool = True

    @property
    def log_transform(self) -> bool:
        """Whether surrogate fits use a log-target for this problem.

        Derived from :attr:`qoi_positive_multiscale` rather than stored as
        a separate hand-set flag, so the two cannot drift apart.
        """
        return self.qoi_positive_multiscale

    @property
    def dim(self) -> int:
        """Number of active parameters."""
        return len(self.param_names)

    def to_unit(self, mu: np.ndarray) -> np.ndarray:
        """Map physical parameters to [0, 1]^d."""
        mu = np.atleast_2d(np.asarray(mu, dtype=float))
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        return (mu - lower) / (upper - lower)

    def from_unit(self, x: np.ndarray) -> np.ndarray:
        """Map [0, 1]^d points to physical parameters."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        return lower + x * (upper - lower)

    @abstractmethod
    def evaluate(self, mu: np.ndarray) -> dict[str, float]:
        """Evaluate all QoIs at one physical parameter point."""

    def evaluate_unit(self, x: np.ndarray, qoi: str) -> np.ndarray:
        """Evaluate one QoI for unit-cube parameter points."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        parameters = self.from_unit(x)
        return np.array([self.evaluate(parameters[row])[qoi] for row in range(len(parameters))])

    def forward(self, qoi: str) -> Callable[[np.ndarray], np.ndarray]:
        """Return a cached batch evaluator for one QoI on the unit cube."""
        cache: dict[tuple[float, ...], dict[str, float]] = {}

        def evaluate_batch(x: np.ndarray) -> np.ndarray:
            x = np.atleast_2d(np.asarray(x, dtype=float))
            parameters = self.from_unit(x)
            values = np.empty(parameters.shape[0])
            for row, parameter in enumerate(parameters):
                key = tuple(np.round(parameter, 10))
                if key not in cache:
                    cache[key] = self.evaluate(parameter)
                values[row] = cache[key][qoi]
            return values

        return evaluate_batch
