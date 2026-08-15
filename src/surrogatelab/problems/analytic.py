"""Analytic test functions (no PDE solve).

:class:`BraninProblem` is the canonical 2D Branin-Hoo benchmark used as
the cheap, well-understood reference problem in the comparative study.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Problem


class BraninProblem(Problem):
    """Branin-Hoo analytic test function (no PDE solve).

    f(x1, x2) = a*(x2 - b*x1**2 + c*x1 - r)**2 + s*(1 - t)*cos(x1) + s,
    with the canonical Branin constants. Three global minima at
    (-pi, 12.275), (pi, 2.275), (9.42478, 2.475) with f* approx 0.397887
    (Forrester-Sobester-Keane 2008, Wiley).
    """

    name = "branin_hoo"
    param_names = ["p_1", "p_2"]
    bounds = np.array([[-5.0, 10.0], [0.0, 15.0]])
    qoi_names = ["f"]

    # f lies in ~[0.4, 308] without scale-spanning behaviour, so the
    # log-transform would only add noise; the cheap analytic reference
    # converges fast, hence the tightest tolerance.
    default_tolerance = 0.05
    default_budgets = tuple(range(5, 61, 5))
    qoi_positive_multiscale = False

    def __init__(self) -> None:
        self.n_solver_calls = 0
        self._eval_cache: dict[tuple[float, ...], dict[str, float]] = {}

    def evaluate(self, mu: np.ndarray) -> dict[str, float]:
        """Evaluate the Branin-Hoo functional."""
        parameters = np.asarray(mu, dtype=float).ravel()
        if parameters.shape != (2,):
            raise ValueError("mu has wrong dimension")
        key = tuple(np.round(parameters, 10))
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached
        x1, x2 = float(parameters[0]), float(parameters[1])
        a, b, c, r, s, t = (
            1.0,
            5.1 / (4.0 * math.pi ** 2),
            5.0 / math.pi,
            6.0,
            10.0,
            1.0 / (8.0 * math.pi),
        )
        value = (
            a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2
            + s * (1.0 - t) * math.cos(x1)
            + s
        )
        result = {"f": float(value)}
        self._eval_cache[key] = result
        self.n_solver_calls += 1
        return result
