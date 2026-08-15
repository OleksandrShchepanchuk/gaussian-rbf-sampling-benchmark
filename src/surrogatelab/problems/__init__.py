"""Parametric forward PDE / ODE / analytic models exposed via a common
:class:`Problem` interface.

  * :class:`ReactionDiffusionProblem` (1D + time, two species, 2 or 4 active
    parameters),
  * :class:`HeatAMICon_FD`, :class:`AdvDiffAMICon_FD` (1D steady finite
    differences; the boundary-layer Heat / Graetz pair),
  * :class:`BraninProblem` (2D analytic test function).
"""
from __future__ import annotations

from .base import Problem
from .analytic import BraninProblem
from .pde import (
    AdvDiffAMICon_FD,
    HeatAMICon_FD,
    ReactionDiffusionProblem,
)

__all__ = [
    "Problem",
    "BraninProblem",
    "ReactionDiffusionProblem",
    "HeatAMICon_FD",
    "AdvDiffAMICon_FD",
]
