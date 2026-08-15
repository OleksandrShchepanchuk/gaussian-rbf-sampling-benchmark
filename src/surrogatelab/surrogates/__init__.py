"""Scalar-output surrogate models used in the adaptive-sampling study.

Two interpolants share a ``fit / predict / standardize_target / latent``
interface plus the uncertainty/residual hooks consumed by the greedy
samplers:

  * :class:`RBFSurrogate` - radial-basis-function interpolant with a
    kernel registry (:data:`KERNELS`), exposing the kernel power function
    and Rippa leave-one-out residuals.
  * :class:`KrigingSurrogate` - ordinary Kriging (DACE) with an anisotropic
    Gaussian correlation and concentrated-MLE hyperparameters; the
    uncertainty hook is the Kriging standard deviation.

Public import paths from the flat ``surrogatelab.surrogates`` module are
preserved as package-level re-exports.
"""
from __future__ import annotations

from .base import Surrogate
from .rbf import (
    DEFAULT_EPS_GRID,
    KERNELS,
    Kernel,
    RBFSurrogate,
    get_kernel,
    pairwise_distances,
    _inverse_diagonal,
    _solve_linear,
)
from .kriging import KrigingSurrogate

__all__ = [
    "Surrogate",
    "DEFAULT_EPS_GRID",
    "KERNELS",
    "Kernel",
    "RBFSurrogate",
    "KrigingSurrogate",
    "get_kernel",
    "pairwise_distances",
]
