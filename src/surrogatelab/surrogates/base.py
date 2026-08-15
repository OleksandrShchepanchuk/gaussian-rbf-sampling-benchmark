"""The surrogate adaptor interface the samplers depend on.

:class:`Surrogate` is the stable contract shared by every scalar-output
interpolant in the study. The greedy samplers never see a concrete model:
they ask the surrogate for two quantities through this interface, so an
RBF interpolant and an ordinary-Kriging model are interchangeable
*adaptors*:

  * an **uncertainty** quantity at arbitrary points -- :meth:`power_function`
    (the kernel power function for RBF; the Kriging/BLUP standard deviation
    for the DACE ordinary-Kriging model), and
  * a **local residual** quantity at the training points --
    :meth:`loo_residuals` (Rippa leave-one-out residuals for RBF; the
    closed-form Kriging leave-one-out residuals for Kriging).

plus the shared fitting / prediction methods :meth:`fit`, :meth:`predict`,
:meth:`latent` (prediction in the standardized transformed-target space)
and :meth:`standardize_target` (raw targets -> that same space).

A sampler that touches only these methods works with any subclass.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Surrogate(ABC):
    """Adaptor interface for a scalar-output surrogate model.

    Concrete subclasses (:class:`~surrogatelab.surrogates.rbf.RBFSurrogate`,
    :class:`~surrogatelab.surrogates.kriging.KrigingSurrogate`) implement the
    same six methods so the samplers can treat them interchangeably.
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Surrogate":
        """Fit on unit-cube inputs ``X`` and scalar targets ``y``."""

    @abstractmethod
    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """Predict the QoI at new unit-cube points, on the original scale."""

    @abstractmethod
    def latent(self, X_new: np.ndarray) -> np.ndarray:
        """Predict in the standardized transformed-target space."""

    @abstractmethod
    def standardize_target(self, y: np.ndarray) -> np.ndarray:
        """Map raw targets into the fitted standardized target space."""

    @abstractmethod
    def power_function(self, X_new: np.ndarray) -> np.ndarray:
        """Uncertainty quantity at new points (non-negative).

        RBF returns the kernel power function; Kriging returns the BLUP
        (Kriging) standard deviation. Both are independent of the observed
        target values and vanish as points approach the design.
        """

    @abstractmethod
    def loo_residuals(self) -> np.ndarray:
        """Local-residual quantity at the training points.

        RBF returns the Rippa leave-one-out residuals; Kriging returns the
        analogous closed-form Kriging leave-one-out residuals. Both live in
        the standardized transformed-target space.
        """
