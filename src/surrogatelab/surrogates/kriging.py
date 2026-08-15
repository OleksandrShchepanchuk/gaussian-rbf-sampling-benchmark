"""Ordinary-Kriging (DACE) surrogate -- the bachelor-thesis formulation.

This is the classic ordinary-Kriging / Gaussian-process model from
O. Shchepanchuk, *Application of surrogate Kriging models for the analysis
and optimization of dynamic systems* (bachelor thesis, LNU 2025), exposed
through the shared :class:`Surrogate` interface so it is interchangeable
with :class:`~surrogatelab.surrogates.rbf.RBFSurrogate`.

The target (log-transformed and standardized, as for the RBF surrogate) is
modelled as a Gaussian random field with a constant trend ``mu`` and an
anisotropic Gaussian correlation (thesis eq. 2.12 / 3.2)

    Psi_ij = exp( - sum_l theta_l * |x^i_l - x^j_l|^p ),

with the correlation lengths ``theta`` (and exponent ``p``, fixed at 2 as in
the thesis) estimated by maximum likelihood. Concentrating the likelihood
over ``mu`` and ``sigma^2`` (thesis §3.1.2) gives the closed forms

    mu_hat    = (1^T Psi^-1 z) / (1^T Psi^-1 1),
    sigma2_hat = (z - 1 mu_hat)^T Psi^-1 (z - 1 mu_hat) / n,

and the remaining ``theta`` maximize the concentrated log-likelihood
(thesis eq. 3.6)  ln L = -(n/2) ln(sigma2_hat) - (1/2) ln|Psi|.

Prediction is the ordinary-Kriging BLUP with its variance (thesis §3.1.3,
§3.2):

    y_hat(x) = mu_hat + psi(x)^T Psi^-1 (z - 1 mu_hat),
    s^2(x)   = sigma2_hat * [ 1 - psi^T Psi^-1 psi
                              + (1 - 1^T Psi^-1 psi)^2 / (1^T Psi^-1 1) ].

The uncertainty hook :meth:`power_function` returns the Kriging standard
deviation ``s(x)``; the local-residual hook :meth:`loo_residuals` returns
the Rippa-style leave-one-out residuals of the Kriging dual coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .base import Surrogate


@dataclass
class KrigingSurrogate(Surrogate):
    """Ordinary Kriging with Gaussian correlation and MLE hyperparameters.

    A drop-in replacement for :class:`RBFSurrogate`: it fits on the
    log-then-standardized target and inverts that transform in
    :meth:`predict`. ``theta`` (one correlation length per dimension) is
    estimated by multi-start maximum likelihood; ``p`` is fixed at 2 (the
    thesis simplification ``p_hat = 2``). The constructor keyword arguments
    (``nugget``, ``log_transform``, ``n_restarts``, ``random_state``) match
    the previous surrogate so existing callers are unaffected.
    """

    #: correlation exponent p_l; the thesis fixes p = 2 and optimizes theta only
    p: float = 2.0
    #: search box for the correlation lengths theta (thesis p. 22: 1e-3..1e2)
    theta_bounds: tuple[float, float] = (1e-3, 1e2)
    #: Tikhonov jitter added to the diagonal of Psi for conditioning
    nugget: float = 1e-10
    log_transform: bool = True
    #: number of multi-start restarts for the theta maximum-likelihood search
    n_restarts: int = 15
    #: seed for the (deterministic) multi-start restarts
    random_state: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KrigingSurrogate":
        """Fit the Kriging model on unit-cube inputs and scalar targets."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have matching first dimension")
        if self.log_transform and np.any(y <= 0.0):
            raise ValueError("log_transform=True requires positive y")

        # log-transform then standardize, exactly as the RBF surrogate does
        transformed = np.log(y) if self.log_transform else y.copy()
        self._mu_t = float(np.mean(transformed))
        sigma = float(np.std(transformed))
        self._sigma_t = sigma if sigma > 1e-14 else 1.0
        z = (transformed - self._mu_t) / self._sigma_t

        self.X_ = X
        self.y_ = y
        n, d = X.shape
        self._ones = np.ones(n)
        # |x^i_l - x^j_l|^p for every pair and dimension, precomputed once
        self._absdiff_p = np.abs(X[:, None, :] - X[None, :, :]) ** self.p

        # --- maximum-likelihood estimate of the correlation lengths ---
        self.theta_ = self._fit_theta(z, n, d)

        # --- final GLS estimates of mu, sigma^2 and the dual coefficients ---
        psi = self._corr_train(self.theta_) + self.nugget * np.eye(n)
        factor = cho_factor(psi, lower=True)
        self._Psi_inv = cho_solve(factor, np.eye(n))
        self._Pinv1 = self._Psi_inv @ self._ones
        self._one_Pinv_one = float(self._ones @ self._Pinv1)
        self._mu_hat = float((self._ones @ (self._Psi_inv @ z)) / self._one_Pinv_one)
        residual = z - self._ones * self._mu_hat
        self._sigma2_hat = float(residual @ (self._Psi_inv @ residual) / n)
        self._dual = self._Psi_inv @ residual           # Psi^-1 (z - 1 mu_hat)
        self._inv_diag = np.diag(self._Psi_inv)
        self._fitted = True
        return self

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """Predict the QoI at new unit-cube points (original scale)."""
        z_pred = self.latent(X_new)
        transformed = self._mu_t + self._sigma_t * z_pred
        return np.exp(transformed) if self.log_transform else transformed

    def latent(self, X_new: np.ndarray) -> np.ndarray:
        """Ordinary-Kriging mean in the standardized transformed-target space."""
        self._check_fitted()
        X_new = np.atleast_2d(np.asarray(X_new, dtype=float))
        psi = self._corr(X_new, self.X_, self.theta_)
        return self._mu_hat + psi @ self._dual

    def standardize_target(self, y: np.ndarray) -> np.ndarray:
        """Map raw targets to the fitted standardised target space."""
        self._check_fitted()
        y = np.asarray(y, dtype=float)
        if self.log_transform and np.any(y <= 0.0):
            raise ValueError("log_transform=True requires positive y")
        transformed = np.log(y) if self.log_transform else y
        return (transformed - self._mu_t) / self._sigma_t

    def power_function(self, X_new: np.ndarray) -> np.ndarray:
        """Uncertainty hook: the ordinary-Kriging standard deviation s(x).

        Implements the variance of thesis §3.2 and shrinks to zero at the
        design points, so it plays the same role as the RBF power function.
        """
        self._check_fitted()
        X_new = np.atleast_2d(np.asarray(X_new, dtype=float))
        psi = self._corr(X_new, self.X_, self.theta_)          # (m, n)
        Pinv_psi = self._Psi_inv @ psi.T                       # (n, m)
        quad = np.einsum("mn,nm->m", psi, Pinv_psi)            # psi^T Psi^-1 psi
        one_Pinv_psi = psi @ self._Pinv1                       # 1^T Psi^-1 psi
        correction = (1.0 - one_Pinv_psi) ** 2 / self._one_Pinv_one
        variance = self._sigma2_hat * np.maximum(1.0 - quad + correction, 0.0)
        return np.sqrt(variance)

    def loo_residuals(self) -> np.ndarray:
        """Local-residual hook: Rippa-style LOO residuals of the dual weights.

        With ``b = Psi^-1 (z - 1 mu_hat)`` the leave-one-out residual at point
        ``i`` is ``b_i / (Psi^-1)_ii`` -- the same closed form as the RBF
        surrogate, in the standardized target space.
        """
        self._check_fitted()
        inverse_diag = np.where(np.abs(self._inv_diag) > 1e-300, self._inv_diag, 1.0)
        return self._dual / inverse_diag

    # ------------------------------------------------------------------
    # correlation kernel and hyperparameter estimation
    # ------------------------------------------------------------------

    def _corr_train(self, theta: np.ndarray) -> np.ndarray:
        """Training correlation matrix Psi for given theta (no nugget)."""
        return np.exp(-np.einsum("l,ijl->ij", theta, self._absdiff_p))

    def _corr(self, A: np.ndarray, B: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Cross-correlation matrix between rows of A and rows of B."""
        diff_p = np.abs(A[:, None, :] - B[None, :, :]) ** self.p
        return np.exp(-np.einsum("l,ijl->ij", theta, diff_p))

    def _neg_log_likelihood(self, log_theta: np.ndarray, z: np.ndarray, n: int) -> float:
        """Negative concentrated log-likelihood (thesis eq. 3.6) at theta."""
        theta = 10.0 ** np.asarray(log_theta, dtype=float)
        psi = self._corr_train(theta) + self.nugget * np.eye(n)
        try:
            factor = cho_factor(psi, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        ones = self._ones
        Pinv_ones = cho_solve(factor, ones)
        Pinv_z = cho_solve(factor, z)
        denom = ones @ Pinv_ones
        if denom <= 0.0:
            return 1e12
        mu = (ones @ Pinv_z) / denom
        residual = z - ones * mu
        sigma2 = (residual @ cho_solve(factor, residual)) / n
        if not np.isfinite(sigma2) or sigma2 <= 1e-300:
            return 1e12
        log_det = 2.0 * float(np.sum(np.log(np.abs(np.diag(factor[0])))))
        return 0.5 * (n * np.log(sigma2) + log_det)

    def _fit_theta(self, z: np.ndarray, n: int, d: int) -> np.ndarray:
        """Multi-start MLE of the correlation lengths theta."""
        lower, upper = self.theta_bounds
        log_lb, log_ub = np.log10(lower), np.log10(upper)
        bounds = [(log_lb, log_ub)] * d
        rng = np.random.default_rng(self.random_state)

        starts: list[np.ndarray] = []
        if n >= 2:
            triu = np.triu_indices(n, k=1)
            median = np.array(
                [np.median(self._absdiff_p[:, :, l][triu] ** (1.0 / self.p))
                 for l in range(d)]
            )
            median = np.where(median > 1e-6, median, 0.1)
            theta0 = np.clip(1.0 / (median ** self.p), lower, upper)
            starts.append(np.log10(theta0))
        while len(starts) < max(1, self.n_restarts):
            starts.append(rng.uniform(log_lb, log_ub, size=d))

        best_x = starts[0]
        best_val = np.inf
        for start in starts:
            result = minimize(
                self._neg_log_likelihood, start, args=(z, n),
                method="L-BFGS-B", bounds=bounds,
            )
            if result.fun < best_val:
                best_val = result.fun
                best_x = result.x
        return 10.0 ** np.asarray(best_x, dtype=float)

    def _check_fitted(self) -> None:
        if not getattr(self, "_fitted", False):
            raise RuntimeError("surrogate is not fitted")
