"""Parametric forward PDE / ODE models with scalar QoIs.

Provided models:
  * :class:`ReactionDiffusionProblem` (1D + time, 2 species, 2D/4D),
  * :class:`HeatAMICon_FD`, :class:`AdvDiffAMICon_FD` (1D steady FD,
    boundary-layer reference).
"""
from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, trapezoid

from .. import fem
from .base import Problem

#: Bump this when a forward-model computation changes so a persisted cache
#: built by older code can never serve wrong QoIs (load_cache rejects a
#: mismatched fingerprint and recomputes from scratch).
CACHE_VERSION = 2


class ReactionDiffusionProblem(Problem):
    """Two-species reaction-diffusion PDE on x in [-2, 2], t in [0, 25].

    Method of lines (P1 FEM in space, ``solve_ivp`` LSODA in time):
        dy1/dt = D1 * d2y1/dx2 + p1*y1 + p2*y1^2 + p3*y1*y2
        dy2/dt = D2 * d2y2/dx2 + p4*y2 + p5*y2^2 + p6*y1*y2
    Initial condition: y_i(x, 0) = Y0i * exp(-a_init * x^2), i = 1, 2.
    Boundary condition: zero-flux Neumann at x = +-2.

    Fixed problem instance: p_base, p_minus, p_plus, t_e=25, Y0=(2,4),
    a=5, D=(0, 0.2). Six reaction parameters p1..p6 live in per-component
    bands [p_minus, p_plus]; only an `active` subset is parameterised:
    default 2D uses (p1, p3); the 4D variant via :meth:`with_4d_params`
    uses (p1, p3, p4, p6) -- the four parameters whose bands are
    non-degenerate (D1, D2 stay fixed).

    The two exposed scalar QoIs:
        J  = integral over t of (y1^2 + y2^2) for the spatially-homogeneous
             reaction ODE (D1 = D2 = 0),
        J2 = integral over t of (y1(0,t)^2 + y2(0,t)^2) at the spatial
             midpoint x = 0 of the PDE solution.
    (The final-time spatial integral int_x (y1(x,te)^2 + y2(x,te)^2) is
    computed internally as J1 but not exposed as a QoI.)
    """

    name = "reaction_diffusion_v9"
    qoi_names = ["J", "J2"]
    # A-priori tolerance ladder: tau = 0.10 for Heat, AdvDiff, RD-2D and RD-4D
    # (Branin alone uses the tighter 0.05). RD-2D and RD-4D inherit this.
    default_tolerance = 0.10

    t0, te = 0.0, 25.0
    x0, xe = -2.0, 2.0
    Y01, Y02 = 2.0, 4.0
    a_init = 5.0
    D1, D2 = 0.0, 0.2
    p_base = np.array([-1.0, 0.0, 0.2, 3.0, 0.0, -0.5])
    p_minus = np.array([-1.4, 0.0, 0.15, 2.0, 0.0, -0.7])
    p_plus = np.array([-0.6, 0.0, 0.25, 4.0, 0.0, -0.3])

    def __init__(
        self,
        pde_nx: int = 21,
        active: tuple[int, ...] | None = None,
        param_indices: tuple[int, ...] = (0, 2),
        mass: str = "consistent",
    ) -> None:
        if mass not in {"consistent", "lumped"}:
            raise ValueError("mass must be 'consistent' or 'lumped'")
        self.pde_nx = int(pde_nx)
        if self.pde_nx < 2:
            raise ValueError("pde_nx must be at least 2")
        self.param_indices = tuple(active if active is not None else param_indices)
        self.active = self.param_indices
        all_names = ["p1", "p2", "p3", "p4", "p5", "p6"]
        if any(index < 0 or index >= len(all_names) for index in self.param_indices):
            raise ValueError("parameter index out of range")

        self.mass = mass
        # display parameters sequentially as p_1, p_2, ... (manuscript notation)
        self.param_names = [f"p_{local + 1}" for local in range(len(self.param_indices))]
        self.bounds = np.array(
            [[self.p_minus[index], self.p_plus[index]] for index in self.param_indices],
            dtype=float,
        )
        self._eval_cache: dict[tuple[float, ...], dict[str, float]] = {}
        self.n_solver_calls = 0
        self._fast_x = np.linspace(self.x0, self.xe, self.pde_nx)
        self._fast_dx = self._fast_x[1] - self._fast_x[0]
        self._fast_laplacian = fem.laplacian_neumann(
            self.pde_nx,
            self._fast_dx,
            mass=self.mass,
        )
        self._fast_midpoint_index = int(np.argmin(np.abs(self._fast_x)))

    @classmethod
    def with_4d_params(
        cls,
        pde_nx: int = 21,
        mass: str = "consistent",
    ) -> "ReactionDiffusionProblem":
        """Create the p1, p3, p4, p6 parameterization."""
        return cls(pde_nx=pde_nx, param_indices=(0, 2, 3, 5), mass=mass)

    def parameter_bounds(self) -> np.ndarray:
        """Bounds for the selected active parameters."""
        return self.bounds.copy()

    @property
    def default_budgets(self) -> tuple[int, ...]:
        """Budget grid; the 4D variant needs a denser, larger grid than 2D."""
        if self.dim == 4:
            return tuple(range(10, 151, 10))
        return tuple(range(5, 61, 5))

    @property
    def L(self) -> float:
        """Spatial-domain length."""
        return self.xe - self.x0

    def full_params(self, mu_active: np.ndarray) -> np.ndarray:
        """Insert active parameters into the full six-parameter vector."""
        parameters = self.p_base.copy()
        active_values = np.asarray(mu_active, dtype=float).ravel()
        if active_values.shape != (len(self.param_indices),):
            raise ValueError("mu has wrong dimension")
        for local_index, parameter_index in enumerate(self.param_indices):
            parameters[parameter_index] = active_values[local_index]
        return parameters

    @staticmethod
    def reaction(
        y1: np.ndarray | float,
        y2: np.ndarray | float,
        parameters: np.ndarray,
    ) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Reaction terms of the resource-consumer system."""
        p1, p2, p3, p4, p5, p6 = parameters
        f1 = p1 * y1 + p2 * y1 * y1 + p3 * y1 * y2
        f2 = p4 * y2 + p5 * y2 * y2 + p6 * y1 * y2
        return f1, f2

    def solve_ode(
        self,
        parameters: np.ndarray | None = None,
        n_t: int = 1201,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve the spatially homogeneous ODE system."""
        parameters = self.p_base if parameters is None else parameters
        time_points = np.linspace(self.t0, self.te, n_t)
        solution = solve_ivp(
            lambda _time, state: self.reaction(state[0], state[1], parameters),
            (self.t0, self.te),
            [self.Y01, self.Y02],
            t_eval=time_points,
            method="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )
        if not solution.success:
            raise RuntimeError(f"ODE solve failed: {solution.message}")
        return solution.t, solution.y

    def ode_functional_J(self, parameters: np.ndarray | None = None) -> float:
        """Time integral of y1^2 + y2^2 for the ODE model."""
        parameters = self.p_base if parameters is None else parameters

        def rhs(_time: float, state: np.ndarray) -> list[float]:
            f1, f2 = self.reaction(state[0], state[1], parameters)
            return [f1, f2, state[0] * state[0] + state[1] * state[1]]

        solution = solve_ivp(
            rhs,
            (self.t0, self.te),
            [self.Y01, self.Y02, 0.0],
            method="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )
        if not solution.success:
            raise RuntimeError(f"ODE-J solve failed: {solution.message}")
        return float(solution.y[2, -1])

    def jacobian(
        self,
        y1: float,
        y2: float,
        parameters: np.ndarray | None = None,
    ) -> np.ndarray:
        """Jacobian of the reaction vector field at one state."""
        parameters = self.p_base if parameters is None else parameters
        p1, p2, p3, p4, p5, p6 = parameters
        return np.array(
            [
                [p1 + 2.0 * p2 * y1 + p3 * y2, p3 * y1],
                [p6 * y2, p4 + 2.0 * p5 * y2 + p6 * y1],
            ],
            dtype=float,
        )

    def equilibria(self, parameters: np.ndarray | None = None) -> list[tuple[float, float]]:
        """Origin and coexistence equilibria of the reaction system."""
        parameters = self.p_base if parameters is None else parameters
        p1, _p2, p3, p4, _p5, p6 = parameters
        equilibria = [(0.0, 0.0)]
        if p3 != 0.0 and p6 != 0.0:
            equilibria.append((-p4 / p6, -p1 / p3))
        return equilibria

    def equilibrium_analysis(self, parameters: np.ndarray | None = None) -> list[dict]:
        """Classify equilibria by reaction-Jacobian eigenvalues."""
        parameters = self.p_base if parameters is None else parameters
        rows = []
        for y1, y2 in self.equilibria(parameters):
            jacobian = self.jacobian(y1, y2, parameters)
            eigenvalues = np.linalg.eigvals(jacobian)
            rows.append(
                {
                    "y1": y1,
                    "y2": y2,
                    "jacobian": jacobian,
                    "lambda1": eigenvalues[0],
                    "lambda2": eigenvalues[1],
                    "type": _classify_eigenvalues(eigenvalues),
                }
            )
        return rows

    def stationary_analysis(self, parameters: np.ndarray | None = None) -> dict:
        """Spatial first-order analysis of t-independent solutions."""
        parameters = self.p_base if parameters is None else parameters
        omega_squared = parameters[3] / self.D2
        omega = math.sqrt(abs(omega_squared))
        return {
            "constant_solutions": self.equilibria(parameters),
            "spatial_omega": omega,
            "spatial_eigenvalues": (complex(0.0, omega), complex(0.0, -omega)),
            "spatial_point_type": "centre" if omega_squared > 0.0 else "saddle",
            "neumann_mode_frequencies": [
                mode * math.pi / self.L for mode in range(1, 7)
            ],
        }

    def solve_pde(
        self,
        parameters: np.ndarray | None = None,
        n_x: int = 161,
        n_t: int = 301,
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve the full method-of-lines PDE system."""
        parameters = self.p_base if parameters is None else parameters
        x = np.linspace(self.x0, self.xe, n_x)
        dx = x[1] - x[0]
        laplacian = fem.laplacian_neumann(n_x, dx, mass=self.mass)
        time_points = np.linspace(self.t0, self.te, n_t)
        initial_profile = np.exp(-self.a_init * x * x)
        initial_state = np.r_[self.Y01 * initial_profile, self.Y02 * initial_profile]

        def rhs(_time: float, state: np.ndarray) -> np.ndarray:
            y1 = state[:n_x]
            y2 = state[n_x:]
            f1, f2 = self.reaction(y1, y2, parameters)
            dy1 = self.D1 * (laplacian @ y1) + f1
            dy2 = self.D2 * (laplacian @ y2) + f2
            return np.r_[dy1, dy2]

        solution = solve_ivp(
            rhs,
            (self.t0, self.te),
            initial_state,
            t_eval=time_points,
            method="LSODA",
            rtol=rtol,
            atol=atol,
        )
        if not solution.success:
            raise RuntimeError(f"PDE solve failed: {solution.message}")
        return x, solution.t, solution.y.reshape(2, n_x, -1)

    def pde_functionals_from_solution(
        self,
        x: np.ndarray,
        t: np.ndarray,
        solution: np.ndarray,
    ) -> tuple[float, float]:
        """Final-time space integral J1 and midpoint time integral J2."""
        y1 = solution[0]
        y2 = solution[1]
        final_energy = y1[:, -1] ** 2 + y2[:, -1] ** 2
        midpoint_y1 = np.array([np.interp(0.0, x, y1[:, step]) for step in range(len(t))])
        midpoint_y2 = np.array([np.interp(0.0, x, y2[:, step]) for step in range(len(t))])
        J1 = float(trapezoid(final_energy, x))
        J2 = float(trapezoid(midpoint_y1 * midpoint_y1 + midpoint_y2 * midpoint_y2, t))
        return J1, J2

    def evaluate(self, mu: np.ndarray) -> dict[str, float]:
        """Evaluate J (functional 4, ODE) and J2 (functional 6, PDE midpoint)."""
        key = tuple(np.round(np.asarray(mu, dtype=float).ravel(), 10))
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached

        parameters = self.full_params(np.asarray(mu, dtype=float))
        J = self.ode_functional_J(parameters)
        _J1, J2 = self._pde_functionals_fast(parameters)
        result = {"J": J, "J2": J2}
        self._eval_cache[key] = result
        self.n_solver_calls += 1
        return result

    def save_cache(self, path: str | Path) -> None:
        """Persist compatible forward-model evaluations."""
        payload = {"meta": self._cache_metadata(), "values": self._eval_cache}
        with Path(path).open("wb") as handle:
            pickle.dump(payload, handle)

    def load_cache(self, path: str | Path) -> int:
        """Load compatible cached forward-model evaluations."""
        path = Path(path)
        if not path.exists():
            return 0
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or payload.get("meta") != self._cache_metadata():
            self._eval_cache = {}
            return 0
        self._eval_cache = payload.get("values", {})
        return len(self._eval_cache)

    def _pde_functionals_fast(self, parameters: np.ndarray) -> tuple[float, float]:
        n_x = self.pde_nx
        x = self._fast_x
        laplacian = self._fast_laplacian
        midpoint_index = self._fast_midpoint_index
        initial_profile = np.exp(-self.a_init * x * x)
        initial_state = np.r_[self.Y01 * initial_profile, self.Y02 * initial_profile, 0.0]

        def rhs(_time: float, state: np.ndarray) -> np.ndarray:
            y1 = state[:n_x]
            y2 = state[n_x:2 * n_x]
            f1, f2 = self.reaction(y1, y2, parameters)
            dy1 = self.D1 * (laplacian @ y1) + f1
            dy2 = self.D2 * (laplacian @ y2) + f2
            dJ2 = y1[midpoint_index] ** 2 + y2[midpoint_index] ** 2
            return np.r_[dy1, dy2, dJ2]

        solution = solve_ivp(
            rhs,
            (self.t0, self.te),
            initial_state,
            method="LSODA",
            rtol=1e-5,
            atol=1e-7,
        )
        if not solution.success:
            raise RuntimeError(f"fast PDE solve failed: {solution.message}")
        final_state = solution.y[:, -1]
        final_energy = final_state[:n_x] ** 2 + final_state[n_x:2 * n_x] ** 2
        J1 = float(trapezoid(final_energy, x))
        return J1, float(final_state[-1])

    def _cache_metadata(self) -> dict:
        return {
            "cache_version": CACHE_VERSION,
            "problem": self.name,
            "pde_nx": self.pde_nx,
            "param_indices": self.param_indices,
            "mass": self.mass,
        }


class HeatAMICon_FD(Problem):
    """Steady 1D heat with piecewise-constant kappa - boundary-layer reference.

    PDE: -(kappa(x; mu) u'(x))' = 1, u(0) = u(1) = 0,
         kappa = mu_1 for x < 0.5, kappa = mu_2 for x >= 0.5.
    QoI: q(mu) = integral_0^1 u(x; mu) dx.

    Discretization: uniform-grid central FD. kappa is evaluated
    pointwise at the cell half-points x_{i+1/2}. For odd `n_grid`
    (default 51) no half-point lands exactly on the discontinuity at
    x=0.5, so pointwise evaluation gives the same kappa as the textbook
    harmonic-average rule. Reproduces the reference solution exactly.

    Reference: O. Shchepanchuk, "Adaptive Sample Selection for Gaussian
    RBF Surrogates of Parametric PDEs" (2026 manuscript).
    """

    name = "heat_amicon_fd"
    param_names = ["p_1", "p_2"]
    bounds = np.array([[0.1, 10.0], [0.1, 10.0]])
    qoi_names = ["q"]
    # default_tolerance is the GRID-STRESS tolerance: on the full-factorial grid
    # the metric plateaus above 0.10 at the conductivity discontinuity (a
    # structural floor). The PRIMARY (random-test) tolerance for this
    # boundary-layer problem is pinned to 0.10 in pipeline.protocol
    # (BOUNDARY_LAYER_RANDOM_TOLERANCE).
    default_tolerance = 0.20
    # Needs a longer budget grid than the analytic problems to converge.
    default_budgets = tuple(range(5, 121, 5))

    def __init__(self, n_grid: int = 51) -> None:
        self.n_grid = int(n_grid)
        if self.n_grid < 3:
            raise ValueError("n_grid must be at least 3")
        self.x = np.linspace(0.0, 1.0, self.n_grid)
        self.h = self.x[1] - self.x[0]
        self.x_half = 0.5 * (self.x[:-1] + self.x[1:])
        self._eval_cache: dict[tuple[float, ...], dict[str, float]] = {}
        self.n_solver_calls = 0

    def _kappa(self, x_eval: np.ndarray, mu: np.ndarray) -> np.ndarray:
        return np.where(x_eval < 0.5, mu[0], mu[1])

    def solve(self, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy.linalg import solve_banded

        mu = np.asarray(mu, dtype=float).ravel()
        if mu.shape != (2,):
            raise ValueError("mu has wrong dimension")
        n = self.n_grid
        h = self.h
        kh = self._kappa(self.x_half, mu)

        n_int = n - 2
        diag = np.empty(n_int)
        lower = np.zeros(n_int)
        upper = np.zeros(n_int)
        rhs = np.full(n_int, -h * h)

        for j in range(n_int):
            i = j + 1
            k_left = kh[i - 1]
            k_right = kh[i]
            diag[j] = -(k_left + k_right)
            if j > 0:
                lower[j] = k_left
            if j < n_int - 1:
                upper[j] = k_right

        ab = np.zeros((3, n_int))
        ab[0, 1:] = upper[:-1]
        ab[1, :] = diag
        ab[2, :-1] = lower[1:]
        u_int = solve_banded((1, 1), ab, rhs)

        u = np.zeros(n)
        u[1:-1] = u_int
        return self.x.copy(), u

    def evaluate(self, mu: np.ndarray) -> dict[str, float]:
        key = tuple(np.round(np.asarray(mu, dtype=float).ravel(), 10))
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached
        _x, u = self.solve(mu)
        q = float(np.trapezoid(u, self.x))
        result = {"q": q}
        self._eval_cache[key] = result
        self.n_solver_calls += 1
        return result


class AdvDiffAMICon_FD(Problem):
    """Steady 1D advection-diffusion - boundary-layer reference.

    PDE: -nu u''(x) + a u'(x) = 1, u(0) = u(1) = 0.
    QoI: q(mu) = integral_0^1 u(x; mu) dx, mu = (nu, a).

    Discretization: uniform-grid central FD for diffusion, upwind FD
    (backward difference, a >= 0) for advection. Stable at high Peclet.

    Reference: O. Shchepanchuk, 2026 manuscript.
    """

    name = "adv_diff_amicon_fd"
    param_names = ["p_1", "p_2"]
    bounds = np.array([[0.01, 1.0], [0.0, 5.0]])
    qoi_names = ["q"]
    # default_tolerance is the GRID-STRESS tolerance: on the full-factorial grid
    # the metric plateaus above 0.10 in the boundary layer (a structural floor).
    # The PRIMARY (random-test) tolerance for this boundary-layer problem is
    # pinned to 0.10 in pipeline.protocol (BOUNDARY_LAYER_RANDOM_TOLERANCE).
    default_tolerance = 0.20
    # Needs a longer budget grid than the analytic problems to converge.
    default_budgets = tuple(range(5, 121, 5))

    def __init__(self, n_grid: int = 51) -> None:
        self.n_grid = int(n_grid)
        if self.n_grid < 3:
            raise ValueError("n_grid must be at least 3")
        self.x = np.linspace(0.0, 1.0, self.n_grid)
        self.h = self.x[1] - self.x[0]
        self._eval_cache: dict[tuple[float, ...], dict[str, float]] = {}
        self.n_solver_calls = 0

    def solve(self, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy.linalg import solve_banded

        mu = np.asarray(mu, dtype=float).ravel()
        if mu.shape != (2,):
            raise ValueError("mu has wrong dimension")
        nu, a = float(mu[0]), float(mu[1])
        n = self.n_grid
        h = self.h
        n_int = n - 2

        lower_val = -nu - a * h
        diag_val = 2.0 * nu + a * h
        upper_val = -nu
        rhs_val = h * h

        diag = np.full(n_int, diag_val)
        lower = np.full(n_int, lower_val)
        upper = np.full(n_int, upper_val)
        rhs = np.full(n_int, rhs_val)

        ab = np.zeros((3, n_int))
        ab[0, 1:] = upper[:-1]
        ab[1, :] = diag
        ab[2, :-1] = lower[1:]
        u_int = solve_banded((1, 1), ab, rhs)

        u = np.zeros(n)
        u[1:-1] = u_int
        return self.x.copy(), u

    def evaluate(self, mu: np.ndarray) -> dict[str, float]:
        key = tuple(np.round(np.asarray(mu, dtype=float).ravel(), 10))
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached
        _x, u = self.solve(mu)
        q = float(np.trapezoid(u, self.x))
        result = {"q": q}
        self._eval_cache[key] = result
        self.n_solver_calls += 1
        return result


def _classify_eigenvalues(eigenvalues: np.ndarray) -> str:
    real_parts = eigenvalues.real
    imaginary_parts = eigenvalues.imag
    if np.any(np.abs(imaginary_parts) > 1e-9):
        if np.allclose(real_parts, 0.0, atol=1e-9):
            return "centre"
        return "stable focus" if np.all(real_parts < 0.0) else "unstable focus"
    if np.all(real_parts < 0.0):
        return "stable node"
    if np.all(real_parts > 0.0):
        return "unstable node"
    return "saddle"
