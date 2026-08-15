"""Single typed source of truth for run-level experiment parameters.

:class:`RunSpec` is a frozen dataclass holding the *global* knobs that are
shared across every problem in a run (seeds, kernel, nugget, candidate
pool size, test-set protocol, ...). Per-problem physical defaults
(tolerance, budget grid, log-transform) live on the :class:`Problem`
subclasses instead, because they are domain knowledge about each problem
rather than run-level settings.

``RunSpec()`` is the frozen production protocol used for every number in
the paper. The command line never overrides a scientific field; it only
selects which slice of the protocol (problem, QoI, strategy, seeds) is
executed.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunSpec:
    """Run-level knobs shared by every problem in a single experiment run.

    All fields are typed with real defaults; nothing here is read from a
    module-level dict. ``RunSpec()`` is the production profile: the
    30-seed main protocol.
    """

    seeds: tuple[int, ...] = tuple(range(30))
    kernel: str = "gaussian"
    nugget: float = 1e-10
    min_distance: float = 0.01
    candidate_pool_size: int = 4000
    grid_test_per_dim_2d: int = 9
    grid_test_per_dim_4d: int = 4
    random_test_size: int = 2000
    random_test_seed: int = 0

    def test_per_dim(self, dim: int) -> int:
        """Grid test points per dimension for a problem of this dimension."""
        return self.grid_test_per_dim_4d if dim >= 4 else self.grid_test_per_dim_2d
