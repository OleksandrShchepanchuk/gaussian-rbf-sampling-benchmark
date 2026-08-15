"""The production problem suite for the comparative study.

Defines which problems the main protocol runs, their display labels and
output slugs, and the budget grid each problem is run on. Budgets and
tolerances are *read* from the :class:`Problem` objects here; they are
never redefined.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..problems import (
    AdvDiffAMICon_FD,
    BraninProblem,
    HeatAMICon_FD,
    Problem,
    ReactionDiffusionProblem,
)
from .spec import RunSpec

#: The eight production samplers, in display order.
PRODUCTION_SAMPLERS: tuple[str, ...] = (
    "Random",
    "LHS",
    "Halton",
    "P-greedy",
    "f-greedy",
    "β-greedy(β=0.5)",
    "MEPE",
    "EIGF",
)

#: The two boundary-layer problems. On the full-factorial GRID test their NRMSE
#: plateaus above tau at the conductivity jump / boundary layer (a structural
#: floor), so the grid is kept ONLY for them as a secondary "grid_stress" corner
#: diagnostic. Every problem's PRIMARY metric is the uniform-random test set.
BOUNDARY_LAYER_LABELS: frozenset[str] = frozenset({"Heat", "Graetz"})

#: Pinned PRIMARY (random-test) tolerance for the boundary-layer pair. Their
#: ``Problem.default_tolerance`` (0.20) is the GRID-STRESS tolerance only; on the
#: random test these problems reach 0.10, so the random headline uses 0.10. All
#: other problems use their own ``default_tolerance`` as the random tolerance
#: (Branin 0.05, RD-2D/RD-4D 0.10).
BOUNDARY_LAYER_RANDOM_TOLERANCE: float = 0.10


@dataclass(frozen=True)
class ProblemRun:
    """A problem ready to run: its label/slug plus resolved run parameters.

    ``tolerance`` is the PRIMARY (random-test) tolerance used for the headline
    ``n*(tau)``. ``grid_tolerance`` is the grid-test tolerance (= the problem's
    ``default_tolerance``), used only for the ``grid_stress`` diagnostic.
    ``grid_stress`` is True only for the two boundary-layer problems, the only
    ones that get a grid corner stress-test.
    """

    label: str
    slug: str
    problem: Problem
    qois: tuple[str, ...]
    budgets: tuple[int, ...]
    tolerance: float
    log_transform: bool
    grid_tolerance: float
    grid_stress: bool


def slugify(label: str) -> str:
    """Output-file slug for a display label (``RD-2D`` -> ``rd_2d``)."""
    return label.lower().replace("-", "_")


def resolve_budgets(problem: Problem, spec: RunSpec) -> tuple[int, ...]:
    """Return the budget grid for one problem (its own ``default_budgets``)."""
    return tuple(problem.default_budgets)


def production_problems(spec: RunSpec | None = None) -> list[ProblemRun]:
    """Build the production suite, resolving budgets/tolerance per problem."""
    spec = spec or RunSpec()
    pde_nx = 81
    factories: list[tuple[str, Problem]] = [
        ("Branin", BraninProblem()),
        ("Heat", HeatAMICon_FD(n_grid=51)),
        ("Graetz", AdvDiffAMICon_FD(n_grid=51)),
        ("RD-2D", ReactionDiffusionProblem(pde_nx=pde_nx)),
        ("RD-4D", ReactionDiffusionProblem.with_4d_params(pde_nx=pde_nx)),
    ]
    suite: list[ProblemRun] = []
    for label, problem in factories:
        is_boundary_layer = label in BOUNDARY_LAYER_LABELS
        grid_tol = problem.default_tolerance
        # PRIMARY (random) tolerance: pinned 0.10 for the boundary-layer pair
        # (whose default_tolerance is the grid-specific 0.20), else the
        # problem's own default.
        random_tol = (
            BOUNDARY_LAYER_RANDOM_TOLERANCE if is_boundary_layer
            else problem.default_tolerance
        )
        suite.append(
            ProblemRun(
                label=label,
                slug=slugify(label),
                problem=problem,
                qois=tuple(problem.qoi_names),
                budgets=resolve_budgets(problem, spec),
                tolerance=random_tol,
                log_transform=problem.log_transform,
                grid_tolerance=grid_tol,
                grid_stress=is_boundary_layer,
            )
        )
    return suite
