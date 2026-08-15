"""Experiment pipeline: the typed run spec, the equal-budget driver, the
production protocol, test-set construction and result aggregation.

  * :class:`RunSpec` - the frozen run-level protocol constants.
  * :func:`production_problems` - the problem suite, reading per-problem
    budgets/tolerances from the :class:`~surrogatelab.problems.base.Problem`
    objects.
  * :func:`run_comparison`, :func:`make_test_set`, :func:`summarise`,
    :func:`samples_to_tolerance` - the equal-budget building blocks.
"""
from __future__ import annotations

from .spec import RunSpec
from .experiment import (
    ExperimentConfig,
    make_random_test_set,
    make_test_set,
    rescore_designs,
    run_comparison,
    samples_to_tolerance,
    summarise,
    TOLERANCE_LADDER,
)
from .protocol import (
    PRODUCTION_SAMPLERS,
    ProblemRun,
    production_problems,
    resolve_budgets,
    slugify,
)

__all__ = [
    "RunSpec",
    "ExperimentConfig",
    "make_test_set",
    "make_random_test_set",
    "rescore_designs",
    "run_comparison",
    "samples_to_tolerance",
    "summarise",
    "TOLERANCE_LADDER",
    "PRODUCTION_SAMPLERS",
    "ProblemRun",
    "production_problems",
    "resolve_budgets",
    "slugify",
]
