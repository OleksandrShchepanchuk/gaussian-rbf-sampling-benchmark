"""Equal-budget surrogate experiment driver."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..metrics import compute_metrics
from ..problems import Problem
from ..sampling import get_sampler
from ..surrogates import KrigingSurrogate, RBFSurrogate
from .spec import RunSpec


@dataclass
class ExperimentConfig:
    """Per-run resolved configuration for an equal-budget sampler comparison.

    This is the typed view a single ``run_comparison`` call needs. It is
    normally built from a :class:`RunSpec` (run-level knobs) plus the
    per-problem budget grid and log-transform via :meth:`from_spec`, so
    the only definition sites for parameters remain the :class:`RunSpec`
    and the :class:`Problem` classes.
    """

    n_grid: list[int] = field(default_factory=lambda: [10, 16, 25, 36, 49])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5])
    surrogate_kernel: str = "gaussian"
    nugget: float = 1e-10
    log_transform: bool = True
    test_per_dim: int = 11
    min_distance: float = 0.01
    candidate_pool_size: int = 4000
    # Surrogate backbone for BOTH scoring (point selection) and evaluation
    # (NRMSE): "rbf" (default, the primary track) or "kriging" (the DACE
    # generality check). Kriging is refit repeatedly, so the MLE restart
    # counts are kept modest for scoring and a little higher for evaluation.
    backbone: str = "rbf"
    scoring_kriging_restarts: int = 4
    eval_kriging_restarts: int = 8
    # Which held-out test set the NRMSE is measured on. ``"random"`` is the
    # primary accuracy metric for every problem (a large uniform-random sample
    # of the parameter cube); ``"grid"`` is the full-factorial corner test,
    # kept only as the boundary-layer ``grid_stress`` diagnostic. The random
    # test size/seed come from the RunSpec.
    test_set: str = "grid"
    random_test_size: int = 2000
    random_test_seed: int = 0

    @property
    def n_max(self) -> int:
        """Largest training budget."""
        return max(self.n_grid)

    @classmethod
    def from_spec(
        cls,
        spec: RunSpec,
        *,
        budgets: tuple[int, ...] | list[int],
        log_transform: bool,
        dim: int,
        backbone: str = "rbf",
        test_set: str = "grid",
    ) -> "ExperimentConfig":
        """Resolve a :class:`RunSpec` plus per-problem values into a config."""
        return cls(
            n_grid=list(budgets),
            seeds=list(spec.seeds),
            surrogate_kernel=spec.kernel,
            nugget=spec.nugget,
            log_transform=log_transform,
            test_per_dim=spec.test_per_dim(dim),
            min_distance=spec.min_distance,
            candidate_pool_size=spec.candidate_pool_size,
            backbone=backbone,
            test_set=test_set,
            random_test_size=spec.random_test_size,
            random_test_seed=spec.random_test_seed,
        )


def make_test_set(
    problem: Problem,
    qoi: str,
    per_dim: int,
    forward=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-factorial unit-cube test grid and QoI values."""
    axes = [np.linspace(0.0, 1.0, per_dim) for _ in range(problem.dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    X = np.column_stack([axis_values.ravel() for axis_values in mesh])
    evaluator = forward if forward is not None else problem.forward(qoi)
    return X, evaluator(X)


def make_random_test_set(
    problem: Problem,
    qoi: str,
    size: int,
    seed: int,
    forward=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform-random unit-cube test sample and QoI values.

    The primary accuracy test set. Built from ``numpy.random.default_rng(seed)``
    re-seeded per call, so a given (problem, size, seed) always yields the same
    points -- identical to the points on which the frozen replicate records
    were measured.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, (size, problem.dim))
    evaluator = forward if forward is not None else problem.forward(qoi)
    return X, evaluator(X)


def build_test_set(
    problem: Problem,
    qoi: str,
    cfg: "ExperimentConfig",
    forward=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the configured test set (``"random"`` primary or ``"grid"``)."""
    if cfg.test_set == "random":
        return make_random_test_set(
            problem, qoi, cfg.random_test_size, cfg.random_test_seed, forward,
        )
    return make_test_set(problem, qoi, cfg.test_per_dim, forward)


def run_comparison(
    problem: Problem,
    qois: list[str],
    sampler_names: list[str],
    cfg: ExperimentConfig | None = None,
    *,
    progress_cb=None,
) -> tuple[pd.DataFrame, dict]:
    """Compare samplers at equal forward-model budgets.

    ``progress_cb(sampler_name, seed, done, total)`` is called after each
    (sampler, seed) unit completes, so long Kriging runs can report live.
    """
    cfg = cfg or ExperimentConfig()
    rows: list[dict] = []
    designs: dict = {}
    done = 0
    total = len(qois) * len(sampler_names) * len(cfg.seeds)

    for qoi in qois:
        forward = problem.forward(qoi)
        X_test, y_test = build_test_set(problem, qoi, cfg, forward)

        for sampler_name in sampler_names:
            sampler = get_sampler(sampler_name)
            if sampler.is_adaptive:
                sampler.min_distance = cfg.min_distance
                sampler.scoring_log_transform = cfg.log_transform
                sampler.pool_size = cfg.candidate_pool_size
                sampler.scoring_surrogate = cfg.backbone
                sampler.scoring_kriging_restarts = cfg.scoring_kriging_restarts

            for seed in cfg.seeds:
                if sampler.is_adaptive:
                    # Vary the candidate pool per seed (not just the initial
                    # design) so the per-seed bands reflect true variability.
                    sampler.pool_seed = 1000 + seed
                    full_design = sampler.build(
                        cfg.n_max,
                        problem.dim,
                        seed,
                        forward=forward,
                    )
                    full_values = forward(full_design)
                    for n_points in cfg.n_grid:
                        design = full_design[:n_points]
                        values = full_values[:n_points]
                        record = _fit_and_score(design, values, X_test, y_test, cfg)
                        rows.append(
                            {
                                "qoi": qoi,
                                "sampler": sampler_name,
                                "seed": seed,
                                "n": n_points,
                                **record,
                            }
                        )
                        designs[(qoi, sampler_name, seed, n_points)] = design
                else:
                    for n_points in cfg.n_grid:
                        design = sampler.build(n_points, problem.dim, seed)
                        values = forward(design)
                        record = _fit_and_score(design, values, X_test, y_test, cfg)
                        rows.append(
                            {
                                "qoi": qoi,
                                "sampler": sampler_name,
                                "seed": seed,
                                "n": n_points,
                                **record,
                            }
                        )
                        designs[(qoi, sampler_name, seed, n_points)] = design

                done += 1
                if progress_cb is not None:
                    progress_cb(sampler_name, seed, done, total)

    return pd.DataFrame(rows), designs


def rescore_designs(
    problem: Problem,
    qois: list[str],
    designs: dict,
    cfg: ExperimentConfig,
) -> pd.DataFrame:
    """Re-evaluate already-built designs on ``cfg``'s test set (no rebuild).

    ``designs`` is the mapping ``(qoi, sampler, seed, n) -> design`` returned by
    :func:`run_comparison`. This refits the surrogate on each stored design and
    scores it on the configured test set, so the primary (random) and the
    ``grid_stress`` (grid) metrics are measured on the *identical* designs
    without paying the (expensive, greedy) design-building cost twice. Design
    forward values are cache hits (they were computed when the design was built).
    """
    rows: list[dict] = []
    for qoi in qois:
        forward = problem.forward(qoi)
        X_test, y_test = build_test_set(problem, qoi, cfg, forward)
        keys = sorted(
            (k for k in designs if k[0] == qoi),
            key=lambda k: (str(k[1]), int(k[2]), int(k[3])),
        )
        for (_qoi, sampler, seed, n) in keys:
            design = designs[(qoi, sampler, seed, n)]
            record = _fit_and_score(design, forward(design), X_test, y_test, cfg)
            rows.append(
                {"qoi": qoi, "sampler": sampler, "seed": seed, "n": n, **record}
            )
    return pd.DataFrame(rows)


#: a-priori tolerance ladder reported per problem (robustness of n*(tau))
TOLERANCE_LADDER = (0.05, 0.10, 0.15, 0.20)


def samples_to_tolerance(
    results: pd.DataFrame,
    tol: float,
    metric: str = "nrmse",
    *,
    min_reached: int = 15,
) -> pd.DataFrame:
    """Smallest budget reaching a metric tolerance for each sampler.

    ``n_star_median`` is reported only when at least ``min_reached`` of the
    replicates (an explicit integer count, default ``min_reached=15`` of the
    30 replicates; fixed 2026-07-12) actually reach the tolerance; otherwise
    the entry is censored (NaN). This is the single censoring rule for the
    whole pipeline: an integer ``n_reached >= min_reached`` test, so the
    boundary is unambiguous (a float ``min_reach_fraction * n_total`` rule
    could land a half-of-N case on either side depending on float rounding
    of ``n_total``). It guards against the misleading case where a single
    replicate happens to fall below tau while the rest never do -- the median
    of one replicate is not a robust ``n*(tau)``. The replicate counts
    (``n_reached`` / ``n_censored``) are always retained for transparency.
    """
    rows = []
    for (qoi, sampler), group in results.groupby(["qoi", "sampler"]):
        reached = []
        n_censored = 0
        for _seed, seed_group in group.groupby("seed"):
            ordered = seed_group.sort_values("n")
            accepted = ordered[ordered[metric] <= tol]
            if len(accepted):
                reached.append(int(accepted["n"].iloc[0]))
            else:
                n_censored += 1
        robust = len(reached) >= min_reached
        if robust:
            values = np.array(reached, dtype=float)
            rows.append(
                {
                    "qoi": qoi,
                    "sampler": sampler,
                    "tol": tol,
                    "n_star_median": float(np.median(values)),
                    "n_star_q25": float(np.percentile(values, 25)),
                    "n_star_q75": float(np.percentile(values, 75)),
                    "n_reached": len(reached),
                    "n_censored": n_censored,
                }
            )
        else:
            rows.append(
                {
                    "qoi": qoi,
                    "sampler": sampler,
                    "tol": tol,
                    "n_star_median": np.nan,
                    "n_star_q25": np.nan,
                    "n_star_q75": np.nan,
                    "n_reached": len(reached),
                    "n_censored": n_censored,
                }
            )
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame, metric: str = "nrmse") -> pd.DataFrame:
    """Median and interquartile range over seeds."""
    return (
        results.groupby(["qoi", "sampler", "n"])[metric]
        .agg(
            median="median",
            q25=lambda values: np.nanpercentile(values, 25),
            q75=lambda values: np.nanpercentile(values, 75),
        )
        .reset_index()
    )


def _fit_and_score(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cfg: ExperimentConfig,
) -> dict:
    try:
        if cfg.backbone == "kriging":
            surrogate = KrigingSurrogate(
                nugget=cfg.nugget,
                log_transform=cfg.log_transform,
                n_restarts=cfg.eval_kriging_restarts,
                random_state=0,
            ).fit(X, y)
            metrics = compute_metrics(y_test, surrogate.predict(X_test))
            record = metrics.as_dict()
            record.update(
                eps_used=float("nan"),           # RBF-specific, n/a for Kriging
                cond_kernel=float("nan"),
                cond_regularized=float("nan"),
                backbone="kriging",
                failed=False,
            )
        else:
            surrogate = RBFSurrogate(
                kernel=cfg.surrogate_kernel,
                eps=None,
                nugget=cfg.nugget,
                log_transform=cfg.log_transform,
            ).fit(X, y)
            metrics = compute_metrics(y_test, surrogate.predict(X_test))
            record = metrics.as_dict()
            record.update(
                eps_used=float(getattr(surrogate, "eps_used_", np.nan)),
                cond_kernel=float(surrogate.condition_number),
                cond_regularized=float(surrogate.condition_number_regularized),
                backbone="rbf",
                failed=False,
            )
    except Exception as exc:
        metric_names = (
            "max_re",
            "i_max_re",
            "max_ae",
            "i_max_ae",
            "mae",
            "mre",
            "mse",
            "rmse",
            "nrmse",
            "eps_used",
            "cond_kernel",
            "cond_regularized",
        )
        record = {name: float("nan") for name in metric_names}
        record.update(
            n_test=len(y_test), backbone=cfg.backbone, failed=True, error=str(exc),
        )
    return record


def _self_test() -> None:
    class ToyProblem(Problem):
        name = "toy"
        param_names = ["a", "b"]
        bounds = np.array([[0.0, 1.0], [0.0, 1.0]])
        qoi_names = ["q"]

        def evaluate(self, mu: np.ndarray) -> dict[str, float]:
            value = 2.0 + np.exp(np.sin(4.0 * mu[0]) + np.cos(4.0 * mu[1]))
            return {"q": float(value)}

    cfg = ExperimentConfig(n_grid=[8, 16, 24], seeds=[0, 1])
    results, _designs = run_comparison(
        ToyProblem(),
        ["q"],
        ["LHS", "Random", "P-greedy", "MEPE"],
        cfg,
    )
    assert len(results) == 4 * 2 * 3 and not results["nrmse"].isna().all()
    assert len(samples_to_tolerance(results, tol=0.3)) == 4
    print("[experiment] self-test OK")


if __name__ == "__main__":
    _self_test()
