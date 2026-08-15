"""Tolerance attainment: how often, and at which budget.

A single "samples-to-tolerance" number per method conflates two different
things -- how OFTEN a method reaches the tolerance, and, WHEN it does, at which
budget -- and it silently treats the independently-regenerated LHS design
family as if it were a stopping time along one nested trajectory.

This module computes the two-part summary behind Table 6.3 and Figure 6.2 from
the replicate-level per-seed, per-budget NRMSE records (no design is rebuilt):

  1. **attainment proportion** at each evaluated budget (a 0..1 curve);
  2. **conditional first evaluated budget attaining the tolerance** -- median +
     quartiles over the replicates that attain -- with the reach count kept
     separate so the two axes never collapse into one ranking number.

Trajectory type is verified against the samplers, not assumed:
  * adaptive greedy designs are ``nested_adaptive`` (grown one point at a time);
  * Random and scrambled Halton are ``nested_prefix`` (each budget is a prefix
    of the largest design) -- confirmed empirically;
  * ``random-cd`` LHS is ``independent_lhs`` (a fresh stratification per budget),
    so its per-budget attainment is NOT a stopping time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..sampling import get_sampler
from .common import load_per_budget, production_entries

#: required note for the independently-regenerated LHS attainment quantity.
LHS_NOTE = ("This is a budget-indexed attainment summary over independently "
            "generated designs rather than a stopping time along a nested "
            "trajectory.")
NESTED_NOTE = ("first evaluated budget attaining the tolerance along the nested "
               "trajectory (a genuine stopping budget)")

TRAJECTORY_NOTE = {
    "nested_adaptive": NESTED_NOTE,
    "nested_prefix": NESTED_NOTE,
    "independent_lhs": LHS_NOTE,
}


def classify_trajectory(method: str, dim: int, budgets: list[int],
                        *, seed: int = 0) -> str:
    """Verify (not assume) a method's trajectory type against the sampler."""
    sampler = get_sampler(method)
    if sampler.is_adaptive:
        return "nested_adaptive"
    design_max = np.atleast_2d(sampler.build(max(budgets), dim, seed))
    kind = _spacefilling_nesting(sampler, dim, seed, budgets, design_max)
    if kind == "independent":
        return "independent_lhs" if method == "LHS" else "independent"
    return "nested_prefix"


def _spacefilling_nesting(sampler, dim: int, seed: int, budgets: list[int],
                          design_max: np.ndarray, *, tol: float = 1e-9) -> str:
    """Empirically classify a space-filling sampler as nested or independent.

    Compares the sampler's design at each sub-budget ``n`` with the first ``n``
    rows of its ``n_max`` design. Random (row-major RNG draw) and scrambled
    Halton (a sequence) are nested prefixes; a ``random-cd`` LHS is a fresh
    stratification per budget and is independent. Builds are inexpensive (no
    forward solves) and depend only on ``(n, dim, seed)``.
    """
    n_max = design_max.shape[0]
    for n in budgets:
        if n >= n_max:
            continue
        sub = np.atleast_2d(sampler.build(n, dim, seed))
        prefix = design_max[:n]
        if sub.shape != prefix.shape or not np.allclose(sub, prefix, atol=tol):
            return "independent"
    return "nested"


def _problem_frame(output_dir: str | Path):
    """Yield (entry, primary per-budget results frame) for each production problem."""
    for slug, entry in production_entries().items():
        df = load_per_budget(output_dir, slug)
        if df is None:
            continue
        yield entry, df


def attainment_by_budget(output_dir: str | Path) -> pd.DataFrame:
    """Pointwise attainment rate at each evaluated budget, per (problem,qoi,method)."""
    rows = []
    for entry, df in _problem_frame(output_dir):
        tol = float(entry.tolerance)
        budgets = sorted(int(n) for n in df["n"].unique())
        traj = {m: classify_trajectory(m, entry.problem.dim, budgets)
                for m in sorted(df["sampler"].unique())}
        for qoi in sorted(df["qoi"].unique()):
            dq = df[df["qoi"] == qoi]
            n_total = int(dq["seed"].nunique())
            for method in sorted(dq["sampler"].unique()):
                dm = dq[dq["sampler"] == method]
                for budget in budgets:
                    at_b = dm[dm["n"] == budget]
                    n_attained = int((at_b["nrmse"] <= tol).sum())
                    rows.append({
                        "problem": entry.label, "qoi": qoi, "method": method,
                        "budget": budget, "tol": tol,
                        "n_attained": n_attained, "n_total": n_total,
                        "attainment_rate": (n_attained / n_total) if n_total else np.nan,
                        "trajectory_type": traj[method],
                    })
    return pd.DataFrame(rows)


def _per_seed_first_budget(dm: pd.DataFrame, tol: float) -> list[int]:
    """First evaluated budget attaining tol, per seed that attains (sorted by n)."""
    firsts = []
    for _seed, g in dm.groupby("seed"):
        ordered = g.sort_values("n")
        hit = ordered[ordered["nrmse"] <= tol]
        if len(hit):
            firsts.append(int(hit["n"].iloc[0]))
    return firsts


def first_evaluated_budget_summary(output_dir: str | Path) -> pd.DataFrame:
    """Reach count + conditional first-attaining-budget summary per method."""
    rows = []
    for entry, df in _problem_frame(output_dir):
        tol = float(entry.tolerance)
        budgets = sorted(int(n) for n in df["n"].unique())
        traj = {m: classify_trajectory(m, entry.problem.dim, budgets)
                for m in sorted(df["sampler"].unique())}
        for qoi in sorted(df["qoi"].unique()):
            dq = df[df["qoi"] == qoi]
            n_total = int(dq["seed"].nunique())
            for method in sorted(dq["sampler"].unique()):
                dm = dq[dq["sampler"] == method]
                firsts = _per_seed_first_budget(dm, tol)
                n_attained = len(firsts)
                arr = np.array(firsts, dtype=float)
                rows.append({
                    "problem": entry.label, "qoi": qoi, "method": method,
                    "tol": tol,
                    "n_attained": n_attained, "n_total": n_total,
                    "attainment_rate_at_max_budget": (n_attained / n_total)
                    if n_total else np.nan,
                    "conditional_median_budget": float(np.median(arr)) if n_attained else np.nan,
                    "conditional_q1": float(np.percentile(arr, 25)) if n_attained else np.nan,
                    "conditional_q3": float(np.percentile(arr, 75)) if n_attained else np.nan,
                    "minimum_attaining_budget": int(arr.min()) if n_attained else np.nan,
                    "maximum_attaining_budget": int(arr.max()) if n_attained else np.nan,
                    "trajectory_type": traj[method],
                    "interpretation_note": TRAJECTORY_NOTE.get(traj[method], NESTED_NOTE),
                })
    return pd.DataFrame(rows)
