"""Supplementary figures and tables beyond the paper's numbered set.

Everything here is derived from the shipped replicate-level records; nothing
re-runs an experiment. The only forward-model evaluations are the
deterministic display-grid backgrounds of the point-placement and sequence
panels (the reaction-diffusion background costs a few minutes once and is
cached under ``results/cache/``). Outputs land under ``results/extras/`` and
are clearly outside the paper's numbered tables and figures; they are provided
because they give useful additional views of the same records.

Figures
    convergence_{slug}_{qoi}.pdf     per-problem NRMSE curves, all nine strategies
    placement_{slug}_{qoi}_*.pdf     final point placement of the eight original
                                     strategies over the reference field (seed 0)
    sequence_{slug}_{qoi}_seed0.pdf  design growth of the five adaptive criteria
                                     (the paper shows only the Graetz variant)
    heat_attainment_ecdf.pdf         empirical CDF of Heat endpoint NRMSE
    rbf_vs_kriging_{slug}_{qoi}.pdf  the backbone curves behind Table 6.7
    conditioning_median.pdf          median kernel-matrix conditioning versus n
    beta_sweep.pdf                   the three-seed beta-blend diagnostic

Tables
    n_star_ladder.csv                n*(tau) at tau in {0.05, 0.10, 0.15, 0.20}
    n_star_censoring_sensitivity.csv the 15/30 censoring rule at 15, 18 and 24
    conditioning_summary.csv         per-problem, per-strategy conditioning
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import figstyle
from .. import plotting as plot
from ..labels import display_label
from ..pipeline.experiment import TOLERANCE_LADDER, samples_to_tolerance, summarise
from ..pipeline.protocol import production_problems
from ..pipeline.publication_figures import METHODS, PublicationFigures
from .naming import NINE_STRATEGIES, SLUG
from .workspace import stage

#: censoring thresholds for the n*(tau) sensitivity table (of 30 seeds)
CENSORING_THRESHOLDS: tuple[int, ...] = (15, 18, 24)

#: Heat endpoint thresholds shown on the empirical-CDF figure
HEAT_ECDF_THRESHOLDS: tuple[float, ...] = (0.10, 0.12, 0.15)

#: the matched acquisition rules of the backbone comparison (Table 6.7)
BACKBONE_METHODS: tuple[str, ...] = (
    "LHS", "P-greedy", "f-greedy", "β-greedy(β=0.5)", "MEPE", "EIGF",
)

#: (slug, qoi) pairs of the placement panels; n is the final budget shown
PLACEMENT_PANELS: tuple[tuple[str, str, int], ...] = (
    ("branin", "f", 60), ("heat", "q", 120), ("graetz", "q", 120),
    ("rd_2d", "J", 60),
)

#: sequence panels beyond the paper's Graetz figure
SEQUENCE_PANELS: tuple[tuple[str, str], ...] = (("heat", "q"), ("rd_2d", "J"))

#: the seven (problem label, QoI) columns in paper order
COLUMNS: tuple[tuple[str, str], ...] = (
    ("Branin", "f"), ("Heat", "q"), ("Graetz", "q"),
    ("RD-2D", "J"), ("RD-2D", "J2"), ("RD-4D", "J"), ("RD-4D", "J2"),
)


# --- shared loaders ----------------------------------------------------------


def _nine_frame(results: Path, label: str) -> pd.DataFrame:
    """Replicate rows of all nine strategies for one problem, one schema."""
    columns = ["qoi", "sampler", "seed", "n", "nrmse"]
    primary = pd.read_csv(results / "tables"
                          / f"{SLUG[label]}_surrogate_results.csv")
    maximin = pd.read_csv(results / "sensitivity"
                          / "sequential_maximin_results.csv")
    maximin = maximin[maximin["problem"] == label].rename(
        columns={"method": "sampler"})
    return pd.concat([primary[columns], maximin[columns]], ignore_index=True)


def _entries() -> dict:
    return {e.label: e for e in production_problems()}


def _restore_caches(panels: PublicationFigures, results: Path) -> dict[str, int]:
    """Load the forward-model caches for the display grids; return the counts."""
    cache_dir = results / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, int] = {}
    for slug, entry in panels.entries.items():
        if hasattr(entry.problem, "load_cache"):
            loaded[slug] = int(entry.problem.load_cache(cache_dir / f"{slug}.pkl"))
    return loaded


def _persist_caches(panels: PublicationFigures, results: Path,
                    loaded: dict[str, int]) -> None:
    """Persist only caches that grew, merged with the current on-disk state.

    The merge-and-replace pattern keeps a concurrently running command from
    losing evaluations: the on-disk cache is re-read first, the new display-
    grid evaluations are layered on top, and the write is atomic.
    """
    import os

    cache_dir = results / "cache"
    for slug, entry in panels.entries.items():
        if not hasattr(entry.problem, "save_cache"):
            continue
        fresh = dict(getattr(entry.problem, "_eval_cache", {}))
        if len(fresh) <= loaded.get(slug, 0):
            continue
        target = cache_dir / f"{slug}.pkl"
        entry.problem.load_cache(target)
        entry.problem._eval_cache.update(fresh)
        temporary = target.with_name(f".{target.name}.tmp")
        entry.problem.save_cache(temporary)
        os.replace(temporary, target)


# --- supplementary figures ---------------------------------------------------


def _fig_convergence(results: Path, entry, qoi: str, out: Path) -> Path:
    """One problem/QoI convergence panel with all nine strategies."""
    summary = summarise(_nine_frame(results, entry.label)
                        .query("qoi == @qoi"), "nrmse")
    fig, ax = plt.subplots(figsize=(figstyle.COL_SINGLE,
                                    0.8 * figstyle.COL_SINGLE))
    for method in NINE_STRATEGIES:
        d = summary[summary["sampler"] == method].sort_values("n")
        if d.empty:
            continue
        st = figstyle.style(method)
        ax.plot(d["n"], d["median"], color=st["color"], ls=st["ls"],
                marker=st["marker"], markevery=figstyle.MARKEVERY, ms=3,
                lw=1.0, label=display_label(method))
    ax.set_yscale("log")
    ax.set_xlabel(r"training set size $n_s$")
    ax.set_ylabel("NRMSE")
    ax.set_title(f"{plot._display_name(entry.slug)} / "
                 f"${plot._qoi_symbol(qoi)}$", fontsize=9, pad=3)
    ax.legend(ncol=2, fontsize=5.5)
    path = out / f"convergence_{entry.slug}_{qoi}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _fig_placement(panels: PublicationFigures, slug: str, qoi: str,
                   n: int, out: Path) -> Path:
    """Final point placement of the eight original strategies (seed 0)."""
    entry = panels.entries[slug]
    background = panels._background(slug, qoi)
    ncol = 4
    nrow = int(np.ceil(len(METHODS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.7 * ncol, 2.7 * nrow),
                             squeeze=False, constrained_layout=True)
    for index, method in enumerate(METHODS):
        ax = axes[index // ncol][index % ncol]
        xy, _y, is_initial = panels._design(entry.label, qoi, method, 0, n)
        panels._scatter_design(ax, background, xy, is_initial,
                               color=figstyle.style(method)["color"])
        ax.set_title(display_label(method), fontsize=8, pad=2)
        if index % ncol == 0:
            ax.set_ylabel(r"$p_2$")
        if index // ncol == nrow - 1:
            ax.set_xlabel(r"$p_1$")
    for ax in axes.ravel()[len(METHODS):]:
        ax.axis("off")
    path = out / f"placement_{slug}_{qoi}_seed0_n{n}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _fig_heat_ecdf(results: Path, out: Path) -> Path:
    """Empirical CDF of the Heat endpoint NRMSE, all nine strategies."""
    frame = _nine_frame(results, "Heat")
    endpoint = frame[(frame["qoi"] == "q") & (frame["n"] == 120)]
    fig, ax = plt.subplots(figsize=(figstyle.COL_DOUBLE,
                                    0.55 * figstyle.COL_DOUBLE))
    for method in NINE_STRATEGIES:
        values = np.sort(endpoint[endpoint["sampler"] == method]["nrmse"]
                         .to_numpy(dtype=float))
        if not len(values):
            continue
        st = figstyle.style(method)
        ax.step(values, np.arange(1, len(values) + 1) / len(values),
                where="post", color=st["color"], ls=st["ls"], lw=1.1,
                label=display_label(method))
    for threshold in HEAT_ECDF_THRESHOLDS:
        ax.axvline(threshold, color="0.65", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("final-budget NRMSE (Heat, $n=120$)")
    ax.set_ylabel("empirical attainment probability")
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=6, ncol=2, frameon=False)
    path = out / "heat_attainment_ecdf.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _fig_backbone(results: Path, entry, qoi: str, out: Path) -> Path:
    """RBF (solid) versus ordinary-Kriging (dashed) convergence, ten seeds."""
    from matplotlib.lines import Line2D

    rbf = pd.read_csv(results / "tables"
                      / f"{entry.slug}_surrogate_results.csv")
    kriging = pd.read_csv(results / "tables"
                          / f"{entry.slug}_kriging_surrogate_results.csv")
    rbf_summary = summarise(rbf[(rbf["qoi"] == qoi) & (rbf["seed"] < 10)],
                            "nrmse")
    kriging_summary = summarise(kriging[kriging["qoi"] == qoi], "nrmse")
    fig, ax = plt.subplots(figsize=(figstyle.COL_SINGLE,
                                    0.8 * figstyle.COL_SINGLE))
    for method in BACKBONE_METHODS:
        color = figstyle.style(method)["color"]
        for summary, ls in ((rbf_summary, "-"), (kriging_summary, "--")):
            d = summary[summary["sampler"] == method].sort_values("n")
            if d.empty:
                continue
            ax.plot(d["n"], d["median"], color=color, ls=ls, lw=1.0,
                    label=display_label(method) if ls == "-" else None)
    ax.set_yscale("log")
    ax.set_xlabel(r"training set size $n_s$")
    ax.set_ylabel("NRMSE (10-seed median)")
    ax.set_title(f"{plot._display_name(entry.slug)} / "
                 f"${plot._qoi_symbol(qoi)}$", fontsize=9, pad=3)
    handles = [Line2D([0], [0], color="black", ls="-", label="RBF backbone"),
               Line2D([0], [0], color="black", ls="--",
                      label="Kriging backbone")]
    first = ax.legend(fontsize=5.5, ncol=2, loc="upper right")
    ax.add_artist(first)
    ax.legend(handles=handles, fontsize=5.5, loc="lower left", frameon=False)
    path = out / f"rbf_vs_kriging_{entry.slug}_{qoi}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _fig_conditioning(results: Path, out: Path) -> Path:
    """Median kernel-matrix condition number versus budget, per problem."""
    entries = _entries()
    fig, axes = plt.subplots(1, len(entries),
                             figsize=(2.4 * len(entries), 2.6),
                             constrained_layout=True, sharey=True)
    for ax, (label, entry) in zip(np.atleast_1d(axes), entries.items()):
        frame = pd.read_csv(results / "tables"
                            / f"{entry.slug}_surrogate_results.csv")
        frame = frame.replace([np.inf], np.nan)
        medians = (frame.groupby(["sampler", "n"], as_index=False)
                   ["cond_kernel"].median())
        for method in METHODS:
            d = medians[medians["sampler"] == method].sort_values("n")
            if d.empty:
                continue
            st = figstyle.style(method)
            ax.plot(d["n"], d["cond_kernel"], color=st["color"], ls=st["ls"],
                    lw=0.9, label=display_label(method))
        ax.set_yscale("log")
        ax.set_title(plot._display_name(entry.slug), fontsize=8, pad=3)
        ax.set_xlabel(r"$n_s$")
    np.atleast_1d(axes)[0].set_ylabel(r"median cond$(\Phi)$")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.16), fontsize=6)
    path = out / "conditioning_median.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _fig_beta_sweep(results: Path, out: Path) -> Path | None:
    """The three-seed beta-blend diagnostic cited in the results discussion."""
    source = results / "diagnostics" / "beta_greedy_sweep.csv"
    if not source.exists():
        return None
    frame = pd.read_csv(source)
    metrics = frame[frame["kind"] == "nrmse"]
    fig, ax = plt.subplots(figsize=(figstyle.COL_DOUBLE,
                                    0.5 * figstyle.COL_DOUBLE))
    palette = plt.get_cmap("viridis")
    order = ["β=0", "β=0.25", "β=0.5", "β=0.75", "β=1"]
    for index, name in enumerate(order):
        group = metrics[metrics["sampler"] == name]
        if group.empty:
            continue
        curve = group.groupby("n")["value"].median().reset_index()
        note = (" (= P-greedy)" if name == "β=0"
                else " (= NN-LOO proxy)" if name == "β=1" else "")
        ax.plot(curve["n"], curve["value"], marker="o", ms=3,
                color=palette(index / 4), label=f"{name}{note}")
    ax.set_yscale("log")
    ax.set_xlabel(r"training set size $n_s$")
    ax.set_ylabel("NRMSE (3-seed median)")
    ax.legend(fontsize=7, ncol=2)
    path = out / "beta_sweep.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def build_extra_figures(results_dir: Path | str | None = None, *,
                        verbose: bool = True) -> list[Path]:
    """Draw the supplementary figure set into ``results/extras/figures``."""
    results = Path(stage(results_dir=results_dir))
    out = results / "extras" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    panels = PublicationFigures(results / "tables", results / "extras",
                                verbose=False)
    loaded = _restore_caches(panels, results)

    written: list[Path] = []
    entries = _entries()
    for label, qoi in COLUMNS:
        written.append(_fig_convergence(results, entries[label], qoi, out))
    for slug, qoi, n in PLACEMENT_PANELS:
        written.append(_fig_placement(panels, slug, qoi, n, out))
    for slug, qoi in SEQUENCE_PANELS:
        written.append(panels.fig_sequence_grid(
            slug, qoi, f"sequence_{slug}_{qoi}_seed0.pdf"))
    written.append(_fig_heat_ecdf(results, out))
    for label, qoi in COLUMNS:
        written.append(_fig_backbone(results, entries[label], qoi, out))
    written.append(_fig_conditioning(results, out))
    beta = _fig_beta_sweep(results, out)
    if beta is not None:
        written.append(beta)

    _persist_caches(panels, results, loaded)
    if verbose:
        for path in written:
            print(f"  extra figure -> extras/figures/{path.name}")
    return written


# --- supplementary tables ----------------------------------------------------


def _table_ladder(results: Path) -> pd.DataFrame:
    """n*(tau) over the full tolerance ladder, all nine strategies."""
    rows: list[pd.DataFrame] = []
    for label, entry in _entries().items():
        frame = _nine_frame(results, label)
        for qoi in entry.qois:
            subset = frame[frame["qoi"] == qoi]
            for tolerance in TOLERANCE_LADDER:
                table = samples_to_tolerance(subset, tolerance)
                table.insert(0, "problem", label)
                rows.append(table)
    ladder = pd.concat(rows, ignore_index=True)
    ladder["method_display"] = ladder["sampler"].map(display_label)
    return ladder


def _table_censoring(results: Path) -> pd.DataFrame:
    """n*(tau) at the primary tolerance under three censoring thresholds."""
    rows: list[pd.DataFrame] = []
    for label, entry in _entries().items():
        frame = _nine_frame(results, label)
        for qoi in entry.qois:
            subset = frame[frame["qoi"] == qoi]
            for min_reached in CENSORING_THRESHOLDS:
                table = samples_to_tolerance(subset, entry.tolerance,
                                             min_reached=min_reached)
                table.insert(0, "problem", label)
                table.insert(1, "min_reached", min_reached)
                rows.append(table)
    sensitivity = pd.concat(rows, ignore_index=True)
    sensitivity["method_display"] = sensitivity["sampler"].map(display_label)
    return sensitivity


def _table_conditioning(results: Path) -> pd.DataFrame:
    """Median and maximum kernel-matrix conditioning per problem and strategy."""
    rows: list[dict] = []
    for label, entry in _entries().items():
        frame = pd.read_csv(results / "tables"
                            / f"{entry.slug}_surrogate_results.csv")
        frame = frame.replace([np.inf], np.nan)
        for sampler, group in frame.groupby("sampler"):
            kernel = group["cond_kernel"].dropna()
            regularized = group["cond_regularized"].dropna()
            rows.append({
                "problem": label,
                "sampler": sampler,
                "method_display": display_label(sampler),
                "cond_kernel_median": float(kernel.median()) if len(kernel) else np.nan,
                "cond_kernel_max": float(kernel.max()) if len(kernel) else np.nan,
                "cond_regularized_median": (float(regularized.median())
                                            if len(regularized) else np.nan),
                "cond_regularized_max": (float(regularized.max())
                                         if len(regularized) else np.nan),
            })
    return pd.DataFrame(rows)


def build_extra_tables(results_dir: Path | str | None = None, *,
                       verbose: bool = True) -> list[Path]:
    """Write the supplementary table set into ``results/extras/tables``."""
    results = Path(stage(results_dir=results_dir))
    out = results / "extras" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, frame in (
        ("n_star_ladder.csv", _table_ladder(results)),
        ("n_star_censoring_sensitivity.csv", _table_censoring(results)),
        ("conditioning_summary.csv", _table_conditioning(results)),
    ):
        frame.to_csv(out / name, index=False)
        written.append(out / name)
        if verbose:
            print(f"  extra table  -> extras/tables/{name}  ({len(frame)} rows)")
    return written
