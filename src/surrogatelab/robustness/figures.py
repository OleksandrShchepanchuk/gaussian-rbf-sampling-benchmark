"""Grayscale-safe figures for the robustness-analysis package.

Every figure mirrors the house journal identity: importing
:mod:`surrogatelab.figstyle` applies the SciencePlots base + Okabe-Ito palette on
import, and each method curve carries its fixed colour AND line-style AND marker
(``figstyle.style`` keyed on the internal identifier) so the panels stay
distinguishable in grayscale. Only the *label* text is display-mapped
(:mod:`surrogatelab.labels`); style lookups keep the internal key.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt

from .. import figstyle
from ..labels import display_label, panel_label, problem_label, qoi_label

#: production method order (excludes backbone-only 'EI')
_ORDER = ("Random", "LHS", "Halton", "P-greedy", "f-greedy",
          "β-greedy(β=0.5)", "MEPE", "EIGF")

#: Deterministic PDF metadata: suppress the embedded creation/modification
#: timestamps (and pin a fixed Producer) so regenerating a figure yields
#: byte-identical output -- no meaningless binary churn in version control.
_PDF_METADATA = {"CreationDate": None, "Creator": "surrogatelab", "Producer": "surrogatelab"}


def _ordered_methods(present) -> list[str]:
    present = set(present)
    return [m for m in _ORDER if m in present]


def _panel_grid(n: int) -> tuple[int, int]:
    ncols = 2 if n <= 4 else 3
    nrows = math.ceil(n / ncols)
    return nrows, ncols


def _legend(fig, methods) -> None:
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=figstyle.style(m)["color"],
                      ls=figstyle.style(m)["ls"], marker=figstyle.style(m)["marker"],
                      label=display_label(m)) for m in methods]
    fig.legend(handles=[h for h in handles], loc="lower center",
               ncol=min(4, len(methods)), frameon=False,
               bbox_to_anchor=(0.5, -0.02))


def plot_attainment_curves(by_budget, path: str | Path) -> Path:
    """Attainment-rate-vs-budget curves, one panel per (problem, QoI).

    Linear y-axis in [0, 1] (attainment is a proportion, not an error); the
    tolerance appears in the panel title rather than as a reference line. Each
    method keeps its fixed colour, line style and marker.
    """
    keys = list(by_budget[["problem", "qoi"]].drop_duplicates().itertuples(index=False))
    nrows, ncols = _panel_grid(len(keys))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(figstyle.COL_DOUBLE, 0.42 * figstyle.COL_DOUBLE * nrows),
                             squeeze=False)
    methods_all = _ordered_methods(by_budget["method"].unique())
    for ax in axes.ravel():
        ax.set_visible(False)
    for idx, (problem, qoi) in enumerate(keys):
        ax = axes.ravel()[idx]
        ax.set_visible(True)
        sub = by_budget[(by_budget["problem"] == problem) & (by_budget["qoi"] == qoi)]
        for method in methods_all:
            d = sub[sub["method"] == method].sort_values("budget")
            if d.empty:
                continue
            st = figstyle.style(method)
            ax.plot(d["budget"], d["attainment_rate"], color=st["color"],
                    ls=st["ls"], marker=st["marker"], markevery=figstyle.MARKEVERY,
                    label=display_label(method))
        tol = float(sub["tol"].iloc[0]) if len(sub) else float("nan")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("budget $n$")
        ax.set_ylabel("attainment rate")
        ax.set_title(f"{panel_label(problem, qoi)} ($\\tau={tol:g}$)",
                     fontsize=8)
    _legend(fig, methods_all)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, bbox_inches="tight", metadata=_PDF_METADATA)
    plt.close(fig)
    return Path(path)


def plot_nrmse_vs_validation_size(long_df, path: str | Path,
                                  *, value="nrmse") -> Path:
    """Median NRMSE (with IQR band) vs validation size, one panel per QoI.

    ``long_df`` columns: qoi, method, validation_size, and per-(qoi,method,size)
    median/q25/q75 of the metric. Log-y (error spans orders of magnitude).
    """
    import numpy as np

    agg = (long_df.groupby(["qoi", "method", "validation_size"])[value]
           .agg(median="median",
                q25=lambda v: np.nanpercentile(v, 25),
                q75=lambda v: np.nanpercentile(v, 75))
           .reset_index())
    qois = sorted(agg["qoi"].unique())
    nrows, ncols = _panel_grid(len(qois))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(figstyle.COL_DOUBLE, 0.5 * figstyle.COL_DOUBLE * nrows),
                             squeeze=False)
    methods_all = _ordered_methods(agg["method"].unique())
    for ax in axes.ravel():
        ax.set_visible(False)
    for idx, qoi in enumerate(qois):
        ax = axes.ravel()[idx]
        ax.set_visible(True)
        sub = agg[agg["qoi"] == qoi]
        for method in methods_all:
            d = sub[sub["method"] == method].sort_values("validation_size")
            if d.empty:
                continue
            st = figstyle.style(method)
            ax.plot(d["validation_size"], d["median"], color=st["color"],
                    ls=st["ls"], marker=st["marker"], label=display_label(method))
            ax.fill_between(d["validation_size"], d["q25"], d["q75"],
                            color=st["color"], alpha=0.12, linewidth=0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("validation size $N_{\\mathrm{val}}$")
        ax.set_ylabel("NRMSE (median, IQR)")
        ax.set_title(f"{problem_label('rd_4d')} / {qoi_label(qoi)}",
                     fontsize=8)
    _legend(fig, methods_all)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, bbox_inches="tight", metadata=_PDF_METADATA)
    plt.close(fig)
    return Path(path)
