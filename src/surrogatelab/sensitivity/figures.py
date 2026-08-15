"""Grayscale-safe figures for the protocol-sensitivity campaigns.

Same house identity as the rest of the figure tree: :mod:`surrogatelab.figstyle`
supplies a fixed colour AND line style AND marker per method keyed on the
internal registry name, and :mod:`surrogatelab.labels` supplies the manuscript
label text. Style and grouping lookups keep the internal key.

Both figures here read the stored per-replicate campaign CSVs and plot the
median over the thirty seeds with the interquartile band — the same summary the
campaign's endpoint-summary tables report at the final budget. No forward
model is solved and no new statistic is introduced; the figures add only the
budget axis, which the endpoint tables structurally cannot show.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import figstyle
from ..labels import display_label, problem_label, qoi_label
from .protocol import ADAPTIVE_METHODS, ALL_ORIGINAL_METHODS, EPSILON_SENSITIVITY_VALUES

_PDF_METADATA = {"CreationDate": None, "Creator": "surrogatelab",
                 "Producer": "surrogatelab"}


def _legend(fig, methods, ncol: int = 4) -> None:
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], color=figstyle.style(m)["color"],
                      ls=figstyle.style(m)["ls"], marker=figstyle.style(m)["marker"],
                      label=display_label(m)) for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=min(ncol, len(methods)),
               frameon=False, bbox_to_anchor=(0.5, -0.02))


def _median_iqr(frame, group_cols, value="nrmse"):
    return (frame.groupby(group_cols)[value]
            .agg(median="median",
                 q25=lambda v: float(np.percentile(v, 25)),
                 q75=lambda v: float(np.percentile(v, 75)))
            .reset_index())


def _draw_budget_panel(ax, agg, methods, *, key, value) -> None:
    sub = agg[agg[key] == value]
    for method in methods:
        d = sub[sub["method"] == method].sort_values("n")
        if d.empty:
            continue
        st = figstyle.style(method)
        ax.fill_between(d["n"], d["q25"], d["q75"], color=st["color"],
                        alpha=0.10, linewidth=0)
        ax.plot(d["n"], d["median"], color=st["color"], ls=st["ls"],
                marker=st["marker"], markevery=figstyle.MARKEVERY, ms=3.2)
    ax.set_yscale("log")
    ax.set_xlabel(r"training set size $n_s$")


def plot_epsilon_sensitivity(results, path: str | Path) -> Path:
    """Heat NRMSE versus budget at each fixed scoring shape parameter.

    One panel per pre-specified scoring value; the evaluation shape parameter
    is still selected by Rippa LOO inside every fit, so the panels differ only
    in the acquisition-scoring scale. Reading across panels shows whether the
    frozen scoring choice is a tuning artefact.
    """
    agg = _median_iqr(results, ["method", "epsilon_score", "n"])
    values = [v for v in EPSILON_SENSITIVITY_VALUES
              if v in set(agg["epsilon_score"])]
    methods = [m for m in ADAPTIVE_METHODS if m in set(agg["method"])]

    fig, axes = plt.subplots(1, len(values),
                             figsize=(figstyle.COL_DOUBLE,
                                      0.42 * figstyle.COL_DOUBLE),
                             squeeze=False, sharey=True)
    for idx, value in enumerate(values):
        ax = axes[0][idx]
        _draw_budget_panel(ax, agg, methods, key="epsilon_score", value=value)
        if idx == 0:
            ax.set_ylabel("NRMSE")
        ax.set_title(rf"$\varepsilon_{{\mathrm{{score}}}}={value:g}$", fontsize=8)
    fig.suptitle(f"{problem_label('heat')} / {qoi_label('q')}", fontsize=9, y=1.02)
    _legend(fig, methods, ncol=3)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, bbox_inches="tight", metadata=_PDF_METADATA)
    plt.close(fig)
    return Path(path)


def plot_transform_sensitivity(results, path: str | Path) -> Path:
    """Heat NRMSE versus budget for the log-fitted and physical-fitted targets.

    Both panels report physical-scale NRMSE, so they are directly comparable;
    only the scale on which the RBF is fitted differs. The static baselines are
    response-independent and so keep their designs across the two arms.
    """
    agg = _median_iqr(results, ["method", "log_transform", "n"])
    methods = [m for m in ALL_ORIGINAL_METHODS if m in set(agg["method"])]
    arms = [(True, r"fitted target $g=\log\psi$"),
            (False, r"fitted target $g=\psi$")]

    fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL_DOUBLE,
                                            0.46 * figstyle.COL_DOUBLE),
                             squeeze=False, sharey=True)
    for idx, (flag, title) in enumerate(arms):
        ax = axes[0][idx]
        _draw_budget_panel(ax, agg, methods, key="log_transform", value=flag)
        if idx == 0:
            ax.set_ylabel("NRMSE (physical scale)")
        ax.set_title(title, fontsize=8)
    fig.suptitle(f"{problem_label('heat')} / {qoi_label('q')}", fontsize=9, y=1.02)
    _legend(fig, methods, ncol=4)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(path, bbox_inches="tight", metadata=_PDF_METADATA)
    plt.close(fig)
    return Path(path)


def build_figures(output_dir: str | Path = "outputs", *, verbose: bool = True) -> list[Path]:
    """Regenerate the protocol-sensitivity figures from the stored campaign CSVs."""
    root = Path(output_dir) / "sensitivity"
    written: list[Path] = []

    eps = root / "epsilon_sensitivity_results.csv"
    if eps.exists():
        written.append(plot_epsilon_sensitivity(
            pd.read_csv(eps), root / "epsilon_sensitivity_convergence.pdf"))

    trn = root / "transform_sensitivity_results.csv"
    if trn.exists():
        written.append(plot_transform_sensitivity(
            pd.read_csv(trn), root / "transform_sensitivity_convergence.pdf"))

    if verbose:
        for p in written:
            print(f"OK {p}")
    return written
