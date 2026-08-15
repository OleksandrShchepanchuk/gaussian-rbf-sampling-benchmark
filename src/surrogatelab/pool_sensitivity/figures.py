"""Grayscale-safe figures for the 2S-RD-4P candidate-pool sensitivity campaign.

Mirrors the house journal identity used by the package: importing
:mod:`surrogatelab.figstyle` applies the SciencePlots base and the Okabe-Ito
palette, and every method curve carries its fixed colour AND line style AND
marker (``figstyle.style`` keyed on the internal identifier) so the panels stay
readable in grayscale. Only the *label* text is display-mapped through
:mod:`surrogatelab.labels`; style and grouping lookups keep the internal key.

Everything here reads the already-aggregated campaign CSVs. No forward-model
solve, no new statistic: the plotted median and quartiles of the paired
per-seed difference are the same summary the campaign's own ``RESULTS.txt``
reports at the final budget.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import figstyle
from ..labels import display_label, notation, panel_label
from .protocol import CANDIDATE_METHODS
from .nested_pool import EXPANDED_POOL_SIZE, FROZEN_POOL_SIZE

#: Deterministic PDF metadata: suppress embedded timestamps so regenerating a
#: figure yields byte-identical output (no meaningless churn in version control).
_PDF_METADATA = {"CreationDate": None, "Creator": "surrogatelab",
                 "Producer": "surrogatelab"}


def _ordered_methods(present) -> list[str]:
    present = set(present)
    return [m for m in CANDIDATE_METHODS if m in present]


def _legend(fig, methods) -> None:
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], color=figstyle.style(m)["color"],
                      ls=figstyle.style(m)["ls"], marker=figstyle.style(m)["marker"],
                      label=display_label(m)) for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=min(3, len(methods)),
               frameon=False, bbox_to_anchor=(0.5, -0.02))


def plot_paired_delta_vs_budget(paired, path: str | Path) -> Path:
    """Paired NRMSE difference between the two candidate pools, versus budget.

    ``paired`` is ``paired_Nc4000_vs_Nc16000_all_budgets.csv``: one row per
    (QoI, method, seed, budget) with the seed-paired difference already stored
    as ``paired_delta_nrmse``. Each curve is the median over the thirty seeds
    with the interquartile band behind it; the dashed line at zero is the
    no-effect reference. A curve above zero means the larger pool gave the
    worse endpoint error at that budget.

    The budget axis is what makes this worth plotting: the endpoint table alone
    cannot show that the pool-resolution effect is concentrated at small
    designs and decays as the design grows.
    """
    agg = (paired.groupby(["qoi", "method", "n"])["paired_delta_nrmse"]
           .agg(median="median",
                q25=lambda v: float(np.percentile(v, 25)),
                q75=lambda v: float(np.percentile(v, 75)))
           .reset_index())
    qois = sorted(agg["qoi"].unique())
    methods = _ordered_methods(agg["method"].unique())

    fig, axes = plt.subplots(1, len(qois),
                             figsize=(figstyle.COL_DOUBLE,
                                      0.52 * figstyle.COL_DOUBLE),
                             squeeze=False, sharey=True)
    for idx, qoi in enumerate(qois):
        ax = axes[0][idx]
        sub = agg[agg["qoi"] == qoi]
        ax.axhline(0.0, color="0.45", ls=":", lw=0.9, zorder=1)
        for method in methods:
            d = sub[sub["method"] == method].sort_values("n")
            if d.empty:
                continue
            st = figstyle.style(method)
            ax.fill_between(d["n"], d["q25"], d["q75"], color=st["color"],
                            alpha=0.10, linewidth=0, zorder=2)
            ax.plot(d["n"], d["median"], color=st["color"], ls=st["ls"],
                    marker=st["marker"], markevery=figstyle.MARKEVERY,
                    ms=3.2, zorder=3)
        ax.set_xlabel(r"evaluated budget $n$")
        if idx == 0:
            pool = notation("pool_size").strip("$")
            ax.set_ylabel(r"paired $\Delta$NRMSE"
                          "\n"
                          rf"(${pool}={EXPANDED_POOL_SIZE}$ "
                          rf"$-$ ${pool}={FROZEN_POOL_SIZE}$)")
        ax.set_title(panel_label("rd_4d", qoi), fontsize=8)
    _legend(fig, methods)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(path, bbox_inches="tight", metadata=_PDF_METADATA)
    plt.close(fig)
    return Path(path)


def build_figures(output_dir: str | Path = "outputs", *, verbose: bool = True) -> list[Path]:
    """Regenerate the campaign figures from the stored aggregate CSVs."""
    root = Path(output_dir) / "rd4d_pool_sensitivity"
    paired = pd.read_csv(root / "paired_Nc4000_vs_Nc16000_all_budgets.csv")
    written = [plot_paired_delta_vs_budget(
        paired, root / "paired_delta_vs_budget.pdf")]
    if verbose:
        for p in written:
            print(f"OK {p}")
    return written
