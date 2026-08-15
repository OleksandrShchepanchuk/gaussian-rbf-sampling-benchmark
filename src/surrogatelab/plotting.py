"""Shared figure primitives and the workflow schematic.

Importing :mod:`surrogatelab.figstyle` applies the journal style (palette,
column widths, marker stride, title policy); the aliases below give the figure
modules one short name for each of those and for the manuscript label maps in
:mod:`surrogatelab.labels`.

The only complete figure defined here is the adaptive-sampling workflow block
diagram (Figure 3.1), which is a schematic and reads no data.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import figstyle  # applies the shared journal style on import
from .labels import problem_label, qoi_symbol

#: fixed Okabe-Ito colour / line-style / marker per strategy (see figstyle)
SAMPLER_STYLE = figstyle.STRATEGY_STYLE
#: column widths and marker stride
COL_SINGLE, COL_DOUBLE, MARKEVERY = (
    figstyle.COL_SINGLE, figstyle.COL_DOUBLE, figstyle.MARKEVERY)
#: set an axes/figure title only when figstyle.SHOW_TITLES is on (off for print)
_title = figstyle.style_title

# Publication labels come from the one presentation map in labels.py; the
# aliases below keep the figure call sites short.
_qoi_symbol = qoi_symbol
_display_name = problem_label


def _style(name: str) -> dict:
    return figstyle.style(name)


def plot_workflow_schematic(path) -> str:
    """Block diagram of the adaptive-sampling loop (protocol overview).

    Initial LHS design -> fit RBF surrogate -> evaluate the adaptivity
    criterion (power function / LOO residuals) -> select the next point by
    argmax over the candidate pool -> run the full model (FOM, the expensive
    step, highlighted) -> augment the dataset -> repeat until the budget is
    exhausted. Parameters are denoted p and functionals psi throughout.
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.4, 9.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    plain, highlight = "#e8eef6", "#f6c6b8"
    boxes = [
        ("Initial design (LHS):\n$n_0=5$ points in $p$-space", 0.93, plain),
        (r"Fit RBF surrogate $\hat{\psi}(p)$", 0.79, plain),
        ("Adaptivity criterion:\npower function $P_X(p)$ / LOO residuals", 0.65, plain),
        ("Select new point\n" r"$p^{\star}=\arg\max$ over candidate pool", 0.51, plain),
        (r"Run full model (FOM): $\psi(p^{\star})$" "\n(expensive step)", 0.37, highlight),
        (r"Augment dataset $X \cup \{p^{\star}\}$", 0.23, plain),
    ]
    w, h = 0.54, 0.088
    y_of = {}
    for i, (text, y, color) in enumerate(boxes):
        is_fom = color == highlight
        ax.add_patch(FancyBboxPatch(
            (0.5 - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=2.4 if is_fom else 1.3,
            edgecolor="#c1440e" if is_fom else "#33526e",
            facecolor=color, zorder=2))
        ax.text(0.5, y, text, ha="center", va="center", zorder=3,
                fontsize=10.5, fontweight="bold" if is_fom else "normal")
        y_of[i] = y

    for i in range(len(boxes) - 1):
        ax.annotate("", xy=(0.5, y_of[i + 1] + h / 2),
                    xytext=(0.5, y_of[i] - h / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#33526e"))

    # loop-back: Augment -> Fit, "budget not exhausted"
    ax.add_patch(FancyArrowPatch(
        (0.5 + w / 2, y_of[5]), (0.5 + w / 2, y_of[1]),
        connectionstyle="arc3,rad=-0.55", arrowstyle="-|>", lw=1.9,
        color="#2e7d32", zorder=1, mutation_scale=18))
    ax.text(0.965, (y_of[1] + y_of[5]) / 2, "repeat until\nbudget exhausted",
            ha="center", va="center", fontsize=9.5, color="#2e7d32", rotation=90)

    # exit: Augment -> final surrogate
    ax.annotate("", xy=(0.5, 0.075), xytext=(0.5, y_of[5] - h / 2),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#33526e"))
    ax.text(0.5, 0.045,
            r"budget reached $\Rightarrow$ final surrogate $\hat{\psi}(p)$",
            ha="center", va="center", fontsize=10.5, style="italic")

    _title(ax, "Adaptive-sampling workflow", fontsize=13, fontweight="bold")
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return path
