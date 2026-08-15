"""Shared journal figure style: SciencePlots base + a fixed Okabe-Ito palette.

Imported by :mod:`surrogatelab.plotting` (and, transitively, the diagnostics)
so every figure shares ONE identity:

  * SciencePlots ``['science', 'no-latex']`` base -- Computer-Modern mathtext,
    NO usetex (there is no TeX install on the run machine);
  * a fixed, colour-blind-safe **Okabe-Ito** colour per strategy, identical in
    every figure (convergence, n*(tau) bars, backbone), so colour -- not
    line-style -- carries identity;
  * solid lines for the adaptive criteria, dashed for the space-filling
    baselines; thin lines (~1.2) with sparse markers (every ~3rd point);
  * serif / CM mathtext ~9 pt; no top/right spines; a faint grid; a frameless
    legend; vector-PDF output sized to the journal column.

In-figure axes titles are OFF by default (``SHOW_TITLES``) -- the manuscript
caption carries the description; use ``style_title`` to add one only if needed.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

#: True when the SciencePlots base style loaded; False -> plain Matplotlib base.
SCIENCE_STYLE = False
try:  # pragma: no cover - depends on the environment
    import scienceplots  # noqa: F401  (registers the 'science' style)

    plt.style.use(["science", "no-latex"])  # CM mathtext, never usetex
    SCIENCE_STYLE = True
except Exception:  # pragma: no cover - graceful fallback to the rcParams below
    SCIENCE_STYLE = False

#: fixed Okabe-Ito colour + line-style + marker per strategy (every figure)
STRATEGY_STYLE: dict[str, dict] = {
    # space-filling baselines -- cool colours, DASHED
    "Random":          dict(color="#999999", ls="--", marker="o"),
    "LHS":             dict(color="#0072B2", ls="--", marker="s"),
    "Halton":          dict(color="#56B4E9", ls="--", marker="^"),
    # adaptive criteria -- SOLID
    "P-greedy":        dict(color="#E69F00", ls="-", marker="D"),
    "f-greedy":        dict(color="#CC79A7", ls="-", marker="v"),
    "β-greedy(β=0.5)": dict(color="#009E73", ls="-", marker="h"),
    "MEPE":            dict(color="#D55E00", ls="-", marker="*"),
    "EIGF":            dict(color="#000000", ls="-", marker="X"),
    # Response-independent, so dashed like the space-filling baselines. Appended
    # last: METHODS in publication_figures slices the first eight entries, and
    # the rcParams prop_cycle is built from this dict in order.
    "sequential-maximin": dict(color="#661100", ls="--", marker="P"),
}

#: method groups (shared so highlight/ordering logic is consistent everywhere)
SPACE_FILLING = ("Random", "LHS", "Halton")
ADAPTIVE_METHODS = ("P-greedy", "f-greedy", "β-greedy(β=0.5)", "MEPE", "EIGF")

#: marker stride -- markers every ~3rd point keep dense curves readable
MARKEVERY = 3

#: journal column widths (inches) -- size figures to these, not arbitrary values
COL_SINGLE = 3.4
COL_DOUBLE = 7.0

#: in-figure axes titles off by default (captions carry the description)
SHOW_TITLES = False

# Overrides applied ON TOP of the SciencePlots base (and a self-sufficient
# journal style when SciencePlots is unavailable).
mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.3,
    "grid.color": "0.8",
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.prop_cycle": mpl.cycler(
        color=[entry["color"] for entry in STRATEGY_STYLE.values()]),
})


def style(name: str) -> dict:
    """Fixed style dict for a strategy (colour / line-style / marker)."""
    return STRATEGY_STYLE.get(name, dict(color="black", ls="-", marker="o"))


def style_title(target, text: str, **kwargs) -> None:
    """Set an axes/figure title only when SHOW_TITLES is on.

    Journal figures carry their description in the caption, so titles are
    suppressed by default; flip ``SHOW_TITLES`` to re-enable them everywhere.
    """
    if not SHOW_TITLES:
        return
    if hasattr(target, "set_title"):
        target.set_title(text, **kwargs)
    else:  # a Figure -> suptitle
        target.suptitle(text, **kwargs)
