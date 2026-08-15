"""Presentation layer: internal identifier -> manuscript display label.

Scientific identity and publication identity are deliberately separate. The
INTERNAL identifiers -- sampler registry ``name`` strings, problem labels and
QoI keys -- are the join and lookup keys used throughout the pipeline: raw
per-seed CSVs, the ``figstyle`` style dict, ``PRODUCTION_SAMPLERS``, every
``groupby``/``set_index`` on a ``sampler``/``method``/``qoi`` column, and the
frozen protocol hashes. They are never renamed at those sites.

This module is the single place that maps an internal identifier to the
notation of the submitted manuscript, applied only at leaf render sites:
figure labels, ticks and titles, and the terminal cells of Markdown/CSV
*display* tables.

Manuscript notation implemented here
------------------------------------
Quantities of interest -- every benchmark functional is denoted psi:

    internal ``f``  (Branin)         -> ``\\psi``
    internal ``q``  (Heat, Graetz)   -> ``\\psi``
    internal ``J``  (2S-RD)          -> ``\\psi_1``
    internal ``J2`` (2S-RD)          -> ``\\psi_2``

Benchmarks -- the reaction-diffusion cases are named by species and active
parameter count, not by the internal ``2D``/``4D`` dimension shorthand:

    ``branin`` -> Branin, ``heat`` -> Heat, ``graetz`` -> Graetz,
    ``rd_2d``/``RD-2D`` -> 2S-RD-2P, ``rd_4d``/``RD-4D`` -> 2S-RD-4P

Sampling strategies -- two internal names differ from the published ones. The
manuscript is explicit that the nearest-neighbour LOO rule is *not* the
mathematical f-greedy method of Wenzel, Santin and Haasdonk (that rule
evaluates the current target residual over the domain), so the internal
``f-greedy`` identifier must never appear in publication-facing output:

    internal ``f-greedy``        -> ``NN-LOO greedy proxy``
    internal ``β-greedy(β=0.5)`` -> ``β-NN-LOO/P proxy``

MEPE and EIGF keep their short names in figures and carry the "RBF-adapted"
qualifier in prose (see :data:`METHOD_DEFINITION`).

Distinct quantities that share similar code variable names are kept distinct:
the physical QoI ``psi``, the fitted target ``g = log psi``, the fixed scoring
shape parameter ``eps_score`` and the Rippa-selected evaluation shape
parameter ``eps`` (see :data:`NOTATION`).

The module is intentionally dependency-free (no numpy/pandas/matplotlib) so it
can be imported from CSV/report generators, plotting code, and standalone
scripts alike.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# sampling strategies
# ---------------------------------------------------------------------------

#: internal sampler identifier -> publication display label.
#: Every method NOT listed here renders verbatim (identity fallback).
DISPLAY_LABEL: dict[str, str] = {
    "f-greedy": "NN-LOO greedy proxy",
    "β-greedy(β=0.5)": "β-NN-LOO/P proxy",
    # explicit ASCII spelling of the β-greedy production id, for robustness
    "beta-greedy(beta=0.5)": "β-NN-LOO/P proxy",
    "sequential-maximin": "sequential maximin",
}

#: prefixes that map to the β-greedy proxy label regardless of the β value
#: suffix (covers the diagnostic β-sweep spellings β-greedy(β=0), …, β-greedy(β=1)).
_BETA_PREFIXES = ("β-greedy", "beta-greedy")
_BETA_DISPLAY = "β-NN-LOO/P proxy"

#: legacy display spellings seen in older generated reports, mapped forward so
#: a regenerated artefact never carries two names for the same method.
_LEGACY_ALIASES: dict[str, str] = {
    "β-NN-LOO/power proxy": _BETA_DISPLAY,
    "NN-LOO/f-greedy": "NN-LOO greedy proxy",
    "MEPE-RBF": "MEPE",
    "EIGF-RBF": "EIGF",
}

#: full definitions for documentation and report prose, where the short figure
#: label alone would understate what the criterion actually is.
METHOD_DEFINITION: dict[str, str] = {
    "Random": "uniform pseudorandom sequence (nested prefixes)",
    "LHS": "Latin-hypercube design, regenerated independently at each budget",
    "Halton": "scrambled Halton low-discrepancy sequence (nested prefixes)",
    "P-greedy": "largest regularised power-function proxy",
    "f-greedy": ("NN-LOO greedy proxy: largest nearest-neighbour propagated "
                 "LOO-residual proxy; study-specific residual implementation, "
                 "not the domain-residual f-greedy rule"),
    "β-greedy(β=0.5)": ("β-NN-LOO/P proxy (β=0.5): logarithmic blend of the "
                        "NN-LOO residual and geometric power proxies"),
    "MEPE": ("RBF-adapted MEPE: adaptive blend of normalised LOO-residual and "
             "regularised power-proxy terms (Kriging variance replaced by the "
             "RBF power proxy)"),
    "EIGF": ("RBF-adapted EIGF: blend of normalised prediction-change and "
             "regularised power-proxy terms (Kriging variance replaced by the "
             "RBF power proxy)"),
    "sequential-maximin": ("nested sequential maximin: response-independent "
                           "greedy maximisation of the minimum design distance"),
}


def display_label(internal: str) -> str:
    """Map an internal method identifier to its publication display label.

    Identity fallback: any name without an explicit mapping (Random, LHS,
    Halton, P-greedy, MEPE, EIGF, EI, …) is returned unchanged. β-greedy
    variants map to the β proxy label by prefix so the diagnostic sweep
    spellings are handled too, and superseded display spellings from older
    generated reports are normalised forward.
    """
    name = str(internal)
    if name in DISPLAY_LABEL:
        return DISPLAY_LABEL[name]
    if name in _LEGACY_ALIASES:
        return _LEGACY_ALIASES[name]
    for prefix in _BETA_PREFIXES:
        if name.startswith(prefix):
            return _BETA_DISPLAY
    return name


def display_labels(names) -> list[str]:
    """Vectorised :func:`display_label` over an iterable of identifiers."""
    return [display_label(n) for n in names]


def method_definition(internal: str) -> str:
    """Full prose definition of a criterion, for documentation and reports."""
    return METHOD_DEFINITION.get(str(internal), display_label(internal))


def relabel_column(frame, column: str, *, into: str | None = None):
    """Return a copy of ``frame`` with a display-labelled method column.

    ``into`` names the new column (default: overwrite ``column`` in the copy).
    Only touches the DISPLAY copy -- the caller keeps the internal-keyed
    original for any downstream join.
    """
    out = frame.copy()
    target = into or column
    out[target] = [display_label(v) for v in frame[column]]
    return out


# ---------------------------------------------------------------------------
# quantities of interest
# ---------------------------------------------------------------------------

#: internal QoI key -> manuscript symbol body (no surrounding math delimiters).
QOI_SYMBOL: dict[str, str] = {
    "f": r"\psi",       # Branin: the analytic function value itself
    "q": r"\psi",       # Heat / Graetz: the integral functional
    "J": r"\psi_1",     # 2S-RD: reaction-ODE functional
    "J2": r"\psi_2",    # 2S-RD: PDE functional at the spatial midpoint
}

#: internal QoI key -> Unicode symbol, for Markdown/CSV cells that are read as
#: text rather than rendered as mathtext.
QOI_TEXT: dict[str, str] = {"f": "ψ", "q": "ψ", "J": "ψ₁", "J2": "ψ₂"}


def qoi_symbol(qoi: str) -> str:
    """Manuscript symbol body for a QoI key, e.g. ``J`` -> ``\\psi_1``.

    Returned without ``$`` delimiters so callers can embed it inside a larger
    math expression (``\\widehat{...}``, ``\\log_{10}|...|``).
    """
    return QOI_SYMBOL.get(str(qoi), str(qoi))


def qoi_label(qoi: str) -> str:
    """Matplotlib mathtext label for a QoI key, e.g. ``J`` -> ``$\\psi_1$``."""
    return f"${qoi_symbol(qoi)}$"


def qoi_text(qoi: str) -> str:
    """Unicode label for a QoI key, e.g. ``J`` -> ``ψ₁`` (Markdown/CSV cells)."""
    return QOI_TEXT.get(str(qoi), str(qoi))


# ---------------------------------------------------------------------------
# benchmark problems
# ---------------------------------------------------------------------------

#: internal problem slug or label -> manuscript benchmark name. The internal
#: ``RD-2D``/``RD-4D`` spelling counts spatial-sounding dimensions; the
#: manuscript names the two-species system by its active parameter count.
PROBLEM_DISPLAY: dict[str, str] = {
    "branin": "Branin", "Branin": "Branin",
    "heat": "Heat", "Heat": "Heat",
    "graetz": "Graetz", "Graetz": "Graetz",
    "rd_2d": "2S-RD-2P", "RD-2D": "2S-RD-2P", "2S-RD-2P": "2S-RD-2P",
    "rd_4d": "2S-RD-4P", "RD-4D": "2S-RD-4P", "2S-RD-4P": "2S-RD-4P",
}

#: one-line role of each benchmark, for documentation tables.
PROBLEM_ROLE: dict[str, str] = {
    "Branin": "smooth analytic reference case",
    "Heat": "interface / localised-sensitivity case",
    "Graetz": "upwind-discretised advection-dominated case",
    "2S-RD-2P": "lower-dimensional nonlinear functional",
    "2S-RD-4P": "higher-dimensional case relative to the 2D tests",
}


def problem_label(name: str) -> str:
    """Manuscript benchmark name for an internal slug or label."""
    return PROBLEM_DISPLAY.get(str(name), str(name))


def problem_role(name: str) -> str:
    """Role of a benchmark in the suite, for documentation tables."""
    return PROBLEM_ROLE.get(problem_label(name), "")


def panel_label(problem: str, qoi: str) -> str:
    """Figure panel title, e.g. ``("rd_4d", "J")`` -> ``2S-RD-4P / $\\psi_1$``."""
    return f"{problem_label(problem)} / {qoi_label(qoi)}"


def panel_text(problem: str, qoi: str) -> str:
    """Markdown/CSV heading, e.g. ``("rd_4d", "J")`` -> ``2S-RD-4P / ψ₁``."""
    return f"{problem_label(problem)} / {qoi_text(qoi)}"


# ---------------------------------------------------------------------------
# protocol notation
# ---------------------------------------------------------------------------

#: Mathtext spellings of the protocol quantities, so no figure or generated
#: table invents its own. Mathematically distinct quantities stay distinct:
#: the physical QoI psi is not the fitted target g, and the fixed scoring
#: shape parameter is not the Rippa-selected evaluation shape parameter.
NOTATION: dict[str, str] = {
    "qoi": r"$\psi$",                        # physical quantity of interest
    "qoi_hat": r"$\widehat{\psi}$",          # physical-scale predictor
    "target": r"$g$",                        # fitted target (g = log psi where used)
    "target_hat": r"$\widehat{g}$",          # fitted-target prediction
    "parameter": r"$p$",                     # normalised parameter vector
    "n_params": r"$n_p$",                    # active parameter count
    "eps": r"$\varepsilon$",                 # evaluation shape parameter (Rippa LOO)
    "eps_score": r"$\varepsilon_{\mathrm{score}}$",   # fixed scoring shape parameter
    "nugget": r"$\eta$",                     # regularisation nugget
    "tolerance": r"$\tau$",                  # NRMSE tolerance
    "pool_size": r"$N_c$",                   # candidate-pool size
    "validation_size": r"$N_{\mathrm{val}}$",  # validation-design size
    "training_size": r"$n_s$",               # training-set size
    "budget": r"$n$",                        # evaluated budget
    "n_star": r"$n^{\ast}(\tau)$",           # first evaluated budget attaining tau
    "power_proxy": r"$\widetilde{P}_{X,\eta}$",  # regularised power-function proxy
}

#: Unicode spellings of the same quantities, for Markdown/CSV prose.
NOTATION_TEXT: dict[str, str] = {
    "qoi": "ψ",
    "qoi_hat": "ψ̂",
    "target": "g",
    "target_hat": "ĝ",
    "parameter": "p",
    "n_params": "n_p",
    "eps": "ε",
    "eps_score": "ε_score",
    "nugget": "η",
    "tolerance": "τ",
    "pool_size": "N_c",
    "validation_size": "N_val",
    "training_size": "n_s",
    "budget": "n",
    "n_star": "n*(τ)",
    "power_proxy": "P̃_{X,η}",
}


def notation(key: str) -> str:
    """Mathtext spelling of a protocol quantity (see :data:`NOTATION`)."""
    return NOTATION[key]


def notation_text(key: str) -> str:
    """Unicode spelling of a protocol quantity (see :data:`NOTATION_TEXT`)."""
    return NOTATION_TEXT[key]


def parameter_label(index: int) -> str:
    """Mathtext label for the ``index``-th normalised parameter (0-based)."""
    return f"$p_{{{index + 1}}}$"
