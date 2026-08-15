"""Command-line names <-> internal identifiers, and the repository layout.

The stored CSVs are keyed by the internal identifiers the pipeline has always
used (``RD-4D``, ``J``, ``f-greedy``). The command line speaks the paper's
names (``rd_4p``, ``psi1``, ``nn_loo``). This module is the only place the two
vocabularies meet; :mod:`surrogatelab.labels` handles the third vocabulary,
the rendered manuscript labels.
"""
from __future__ import annotations

from pathlib import Path

#: repository root (this file is ``<root>/src/surrogatelab/paper/naming.py``)
ROOT = Path(__file__).resolve().parents[3]

#: frozen, read-only replicate-level records shipped with the repository
DATA = ROOT / "data"

#: everything the CLI writes
RESULTS = ROOT / "results"


# --- problems ---------------------------------------------------------------

#: CLI ``--problem`` value -> internal problem label
PROBLEM: dict[str, str] = {
    "branin": "Branin",
    "heat": "Heat",
    "graetz": "Graetz",
    "rd_2p": "RD-2D",
    "rd_4p": "RD-4D",
}

#: internal problem label -> CLI ``--problem`` value
PROBLEM_CLI: dict[str, str] = {v: k for k, v in PROBLEM.items()}

#: internal problem label -> output-file slug
SLUG: dict[str, str] = {
    "Branin": "branin",
    "Heat": "heat",
    "Graetz": "graetz",
    "RD-2D": "rd_2d",
    "RD-4D": "rd_4d",
}


# --- quantities of interest -------------------------------------------------

#: CLI ``--qoi`` value -> internal QoI key, per problem
QOI: dict[str, dict[str, str]] = {
    "Branin": {"psi": "f"},
    "Heat": {"psi": "q"},
    "Graetz": {"psi": "q"},
    "RD-2D": {"psi1": "J", "psi2": "J2"},
    "RD-4D": {"psi1": "J", "psi2": "J2"},
}

#: internal QoI key -> CLI ``--qoi`` value
QOI_CLI: dict[str, str] = {"f": "psi", "q": "psi", "J": "psi1", "J2": "psi2"}


# --- sampling strategies ----------------------------------------------------

#: CLI ``--strategy`` value -> internal sampler-registry name, in paper order
STRATEGY: dict[str, str] = {
    "random": "Random",
    "lhs": "LHS",
    "halton": "Halton",
    "maximin": "sequential-maximin",
    "p_greedy": "P-greedy",
    "nn_loo": "f-greedy",
    "beta_nn_loo_p": "β-greedy(β=0.5)",
    "mepe": "MEPE",
    "eigf": "EIGF",
}

#: internal sampler name -> CLI ``--strategy`` value
STRATEGY_CLI: dict[str, str] = {v: k for k, v in STRATEGY.items()}

#: the nine strategies in the order Tables 6.1 and 6.3 list them
NINE_STRATEGIES: tuple[str, ...] = tuple(STRATEGY.values())

#: the eight strategies of the original inferential comparison (Tables 6.2,
#: 6.6, A.1 and A.2); sequential maximin was added afterwards and was
#: deliberately not folded into those Holm families.
EIGHT_STRATEGIES: tuple[str, ...] = (
    "Random", "LHS", "Halton", "P-greedy", "f-greedy",
    "β-greedy(β=0.5)", "MEPE", "EIGF",
)

#: the five response-informed adaptive criteria
ADAPTIVE_STRATEGIES: tuple[str, ...] = (
    "P-greedy", "f-greedy", "β-greedy(β=0.5)", "MEPE", "EIGF",
)


def default_qoi(problem_cli: str) -> str:
    """The single ``--qoi`` value of a problem, or an error when ambiguous."""
    table = QOI[PROBLEM[problem_cli]]
    if len(table) != 1:
        raise SystemExit(
            f"--qoi is required for --problem {problem_cli}; "
            f"choose one of: {', '.join(sorted(table))}"
        )
    return next(iter(table))


def resolve_qoi(problem_cli: str, qoi_cli: str) -> str:
    """Internal QoI key for a ``--problem``/``--qoi`` pair, or a clear error."""
    label = PROBLEM[problem_cli]
    table = QOI[label]
    if qoi_cli not in table:
        allowed = ", ".join(sorted(table))
        raise SystemExit(
            f"--qoi {qoi_cli} is not defined for --problem {problem_cli}; "
            f"allowed: {allowed}"
        )
    return table[qoi_cli]


def parse_seeds(text: str) -> tuple[int, ...]:
    """Parse a seed specification: ``0``, ``0-29`` or ``0,3,7``.

    Seeds index the frozen 30-replicate protocol, so every value must lie in
    ``0..29``; the returned tuple is sorted and de-duplicated.
    """
    seeds: set[int] = set()
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, _, hi = chunk.partition("-")
            try:
                start, stop = int(lo), int(hi)
            except ValueError:
                raise SystemExit(f"--seeds: cannot parse range {chunk!r}") from None
            if start > stop:
                raise SystemExit(f"--seeds: empty range {chunk!r}")
            seeds.update(range(start, stop + 1))
        else:
            try:
                seeds.add(int(chunk))
            except ValueError:
                raise SystemExit(f"--seeds: cannot parse {chunk!r}") from None
    if not seeds:
        raise SystemExit("--seeds: no seeds selected")
    out_of_range = sorted(s for s in seeds if not 0 <= s <= 29)
    if out_of_range:
        raise SystemExit(
            f"--seeds: {out_of_range} outside the frozen protocol range 0-29"
        )
    return tuple(sorted(seeds))
