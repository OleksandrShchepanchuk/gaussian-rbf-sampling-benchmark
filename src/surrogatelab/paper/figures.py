"""``figures``: the ten publication figures, from the stored CSVs.

Pure post-processing. Nothing here rebuilds a design or re-runs an experiment:
the point sets come from ``design_history.csv`` and every curve comes from a
replicate-level CSV. The two Graetz panels additionally evaluate the reference
functional on a 60x60 display grid, which is a deterministic forward-model
evaluation of the benchmark itself, not part of any experiment.

    Figure 3.1  workflow.pdf
    Figure 6.1  main_convergence_random_validation.pdf
    Figure 6.2  attainment_curves.pdf
    Figure 6.3  epsilon_sensitivity_convergence.pdf
    Figure 6.4  transform_sensitivity_convergence.pdf
    Figure 6.5  paired_delta_vs_budget.pdf
    Figure 6.6  main_grid_stress_heat_graetz.pdf
    Figure 6.7  main_graetz_sequence_adaptive_seed0.pdf
    Figure 6.8  main_graetz_true_surrogate_error_MEPE_seed0_n120.pdf
    Figure B.1  rd4d_validation_size_sensitivity.pdf

All ten land in ``results/figures/`` under exactly the file names the
manuscript's ``figures/`` directory uses.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import plotting as plot
from ..pipeline.publication_figures import PublicationFigures
from ..pool_sensitivity.figures import plot_paired_delta_vs_budget
from ..robustness.attainment import attainment_by_budget
from ..robustness.figures import plot_attainment_curves, plot_nrmse_vs_validation_size
from ..sensitivity.figures import plot_epsilon_sensitivity, plot_transform_sensitivity
from .workspace import stage

#: figure number -> (output file name, one-line description)
FIGURES: dict[str, tuple[str, str]] = {
    "3.1": ("workflow.pdf",
            "sequential workflow for the adaptive RBF sampling criteria"),
    "6.1": ("main_convergence_random_validation.pdf",
            "random-validation NRMSE versus training budget"),
    "6.2": ("attainment_curves.pdf",
            "tolerance-attainment rate versus evaluated budget"),
    "6.3": ("epsilon_sensitivity_convergence.pdf",
            "Heat NRMSE sensitivity to the scoring shape parameter"),
    "6.4": ("transform_sensitivity_convergence.pdf",
            "Heat NRMSE for the log-fitted and physical-fitted targets"),
    "6.5": ("paired_delta_vs_budget.pdf",
            "paired 2S-RD-4P NRMSE change after expanding the candidate pool"),
    "6.6": ("main_grid_stress_heat_graetz.pdf",
            "grid-stress NRMSE versus budget for Heat and Graetz"),
    "6.7": ("main_graetz_sequence_adaptive_seed0.pdf",
            "sequential Graetz designs for the five adaptive criteria"),
    "6.8": ("main_graetz_true_surrogate_error_MEPE_seed0_n120.pdf",
            "Graetz reference, MEPE surrogate and relative error at n=120"),
    "B.1": ("rd4d_validation_size_sensitivity.pdf",
            "2S-RD-4P NRMSE versus validation-design size"),
}


def _draw(number: str, results: Path, panels: PublicationFigures) -> Path:
    name = FIGURES[number][0]
    target = results / "figures" / name

    if number == "3.1":
        plot.plot_workflow_schematic(str(target))
        return target
    if number == "6.1":
        return panels.fig_main_convergence()
    if number == "6.2":
        return plot_attainment_curves(attainment_by_budget(results), target)
    if number == "6.3":
        source = results / "sensitivity" / "epsilon_sensitivity_results.csv"
        return plot_epsilon_sensitivity(pd.read_csv(source), target)
    if number == "6.4":
        source = results / "sensitivity" / "transform_sensitivity_results.csv"
        return plot_transform_sensitivity(pd.read_csv(source), target)
    if number == "6.5":
        source = (results / "rd4d_pool_sensitivity"
                  / "paired_Nc4000_vs_Nc16000_all_budgets.csv")
        return plot_paired_delta_vs_budget(pd.read_csv(source), target)
    if number == "6.6":
        return panels.fig_grid_stress()
    if number == "6.7":
        return panels.fig_sequence_grid("graetz", "q", name)
    if number == "6.8":
        return panels.fig_true_surrogate_error("graetz", "q", "MEPE", 120, name)
    if number == "B.1":
        source = results / "robustness" / "rd4d_validation_size_sensitivity.csv"
        return plot_nrmse_vs_validation_size(pd.read_csv(source), target)
    raise SystemExit(f"unknown figure {number!r}; choose from {sorted(FIGURES)}")


def build_figures(only: str | None = None, *,
                  results_dir: Path | str | None = None,
                  verbose: bool = True) -> dict:
    """Draw every publication figure, or just the one named by ``only``."""
    results = Path(stage(results_dir=results_dir))
    (results / "figures").mkdir(parents=True, exist_ok=True)
    wanted = list(FIGURES) if only is None else [only]
    unknown = [n for n in wanted if n not in FIGURES]
    if unknown:
        raise SystemExit(
            f"unknown figure(s) {unknown}; choose from {', '.join(FIGURES)}")

    panels = PublicationFigures(results / "tables", results, verbose=False)
    written: dict[str, str] = {}
    for number in wanted:
        path = _draw(number, results, panels)
        written[number] = f"figures/{Path(path).name}"
        if verbose:
            print(f"  Figure {number:<4} -> figures/{Path(path).name}"
                  f"   ({FIGURES[number][1]})")
    return written
