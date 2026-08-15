"""Aggregation of the Heat sensitivity campaigns.

  * :func:`run_heat_attainment` recomputes the fixed-budget Heat attainment
    counts behind Table 6.4 from the replicate-level endpoint rows.
  * :func:`_epsilon_tables` and :func:`_transform_tables` combine the frozen
    Heat reference arm with freshly computed campaign units into the
    replicate-level CSVs that Figures 6.3 and 6.4 are drawn from.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..labels import display_label
from .figures import _PDF_METADATA
from .protocol import (
    ADAPTIVE_METHODS,
    ALL_ORIGINAL_METHODS,
    ATTAINMENT_THRESHOLDS,
    EPSILON_SENSITIVITY_VALUES,
    production_units,
)
from .runner import _atomic_csv, _unit_dir, _valid_complete_output


def run_heat_attainment(output_dir: str | Path, *, make_figure: bool = True) -> dict:
    """Recompute fixed-budget Heat attainment from authoritative seed rows."""
    output_dir = Path(output_dir)
    campaign_root = output_dir / "sensitivity"
    source = output_dir / "tables" / "heat_surrogate_results.csv"
    frame = pd.read_csv(source)
    endpoint = frame[frame["n"] == 120].copy()
    if len(endpoint) != len(ALL_ORIGINAL_METHODS) * 30:
        raise ValueError(
            f"Heat endpoint source has {len(endpoint)} rows; expected 240"
        )
    if endpoint.duplicated(["sampler", "seed"]).any():
        raise ValueError("Heat endpoint source has duplicate method/seed rows")
    if set(endpoint["seed"].astype(int)) != set(range(30)):
        raise ValueError("Heat endpoint source does not contain seeds 0..29")

    rows: list[dict] = []
    for method in ALL_ORIGINAL_METHODS:
        values = endpoint[endpoint["sampler"] == method]["nrmse"].to_numpy()
        for threshold in ATTAINMENT_THRESHOLDS:
            attained = int(np.sum(values <= threshold))
            rows.append({
                "problem": "Heat",
                "budget": 120,
                "method": method,
                "display_method": display_label(method),
                "threshold": threshold,
                "n_attained": attained,
                "n_total": len(values),
                "attainment_probability": attained / len(values),
            })
    attainment = pd.DataFrame(rows)

    ecdf_rows: list[dict] = []
    for method in ALL_ORIGINAL_METHODS:
        values = np.sort(
            endpoint[endpoint["sampler"] == method]["nrmse"].to_numpy()
        )
        for rank, value in enumerate(values, start=1):
            ecdf_rows.append({
                "problem": "Heat",
                "budget": 120,
                "method": method,
                "display_method": display_label(method),
                "nrmse": float(value),
                "empirical_cdf": rank / len(values),
                "rank": rank,
                "n_total": len(values),
            })
    ecdf = pd.DataFrame(ecdf_rows)
    _atomic_csv(campaign_root / "heat_attainment_final_budget.csv", attainment)
    _atomic_csv(campaign_root / "heat_attainment_ecdf.csv", ecdf)

    figure_path = campaign_root / "heat_attainment_ecdf.pdf"
    if make_figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(6.3, 4.0))
        for method in ALL_ORIGINAL_METHODS:
            subset = ecdf[ecdf["method"] == method]
            axis.step(
                subset["nrmse"], subset["empirical_cdf"], where="post",
                label=display_label(method), linewidth=1.2,
            )
        for threshold in ATTAINMENT_THRESHOLDS:
            axis.axvline(threshold, color="0.65", linestyle="--", linewidth=0.8)
        axis.set_xscale("log")
        axis.set_xlabel("final-budget physical-scale NRMSE")
        axis.set_ylabel("empirical attainment probability")
        axis.set_ylim(0.0, 1.02)
        axis.legend(fontsize=6.5, ncol=2, frameon=False)
        figure.tight_layout()
        temporary = figure_path.with_name(f".{figure_path.name}.tmp.pdf")
        # Same deterministic metadata convention as the other figure
        # modules: no embedded timestamp, so a rebuild is byte-identical.
        figure.savefig(temporary, metadata=_PDF_METADATA)
        plt.close(figure)
        os.replace(temporary, figure_path)

    return {
        "status": "complete",
        "source": str(source),
        "source_rows": len(endpoint),
        "table": attainment.to_dict(orient="records"),
        "files": [
            "sensitivity/heat_attainment_final_budget.csv",
            "sensitivity/heat_attainment_ecdf.csv",
            "sensitivity/heat_attainment_ecdf.pdf",
        ],
    }


def _completed_production_frames(output_dir: Path) -> tuple[pd.DataFrame, dict]:
    campaign_root = output_dir / "sensitivity"
    manifest_path = campaign_root / "RUN_STATUS.json"
    if not manifest_path.exists():
        return pd.DataFrame(), {
            "epsilon_sensitivity": {"expected": 300, "completed": 0, "failed": 0, "pending": 300},
            "transform_sensitivity": {"expected": 240, "completed": 0, "failed": 0, "pending": 240},
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames: list[pd.DataFrame] = []
    completeness = {
        name: {"expected": 0, "completed": 0, "failed": 0, "pending": 0}
        for name in ("epsilon_sensitivity", "transform_sensitivity")
    }
    unit_map = {unit.unit_id: unit for unit in production_units()}
    for unit_id, record in manifest["units"].items():
        unit = unit_map[unit_id]
        summary = completeness[unit.experiment]
        summary["expected"] += 1
        status = record["status"]
        directory = _unit_dir(campaign_root, unit)
        if status == "complete" and _valid_complete_output(directory, unit):
            summary["completed"] += 1
            frames.append(pd.read_csv(directory / "results.csv"))
        elif status == "failed":
            summary["failed"] += 1
        else:
            summary["pending"] += 1
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, completeness


def _frozen_heat_reference(output_dir: Path) -> pd.DataFrame:
    frozen = pd.read_csv(output_dir / "tables" / "heat_surrogate_results.csv")
    frozen = frozen.rename(columns={"sampler": "method"})
    frozen["epsilon_score"] = np.where(
        frozen["method"].isin(ADAPTIVE_METHODS), 1.0, np.nan,
    )
    frozen["log_transform"] = True
    return frozen


def _endpoint_summary(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    endpoint = frame[frame["n"] == frame.groupby(group_columns)["n"].transform("max")]
    return (
        endpoint.groupby(group_columns, dropna=False)["nrmse"]
        .agg(
            n_seeds="count",
            median="median",
            q25=lambda values: np.percentile(values, 25),
            q75=lambda values: np.percentile(values, 75),
        )
        .reset_index()
    )


def _epsilon_tables(
    output_dir: Path,
    production: pd.DataFrame,
    campaign_root: Path,
) -> dict:
    frozen = _frozen_heat_reference(output_dir)
    reference = frozen[frozen["method"].isin(ADAPTIVE_METHODS)].copy()
    reference["experiment"] = "epsilon_sensitivity"
    computed = production[production["experiment"] == "epsilon_sensitivity"].copy()
    combined = pd.concat([reference, computed], ignore_index=True, sort=False)
    _atomic_csv(campaign_root / "epsilon_sensitivity_results.csv", combined)
    summary = _endpoint_summary(combined, ["method", "epsilon_score"])
    _atomic_csv(campaign_root / "epsilon_sensitivity_endpoint_summary.csv", summary)

    attainment_rows: list[dict] = []
    endpoint = combined[combined["n"] == 120]
    for (method, epsilon), group in endpoint.groupby(["method", "epsilon_score"]):
        for threshold in ATTAINMENT_THRESHOLDS:
            attainment_rows.append({
                "method": method,
                "epsilon_score": epsilon,
                "threshold": threshold,
                "n_attained": int((group["nrmse"] <= threshold).sum()),
                "n_total": len(group),
                "attainment_probability": float((group["nrmse"] <= threshold).mean()),
            })
    attainment = pd.DataFrame(attainment_rows)
    _atomic_csv(campaign_root / "epsilon_sensitivity_attainment.csv", attainment)

    rank_rows: list[dict] = []
    medians = summary.pivot(index="method", columns="epsilon_score", values="median")
    if set(EPSILON_SENSITIVITY_VALUES).issubset(medians.columns):
        for left, right in ((0.5, 1.0), (1.0, 2.0), (0.5, 2.0)):
            correlation = spearmanr(medians[left], medians[right]).statistic
            rank_rows.append({
                "epsilon_a": left,
                "epsilon_b": right,
                "spearman_method_ranking": float(correlation),
            })
    ranks = pd.DataFrame(rank_rows)
    _atomic_csv(campaign_root / "epsilon_sensitivity_rank_stability.csv", ranks)
    return {"summary": summary, "attainment": attainment, "ranks": ranks}


def _transform_tables(
    output_dir: Path,
    production: pd.DataFrame,
    campaign_root: Path,
) -> dict:
    reference = _frozen_heat_reference(output_dir)
    reference["experiment"] = "transform_sensitivity"
    computed = production[production["experiment"] == "transform_sensitivity"].copy()
    combined = pd.concat([reference, computed], ignore_index=True, sort=False)
    _atomic_csv(campaign_root / "transform_sensitivity_results.csv", combined)
    summary = _endpoint_summary(combined, ["method", "log_transform"])
    _atomic_csv(campaign_root / "transform_sensitivity_endpoint_summary.csv", summary)
    attainment_rows: list[dict] = []
    endpoint = combined[combined["n"] == 120]
    for (method, transform), group in endpoint.groupby(["method", "log_transform"]):
        for threshold in ATTAINMENT_THRESHOLDS:
            attainment_rows.append({
                "method": method,
                "log_transform": bool(transform),
                "threshold": threshold,
                "n_attained": int((group["nrmse"] <= threshold).sum()),
                "n_total": len(group),
                "attainment_probability": float((group["nrmse"] <= threshold).mean()),
            })
    attainment = pd.DataFrame(attainment_rows)
    _atomic_csv(campaign_root / "transform_sensitivity_attainment.csv", attainment)
    return {"summary": summary, "attainment": attainment}
