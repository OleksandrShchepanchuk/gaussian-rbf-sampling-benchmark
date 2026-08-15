"""Main-text figures that are drawn from the primary replicate CSVs.

Every figure here is built from stored artefacts, never from a fresh
experiment:

  * convergence and grid-stress curves come from the replicate-level
    ``*_surrogate_results.csv`` / ``*_grid_stress_results.csv`` tables;
  * the design-growth and response-surface panels read their point sets
    from ``design_history.csv`` (seed 0).

The only figure-time computation is, for the response-surface panels, the
reference functional on a display grid (``problem.forward(qoi)``,
deterministic) and a fitted Gaussian-RBF prediction on the same grid (an
``RBFSurrogate`` fit on the *stored* design and its stored ``y_value``).
These are labelled distinctly and never conflated. No result number is
typed by hand.

Figures produced here: 6.1 (convergence), 6.6 (grid stress), 6.7
(sequential Graetz designs) and 6.8 (reference / surrogate / error).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import figstyle
from .. import plotting as plot
from ..labels import display_label
from ..surrogates import RBFSurrogate
from .experiment import summarise
from .protocol import production_problems

import matplotlib.pyplot as plt
import matplotlib as mpl

#: the eight strategies of the original comparison, in the order every figure
#: draws them; colour, line style and marker come from figstyle so one method
#: looks the same everywhere and the panels stay readable in grayscale.
METHODS = list(figstyle.SPACE_FILLING) + list(figstyle.ADAPTIVE_METHODS)
ADAPTIVE = list(figstyle.ADAPTIVE_METHODS)              # 5 adaptive criteria

SURFACE_METHOD = "MEPE"                                 # representative adaptive design
DESIGN_SEED = 0                                         # the design-visualisation seed

#: reference display-grid resolution per problem
_DEFAULT_PER_DIM = 60
_PER_DIM = {"rd_2d": 24, "rd_4d": 24}


def _style(name):
    return figstyle.style(name)


def _budget_ladder(n_max: int) -> list[int]:
    """Four nested budgets for sequence panels (5 -> n_max)."""
    if n_max >= 120:
        return [5, 20, 60, 120]
    if n_max >= 60:
        return [5, 20, 40, 60]
    return [5, 10, 20, n_max]


class PublicationFigures:
    """Draw the stored-data main-text figures into ``<results>/figures``."""

    def __init__(self, data_dir, results_dir, *, verbose: bool = True):
        self.tab = Path(data_dir)
        self.fig = Path(results_dir) / "figures"
        self.fig.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        # problem objects (no solves to construct); keyed by slug
        self.entries = {e.slug: e for e in production_problems()}
        self.history: pd.DataFrame | None = None
        self._bg: dict = {}

    # --- small helpers ---

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _csv(self, name: str) -> pd.DataFrame | None:
        path = self.tab / name
        return pd.read_csv(path) if path.exists() else None

    def _save(self, fig, fname: str) -> Path:
        path = self.fig / fname
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        self._log(f"  OK {fname}")
        return path

    def _per_dim(self, slug: str) -> int:
        return _PER_DIM.get(slug, _DEFAULT_PER_DIM)

    # --- reference field on the display grid (deterministic forward solves) ---

    def _background(self, slug: str, qoi: str) -> dict:
        per_dim = self._per_dim(slug)
        key = (slug, qoi, per_dim)
        if key in self._bg:
            return self._bg[key]
        problem = self.entries[slug].problem
        log = problem.log_transform
        u = np.linspace(0.0, 1.0, per_dim)
        g1, g2 = np.meshgrid(u, u, indexing="xy")
        X = np.column_stack([g1.ravel(), g2.ravel()])
        Z = np.asarray(problem.forward(qoi)(X), dtype=float)
        disp = np.log10(np.abs(Z) + 1e-12) if log else Z
        bg = {"g1": g1, "g2": g2, "X": X, "Zraw": Z.reshape(g1.shape),
              "disp": disp.reshape(g1.shape), "log": log, "per_dim": per_dim}
        self._bg[key] = bg
        return bg

    # --- stored-design loader (the provenance guarantee) ---

    def ensure_history(self) -> None:
        if self.history is None:
            self.history = pd.read_csv(self.tab / "design_history.csv")

    def _design(self, problem_label, qoi, method, seed, n):
        """Return (xy, y, is_initial) for the first ``n`` points from the CSV."""
        self.ensure_history()
        h = self.history
        sub = h[(h["problem"] == problem_label) & (h["qoi"] == qoi)
                & (h["method"] == method) & (h["seed"] == seed)
                & (h["point_order"] < n)].sort_values("point_order")
        xy = sub[["p1", "p2"]].to_numpy(dtype=float)
        y = sub["y_value"].to_numpy(dtype=float)
        is_initial = sub["is_initial"].to_numpy(dtype=bool)
        return xy, y, is_initial

    def _rbf_grid(self, slug, qoi, xy, y):
        """Fitted Gaussian-RBF prediction on the display grid (figure-time fit)."""
        problem = self.entries[slug].problem
        bg = self._background(slug, qoi)
        surrogate = RBFSurrogate(kernel="gaussian", eps=None, nugget=1e-10,
                                 log_transform=problem.log_transform).fit(xy, y)
        pred = np.asarray(surrogate.predict(bg["X"]), dtype=float)
        return pred.reshape(bg["g1"].shape)

    # --- Figure 6.1: convergence (random validation) ---

    def _draw_convergence_ax(self, ax, summary, qoi, *, ylabel="NRMSE"):
        sub = summary[summary["qoi"] == qoi]
        n_max = sub["n"].max()
        at_max = sub[(sub["n"] == n_max) & (sub["sampler"].isin(ADAPTIVE))]
        best = at_max.loc[at_max["median"].idxmin(), "sampler"] if len(at_max) else None
        highlight = {s for s in (best, "LHS") if s is not None}
        has_band = {"q25", "q75"}.issubset(sub.columns)
        for sname in METHODS:
            d = sub[sub["sampler"] == sname].sort_values("n")
            if d.empty:
                continue
            st = _style(sname)
            if sname in highlight:
                if has_band:
                    ax.fill_between(d["n"], d["q25"], d["q75"],
                                    color=st["color"], alpha=0.18, linewidth=0)
                ax.plot(d["n"], d["median"], color=st["color"], marker=st["marker"],
                        ls=st["ls"], markevery=figstyle.MARKEVERY,
                        label=display_label(sname))
            else:
                ax.plot(d["n"], d["median"], color=st["color"], ls=st["ls"],
                        marker=st["marker"], markevery=figstyle.MARKEVERY, ms=3,
                        lw=0.8, alpha=0.75, label=display_label(sname))
        ax.set_yscale("log")
        ax.set_xlabel(r"training set size $n_s$")
        ax.set_ylabel(ylabel)

    def fig_main_convergence(self) -> Path:
        panels = [("branin", "f"), ("heat", "q"), ("graetz", "q"), ("rd_4d", "J")]
        fig, axes = plt.subplots(2, 2, figsize=(figstyle.COL_DOUBLE,
                                                0.82 * figstyle.COL_DOUBLE),
                                 constrained_layout=True)
        for idx, (ax, (slug, qoi)) in enumerate(zip(axes.ravel(), panels)):
            df = self._csv(f"{slug}_surrogate_results.csv")
            if df is None:
                ax.axis("off"); continue
            self._draw_convergence_ax(ax, summarise(df, "nrmse"), qoi)
            ax.set_title(f"({chr(97 + idx)}) "
                         f"{plot._display_name(slug)} / ${plot._qoi_symbol(qoi)}$",
                         fontsize=9, pad=3)
        handles, labels = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4,
                   bbox_to_anchor=(0.5, -0.06), fontsize=8)
        return self._save(fig, "main_convergence_random_validation.pdf")

    # --- Figure 6.6: grid stress (secondary corner diagnostic) ---

    def fig_grid_stress(self) -> Path:
        slugs = [(s, self.entries[s]) for s in ("heat", "graetz")]
        fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL_DOUBLE,
                                                0.46 * figstyle.COL_DOUBLE),
                                 constrained_layout=True)
        for ax, (slug, e) in zip(axes, slugs):
            df = self._csv(f"{slug}_grid_stress_results.csv")
            if df is None:
                ax.axis("off"); continue
            self._draw_convergence_ax(ax, summarise(df, "nrmse"), "q",
                                      ylabel="NRMSE (grid stress)")
            ax.axhline(e.grid_tolerance, color="0.4", ls=":", lw=0.8)
            ax.set_title(f"{plot._display_name(slug)} "
                         f"(grid $\\tau={e.grid_tolerance}$)", fontsize=8, pad=3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4,
                   bbox_to_anchor=(0.5, -0.12), fontsize=7)
        return self._save(fig, "main_grid_stress_heat_graetz.pdf")

    # --- Figure 6.7: sequential point addition (stored designs) ---

    def _scatter_design(self, ax, bg, xy, is_initial, *, color, order_color=False,
                        n_max_order=None):
        ax.contourf(bg["g1"], bg["g2"], bg["disp"], levels=18, cmap="cividis",
                    alpha=0.9)
        init = xy[is_initial]
        added = xy[~is_initial]
        ax.scatter(init[:, 0], init[:, 1], c="white", edgecolors="black",
                   s=34, linewidth=0.7, zorder=5)
        if len(added):
            if order_color:
                k0 = int(is_initial.sum())
                orders = np.arange(k0, k0 + len(added))
                norm = mpl.colors.Normalize(0, n_max_order or (k0 + len(added)))
                ax.scatter(added[:, 0], added[:, 1], c=orders, cmap="plasma",
                           norm=norm, edgecolors="black", s=34, linewidth=0.4,
                           zorder=6)
            else:
                ax.scatter(added[:, 0], added[:, 1], c=color, edgecolors="black",
                           s=34, linewidth=0.5, zorder=6)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])

    def fig_sequence_grid(self, slug, qoi, fname) -> Path:
        e = self.entries[slug]
        n_max = e.budgets[-1]
        budgets = _budget_ladder(n_max)
        bg = self._background(slug, qoi)
        methods = ADAPTIVE
        fig, axes = plt.subplots(len(methods), len(budgets),
                                 figsize=(2.5 * len(budgets), 2.5 * len(methods)),
                                 squeeze=False, constrained_layout=True)
        for r, method in enumerate(methods):
            for c, n in enumerate(budgets):
                ax = axes[r][c]
                xy, _y, is_init = self._design(e.label, qoi, method, DESIGN_SEED, n)
                self._scatter_design(ax, bg, xy, is_init, color=None,
                                     order_color=True, n_max_order=n_max)
                if r == 0:
                    ax.set_title(f"$n={n}$", fontsize=8, pad=2)
                if c == 0:
                    ax.set_ylabel(f"{display_label(method)}\n$p_2$", fontsize=7)
                if r == len(methods) - 1:
                    ax.set_xlabel(r"$p_1$")
        scalar = mpl.cm.ScalarMappable(
            cmap="plasma", norm=mpl.colors.Normalize(0, n_max))
        scalar.set_array([])
        fig.colorbar(scalar, ax=axes, shrink=0.6, label="acquisition order")
        return self._save(fig, fname)

    # --- Figure 6.8: reference surface, surrogate surface and error ---

    def fig_true_surrogate_error(self, slug, qoi, method, n, fname) -> Path:
        """3-panel: reference/FOM | fitted RBF surrogate | error field."""
        bg = self._background(slug, qoi)
        log = bg["log"]
        symbol = plot._qoi_symbol(qoi)
        e = self.entries[slug]
        xy, y, _ = self._design(e.label, qoi, method, DESIGN_SEED, n)
        true_raw = bg["Zraw"]
        pred_raw = self._rbf_grid(slug, qoi, xy, y)
        true_d = np.log10(np.abs(true_raw) + 1e-12) if log else true_raw
        pred_d = np.log10(np.abs(pred_raw) + 1e-12) if log else pred_raw
        vmin = float(min(true_d.min(), pred_d.min()))
        vmax = float(max(true_d.max(), pred_d.max()))
        clabel = rf"$\log_{{10}}|{symbol}|$" if log else rf"${symbol}$"
        # For log-transformed (positive, multiscale) functionals, panels (a)/(b)
        # are log10|psi|; a physical-scale absolute error in panel (c) would be
        # incommensurate, so report a scale-consistent RELATIVE error. For
        # linear-scale problems (e.g. Branin) keep the raw absolute error.
        if log:
            err = np.abs(pred_raw - true_raw) / np.maximum(np.abs(true_raw), 1e-12)
            err_title = rf"(c) Relative error $|\hat{{{symbol}}}-{symbol}|/|{symbol}|$"
            err_clabel = "relative error"
        else:
            err = np.abs(pred_raw - true_raw)
            err_title = rf"(c) Absolute error $|\hat{{{symbol}}}-{symbol}|$"
            err_clabel = rf"$|\hat{{{symbol}}}-{symbol}|$"

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
        c0 = axes[0].contourf(bg["g1"], bg["g2"], true_d, levels=18, cmap="viridis",
                              vmin=vmin, vmax=vmax)
        plot._title(axes[0], f"True/FOM functional ${symbol}$")
        axes[0].set_title("(a) True/FOM functional", fontsize=9, pad=3)
        fig.colorbar(c0, ax=axes[0], shrink=0.85, label=clabel)

        c1 = axes[1].contourf(bg["g1"], bg["g2"], pred_d, levels=18, cmap="viridis",
                              vmin=vmin, vmax=vmax)
        axes[1].scatter(xy[:, 0], xy[:, 1], s=16, c="white", edgecolors="black",
                        linewidths=0.5, zorder=3)
        axes[1].set_title("(b) Fitted Gaussian-RBF surrogate "
                          f"({display_label(method)})",
                          fontsize=9, pad=3)
        fig.colorbar(c1, ax=axes[1], shrink=0.85, label=clabel)

        c2 = axes[2].contourf(bg["g1"], bg["g2"], err, levels=18, cmap="magma")
        axes[2].scatter(xy[:, 0], xy[:, 1], s=16, c="white", edgecolors="black",
                        linewidths=0.5, zorder=3)
        axes[2].set_title(err_title, fontsize=9, pad=3)
        fig.colorbar(c2, ax=axes[2], shrink=0.85, label=err_clabel)
        for ax in axes:
            ax.set_xlabel(r"$p_1$"); ax.set_ylabel(r"$p_2$")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        return self._save(fig, fname)
