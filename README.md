# Adaptive versus non-adaptive sampling for Gaussian-RBF surrogates

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21959822.svg)](https://doi.org/10.5281/zenodo.21959822)

This repository reproduces every number, table and figure of the paper below. It
contains the sampling framework (nine design-of-experiments strategies on one
weakly regularised Gaussian-RBF surrogate, five benchmark problems, seven
problem–quantity-of-interest combinations, thirty replicates each), the frozen
replicate-level records the paper was written from, and a four-command interface
that rebuilds the published tables and figures from those records or re-runs any
slice of the experiment from scratch.

> O. M. Shchepanchuk and M. V. Shcherbatyy,
> *Adaptive versus non-adaptive sampling for Gaussian-RBF surrogates: a
> replicated benchmark across analytical and differential-equation models*,
> Faculty of Applied Mathematics and Informatics, Ivan Franko National
> University of Lviv, 2026. Manuscript submitted to the *Journal of Applied and
> Numerical Analysis*. UDC 519.6; MSC 65D12, 65D05, 65D15, 62K05, 65N06.

---

## Contents

```
cli.py               the only entry point: run / campaign / analyze / figures
requirements.txt     pinned versions the published results were produced with
LICENSE              MIT

data/                frozen replicate-level records (read-only, never written to)
  primary/           30-seed random-validation and grid-stress records for the
                     eight-method comparison, the ten-seed Kriging backbone
                     records, the seed-0 design history, provenance.json
  sensitivity/       Heat scoring-parameter and target-transform campaigns,
                     sequential-maximin replicates, candidate-pool geometry
  pool_sensitivity/  2S-RD-4P candidate-pool expansion (Nc = 16000) campaign
  validation/        2S-RD-4P 8192-point scrambled-Sobol validation campaign
  diagnostics/       small development diagnostics cited in the discussion
                     (beta-blend sweep, acquisition-overhead timing)

src/surrogatelab/
  surrogates/        RBFSurrogate (the study surrogate) and KrigingSurrogate
  sampling/          space-filling, sequential maximin and greedy samplers
  problems/          Branin, Heat, Graetz, the two-species reaction-diffusion
  pipeline/          run spec, problem suite, equal-budget driver, endpoint
                     statistics, main-text figure panels
  sensitivity/       the two Heat campaigns (audit, smoke gate, runner)
  pool_sensitivity/  the candidate-pool campaign
  robustness/        permutation statistics, attainment, Sobol validation
  paper/             the CLI surface: naming, workspace, runner, tables,
                     figures, campaigns, extras
  metrics.py fem.py plotting.py figstyle.py labels.py provenance.py

results/             everything the CLI writes (git-ignored, safe to delete)
```

`data/` is never modified. At the start of every command its contents are copied
into `results/` under the layout the analysis code reads, so deleting `results/`
always returns the repository to its shipped state.

---

## Installation

Python 3.12 (the reference environment is CPython 3.12.3).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No installation of the package itself is needed: `cli.py` puts `src/` on the
import path. All paths in the repository are relative to the repository root, so
run the commands from there.

Check the installation with the two post-processing commands, which need no
forward-model solves and finish in well under a minute:

```bash
python cli.py analyze      # rebuilds all nine numbered tables
python cli.py figures      # rebuilds all ten publication figures
```

---

## Command-line interface

```
python cli.py run       --problem {branin,heat,graetz,rd_2p,rd_4p}
                        [--qoi {psi,psi1,psi2}]
                        --strategy {random,lhs,halton,maximin,p_greedy,
                                    nn_loo,beta_nn_loo_p,mepe,eigf}
                        [--seeds 0-29]
python cli.py run --all [--seeds 0-29]
python cli.py campaign  {epsilon-sensitivity,transform-sensitivity,
                         pool-sensitivity,validation-robustness} [--max-units N]
python cli.py analyze   [--extras]
python cli.py figures   [--only 6.1 | --extras]
```

Scientific settings are deliberately **not** command-line options. The protocol
constants live in `src/surrogatelab/pipeline/spec.py` and on the `Problem`
classes; the command line only selects which slice of that protocol to execute.
The three remaining options are operational, not scientific: `--seeds` selects
replicates, `--max-units` checkpoints a long campaign, `--only` picks one
figure (`--extras` cannot be combined with `--only`). Every subcommand also
accepts `--results-dir DIR` to write somewhere other than `results/`.

### `run` — one problem × QoI × strategy

Runs the frozen equal-budget protocol for one cell of the design and writes
`results/runs/<problem>_<qoi>_<strategy>/results.csv`. `--qoi` may be omitted
where the problem defines only one (`psi` for Branin, Heat and Graetz); it is
required for `rd_2p` and `rd_4p`, which have `psi1` and `psi2`. For Heat and
Graetz the same designs are additionally re-scored on the full-factorial grid
and written to `grid_stress_results.csv` alongside.

Because every design depends on nothing but the strategy and the seed, one slice
reproduces exactly the rows the full campaign wrote for it. When a frozen record
for the slice is shipped, `run` compares the two cell by cell and prints the
agreement in significant digits.

```bash
# reproduce a single replicate and check it against the frozen record
python cli.py run --problem heat --strategy mepe --seeds 0

# the full 30-replicate column of Table 6.1 for one strategy
python cli.py run --problem graetz --strategy beta_nn_loo_p --seeds 0-29

# a subset of seeds, and a two-QoI problem
python cli.py run --problem rd_4p --qoi psi2 --strategy p_greedy --seeds 0,7,13

# the COMPLETE primary comparison: all 63 slices, every strategy, every seed
python cli.py run --all
```

`run --all` executes all 63 problem–QoI–strategy slices in sequence and prints
an explicit warning first: with all 30 seeds it takes on the order of a **day**
on one core, dominated by the two reaction-diffusion problems (Branin, Heat and
Graetz together finish within about an hour). It is safe to interrupt — slices
whose stored output already covers the requested seeds are skipped on re-run —
and each slice is checked against its frozen record as it completes, with an
aggregate agreement summary written to `results/runs/full_run_summary.json`.

The strategy names map onto the paper as follows.

| `--strategy` | paper | selection principle |
|---|---|---|
| `random` | Random | uniform pseudorandom, nested prefixes |
| `lhs` | LHS | Latin hypercube (`random-cd`), regenerated per budget |
| `halton` | Halton | scrambled Halton sequence, nested prefixes |
| `maximin` | sequential maximin | nested response-independent farthest point |
| `p_greedy` | *P*-greedy | largest regularised power-function proxy |
| `nn_loo` | NN-LOO greedy proxy | largest nearest-neighbour LOO-residual proxy |
| `beta_nn_loo_p` | β-NN-LOO/*P* proxy | log blend of the two at β = 0.5 |
| `mepe` | MEPE | RBF-adapted maximum expected prediction error |
| `eigf` | EIGF | RBF-adapted expected improvement for global fit |

### `campaign` — the four sensitivity campaigns

Each campaign writes only inside its own subdirectory of `results/` and reads
the frozen primary records read-only. Neither Heat campaign starts until its
protocol audit and its isolated smoke gate pass; the smoke gate re-runs frozen
replicates and requires agreement to 1e-12, so a campaign cannot silently run on
drifted code. Both are checkpointed per unit and resumable — re-run the command
to continue, or use `--max-units N` to stop after N new units.

```bash
python cli.py campaign epsilon-sensitivity      # Heat, eps_score in {0.5, 1, 2}
python cli.py campaign transform-sensitivity    # Heat, g = psi vs g = log psi
OMP_NUM_THREADS=4 python cli.py campaign pool-sensitivity   # 2S-RD-4P, Nc = 16000
python cli.py campaign validation-robustness    # 2S-RD-4P, Sobol 8192
```

`pool-sensitivity` was frozen at four BLAS threads and its audit enforces that,
so export `OMP_NUM_THREADS=4` before running it.

Because every command refreshes `results/` from `data/`, a campaign also keeps
its own aggregate under `results/recomputed/`, where the shipped record never
displaces it, and prints how far the two agree. The figures and tables are
always drawn from the shipped record, so a partially completed campaign can
never quietly replace a published curve.

### `analyze` and `figures` — pure post-processing

Neither solves a forward model. `analyze` rebuilds every numbered table from the
replicate-level CSVs, writes one tidy CSV per table into `results/tables/`, and
renders all of them in the paper's own layout to
`results/tables/paper_tables.txt` (also printed to the terminal). `figures`
rebuilds the ten publication figures into `results/figures/` under exactly the
file names the manuscript uses; `--only` rebuilds a single one.

```bash
python cli.py analyze
python cli.py figures
python cli.py figures --only 6.1
```

The two Graetz panels (Figures 6.7 and 6.8) additionally evaluate the reference
functional on a 60 × 60 display grid. That is a deterministic evaluation of the
benchmark itself, not part of any experiment, and takes a few seconds.

---

## Every table and figure

| Paper | Command | Output file |
|---|---|---|
| Table 6.1 final-budget NRMSE, nine strategies | `python cli.py analyze` | `results/tables/table_6_1_endpoint_nrmse.csv` |
| Table 6.2 best error reduction versus LHS | `python cli.py analyze` | `results/tables/table_6_2_error_reduction_vs_lhs.csv` |
| Table 6.3 tolerance attainment | `python cli.py analyze` | `results/tables/table_6_3_attainment.csv` |
| Table 6.4 Heat attainment at three thresholds | `python cli.py analyze` | `results/tables/table_6_4_heat_attainment_thresholds.csv` |
| Table 6.5 candidate-pool geometry | `python cli.py analyze` | `results/tables/table_6_5_candidate_pool_geometry.csv` |
| Table 6.6 final-budget grid-stress NRMSE | `python cli.py analyze` | `results/tables/table_6_6_grid_stress_endpoint.csv` |
| Table 6.7 ten-seed RBF/Kriging backbones | `python cli.py analyze` | `results/tables/table_6_7_backbone_comparison.csv` |
| Table A.1 paired endpoint statistics vs LHS | `python cli.py analyze` | `results/tables/table_A1_paired_endpoint_statistics.csv` |
| Table A.2 paired/unpaired disagreements | `python cli.py analyze` | `results/tables/table_A2_paired_unpaired_disagreements.csv` |
| Figure 3.1 sampling workflow | `python cli.py figures --only 3.1` | `results/figures/workflow.pdf` |
| Figure 6.1 NRMSE versus training budget | `python cli.py figures --only 6.1` | `results/figures/main_convergence_random_validation.pdf` |
| Figure 6.2 attainment rate versus budget | `python cli.py figures --only 6.2` | `results/figures/attainment_curves.pdf` |
| Figure 6.3 scoring-parameter sensitivity | `python cli.py figures --only 6.3` | `results/figures/epsilon_sensitivity_convergence.pdf` |
| Figure 6.4 target-transform sensitivity | `python cli.py figures --only 6.4` | `results/figures/transform_sensitivity_convergence.pdf` |
| Figure 6.5 paired change from a larger pool | `python cli.py figures --only 6.5` | `results/figures/paired_delta_vs_budget.pdf` |
| Figure 6.6 grid-stress NRMSE versus budget | `python cli.py figures --only 6.6` | `results/figures/main_grid_stress_heat_graetz.pdf` |
| Figure 6.7 sequential Graetz designs | `python cli.py figures --only 6.7` | `results/figures/main_graetz_sequence_adaptive_seed0.pdf` |
| Figure 6.8 Graetz reference/surrogate/error | `python cli.py figures --only 6.8` | `results/figures/main_graetz_true_surrogate_error_MEPE_seed0_n120.pdf` |
| Figure B.1 NRMSE versus validation size | `python cli.py figures --only B.1` | `results/figures/rd4d_validation_size_sensitivity.pdf` |

`python cli.py analyze` writes all nine tables in one pass; `python cli.py
figures` writes all ten figures in one pass. Both also write the intermediate
replicate-level statistics the tables are read off:
`results/tables/final_nrmse_seed_level.csv` (per-seed endpoint NRMSE),
`results/tables/final_nrmse_pairwise_stats.csv` (the paired Wilcoxon family),
`results/robustness/final_nrmse_unpaired_sensitivity.csv` (the independent
permutation family) and `results/robustness/attainment_by_budget.csv`.

To regenerate the underlying replicate records rather than post-process them,
use `run` for the nine strategies of the primary comparison and `campaign` for
the four sensitivity studies. One record has no re-run path: Table 6.7 compares
the study's Gaussian-RBF surrogate against an ordinary-Kriging backbone over ten
seeds, and that backbone is a diagnostic rather than one of the paper's nine
strategies, so the table is derived from the shipped
`data/primary/*_kriging_surrogate_results.csv` records and the CLI exposes no
command that re-solves them.

---

## The protocol

One equal-budget comparison: every strategy receives the same number of
forward-model evaluations, and accuracy is physical-scale
NRMSE = RMSE / std(ψ) on a held-out validation design.

| Setting | Value |
|---|---|
| Design seeds | 0–29 (thirty replicates) |
| Candidate-pool seed | 1000 + design seed |
| Candidate-pool size *N*<sub>c</sub> | 4000 (16000 in the pool-sensitivity campaign) |
| Minimum spacing (blocking radius) | 0.01 in the normalised parameter cube |
| Initial design | optimised LHS, 5 points, snapped to the candidate pool |
| Validation design | *N*<sub>val</sub> = 2000 uniform-random points, seed 0 |
| Kernel | Gaussian, nugget η = 1e-10 |
| Evaluation shape parameter ε | Rippa LOO-RMS over 28 log-spaced values in [1e-1, 10^1.3], reselected at every fit |
| Scoring shape parameter ε_score | fixed at 1 (varied only in the epsilon-sensitivity campaign) |
| Statistics | paired two-sided Wilcoxon signed-rank (`zero_method="wilcox"`) and independent two-sample permutation on the median difference, 9999 resamples, seed 0; Holm step-down within each problem/QoI over the ten adaptive-versus-baseline comparisons; Cliff's δ; percentile-bootstrap 95 % CIs, 9999 resamples, seed 0 |

The validation design depends only on the problem, its size and the validation
seed, so it is identical across strategies and replicates. The candidate pool
varies per replicate (seed 1000 + design seed) so the per-seed bands reflect
genuine variability rather than one fixed pool.

| Benchmark | `--problem` | *n*<sub>p</sub> | QoIs | budgets | τ | grid-stress τ | fitted target |
|---|---|---|---|---|---|---|---|
| Branin | `branin` | 2 | ψ | 5:5:60 | 0.05 | — | *g* = ψ |
| Heat | `heat` | 2 | ψ | 5:5:120 | 0.10 | 0.20 | *g* = log ψ |
| Graetz | `graetz` | 2 | ψ | 5:5:120 | 0.10 | 0.20 | *g* = log ψ |
| 2S-RD-2P | `rd_2p` | 2 | ψ₁, ψ₂ | 5:5:60 | 0.10 | — | *g* = log ψ |
| 2S-RD-4P | `rd_4p` | 4 | ψ₁, ψ₂ | 10:10:150 | 0.10 | — | *g* = log ψ |

`a:h:b` denotes every budget from `a` to `b` in steps of `h`. The grid-stress
tolerance applies only to the secondary full-factorial corner test, which is
reported for the two boundary-layer problems.

---

## Reading the CSVs

Internal identifiers key every stored file and are never renamed at those sites;
the manuscript labels are applied only when a table or figure is rendered.

| Internal | Paper |
|---|---|
| `Branin`, `Heat`, `Graetz` | Branin, Heat, Graetz |
| `RD-2D`, `RD-4D` | 2S-RD-2P, 2S-RD-4P |
| QoI `f`, `q` | ψ |
| QoI `J`, `J2` | ψ₁, ψ₂ |
| `f-greedy` | NN-LOO greedy proxy |
| `β-greedy(β=0.5)` | β-NN-LOO/*P* proxy |
| `sequential-maximin` | sequential maximin |

### `data/primary/{branin,heat,graetz,rd_2d,rd_4d}_surrogate_results.csv`

One row per (QoI, strategy, seed, budget) — the primary random-validation
record, 5760 rows for a one-QoI problem over 24 budgets.

| Column | Meaning |
|---|---|
| `problem`, `qoi`, `sampler`, `seed`, `n` | the experimental cell: benchmark, QoI, strategy, design seed 0–29, training budget |
| `n_test` | validation-design size (2000 throughout) |
| `nrmse` | **the headline metric**: RMSE / std(ψ) on the validation design, physical scale |
| `rmse`, `mse`, `mae` | root-mean-square, mean-square and mean absolute error, physical scale |
| `mre` | mean relative error, `|err| / max(1, |ψ|)` |
| `max_ae`, `i_max_ae` | worst absolute error and the index of the validation point attaining it |
| `max_re`, `i_max_re` | worst relative error and its validation-point index |
| `eps_used` | shape parameter the Rippa LOO criterion selected for this fit |
| `cond_kernel` | condition number of the unregularised kernel matrix Φ |
| `cond_regularized` | condition number of Φ + ηI, the matrix actually solved |
| `backbone` | `rbf` here, `kriging` in the `*_kriging_*` files |
| `failed` | `True` if the fit raised; `False` for every shipped row |

`*_grid_stress_results.csv` has the identical schema for the same designs
re-scored on the full-factorial corner grid (Heat and Graetz only).
`*_kriging_surrogate_results.csv` is the ten-seed ordinary-Kriging backbone
diagnostic behind Table 6.7; `eps_used`, `cond_kernel` and `cond_regularized`
are not defined for it and are stored as `NaN`.

### `data/primary/design_history.csv`

The seed-0 point sets the design-growth and response-surface figures are drawn
from — one row per placed point, never rebuilt at figure time.

| Column | Meaning |
|---|---|
| `problem`, `qoi`, `method`, `seed`, `n_max` | the design this point belongs to |
| `point_order` | 0-based acquisition order within the design |
| `is_initial`, `is_added` | whether the point came from the 5-point initial design or was acquired |
| `p1`–`p4` | normalised parameter coordinates (`NaN` beyond the problem's dimension) |
| `y_value` | the forward-model QoI at that point |
| `candidate_pool_seed`, `candidate_pool_size`, `min_distance` | the pool the point was drawn from |
| `initial_design_seed` | the design seed |
| `log_transform` | whether the surrogate was fitted to log ψ |
| `backbone` | scoring surrogate the design was grown on (`rbf` throughout) |
| `nesting` | `nested` or `independent`, verified against the sampler |
| `source_run_commit` | commit of the original run that produced the record; it belongs to the development history and is not a commit of this repository |

### `data/sensitivity/`

`epsilon_sensitivity_results.csv` and `transform_sensitivity_results.csv` carry
the primary schema plus the campaign columns: `experiment`, `epsilon_score`
(0.5, 1 or 2), `log_transform` (the fitted target), `candidate_pool_seed`,
`candidate_pool_size`, `minimum_distance`, `design_sha256` (SHA-256 of the
design array, so a trajectory can be compared without comparing errors) and
`log_nrmse` (NRMSE computed on the log scale, reported for context — the paper
uses the physical-scale `nrmse`). In both files the reference arm (ε_score = 1,
respectively *g* = log ψ) is the frozen primary Heat record, so the two arms are
directly comparable. `sequential_maximin_results.csv` uses the same schema with
`method = sequential-maximin` across all five benchmarks and seven QoIs.

`heat_attainment_final_budget.csv` gives `n_attained` of `n_total` replicates at
each `threshold` for the Heat endpoint (`budget = 120`).
`candidate_pool_geometry_{summary,by_seed}.csv` report, per parameter
dimension, the distance from independent probe points to the nearest candidate
(`probe_distance_median`, `_p95`, `_max`) and the fraction of pool points whose
nearest neighbour falls inside the 0.01 blocking radius.

### `data/pool_sensitivity/`

`Nc16000_results.csv` repeats the primary schema for the expanded pool and adds
`frozen_pool_prefix_size`, `pool_prefix_byte_equal` and `initial_design_equal`
(the expanded pool's first 4000 rows reproduce the frozen pool byte for byte and
the initial design is unchanged), plus
`selected_new_count_post_initial` / `selected_new_fraction_post_initial` — how
much of the design came from candidates that did not exist at *N*<sub>c</sub> =
4000. `paired_Nc4000_vs_Nc16000_all_budgets.csv` is the replicate-paired join:
`nrmse_Nc4000`, `nrmse_Nc16000`, `paired_delta_nrmse` (expanded minus frozen,
negative favours the larger pool) and `paired_relative_change`.
`endpoint_paired_effects.csv`, `endpoint_attainment.csv` and
`endpoint_ranking_stability.csv` summarise those pairs at the final budget.

### `data/validation/`

`rd4d_validation_points.csv` is the shared 8192-point scrambled-Sobol design and
`rd4d_validation_truth.csv` its forward-model QoI values, so the campaign can be
re-analysed without an hour of solves. `rd4d_validation_size_sensitivity.csv`
holds one row per (QoI, method, seed, `validation_size` ∈ {1024, 2048, 4096,
8192}) with the recomputed `nrmse`, `rmse`, `epsilon_selected` and
`training_budget`; `rd4d_validation_robustness_summary.csv` adds the per-method
medians, the rank against the 2000-point design, Spearman rank correlations and
the Holm-adjusted paired and unpaired *p*-values versus LHS and Random.

---

## Expected runtimes

Measured on one core of a desktop CPU with the pinned environment. Forward-model
cost dominates. Branin, Heat and Graetz solve in well under a millisecond; one
reaction-diffusion solve takes about 0.5 s, so what matters there is how many
distinct parameter points a strategy asks for. Both reaction-diffusion QoIs come
out of the same solve, and solves are cached under `results/cache/`, so the
first `rd_2p` or `rd_4p` command pays 2000 solves for the shared validation
design (about 17 min) and every later command on that problem reuses them.

The nested strategies — Random, Halton, sequential maximin and the five adaptive
criteria — grow one design up to the largest budget, so a replicate costs
`n_max` solves. LHS regenerates a fresh design at every budget, so a replicate
costs the sum of the budget grid: 390 solves on `rd_2p` and 1200 on `rd_4p`.

| Command | Wall clock |
|---|---|
| `analyze` | ~15 s |
| `figures` (all ten) | ~16 s |
| `run --problem branin … --seeds 0` | ~1 s |
| `run --problem heat … --seeds 0` | ~3 s |
| `run --problem graetz … --seeds 0` | ~4 s |
| `run --problem rd_2p … --seeds 0`, first command on the problem | ~20 min (measured 1224 s) |
| `run --problem rd_4p … --seeds 0`, first command on the problem | ~18 min (measured 1101 s) |
| `run --problem rd_2p … --seeds 0`, cache warm, nested strategy | ~40 s (measured 41 s) |
| `run --problem rd_4p … --seeds 0`, cache warm, nested strategy | ~1 min (measured 46 s) |
| `run --problem {branin,heat,graetz} --seeds 0-29` | 1–3 min per strategy |
| `run --problem rd_2p --seeds 0-29`, nested strategy | ~20 min (after the first 17) |
| `run --problem rd_2p --seeds 0-29`, LHS | ~2 h |
| `run --problem rd_4p --seeds 0-29`, nested strategy | ~40 min (after the first 17) |
| `run --problem rd_4p --seeds 0-29`, LHS | ~5 h |
| `run --all --seeds 0-29` (complete primary comparison) | on the order of a day |
| `figures --extras`, first run | ~6 min (reaction-diffusion display grid), then ~1 min |
| `analyze --extras` | ~30 s on top of `analyze` |
| `campaign epsilon-sensitivity` | seconds of gates, then ~15 min for 300 units |
| `campaign transform-sensitivity` | seconds of gates, then ~10 min for 240 units |
| `campaign pool-sensitivity` | several hours for 360 units at *N*<sub>c</sub> = 16000 |
| `campaign validation-robustness` | ~70 min for the 8192-point truth, then minutes |

Reproducing the complete primary comparison — five problems, seven problem–QoI
combinations, nine strategies, thirty replicates — is dominated by the two
reaction-diffusion problems, and by LHS within them, so budget of the order of a
day on one core. Everything else finishes in minutes.

---

## Supplementary outputs (not in the paper)

The study computed more views of the same records than the paper prints.
`analyze --extras` and `figures --extras` rebuild a curated supplementary set
under `results/extras/`, kept strictly apart from the numbered tables and
figures so nothing in `results/tables/` or `results/figures/` can be mistaken
for it. Everything is derived from the shipped records; the only computation
is the deterministic display-grid background of the placement and sequence
panels (the reaction-diffusion grid costs a few minutes once, then lives in
`results/cache/`).

| Output | Content |
|---|---|
| `extras/figures/convergence_{slug}_{qoi}.pdf` (7) | per-problem NRMSE convergence, all nine strategies including sequential maximin |
| `extras/figures/placement_{slug}_{qoi}_seed0_n{n}.pdf` (4) | final point placement of the eight original strategies over the reference field |
| `extras/figures/sequence_{heat,rd_2d}_*_seed0.pdf` (2) | design growth of the five adaptive criteria (the paper prints only the Graetz variant, Figure 6.7) |
| `extras/figures/heat_attainment_ecdf.pdf` | empirical CDF of the Heat endpoint NRMSE behind Table 6.4 |
| `extras/figures/rbf_vs_kriging_{slug}_{qoi}.pdf` (7) | the ten-seed backbone convergence curves behind Table 6.7 |
| `extras/figures/conditioning_median.pdf` | median kernel-matrix condition number versus budget |
| `extras/figures/beta_sweep.pdf` | the three-seed β-blend diagnostic cited in the results discussion |
| `extras/tables/n_star_ladder.csv` | n*(τ) at τ ∈ {0.05, 0.10, 0.15, 0.20}, all nine strategies |
| `extras/tables/n_star_censoring_sensitivity.csv` | the 15-of-30 censoring rule re-evaluated at thresholds 15, 18 and 24 |
| `extras/tables/conditioning_summary.csv` | median/maximum cond(Φ) and cond(Φ + ηI) per problem and strategy |

Two small development diagnostics that the discussion cites qualitatively are
shipped as frozen records under `data/diagnostics/`:
`beta_greedy_sweep.csv` (the three-seed β ∈ {0, 0.25, 0.5, 0.75, 1} sweep on
2S-RD-2P/ψ₂; columns `kind` = nrmse, `sampler` = the β label plus P-greedy and
NN-LOO reference runs, `seed`, `n`, `value`) and `adaptive_overhead_timing.csv` (per problem/strategy: mean
forward-solve time, per-run surrogate-fit / acquisition-scoring cost, and the
overhead-to-forward-cost ratio). The replicate-level statistics behind the
appendix — including the paired family against Random, not only against LHS —
are written by every `analyze` run as
`results/tables/final_nrmse_pairwise_stats.csv` and
`results/robustness/final_nrmse_unpaired_sensitivity.csv`.

---

## Extending the framework

The framework separates problems, strategies and the protocol, so either of
the first two can be added without touching the other.

**A new benchmark problem.** Subclass `Problem`
(`src/surrogatelab/problems/base.py`) in a new module or alongside the
existing ones: define `name`, `param_names`, `bounds` (physical box, mapped to
the unit cube internally), `qoi_names`, and `evaluate(mu) -> dict` returning
every QoI at one physical parameter point. Give it the per-problem protocol
fields the pipeline reads — `default_budgets`, `default_tolerance` and
`qoi_positive_multiscale` (which drives the log-transform choice) — re-export
it in `problems/__init__.py`, and append it to
`production_problems()` in `src/surrogatelab/pipeline/protocol.py`. To expose
it on the command line, add its name to `PROBLEM`, `QOI` and `SLUG` in
`src/surrogatelab/paper/naming.py`. If the forward model is costly, implement
the `load_cache`/`save_cache` pair (see `ReactionDiffusionProblem`) and the
runner will persist its evaluations automatically. Note that `run` compares
against the frozen records only for the five shipped problems; a new problem
simply runs without a comparison.

**A new sampling strategy.** Subclass `Sampler` (one-shot designs) or
`GreedySampler` (sequential designs scored through the surrogate's
`power_function`/`loo_residuals` hooks) in `src/surrogatelab/sampling/`,
decorate it with `@register_sampler`, give it a fixed colour/line-style/marker
in `figstyle.STRATEGY_STYLE`, a display label in `labels.py` if its internal
name differs from the published one, and a command-line name in
`paper/naming.py::STRATEGY`. A `GreedySampler` subclass only implements
`score(context)`; the shared build loop already enforces the candidate pool,
the blocking radius and the nested-design bookkeeping, so a new criterion is
automatically run under the identical protocol as the published nine.

---

## Numerical reproducibility

`run` compares every recomputed cell against the frozen record and reports the
agreement in significant digits. On the primary records the agreement is limited
only by the decimal precision the CSVs were written at: reruns match to 14–15
significant digits, and cells whose stored decimal string is the full
round-trip representation match bit for bit.

One regime is more delicate. At the largest budgets of Heat, Graetz and
2S-RD-4P the Gaussian kernel matrix reaches condition numbers of order
1e17–1e19 even after the η = 1e-10 nugget, so the linear solve there becomes
sensitive to the exact order of floating-point operations inside the BLAS.
Rerunning such a replicate still reproduces the design byte for byte — the
stored `design_sha256` values match exactly — but its NRMSE can differ in the
sixth significant digit at budgets *n* ≥ 100. That is four orders of magnitude
below the seed-to-seed spread and below the last decimal the paper prints, so
no reported value moves; it is a property of interpolating at those budgets
rather than of a particular machine.

Concretely, a complete `run --all --seeds 0` compares 1026 cells: 59 of the
63 slices agree with their frozen records to 14–16 significant digits (many
cells bitwise), and the four sequential-maximin slices that reach *n* ≥ 100 on
Heat, Graetz and 2S-RD-4P bottom out at 5.0–6.7 digits with a maximum absolute
NRMSE difference of 1.8e-6.

---

## Citation

```bibtex
@article{ShchepanchukShcherbatyy2026,
  author  = {Shchepanchuk, O. M. and Shcherbatyy, M. V.},
  title   = {Adaptive versus non-adaptive sampling for {G}aussian-{RBF}
             surrogates: a replicated benchmark across analytical and
             differential-equation models},
  journal = {Journal of Applied and Numerical Analysis},
  year    = {2026},
  note    = {Manuscript submitted}
}
```

Every release of this repository is archived on Zenodo; the concept DOI
[10.5281/zenodo.21959822](https://doi.org/10.5281/zenodo.21959822) always
resolves to the latest archived version
([10.5281/zenodo.21959823](https://doi.org/10.5281/zenodo.21959823) is v1.0.0).

## License

MIT — see [LICENSE](LICENSE). Please cite the paper above if you use this code
or the records in `data/`.
