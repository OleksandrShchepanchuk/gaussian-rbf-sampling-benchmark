#!/usr/bin/env python3
"""Command-line entry point for the paper's experiments, tables and figures.

    run       one problem x QoI x strategy of the frozen equal-budget protocol
    campaign  one of the four sensitivity campaigns
    analyze   every numbered table, from the stored CSVs (no forward solves)
    figures   all ten publication figures, from the stored CSVs

Scientific settings are not command-line options. The protocol constants
(30 design seeds, candidate-pool seed 1000 + design seed, Nc = 4000, minimum
spacing 0.01, Gaussian kernel, nugget 1e-10, Rippa-LOO evaluation epsilon over
28 log-spaced values, 2000-point uniform-random validation design at seed 0)
live in ``surrogatelab.pipeline.spec.RunSpec``; the per-problem budgets,
tolerances and target transforms live on the ``Problem`` classes. The command
line only selects which slice of that protocol to execute.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from surrogatelab.paper.campaigns import CAMPAIGNS, run_campaign
from surrogatelab.paper.figures import FIGURES, build_figures
from surrogatelab.paper.naming import (
    PROBLEM, STRATEGY, default_qoi, parse_seeds,
)
from surrogatelab.paper.extras import build_extra_figures, build_extra_tables
from surrogatelab.paper.runner import run_full, run_slice
from surrogatelab.paper.tables import run_analysis


def _cmd_run(args: argparse.Namespace) -> int:
    if args.run_all:
        if args.problem or args.qoi or args.strategy:
            raise SystemExit(
                "--all runs every slice; do not combine it with "
                "--problem/--qoi/--strategy")
        run_full(parse_seeds(args.seeds), results_dir=args.results_dir)
        return 0
    if not args.problem or not args.strategy:
        raise SystemExit("run needs --problem and --strategy (or --all)")
    qoi = args.qoi or default_qoi(args.problem)
    run_slice(args.problem, qoi, args.strategy, parse_seeds(args.seeds),
              results_dir=args.results_dir)
    return 0


def _relativise(value, root: str):
    """Rewrite any path inside the repository as a repository-relative one."""
    if isinstance(value, dict):
        return {k: _relativise(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_relativise(v, root) for v in value]
    if isinstance(value, str) and value.startswith(root):
        return value[len(root):].lstrip("/")
    return value


def _cmd_campaign(args: argparse.Namespace) -> int:
    payload = run_campaign(args.name, results_dir=args.results_dir,
                           max_units=args.max_units)
    root = str(Path(__file__).resolve().parent)
    print(json.dumps(_relativise(payload, root), indent=2, ensure_ascii=False,
                     default=str))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    run_analysis(results_dir=args.results_dir)
    if args.extras:
        build_extra_tables(results_dir=args.results_dir)
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    if args.only and args.extras:
        raise SystemExit("--only rebuilds a single paper figure; "
                         "use --extras without --only")
    build_figures(args.only, results_dir=args.results_dir)
    if args.extras:
        build_extra_figures(results_dir=args.results_dir)
    return 0


def _add_results_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--results-dir", default=None, metavar="DIR",
        help="where to write (default: ./results)")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser (separate from main so tests can use it)."""
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Adaptive versus non-adaptive sampling for Gaussian-RBF "
                    "surrogates: reproduction entry point.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run", help="run one problem x QoI x strategy over a seed range")
    p_run.add_argument(
        "--all", action="store_true", dest="run_all",
        help="run all 63 problem x QoI x strategy slices of the primary "
             "protocol in sequence (LONG: about a day for seeds 0-29 on one "
             "core; resumable, completed slices are skipped)")
    p_run.add_argument("--problem", choices=list(PROBLEM))
    p_run.add_argument(
        "--qoi", default=None, choices=("psi", "psi1", "psi2"),
        help="quantity of interest; optional where the problem defines only "
             "one (psi for Branin, Heat and Graetz), required for rd_2p/rd_4p")
    p_run.add_argument("--strategy", choices=list(STRATEGY))
    p_run.add_argument(
        "--seeds", default="0-29", metavar="SPEC",
        help="design seeds within the frozen 0-29 protocol: "
             "'0', '0-29' or '0,3,7' (default: 0-29)")
    _add_results_flag(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_campaign = sub.add_parser(
        "campaign", help="run one of the four sensitivity campaigns",
        epilog="\n".join(f"  {name:<22} {text} ({size})"
                         for name, (text, size) in CAMPAIGNS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p_campaign.add_argument("name", choices=list(CAMPAIGNS))
    p_campaign.add_argument(
        "--max-units", type=int, default=None, metavar="N",
        help="stop after N newly attempted units and checkpoint; "
             "re-run the command to resume")
    _add_results_flag(p_campaign)
    p_campaign.set_defaults(func=_cmd_campaign)

    p_analyze = sub.add_parser(
        "analyze", help="rebuild every numbered table from the stored CSVs")
    p_analyze.add_argument(
        "--extras", action="store_true",
        help="also build the supplementary tables under results/extras/ "
             "(not part of the paper's numbered set; see README)")
    _add_results_flag(p_analyze)
    p_analyze.set_defaults(func=_cmd_analyze)

    p_figures = sub.add_parser(
        "figures", help="rebuild the ten publication figures from the stored CSVs",
        epilog="\n".join(f"  {number:<5} {name}"
                         for number, (name, _) in FIGURES.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p_figures.add_argument(
        "--only", default=None, metavar="NUMBER", choices=list(FIGURES),
        help="rebuild a single figure, e.g. --only 6.1 (default: all ten)")
    p_figures.add_argument(
        "--extras", action="store_true",
        help="also build the supplementary figures under results/extras/ "
             "(not part of the paper's numbered set; see README)")
    _add_results_flag(p_figures)
    p_figures.set_defaults(func=_cmd_figures)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
