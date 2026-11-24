"""Command line: ``movedminds fetch | run | judge | e8 | figures | summarize``.

``judge`` and ``figures`` are passed on, with their remaining arguments, to
``movedminds.judges.main`` and ``movedminds.figures.main``; the model libraries are
imported only when a command needs them.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys

DISPATCH = {"judge": "judges", "figures": "figures"}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="movedminds",
        description="What a persuasion score measures: a reanalysis of a public dataset "
                    "of arguments and human ratings.",
        epilog="Other commands: `movedminds judge ...` and `movedminds figures` (each has "
               "its own --help).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download the dataset into data/")
    fetch.add_argument("--data", default="data")

    run = commands.add_parser("run", help="run E1 to E7")
    run.add_argument("--out", default="results/")
    run.add_argument("--data", default="data")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--draws", type=int, default=None, help="bootstrap draws (default 2000)")
    run.add_argument("--sims", type=int, default=None,
                     help="simulations per cell in E4 (default 20000)")
    run.add_argument("--only", default=None, help="comma-separated subset, e.g. e1,e3")
    run.add_argument("--synthetic", action="store_true",
                     help="run on generated data with a known answer instead of the dataset")

    e8 = commands.add_parser("e8", help="baselines, and judges whose scores are on disk")
    e8.add_argument("--out", default="results/")
    e8.add_argument("--data", default="data")
    e8.add_argument("--seed", type=int, default=0)
    e8.add_argument("--draws", type=int, default=None)
    e8.add_argument("--threads", type=int, default=2)

    summarize = commands.add_parser("summarize", help="rebuild results/summary.json")
    summarize.add_argument("--out", default="results/")
    return parser


def _print_verdicts(summary: dict) -> None:
    for prediction in summary["predictions"]:
        print(f"prediction {prediction['id']}: {prediction['verdict']}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for variable in THREAD_VARIABLES:          # a shared machine: two threads unless told
        os.environ.setdefault(variable, "2")
    if argv and argv[0] in DISPATCH:
        module = importlib.import_module(f"movedminds.{DISPATCH[argv[0]]}")
        return module.main(argv[1:]) or 0

    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        from . import data

        path = data.fetch(args.data)
        df = data.load(args.data)
        print(f"{path}: {len(df)} rows, {df['claim_id'].nunique()} claims, "
              f"{df['arg_id'].nunique()} arguments")
        return 0
    if args.command == "run":
        from . import data, experiments, synth

        df = synth.make_dataset(args.seed) if args.synthetic else data.load(args.data)
        only = [n.strip() for n in args.only.split(",") if n.strip()] if args.only else None
        experiments.run_all(df, args.out, seed=args.seed,
                            draws=args.draws or experiments.DRAWS,
                            sims=args.sims or experiments.SIMS, only=only, verbose=True)
        _print_verdicts(experiments.summarize(args.out))
        print(f"wrote {args.out}")
        return 0
    if args.command == "e8":
        from pathlib import Path

        from . import data, experiments, judges

        df = data.load(args.data)
        baselines = judges.baseline_scores(df, data_dir=args.data, threads=args.threads)
        scores_dir = Path(args.out) / judges.SCORES_DIR
        scores_dir.mkdir(parents=True, exist_ok=True)
        baselines.round(6).to_csv(scores_dir / "baselines.csv")
        judge_scores = judges.read_judge_scores(args.out)
        scores = baselines.join(judge_scores, how="left")
        kinds = {c: "baseline" for c in baselines.columns}
        kinds.update({c: "judge" for c in judge_scores.columns})
        ctx = experiments.Context(df, seed=args.seed, draws=args.draws or experiments.DRAWS)
        result = {"experiment": "e8", "seed": args.seed, "bootstrap_draws": ctx.draws,
                  **experiments.e8(ctx, scores, kinds, list(judges.MODELS),
                                   subset=experiments.judge_subset(df))}
        experiments.write_json(Path(args.out) / "e8.json", result)
        _print_verdicts(experiments.summarize(args.out))
        print(f"wrote {args.out}")
        return 0
    if args.command == "summarize":
        from . import experiments

        _print_verdicts(experiments.summarize(args.out))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
