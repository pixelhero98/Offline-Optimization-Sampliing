"""Command-line stages for a single backbone, solver and NFE budget."""

import argparse
import json
from pathlib import Path

from filelock import FileLock, Timeout

from .collection import collect, score, train
from .data import Run, prepare
from .evaluation import evaluate_vbench, report
from .references import METHODS


def main():
    parser = argparse.ArgumentParser(prog="coda")
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, description in {
        "prepare": "Freeze prompt splits and reference assignments",
        "collect": "Generate matched media from a frozen model",
        "score": "Measure each generated comparison group",
        "fit": "Fit and select both networks from offline evidence",
        "vbench": "Evaluate the locked video pairs with VBench",
        "report": "Export validated observations and paired metrics",
    }.items():
        command = stages.add_parser(name, help=description)
        command.add_argument("--run", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--prompts", type=Path, required=True)
            command.add_argument(
                "--reference-method",
                choices=METHODS,
                help="Override the reference design for a new run (default: family)",
            )
        if name in ("collect", "score"):
            command.add_argument("--assets", type=Path, required=True)
            command.add_argument(
                "--test", action="store_true", help="Use the frozen policy on locked prompts"
            )
        if name == "fit":
            command.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(args.run / ".run.lock", timeout=0):
            execute(args, parser)
    except Timeout:
        parser.error("Another process is already using this run directory")


def execute(args, parser):
    if args.stage == "prepare":
        prepare(args.run, args.config, args.prompts, reference_method=args.reference_method)
        return
    run = Run(args.run)
    if args.stage == "collect":
        collect(run, args.assets, args.test)
    elif args.stage == "score":
        score(run, args.assets, args.test)
    elif args.stage == "fit":
        train(run, args.device)
    elif args.stage == "vbench":
        if not run.settings.video:
            parser.error("VBench requires a video run")
        evaluate_vbench(run)
    else:
        print(json.dumps(report(run), indent=2))


if __name__ == "__main__":
    main()
