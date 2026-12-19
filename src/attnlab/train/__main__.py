"""Command line: ``uv run python -m attnlab.train --config PATH [--set k=v ...] [--resume X]``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from attnlab.train.config import load_config
from attnlab.train.loop import train


def main(argv: Sequence[str] | None = None) -> int:
    """Train the run described by ``--config`` and print the path of its results JSON."""
    parser = argparse.ArgumentParser(
        prog="python -m attnlab.train",
        description="Train one run from a YAML config; override keys with --set dotted.key=value.",
    )
    parser.add_argument("--config", type=Path, required=True, help="path of the run's YAML file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="extend",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="override a config key, e.g. optim.lr=3e-4 train.max_steps=20 (values are YAML)",
    )
    parser.add_argument(
        "--resume",
        metavar="PATH|latest",
        default=None,
        help="continue from a checkpoint file, or from the newest one of this run ('latest'; "
        "a fresh start if there is none)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config, args.overrides)
    if args.resume is not None:
        cfg.resume_from = args.resume
    print(train(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
