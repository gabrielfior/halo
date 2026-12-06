#!/usr/bin/env python
"""Check training data against eval sets before training: flags every training prompt that is an exact or near
duplicate of an eval item, or the same problem with other numbers (a sibling), and writes the flags as JSON."""

import argparse
from pathlib import Path

from halo.data.decontamination import RULE, run_overlap_check
from halo.log import configure_cli_logging


def _paths_by_name(values: list[str]) -> dict[str, str]:
    """``name=path`` or a bare path, named by its file stem."""
    named = {}
    for value in values:
        name, _, path = value.rpartition("=")
        named[name or Path(path).stem] = path
    if len(named) != len(values):
        raise SystemExit(f"two files share a name in {values}: name them as name=path")
    return named


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Overlap rule: {RULE}.")
    files = (
        "JSONL files, each as name=path or a bare path; a row's prompt is its problem, prompt or first user message."
    )
    parser.add_argument("--training", nargs="+", required=True, help=f"Training {files}")
    parser.add_argument("--eval", nargs="+", required=True, help=f"Eval {files}")
    parser.add_argument("--output", required=True, help="JSON report: the rule, row counts and every flagged pair.")
    return parser.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    run_overlap_check(_paths_by_name(args.training), _paths_by_name(args.eval), args.output)


if __name__ == "__main__":
    main()
