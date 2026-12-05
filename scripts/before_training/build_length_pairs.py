#!/usr/bin/env python
"""Build verified length preference pairs (DPO rows) from sampled replies: per prompt, the shortest correct reply is
chosen and the longest rejected, on prompts the model solves at least ``--min_correct`` times."""

import argparse
import json

from halo.data.length_pairs import PairRule, run_length_pairs
from halo.log import configure_cli_logging


def parse_args() -> argparse.Namespace:
    defaults = PairRule()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help="JSONL with id, source, prompt (messages), tools (a JSON string or null), check, prompt_tokens and "
        "samples ({text, answer, tokens, think_tokens, closed, truncated}) per row.",
    )
    parser.add_argument("--output", required=True, help="JSONL of DPO rows (prompt, chosen, rejected, tools).")
    parser.add_argument("--min_correct", type=int, default=defaults.min_correct)
    parser.add_argument("--min_ratio", type=float, default=defaults.min_ratio)
    parser.add_argument("--min_gap", type=int, default=defaults.min_gap)
    parser.add_argument(
        "--max_length", type=int, default=defaults.max_length, help="The DPO run's max_length; longer pairs drop."
    )
    parser.add_argument(
        "--max_pairs", type=json.loads, default=None, help="Per-source cap as JSON, e.g. '{\"math\": 1000}'."
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    rule = PairRule(args.min_correct, args.min_ratio, args.min_gap, args.max_length)
    run_length_pairs(args.input, args.output, rule, args.max_pairs, args.seed)


if __name__ == "__main__":
    main()
