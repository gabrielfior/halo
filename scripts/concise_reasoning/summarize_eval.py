"""Summarizes eval_concise.py records for the base, base + brevity instruction and trained rows over their seeds.

Reads <dir>/{base,trained}-seed<s>[-hint].jsonl (modal_eval.py's names). Per row and source it prints the accuracy
(mean and spread over seeds), reasoning and total tokens, and the reasoning spent on the problems the base solved at
every seed, so a row cannot look short by failing the hard problems.

    python scripts/concise_reasoning/summarize_eval.py <dir> [--json out.json]
"""

import argparse
import json
import statistics
from pathlib import Path

ROWS = {"base": ("base", ""), "base+instruction": ("base", "-hint"), "trained": ("trained", "")}


def _load(directory: Path, prefix: str, suffix: str) -> dict[int, list[dict]]:
    runs = {}
    for path in sorted(directory.glob(f"{prefix}-seed*{suffix}.jsonl")):
        seed = path.stem.removeprefix(f"{prefix}-seed").removesuffix(suffix)
        if seed.isdigit():
            runs[int(seed)] = [json.loads(line) for line in path.read_text().splitlines()]
    return runs


def summarize(directory: Path) -> dict:
    rows = {name: _load(directory, *parts) for name, parts in ROWS.items()}
    base = rows["base"]
    outcomes: dict[str, list[bool]] = {}
    for run in base.values():
        for r in run:
            outcomes.setdefault(r["id"], []).append(r["correct"])
    solved = {pid for pid, correct in outcomes.items() if all(correct)}
    summary = {"seeds": {name: sorted(runs) for name, runs in rows.items()}, "base_solved_every_seed": len(solved)}
    for name, runs in rows.items():
        for source in sorted({r["source"] for run in runs.values() for r in run}):
            per_seed = [[r for r in run if r["source"] == source] for run in runs.values()]
            accuracy = [sum(r["correct"] for r in rs) / len(rs) for rs in per_seed]
            flat = [r for rs in per_seed for r in rs]
            on_solved = [r["think_tokens"] for r in flat if r["id"] in solved]
            summary[f"{name}/{source}"] = {
                "n": len(per_seed[0]),
                "accuracy_mean": round(statistics.mean(accuracy), 4),
                "accuracy_by_seed": [round(a, 4) for a in accuracy],
                "think_tokens": round(statistics.mean(r["think_tokens"] for r in flat), 1),
                "total_tokens": round(statistics.mean(r["tokens"] for r in flat), 1),
                "think_tokens_on_base_solved": round(statistics.mean(on_solved), 1) if on_solved else None,
                "truncated": round(statistics.mean(r["truncated"] for r in flat), 4),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    summary = summarize(args.directory)
    print(f"seeds: {summary['seeds']}; problems the base solved at every seed: {summary['base_solved_every_seed']}")
    print(
        f"{'row':18s} {'source':6s} {'acc':>6s} {'by seed':>24s} {'think':>7s} {'total':>7s} {'think@solved':>12s} {'trunc':>6s}"
    )
    for key, s in summary.items():
        if "/" in key:
            row, source = key.split("/")
            print(
                f"{row:18s} {source:6s} {s['accuracy_mean']:6.3f} {str(s['accuracy_by_seed']):>24s} "
                f"{s['think_tokens']:7.0f} {s['total_tokens']:7.0f} {s['think_tokens_on_base_solved'] or 0:12.0f} "
                f"{s['truncated']:6.3f}"
            )
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
