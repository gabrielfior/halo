"""Re-grades eval_concise.py records written with --keep-text using Math-Verify, beside the eval's own checker.

Adds `correct_mv` to each record (a closed reply whose answer text Math-Verify matches to the gold answer) and prints,
per file and source, both accuracies and the share of replies that finished with a wrong answer under Math-Verify.

    uv run --no-project --python 3.12 --with 'math-verify[antlr4_13_2]==0.9.0' \
        python scripts/concise_reasoning/regrade.py --data dev.jsonl --out regraded/ base-seed0.jsonl trained-seed0.jsonl
"""

import argparse
import json
from pathlib import Path

from math_verify import parse, verify


def _solved(answer: str, gold: str) -> bool:
    return bool(answer) and verify(parse(f"${gold}$"), parse(answer))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("records", nargs="+", help="eval_concise.py output files written with --keep-text")
    parser.add_argument("--data", required=True, help="the eval jsonl the records came from, for the gold answers")
    parser.add_argument("--out", required=True, help="directory for the re-graded files, same names")
    args = parser.parse_args()
    gold = {r["id"]: r["answer"] for r in map(json.loads, Path(args.data).read_text().splitlines())}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in map(Path, args.records):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            r["correct_mv"] = r["closed"] and _solved(r["answer_text"], gold[r["id"]])
        (out / path.name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        for source in sorted({r["source"] for r in rows}):
            rs = [r for r in rows if r["source"] == source]
            summary[f"{path.stem}/{source}"] = {
                "n": len(rs),
                "accuracy_checker": round(sum(r["correct"] for r in rs) / len(rs), 4),
                "accuracy_math_verify": round(sum(r["correct_mv"] for r in rs) / len(rs), 4),
                "finished_wrong": round(sum(r["closed"] and not r["correct_mv"] for r in rs) / len(rs), 4),
                "truncated": round(sum(r["truncated"] for r in rs) / len(rs), 4),
            }
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
