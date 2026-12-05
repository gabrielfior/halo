"""Compare models on the gate's problems, measuring reasoning on one problem set for every row.

Reads the gate's JSONL records (`modal volume get concise-reasoning /gate/<name>.jsonl`): the base file's three
conditions give the base and prompted rows, and every further file's `plain` records a trained row. Reasoning
lengths are averaged over the problems the base solved in both plain samples, so a row cannot look short by failing
the hard problems.

    python scripts/concise_reasoning/compare_gate.py Ministral-3-8B-Reasoning-2512.jsonl v1-ckpt10.jsonl ...
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def _records(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main() -> None:
    base = _records(sys.argv[1])
    rows = {
        f"base+{c}" if c != "plain" else "base": [r for r in base if r["cond"] == c]
        for c in ("plain", "hint", "brief_system")
        if any(r["cond"] == c for r in base)
    }
    for path in sys.argv[2:]:
        rows[Path(path).stem] = [r for r in _records(path) if r["cond"] == "plain"]
    outcomes = defaultdict(list)
    for r in rows["base"]:
        outcomes[r["id"]].append(r["correct"])
    solved = {pid for pid, correct in outcomes.items() if all(correct)}
    print(f"{'row':22s} {'source':8s} {'acc':>6s} {'think(all)':>10s} {'think(base-solved)':>18s} {'trunc':>6s}")
    for name, records in rows.items():
        for source in ("math500", "gsm8k"):
            rs = [r for r in records if r["source"] == source]
            on_solved = [r["think_tokens"] for r in rs if r["id"] in solved]
            print(
                f"{name:22s} {source:8s} {sum(r['correct'] for r in rs) / len(rs):6.3f} "
                f"{sum(r['think_tokens'] for r in rs) / len(rs):10.0f} "
                f"{sum(on_solved) / len(on_solved):18.0f} {sum(r['truncated'] for r in rs) / len(rs):6.3f}"
            )


if __name__ == "__main__":
    main()
