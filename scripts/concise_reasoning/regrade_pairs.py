"""Regrade the step-2 pairs with Math-Verify, independently of the eval's grader.

    uv run --no-project --python 3.12 --with 'math-verify[antlr4_13_2]==0.9.0' \
        python scripts/concise_reasoning/regrade_pairs.py pairs.jsonl prompts.jsonl report.json

pairs.jsonl is /vol/pairs/train.jsonl and prompts.jsonl is /vol/online/prompts.jsonl, which holds each prompt's
reference answer. The report counts the replies Math-Verify accepts per source and lists every reply it rejects.
"""

import collections
import json
import sys
from pathlib import Path

from math_verify import parse, verify


def main() -> None:
    pairs_path, prompts_path, out_path = sys.argv[1:4]
    reference = {}
    for line in Path(prompts_path).read_text().splitlines():
        row = json.loads(line)
        reference[row["prompt"]] = (row["answer"], row["source"])
    counts = collections.defaultdict(collections.Counter)
    rejected = []
    for line in Path(pairs_path).read_text().splitlines():
        pair = json.loads(line)
        gold, source = reference[pair["prompt"][-1]["content"]]
        counts[source]["pairs"] += 1
        for side in ("chosen", "rejected"):
            answer = pair[side][0]["content"]
            gold_parsed, answer_parsed = parse("\\boxed{" + str(gold) + "}"), parse(answer)
            accepted = bool(gold_parsed) and bool(answer_parsed) and verify(gold_parsed, answer_parsed)
            counts[source]["replies"] += 1
            counts[source]["math_verify_correct"] += accepted
            if not accepted:
                rejected.append({"source": source, "side": side, "reference": gold, "answer_tail": answer[-300:]})
    total = sum(counts.values(), collections.Counter())
    report = {"by_source": counts, "total": total, "rejected_by_math_verify": rejected}
    Path(out_path).write_text(json.dumps(report, indent=1))
    print(json.dumps({"total": total, "rejected": len(rejected)}))


if __name__ == "__main__":
    main()
