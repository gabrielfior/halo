"""Held-out eval set for concise reasoning, and its overlap check against the training data, on Modal.

Every checkpoint was picked on the gate's problems (MATH-500 and 500 GSM8K test problems), so the eval takes only
test problems the gate never saw: 1,000 drawn from the rest of the MATH test split and the other 819 of GSM8K's.
An item that is an exact or near duplicate of a training prompt (step 1's prompts, which also hold step 2's pairs)
is dropped, and the counts are reported.

    modal run scripts/concise_reasoning/modal_eval_data.py      # writes /vol/eval/eval.jsonl and overlap.json
"""

import json
import re
from pathlib import Path

import modal
from grading import last_boxed

N_MATH = 1000
NGRAM = 8
# An eval item sharing this share of its word 8-grams with one training prompt counts as a near duplicate.
NEAR_DUPLICATE = 0.5
OUT = Path("/vol/eval")

app = modal.App("concise-reasoning-eval-data")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("datasets==5.0.1").add_local_python_source("grading")
)


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


@app.function(image=image, volumes={"/vol": volume}, timeout=3600)
def build() -> dict:
    from datasets import load_dataset  # noqa: PLC0415

    volume.reload()
    gate = {_key(json.loads(line)["problem"]) for line in Path("/vol/gate/problems.jsonl").read_text().splitlines()}
    gate |= {_key(r["problem"]) for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    items = []
    math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="test").shuffle(seed=1234)
    for i, r in enumerate(math):
        answer = last_boxed(r["solution"])
        if answer is not None and _key(r["problem"]) not in gate:
            items.append(
                {
                    "id": f"math-test-{i}",
                    "source": "math",
                    "level": r["level"],
                    "problem": r["problem"],
                    "answer": answer,
                }
            )
        if len(items) == N_MATH:
            break
    for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
        if _key(r["question"]) not in gate:
            items.append(
                {
                    "id": f"gsm8k-test-{i}",
                    "source": "gsm8k",
                    "level": "0",
                    "problem": r["question"],
                    "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
                }
            )

    train = [json.loads(line)["prompt"] for line in Path("/vol/online/prompts.jsonl").read_text().splitlines()]
    train_keys = {_key(t) for t in train}
    index: dict[tuple[str, ...], set[int]] = {}
    for j, t in enumerate(train):
        for g in _ngrams(t):
            index.setdefault(g, set()).add(j)
    kept, exact, near = [], [], []
    for it in items:
        if _key(it["problem"]) in train_keys:
            exact.append(it["id"])
            continue
        grams = _ngrams(it["problem"])
        hits: dict[int, int] = {}
        for g in grams:
            for j in index.get(g, ()):
                hits[j] = hits.get(j, 0) + 1
        if grams and hits and max(hits.values()) / len(grams) >= NEAR_DUPLICATE:
            near.append(it["id"])
            continue
        kept.append(it)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    report = {
        "candidates": len(items),
        "kept": len(kept),
        "exact_duplicates": exact,
        "near_duplicates": near,
        "by_source": {s: sum(r["source"] == s for r in kept) for s in ("math", "gsm8k")},
        "training_prompts": len(train),
        "near_duplicate_rule": f"{NEAR_DUPLICATE} of word {NGRAM}-grams",
    }
    (OUT / "overlap.json").write_text(json.dumps(report, indent=1))
    volume.commit()
    print(json.dumps({k: v if not isinstance(v, list) else len(v) for k, v in report.items()}), flush=True)
    return report
