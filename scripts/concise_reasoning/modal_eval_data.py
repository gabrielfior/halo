"""Held-out eval set for concise reasoning, and its overlap check against the training data, on Modal.

Every checkpoint was picked on the gate's problems (MATH-500 and 500 GSM8K test problems), so the eval takes only
test problems the gate never saw: 1,000 drawn from the rest of the MATH test split and the other 819 of GSM8K's.
An item that is an exact or near duplicate of a training prompt (step 1's prompts, which also hold step 2's pairs)
is dropped, and the counts are reported.

    modal run scripts/concise_reasoning/modal_eval_data.py::build        # /vol/eval/eval.jsonl and overlap.json
    modal run scripts/concise_reasoning/modal_eval_data.py::build_hard   # /vol/eval/hard.jsonl and overlap-hard.json
    modal run scripts/concise_reasoning/modal_eval_data.py::audit        # every training file against every eval set

The hard set holds AIME 2024 and 2025 and HMMT February 2025, competition math where Caveling 2 Mini lost the most
accuracy; --gpqa adds GPQA Diamond, gated on the Hub (the token must have accepted its terms).
"""

import json
import random
import re
from pathlib import Path

import modal
from grading import last_boxed
from overlap import RULE, OverlapIndex

N_MATH = 1000
NGRAM = 8
# An eval item sharing this share of its word 8-grams with one training prompt counts as a near duplicate.
NEAR_DUPLICATE = 0.5
OUT = Path("/vol/eval")
LETTERS = "ABCD"

app = modal.App("concise-reasoning-eval-data")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("datasets==5.0.1").add_local_python_source("grading", "overlap")
)
# GPQA is gated on the Hub: the user's token reads it once it has accepted the terms.
hf_secret = modal.Secret.from_name("hf-gabrielfior")


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def _write_without_overlaps(items: list[dict], name: str) -> dict:
    """Drops exact and near duplicates of a training prompt and writes <name>.jsonl and its overlap report."""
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
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    report = {
        "candidates": len(items),
        "kept": len(kept),
        "exact_duplicates": exact,
        "near_duplicates": near,
        "by_source": {s: sum(r["source"] == s for r in kept) for s in sorted({r["source"] for r in kept})},
        "training_prompts": len(train),
        "near_duplicate_rule": f"{NEAR_DUPLICATE} of word {NGRAM}-grams",
    }
    (OUT / ("overlap.json" if name == "eval" else f"overlap-{name}.json")).write_text(json.dumps(report, indent=1))
    volume.commit()
    print(json.dumps({k: v if not isinstance(v, list) else len(v) for k, v in report.items()}), flush=True)
    return report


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

    return _write_without_overlaps(items, "eval")


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, secrets=[hf_secret])
def build_hard(gpqa: bool = False) -> dict:
    from datasets import load_dataset  # noqa: PLC0415

    volume.reload()
    items = [
        {
            "id": f"aime-2024-{i}",
            "source": "aime",
            "level": "2024",
            "problem": r["problem"],
            "answer": str(r["answer"]),
        }
        for i, r in enumerate(load_dataset("HuggingFaceH4/aime_2024", split="train"))
    ]
    items += [
        {
            "id": f"aime-2025-{i}",
            "source": "aime",
            "level": "2025",
            "problem": r["problem"],
            "answer": str(r["answer"]),
        }
        for i, r in enumerate(load_dataset("MathArena/aime_2025", split="train"))
    ]
    items += [
        {
            "id": f"hmmt-feb-2025-{i}",
            "source": "hmmt",
            "level": "2025",
            "problem": r["problem"],
            "answer": str(r["answer"]),
        }
        for i, r in enumerate(load_dataset("MathArena/hmmt_feb_2025", split="train"))
    ]
    gpqa_rows = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train") if gpqa else []
    for i, r in enumerate(gpqa_rows):
        options = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(i).shuffle(order)
        listed = "\n".join(f"{LETTERS[k]}. {options[j].strip()}" for k, j in enumerate(order))
        items.append(
            {
                "id": f"gpqa-diamond-{i}",
                "source": "gpqa",
                "level": "diamond",
                "problem": f"{r['Question'].strip()}\n\n{listed}\n\nPut the letter of the correct option in \\boxed{{}}.",
                "answer": LETTERS[order.index(0)],
            }
        )
    return _write_without_overlaps(items, "hard")


def _texts(path: str) -> dict[str, str]:
    """Item id -> prompt text of a jsonl file in any of the pipeline's row formats."""
    out = {}
    for n, line in enumerate(Path(path).read_text().splitlines()):
        r = json.loads(line)
        text = r.get("problem") or r.get("prompt") or r.get("messages")
        if isinstance(text, list):
            text = next(m["content"] for m in text if m["role"] == "user")
        out[f"{r.get('id', n)}#{r.get('source', '')}"] = text
    return out


# Every prompt any released or candidate model trained on, against every set a reported number comes from.
TRAINING_FILES = {
    "step1_v1": "/vol/online/prompts.jsonl",
    "step1_hinted": "/vol/online/prompts-hinted.jsonl",
    "step2_v1_pairs": "/vol/pairs/train.jsonl",
    "step2_mix_prompts": "/vol/pairs/mix/prompts.jsonl",
}
EVAL_FILES = {
    "heldout_math_gsm8k": "/vol/eval/eval.jsonl",
    "gate_math500_gsm8k": "/vol/gate/problems.jsonl",
    "hard_aime_hmmt": "/vol/eval/hard.jsonl",
    "general_ifeval_mmlu_pro": "/vol/general/items.jsonl",
    "heldout_tools_json": "/vol/pairs/mix/heldout.jsonl",
    "ifbench": "/vol/general/ifbench/items.jsonl",
}


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, cpu=4)
def audit() -> dict:
    """Flags every training prompt that overlaps an eval item (overlap.RULE) into /vol/eval/decontamination.json."""
    volume.reload()
    training = {name: _texts(path) for name, path in TRAINING_FILES.items()}
    report = {"rule": RULE, "training_rows": {n: len(t) for n, t in training.items()}, "eval_items": {}, "flagged": {}}
    for eval_name, path in EVAL_FILES.items():
        items = _texts(path)
        report["eval_items"][eval_name] = len(items)
        for train_name, texts in training.items():
            index = OverlapIndex(items, list(texts.values()))
            flagged = []
            for train_id, text in texts.items():
                found = index.find(text)
                if found:
                    flagged.append(
                        {
                            "train_id": train_id,
                            "eval_id": found[0],
                            "reason": found[1],
                            "kind": found[2],
                            "train_text": text[:300],
                            "eval_text": items[found[0]][:300],
                        }
                    )
            report["flagged"][f"{train_name} vs {eval_name}"] = flagged
            kinds = {k: sum(f["kind"] == k for f in flagged) for k in ("duplicate", "sibling")}
            print(f"{train_name} vs {eval_name}: {kinds}", flush=True)
    (OUT / "decontamination.json").write_text(json.dumps(report, indent=1))
    volume.commit()
    return report
