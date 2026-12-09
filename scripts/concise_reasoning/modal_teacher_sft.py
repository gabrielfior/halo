"""Step 3 SFT rows: Mistral Large 4's correct hard-problem solutions, plus step 2's short replies so easy problems stay short.

Teacher rows come from mistral_teacher.py (uploaded as /vol/hard/teacher/*.jsonl): a reply counts only if it finished,
Math-Verify found the gold answer in it, and it fits MAX_LENGTH in Ministral's tokens with its prompt. The anchor rows
are the chosen (shorter, correct) replies of step 2's pairs, ANCHOR_SHARE of the teacher rows' count.

    modal volume put concise-reasoning teacher-mistral.jsonl hard/teacher/mistral.jsonl   # and the OpenRouter file
    modal run scripts/concise_reasoning/modal_teacher_sft.py           # writes /vol/hard/sft/train.jsonl
    modal run --detach scripts/concise_reasoning/modal_train.py --script scripts/training/sft.py \
        --config examples/sft/ministral3/sft-ministral3-8b-reasoning-large4-teacher.yaml \
        --output-dir /vol/hard/sft-run/checkpoints
"""

import json
import random
from pathlib import Path

import modal
from modal_train import image as train_image
from modal_train import volume

TEACHER = Path("/vol/hard/teacher")
OUT = Path("/vol/hard/sft/train.jsonl")
STEP2_PAIRS = Path("/vol/pairs/train.jsonl")
TOKENIZER = "mistralai/Ministral-3-8B-Reasoning-2512"
# The recipe's max_length; the trainer drops longer rows, so they are left out here where they can be counted.
MAX_LENGTH = 24576
ANCHOR_SHARE = 0.33

app = modal.App("concise-reasoning-teacher-sft")
image = train_image.add_local_python_source("modal_train")
with image.imports():
    from transformers import AutoTokenizer


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@app.function(image=image, volumes={"/vol": volume}, cpu=8, memory=32768, timeout=3600)
def build() -> dict:
    """Writes OUT; returns the kept counts per source, the drop reasons and the rows' token lengths."""
    volume.reload()
    # Loaded as the trainer loads it, so the lengths match what it measures against max_length.
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    replies = {}
    for path in sorted(TEACHER.glob("*.jsonl")):
        for r in _read(path):
            replies.setdefault(r["id"], r)
    rows, dropped, lengths = [], {"not_correct": 0, "no_thinking": 0, "too_long": 0}, []
    for r in replies.values():
        if not r["correct"]:
            dropped["not_correct"] += 1
            continue
        if not r["thinking"].strip():
            dropped["no_thinking"] += 1
            continue
        messages = [
            {"role": "user", "content": r["problem"]},
            {"role": "assistant", "reasoning_content": r["thinking"].strip(), "content": r["answer_text"].strip()},
        ]
        n = len(tok(tok.apply_chat_template(messages, tokenize=False), add_special_tokens=False)["input_ids"])
        if n > MAX_LENGTH:
            dropped["too_long"] += 1
            continue
        lengths.append(n)
        rows.append({"messages": messages, "kind": "teacher", "source": r["source"], "id": r["id"]})
    anchors = _read(STEP2_PAIRS)
    random.Random(0).shuffle(anchors)
    anchors = [
        {"messages": [*p["prompt"], *p["chosen"]], "kind": "step2_chosen", "source": p.get("source", "step2")}
        for p in anchors[: round(len(rows) * ANCHOR_SHARE)]
    ]
    train = rows + anchors
    random.Random(1).shuffle(train)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in train))
    volume.commit()
    lengths.sort()
    return {
        "teacher_rows": len(rows),
        "anchor_rows": len(anchors),
        "by_source": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})},
        "dropped": dropped,
        "teacher_row_tokens": {"median": lengths[len(lengths) // 2], "p90": lengths[int(len(lengths) * 0.9)]},
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(build.remote(), indent=1), flush=True)
