"""Verified preference pairs for concise reasoning (step 2 of 2), on Modal.

Samples the step-1 model with no hint on the gradable step-1 prompts (MATH levels 1-4, GSM8K, ARC; eval problems
already removed) and keeps a prompt when at least two samples are correct: the shortest correct reasoning is chosen,
the longest correct one rejected, so a pair only ever teaches length, never correctness.

    modal run scripts/concise_reasoning/modal_pairs.py --model /vol/online/run/merged-10 --limit 64   # smoke
    modal run --detach scripts/concise_reasoning/modal_pairs.py --model /vol/online/run/merged-10
    modal run scripts/concise_reasoning/modal_pairs.py::inspect                                      # render a pair
"""

import json
import random
from pathlib import Path

import modal
from grading import is_correct

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MAX_MODEL_LEN = 16384
MAX_TOKENS = 8192
SAMPLES = 4
# A pair whose rejected reasoning is barely longer teaches noise, not brevity.
MIN_RATIO = 1.5
MIN_GAP = 100
OUT = Path("/vol/pairs")

app = modal.App("concise-reasoning-pairs")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/vol/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_python_source("grading")
)
train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/vol/hf"})
    .add_local_python_source("grading")
)


def _reply(text: str) -> dict:
    think, answer = text.removeprefix("[THINK]").split("[/THINK]", 1)
    return {"role": "assistant", "reasoning_content": think, "content": answer.strip()}


@app.function(image=vllm_image, gpu="H200", volumes={"/vol": volume}, timeout=5 * 3600)
def generate(model: str, limit: int = 0, seed: int = 0) -> dict:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    volume.reload()
    rows = [json.loads(line) for line in Path("/vol/online/prompts.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["answer"]]
    random.Random(seed).shuffle(rows)
    rows = rows[:limit] if limit else rows
    llm = LLM(
        model=model, tokenizer_mode="hf", config_format="hf", load_format="hf", max_model_len=MAX_MODEL_LEN, seed=seed
    )
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("[/THINK]")
    params = SamplingParams(
        n=SAMPLES, temperature=0.7, top_p=0.95, max_tokens=MAX_TOKENS, seed=seed, skip_special_tokens=False
    )
    outputs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], params)
    pairs, stats = [], {"prompts": len(rows), "samples": 0, "correct": 0, "with_two_correct": 0}
    for r, out in zip(rows, outputs, strict=True):
        correct = []
        for comp in out.outputs:
            ids = list(comp.token_ids)
            stats["samples"] += 1
            if end_think not in ids or comp.finish_reason == "length":
                continue
            text = tok.decode(ids, skip_special_tokens=False).removesuffix(tok.eos_token)
            answer = tok.decode(ids[ids.index(end_think) + 1 :], skip_special_tokens=True)
            # The model opens its reasoning itself; a reply without the marker would teach skipping it.
            if text.startswith("[THINK]") and is_correct(answer, r["answer"]):
                correct.append((ids.index(end_think), text))
        stats["correct"] += len(correct)
        if len(correct) < 2:
            continue
        stats["with_two_correct"] += 1
        (short_len, short), (long_len, long) = min(correct), max(correct)
        if long_len >= MIN_RATIO * short_len and long_len - short_len >= MIN_GAP:
            pairs.append(
                {
                    "prompt": [{"role": "user", "content": r["prompt"]}],
                    "chosen": [_reply(short)],
                    "rejected": [_reply(long)],
                    "chosen_think": short_len,
                    "rejected_think": long_len,
                    "source": r.get("source", ""),
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    volume.commit()
    stats["pairs"] = len(pairs)
    if pairs:
        stats["median_think_chosen"] = sorted(p["chosen_think"] for p in pairs)[len(pairs) // 2]
        stats["median_think_rejected"] = sorted(p["rejected_think"] for p in pairs)[len(pairs) // 2]
        stats["by_source"] = {s: sum(p["source"] == s for p in pairs) for s in {p["source"] for p in pairs}}
    return stats


@app.function(image=train_image, volumes={"/vol": volume}, timeout=1800)
def inspect(model: str = "mistralai/Ministral-3-8B-Reasoning-2512") -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    pair = json.loads((OUT / "train.jsonl").read_text().splitlines()[0])
    tok = AutoTokenizer.from_pretrained(model)
    prompt = tok.apply_chat_template(pair["prompt"], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(pair["prompt"] + pair["chosen"], tokenize=False)
    print("PROMPT:", repr(prompt[-200:]))
    print("CHOSEN COMPLETION:", repr(full[len(prompt) :][:400]), "...", repr(full[-200:]))
    print("starts with prompt:", full.startswith(prompt))


@app.local_entrypoint()
def main(model: str, limit: int = 0, seed: int = 0) -> None:
    print("pairs:", generate.remote(model, limit, seed))
