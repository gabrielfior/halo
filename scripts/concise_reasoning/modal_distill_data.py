"""Self-distillation data for concise reasoning on Ministral 3 8B Reasoning, on Modal.

Samples train-split MATH and GSM8K problems with the concise hint on the user turn and keeps, per problem, the
shortest correct completion whose reasoning closed. The rows hold the plain prompt (no hint), so SFT and the hinted
teacher's OPD term teach the model to reason briefly without being told to. Problems equal to an eval problem are
dropped.

    modal run scripts/concise_reasoning/modal_distill_data.py                      # generate + select
    modal run scripts/concise_reasoning/modal_distill_data.py --n-math 64 --n-gsm8k 32 --shards 1   # smoke
"""

import json
import re
from pathlib import Path

import modal
from grading import HINT_SUFFIX, is_correct, last_boxed

MODEL = "mistralai/Ministral-3-8B-Reasoning-2512"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MAX_MODEL_LEN = 16384
# Completions past this are never the shortest correct one worth teaching, and they cap the training row length.
MAX_TOKENS = 8192
SAMPLES = 4
OUT = Path("/vol/distill")

app = modal.App("concise-reasoning-distill-data")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
data_image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("datasets==4.4.1").add_local_python_source("grading")
)
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/vol/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_python_source("grading")
)


def _key(problem: str) -> str:
    return re.sub(r"\s+", " ", problem).strip().lower()


@app.function(image=data_image, volumes={"/vol": volume}, timeout=1800)
def prepare_problems(n_math: int, n_gsm8k: int, shards: int) -> dict:
    from datasets import load_dataset  # noqa: PLC0415

    eval_problems = Path("/vol/gate/problems.jsonl").read_text().splitlines()
    eval_keys = {_key(json.loads(line)["problem"]) for line in eval_problems}
    rows = []
    math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train").shuffle(seed=0)
    for i, r in enumerate(math):
        answer = last_boxed(r["solution"])
        if answer is not None:
            rows.append(
                {
                    "id": f"math-train-{i}",
                    "source": "math",
                    "level": r["level"],
                    "problem": r["problem"],
                    "answer": answer,
                }
            )
        if len(rows) == n_math:
            break
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0).select(range(n_gsm8k))
    rows += [
        {
            "id": f"gsm8k-train-{i}",
            "source": "gsm8k",
            "level": "0",
            "problem": r["question"],
            "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
        }
        for i, r in enumerate(gsm)
    ]
    kept = [r for r in rows if _key(r["problem"]) not in eval_keys]
    OUT.mkdir(parents=True, exist_ok=True)
    for s in range(shards):
        (OUT / f"problems-{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept[s::shards]))
    volume.commit()
    return {"problems": len(kept), "dropped_as_eval_overlap": len(rows) - len(kept)}


@app.function(image=vllm_image, gpu="H200", volumes={"/vol": volume}, timeout=5 * 3600)
def generate(shard: int) -> int:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    volume.reload()
    problems = [json.loads(line) for line in (OUT / f"problems-{shard}.jsonl").read_text().splitlines()]
    llm = LLM(
        model=MODEL, tokenizer_mode="hf", config_format="hf", load_format="hf", max_model_len=MAX_MODEL_LEN, seed=shard
    )
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("[/THINK]")
    params = SamplingParams(
        n=SAMPLES, temperature=0.7, top_p=0.95, max_tokens=MAX_TOKENS, seed=shard, skip_special_tokens=False
    )
    out_path = OUT / f"samples-{shard}.jsonl"
    done = len(out_path.read_text().splitlines()) if out_path.exists() else 0
    chunk = 256
    for start in range(done, len(problems), chunk):
        batch = problems[start : start + chunk]
        outputs = llm.chat([[{"role": "user", "content": p["problem"] + HINT_SUFFIX}] for p in batch], params)
        lines = []
        for p, out in zip(batch, outputs, strict=True):
            samples = []
            for comp in out.outputs:
                ids = list(comp.token_ids)
                closed = end_think in ids
                answer = tok.decode(ids[ids.index(end_think) + 1 :], skip_special_tokens=True) if closed else ""
                samples.append(
                    {
                        "text": tok.decode(ids, skip_special_tokens=False).removesuffix(tok.eos_token),
                        "tokens": len(ids),
                        "think_tokens": ids.index(end_think) if closed else len(ids),
                        "closed": closed,
                        "truncated": comp.finish_reason == "length",
                        "correct": closed and comp.finish_reason != "length" and is_correct(answer, p["answer"]),
                    }
                )
            lines.append(json.dumps({**p, "samples": samples}) + "\n")
        # One line per problem, appended per chunk, so a timeout resumes where it stopped.
        with out_path.open("a") as f:
            f.writelines(lines)
        volume.commit()
    return len(problems)


@app.function(image=data_image, volumes={"/vol": volume}, timeout=1800)
def select(shards: int) -> dict:
    volume.reload()
    rows, stats = [], {"problems": 0, "with_correct": 0, "samples": 0, "correct": 0, "truncated": 0}
    for s in range(shards):
        for line in (OUT / f"samples-{s}.jsonl").read_text().splitlines():
            p = json.loads(line)
            stats["problems"] += 1
            stats["samples"] += len(p["samples"])
            stats["correct"] += sum(x["correct"] for x in p["samples"])
            stats["truncated"] += sum(x["truncated"] for x in p["samples"])
            # The model opens its reasoning itself; a row without the marker would teach skipping it.
            correct = [x for x in p["samples"] if x["correct"] and x["text"].startswith("[THINK]")]
            if not correct:
                continue
            stats["with_correct"] += 1
            best = min(correct, key=lambda x: x["tokens"])
            rows.append(
                {
                    "id": p["id"],
                    "source": p["source"],
                    "answer": p["answer"],
                    "think_tokens": best["think_tokens"],
                    "messages": [
                        {"role": "user", "content": p["problem"]},
                        {"role": "assistant", "content": best["text"]},
                    ],
                }
            )
    (OUT / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    volume.commit()
    think = sorted(r["think_tokens"] for r in rows)
    stats["rows"] = len(rows)
    stats["think_tokens_median"] = think[len(think) // 2] if think else 0
    return stats


@app.local_entrypoint()
def main(n_math: int = 4000, n_gsm8k: int = 2000, shards: int = 4) -> None:
    print("prepare:", prepare_problems.remote(n_math, n_gsm8k, shards))
    print("generated:", sum(generate.map(range(shards))))
    print("select:", select.remote(shards))
