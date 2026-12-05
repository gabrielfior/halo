"""Go/no-go gate for concise-reasoning distillation on Ministral 3 Reasoning, on Modal.

Answers MATH-500 and GSM8K test problems with each model plain, with a concise-reasoning hint on the user turn (where
self-distillation's teacher sees it) and with a brevity system prompt, and reports accuracy and reasoning tokens.

    modal run scripts/concise_reasoning/modal_gate.py
"""

import json
from pathlib import Path

import modal
from grading import CONCISE_RULES, HINT_SUFFIX, is_correct

GPU = "H200"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODELS = ("mistralai/Ministral-3-3B-Reasoning-2512", "mistralai/Ministral-3-8B-Reasoning-2512")
# Below the tower's query-scale start (16,384), vLLM's config.json and params.json routes agree.
MAX_MODEL_LEN = 16384
SAMPLES = 2
# The release's default system prompt (SYSTEM_PROMPT.txt), which invites long reasoning.
DEFAULT_SYSTEM = (
    "# HOW YOU SHOULD THINK AND ANSWER\n\nFirst draft your thinking process (inner monologue) until you arrive at a "
    "response. Format your response using Markdown, and use LaTeX for any mathematical equations. Write both your "
    "thoughts and the response in the same language as the input.\n\nYour thinking process must follow the template "
    "below:[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as "
    "long as you want until you are confident to generate the response to the user.[/THINK]Here, provide a "
    "self-contained response."
)
BRIEF_SYSTEM = DEFAULT_SYSTEM.replace(
    "Be as casual and as long as you want until you are confident to generate the response to the user.",
    CONCISE_RULES,
)
# (system prompt, suffix of the user turn). None keeps the template's default system prompt.
CONDITIONS = {
    "plain": (None, ""),
    "hint": (None, HINT_SUFFIX),  # where self-distillation's teacher sees it
    "brief_system": (BRIEF_SYSTEM, ""),  # the prompt-only baseline the fine-tune has to beat
}

app = modal.App("concise-reasoning-gate")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
data_image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets==4.4.1")
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # The image ships only `python3`; Modal reads the interpreter version through `python`.
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/vol/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_python_source("grading")
)


@app.function(image=data_image, volumes={"/vol": volume}, timeout=1800)
def prepare_gate_data(n_math: int = 250, n_gsm8k: int = 250) -> int:
    from datasets import load_dataset  # noqa: PLC0415

    rows = []
    math = load_dataset("HuggingFaceH4/MATH-500", split="test").shuffle(seed=0).select(range(n_math))
    rows += [
        {
            "id": f"math500-{r['unique_id']}",
            "source": "math500",
            "level": r["level"],
            "problem": r["problem"],
            "answer": r["answer"],
        }
        for r in math
    ]
    gsm = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0).select(range(n_gsm8k))
    rows += [
        {
            "id": f"gsm8k-{i}",
            "source": "gsm8k",
            "level": 0,
            "problem": r["question"],
            "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
        }
        for i, r in enumerate(gsm)
    ]
    out = Path("/vol/gate/problems.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    volume.commit()
    return len(rows)


@app.function(image=vllm_image, gpu=GPU, volumes={"/vol": volume}, timeout=3 * 3600)
def run_gate(
    model: str, conds: tuple[str, ...] = tuple(CONDITIONS), name: str = "", limit: int = 0, seed: int = 0
) -> dict:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    problems = [json.loads(line) for line in Path("/vol/gate/problems.jsonl").read_text().splitlines()]
    problems = problems[:limit] if limit else problems
    llm = LLM(
        model=model, tokenizer_mode="hf", config_format="hf", load_format="hf", max_model_len=MAX_MODEL_LEN, seed=seed
    )
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("[/THINK]")
    params = SamplingParams(
        n=SAMPLES, temperature=0.7, top_p=0.95, max_tokens=MAX_MODEL_LEN - 1024, seed=seed, skip_special_tokens=False
    )
    records = []
    for cond in conds:
        system, hint = CONDITIONS[cond]
        prefix = [{"role": "system", "content": system}] if system else []
        convs = [prefix + [{"role": "user", "content": p["problem"] + hint}] for p in problems]
        outputs = llm.chat(convs, params)
        for p, out in zip(problems, outputs, strict=True):
            for k, comp in enumerate(out.outputs):
                ids = list(comp.token_ids)
                closed = end_think in ids
                think_tokens = ids.index(end_think) if closed else len(ids)
                answer = tok.decode(ids[think_tokens + 1 :], skip_special_tokens=True) if closed else ""
                records.append(
                    {
                        "model": model,
                        "cond": cond,
                        "id": p["id"],
                        "source": p["source"],
                        "level": p["level"],
                        "sample": k,
                        "tokens": len(ids),
                        "think_tokens": think_tokens,
                        "closed": closed,
                        "truncated": comp.finish_reason == "length",
                        "correct": closed and is_correct(answer, p["answer"]),
                    }
                )
        # Saved after every condition, so a timeout keeps the conditions already run.
        out = Path(f"/vol/gate/{name or model.split('/')[-1]}.jsonl")
        out.write_text("".join(json.dumps(r) + "\n" for r in records))
        volume.commit()
    return _summarize(records)


def _summarize(records: list[dict]) -> dict:
    summary = {}
    by_pid = {}
    for r in records:
        by_pid.setdefault((r["cond"], r["id"]), []).append(r)
    for cond in sorted({r["cond"] for r in records}):
        for source in ("math500", "gsm8k"):
            rs = [r for r in records if r["cond"] == cond and r["source"] == source]
            if not rs:
                continue
            # Problems every plain sample solved: the reasoning spent there is the waste we want to cut.
            solved = {r["id"] for r in rs if all(x["correct"] for x in by_pid[("plain", r["id"])])}
            on_solved = [r["think_tokens"] for r in rs if r["id"] in solved and r["correct"]]
            summary[f"{cond}/{source}"] = {
                "n": len(rs),
                "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
                "mean_tokens": round(sum(r["tokens"] for r in rs) / len(rs), 1),
                "mean_think_tokens": round(sum(r["think_tokens"] for r in rs) / len(rs), 1),
                "mean_think_tokens_on_plain_solved": round(sum(on_solved) / max(len(on_solved), 1), 1),
                "truncated": round(sum(r["truncated"] for r in rs) / len(rs), 4),
                "unclosed_think": round(sum(not r["closed"] for r in rs) / len(rs), 4),
            }
    return summary


@app.local_entrypoint()
def main(model: str = "", conds: str = "", name: str = "", limit: int = 0, seed: int = 0) -> None:
    """No --model: the gate over both releases. --model: one model (a Hub id or a /vol path), e.g. a merged
    checkpoint, on the comma-separated --conds, saved as /vol/gate/<name>.jsonl."""
    if model:
        summary = run_gate.remote(model, tuple(conds.split(",")) if conds else tuple(CONDITIONS), name, limit, seed)
        for key, stats in summary.items():
            print(f"{key:20s} {stats}")
        return
    print("problems:", prepare_gate_data.remote())
    for model_id, summary in zip(MODELS, run_gate.map(MODELS), strict=True):
        print(f"\n=== {model_id}")
        for key, stats in summary.items():
            print(f"{key:20s} {stats}")
