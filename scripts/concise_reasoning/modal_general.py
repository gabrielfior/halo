"""General regression check for concise reasoning, on Modal: IFEval and MMLU-Pro, base model vs trained.

Shortening the reasoning must not cost instruction following or knowledge. Generation runs in Halo's public vLLM
image; IFEval is graded by lm-eval's IFEval checker (the official instruction checks) in a CPU image, and MMLU-Pro by
the last \\boxed{} letter. IFBench (``--suite ifbench``, Ai2's 58 constraint types that no training row uses) is
graded by Ai2's own evaluation_lib at a pinned commit. One sample per item at the release's sampling. Answers are
graded after the reasoning ([/THINK]); an item whose reasoning never closes scores 0.

    modal run scripts/concise_reasoning/modal_general.py::prepare
    modal run --detach scripts/concise_reasoning/modal_general.py
    modal run scripts/concise_reasoning/modal_general.py --grade-only     # grade saved generations again
    modal run --detach scripts/concise_reasoning/modal_general.py --trained /vol/pairs/run4/merged-N --name v2 --no-base
    modal run scripts/concise_reasoning/modal_general.py::prepare_ifbench
    modal run --detach scripts/concise_reasoning/modal_general.py --suite ifbench --seed 0   # and seeds 1, 2
"""

import json
import random
from pathlib import Path

import modal
from grading import last_boxed

BASE = "mistralai/Ministral-3-8B-Reasoning-2512"
TRAINED = "/vol/pairs/run2/merged-80"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MAX_MODEL_LEN = 16384
N_MMLU_PRO = 1000
LETTERS = "ABCDEFGHIJ"
OUT = Path("/vol/general")
IFBENCH_COMMIT = "36e538d6c7fd293a810c662db36f2e359f87855d"

app = modal.App("concise-reasoning-general")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
data_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets==5.0.1", "lm-eval[ifeval]==0.4.9", "transformers<5")  # lm-eval 0.4.9 imports a v4 class
    .add_local_python_source("grading")
)
ifbench_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "git clone https://github.com/allenai/IFBench /ifbench",
        f"cd /ifbench && git checkout {IFBENCH_COMMIT} && pip install --no-cache-dir .",
        "python -c 'from ifbench import instructions_util as u; u.download_nltk_resources()'",
    )
    .env({"PYTHONPATH": "/ifbench"})
    .add_local_python_source("grading")
)
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/vol/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_python_source("grading")
)


@app.function(image=data_image, volumes={"/vol": volume}, timeout=1800)
def prepare() -> dict:
    from datasets import load_dataset  # noqa: PLC0415

    OUT.mkdir(parents=True, exist_ok=True)
    ifeval = [
        {"id": f"ifeval-{r['key']}", "source": "ifeval", "problem": r["prompt"], "doc": dict(r)}
        for r in load_dataset("google/IFEval", split="train")
    ]
    mmlu = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    random.Random(1234).shuffle(mmlu)
    mmlu_pro = []
    for r in mmlu[:N_MMLU_PRO]:
        options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
        mmlu_pro.append(
            {
                "id": f"mmlu-pro-{r['question_id']}",
                "source": "mmlu_pro",
                "category": r["category"],
                "problem": f"{r['question']}\n\n{options}\n\nPut the letter of the correct option in \\boxed{{}}.",
                "answer": r["answer"],
            }
        )
    rows = ifeval + mmlu_pro
    (OUT / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    volume.commit()
    return {"ifeval": len(ifeval), "mmlu_pro": len(mmlu_pro)}


@app.function(image=ifbench_image, volumes={"/vol": volume}, timeout=600)
def prepare_ifbench() -> dict:
    from ifbench import data_path  # noqa: PLC0415

    rows = [json.loads(line) for line in Path(data_path()).read_text().splitlines()]
    items = [{"id": f"ifbench-{r['key']}", "source": "ifbench", "problem": r["prompt"], "doc": r} for r in rows]
    (OUT / "ifbench").mkdir(parents=True, exist_ok=True)
    (OUT / "ifbench" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    volume.commit()
    return {"ifbench": len(items)}


def _suite_dir(suite: str) -> Path:
    return OUT if suite == "general" else OUT / suite


@app.function(image=vllm_image, gpu="H200", volumes={"/vol": volume}, timeout=3 * 3600)
def generate(model: str, name: str, seed: int = 0, suite: str = "general") -> str:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    volume.reload()
    items = [json.loads(line) for line in (_suite_dir(suite) / "items.jsonl").read_text().splitlines()]
    llm = LLM(
        model=model, tokenizer_mode="hf", config_format="hf", load_format="hf", max_model_len=MAX_MODEL_LEN, seed=seed
    )
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("[/THINK]")
    params = SamplingParams(
        temperature=0.7, top_p=0.95, max_tokens=MAX_MODEL_LEN - 2048, seed=seed, skip_special_tokens=False
    )
    outputs = llm.chat([[{"role": "user", "content": it["problem"]}] for it in items], params)
    records = []
    for it, out in zip(items, outputs, strict=True):
        ids = list(out.outputs[0].token_ids)
        closed = end_think in ids
        think = ids.index(end_think) if closed else len(ids)
        response = tok.decode(ids[think + 1 :], skip_special_tokens=True).strip() if closed else ""
        record = {
            "id": it["id"],
            "source": it["source"],
            "tokens": len(ids),
            "think_tokens": think,
            "closed": closed,
            "truncated": out.outputs[0].finish_reason == "length",
            "response": response,
        }
        if it["source"] == "mmlu_pro":
            record["correct"] = (last_boxed(response) or "").strip().strip("()") == it["answer"]
        records.append(record)
    path = _suite_dir(suite) / f"{name}-seed{seed}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    volume.commit()
    return str(path)


@app.function(image=data_image, volumes={"/vol": volume}, timeout=1800)
def grade(path: str) -> dict:
    from lm_eval.tasks.ifeval.utils import process_results  # noqa: PLC0415

    volume.reload()
    docs = {json.loads(line)["id"]: json.loads(line) for line in (OUT / "items.jsonl").read_text().splitlines()}
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    for r in records:
        if r["source"] == "ifeval":
            scores = process_results(docs[r["id"]]["doc"], [r["response"]])
            r["correct"] = bool(scores["prompt_level_strict_acc"])
            r["instruction_strict"] = scores["inst_level_strict_acc"]
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))
    volume.commit()
    summary = {}
    for source in ("ifeval", "mmlu_pro"):
        rs = [r for r in records if r["source"] == source]
        summary[source] = {
            "n": len(rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_think_tokens": round(sum(r["think_tokens"] for r in rs) / len(rs), 1),
            "truncated": round(sum(r["truncated"] for r in rs) / len(rs), 4),
        }
    ifeval = [x for r in records if r["source"] == "ifeval" for x in r["instruction_strict"]]
    summary["ifeval"]["instruction_level_strict"] = round(sum(ifeval) / len(ifeval), 4)
    return summary


@app.function(image=ifbench_image, volumes={"/vol": volume}, timeout=1800)
def grade_ifbench(path: str) -> dict:
    """Prompt- and instruction-level accuracy, strict and loose, by Ai2's evaluation_lib; the paper reports
    prompt-level loose."""
    import evaluation_lib  # noqa: PLC0415

    volume.reload()
    docs = {
        json.loads(line)["id"]: json.loads(line)["doc"]
        for line in (OUT / "ifbench" / "items.jsonl").read_text().splitlines()
    }
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    summary = {"n": len(records)}
    for mode, test in (
        ("strict", evaluation_lib.test_instruction_following_strict),
        ("loose", evaluation_lib.test_instruction_following_loose),
    ):
        prompt, inst = [], []
        for r in records:
            doc = docs[r["id"]]
            inp = evaluation_lib.InputExample(
                key=doc["key"],
                instruction_id_list=doc["instruction_id_list"],
                prompt=doc["prompt"],
                kwargs=doc["kwargs"],
            )
            out = test(inp, {doc["prompt"]: r["response"]})
            r[f"correct_{mode}"] = out.follow_all_instructions
            r[f"instructions_{mode}"] = out.follow_instruction_list
            prompt.append(out.follow_all_instructions)
            inst.extend(out.follow_instruction_list)
        summary[f"prompt_level_{mode}"] = round(sum(prompt) / len(prompt), 4)
        summary[f"instruction_level_{mode}"] = round(sum(inst) / len(inst), 4)
    summary["mean_think_tokens"] = round(sum(r["think_tokens"] for r in records) / len(records), 1)
    summary["truncated"] = round(sum(r["truncated"] for r in records) / len(records), 4)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    seed: int = 0,
    grade_only: bool = False,
    trained: str = TRAINED,
    name: str = "trained",
    base: bool = True,
    suite: str = "general",
) -> None:
    """--grade-only grades the generations already on the volume; --name keeps a candidate's records beside the
    release's (``<name>-seed<s>.jsonl``), and --no-base skips the base row already on the volume. --suite ifbench
    runs IFBench (records in /vol/general/ifbench/)."""
    rows = [(BASE, "base"), (trained, name)] if base else [(trained, name)]
    if grade_only:
        paths = [str(_suite_dir(suite) / f"{n}-seed{seed}.jsonl") for _, n in rows]
    else:
        # IFBench's 300 prompts take minutes; its cap keeps a stuck run from spending three hours.
        fn = generate if suite == "general" else generate.with_options(timeout=3600)
        paths = fn.starmap([(m, n, seed, suite) for m, n in rows])
    grader = grade if suite == "general" else grade_ifbench
    for (_, n), path in zip(rows, paths, strict=True):
        print(n, json.dumps(grader.remote(path)), flush=True)
