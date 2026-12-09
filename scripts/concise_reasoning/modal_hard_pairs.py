"""Step 3 data (think long when needed): samples on the hard pool and the pairs built from them, on Modal.

The release samples every pool problem SAMPLES times with a MAX_TOKENS budget; the base model samples only the problems
the release never solved. A "keep going" pair prefers a correct reply over a wrong one that finished with less
reasoning (the base's correct reply over the release's wrong one where the release never solves it), and "stay short"
pairs come from step 2's pairs, so the easy-problem savings hold. Every reply is one of the two models' own. Replies
are graded with Math-Verify, never with the eval's checker (grading.is_correct), which also misreads equal forms.

    modal run --detach scripts/concise_reasoning/modal_hard_pairs.py::sample_release --minutes 40   # 4 H200, resumable
    modal run --detach scripts/concise_reasoning/modal_hard_pairs.py::sample_base      # the release's unsolved ones
    modal run scripts/concise_reasoning/modal_hard_pairs.py::build_pairs               # /vol/hard/pairs/train.jsonl
"""

import json
import random
import time
from pathlib import Path

import modal
from modal_eval import BASE, TRAINED, VLLM_IMAGE

HARD = Path("/vol/hard")
SAMPLES = 4
# A reply past MAX_PAIR_THINK cannot enter a pair, so sampling stops just above it.
MAX_TOKENS = 24576
SHARDS = 4
# The release solves MATH level 5 almost always, so most of those problems would yield no pair; a sample of them is kept.
MATH_L5_KEEP = 400
# Each chunk waits for its longest reply; 64 problems commit every 20-30 minutes on one H200.
CHUNK = 64
# DPO trains at 24,576 tokens: a pair with a longer reply would be cut mid-reasoning.
MAX_PAIR_THINK = 23000
STAY_SHORT = 800
MIN_KEEP_GOING = 400

app = modal.App("concise-reasoning-hard-pairs")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'math-verify[antlr4_13_2]==0.9.0'"
    )
    .env({"HF_HOME": "/vol/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_python_source("grading", "eval_concise", "modal_eval")
)
with image.imports():
    from eval_concise import llama_4_scaling_override
    from math_verify import parse, verify
    from vllm import LLM, SamplingParams


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _samples(name: str) -> list[dict]:
    return [r for path in sorted((HARD / "samples").glob(f"{name}-*.jsonl")) for r in _read(path)]


def _solved(answer: str, gold: str) -> bool:
    return bool(answer) and verify(parse(f"${gold}$"), parse(answer))


def _sample(model: str, problems: list[dict], out: Path, seed: int, deadline: float) -> dict:
    """Samples the problems not yet in out, CHUNK at a time with a commit after each, until the next chunk would
    likely end past deadline (a time.monotonic() value); a later call resumes where this one stopped."""
    done = {r["id"] for r in _read(out)}
    todo = [p for p in problems if p["id"] not in done]
    llm = LLM(
        model=model,
        tokenizer_mode="hf",
        config_format="hf",
        load_format="hf",
        max_model_len=MAX_TOKENS + 1024,
        hf_overrides=llama_4_scaling_override(model),
        seed=seed,
    )
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("[/THINK]")
    params = SamplingParams(
        n=SAMPLES, temperature=0.7, top_p=0.95, max_tokens=MAX_TOKENS, seed=seed, skip_special_tokens=False
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    longest_chunk = 0.0
    for start in range(0, len(todo), CHUNK):
        if time.monotonic() + 1.5 * longest_chunk > deadline:
            break
        began = time.monotonic()
        chunk = todo[start : start + CHUNK]
        outputs = llm.chat([[{"role": "user", "content": p["problem"]}] for p in chunk], params)
        with out.open("a") as f:
            for p, o in zip(chunk, outputs, strict=True):
                replies = []
                for comp in o.outputs:
                    ids = list(comp.token_ids)
                    closed = end_think in ids and comp.finish_reason != "length"
                    think = ids.index(end_think) if closed else len(ids)
                    answer = tok.decode(ids[think + 1 :], skip_special_tokens=True) if closed else ""
                    text = tok.decode(ids, skip_special_tokens=False).removesuffix(tok.eos_token)
                    replies.append(
                        {
                            "think_tokens": think,
                            "closed": closed,
                            "correct": closed and text.startswith("[THINK]") and _solved(answer, p["answer"]),
                            "text": text,
                        }
                    )
                f.write(json.dumps({**p, "model": model, "replies": replies}) + "\n")
        volume.commit()
        longest_chunk = max(longest_chunk, time.monotonic() - began)
    rows = _read(out)
    return {
        "todo": len(problems) - len(rows),
        "problems": len(rows),
        "solved_any": sum(any(x["correct"] for x in r["replies"]) for r in rows),
        "solved_none": sum(not any(x["correct"] for x in r["replies"]) for r in rows),
    }


def _deadline(minutes: int) -> float:
    # Leaves time for the last commit inside the function timeout (_timeout).
    return time.monotonic() + (minutes - 3) * 60


def _timeout(minutes: int) -> int:
    return (minutes + 5) * 60


@app.function(image=image, gpu="H200", volumes={"/vol": volume}, timeout=_timeout(150))
def sample_shard(shard: int, limit: int = 0, minutes: int = 150) -> dict:
    """The run's minutes bound both the sampling (a deadline) and the function's timeout (set by the caller)."""
    deadline = _deadline(minutes)
    volume.reload()
    pool = _read(HARD / "pool.jsonl")
    if limit:
        pool = pool[:limit]
    else:
        math_l5 = [r for r in pool if r["source"] == "math_l5"]
        kept = {r["id"] for r in random.Random(0).sample(math_l5, min(MATH_L5_KEEP, len(math_l5)))}
        pool = [r for r in pool if r["source"] != "math_l5" or r["id"] in kept]
    # Every chunk mixes the sources, so the first commits already show each source's pair yield.
    random.Random(0).shuffle(pool)
    mine = pool[shard::SHARDS]
    name = "smoke-release" if limit else "release"
    return _sample(TRAINED, mine, HARD / "samples" / f"{name}-{shard}.jsonl", seed=shard, deadline=deadline)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/vol": volume},
    timeout=_timeout(120),
    secrets=[modal.Secret.from_name("hf-gabrielfior")],
)
def sample_unsolved_on_base(minutes: int = 120) -> dict:
    deadline = _deadline(minutes)
    volume.reload()
    unsolved = [
        {k: r[k] for k in ("id", "source", "level", "problem", "answer")}
        for r in _samples("release")
        if not any(x["correct"] for x in r["replies"])
    ]
    return _sample(BASE, unsolved, HARD / "samples" / "base-0.jsonl", seed=100, deadline=deadline)


def _reply(text: str) -> list[dict]:
    think, answer = text.removeprefix("[THINK]").split("[/THINK]", 1)
    return [{"role": "assistant", "reasoning_content": think, "content": answer.strip()}]


def _pair(problem: dict, chosen: dict, rejected: dict, kind: str) -> dict:
    return {
        "prompt": [{"role": "user", "content": problem["problem"]}],
        "chosen": _reply(chosen["text"]),
        "rejected": _reply(rejected["text"]),
        "chosen_think": chosen["think_tokens"],
        "rejected_think": rejected["think_tokens"],
        "source": problem["source"],
        "kind": kind,
    }


@app.function(image=image, volumes={"/vol": volume}, timeout=1800)
def build_pairs_on_volume() -> dict:
    """Writes the step-3 pairs; returns their counts and median reasoning lengths."""
    volume.reload()
    base = {r["id"]: r for r in _samples("base")}
    keep_going = []
    for r in _samples("release"):
        right = sorted((x for x in r["replies"] if x["correct"]), key=lambda x: x["think_tokens"])
        # A wrong reply that finished: the model stopped and committed, which is the behaviour this step corrects.
        wrong = sorted((x for x in r["replies"] if x["closed"] and not x["correct"]), key=lambda x: x["think_tokens"])
        kind = "keep_going"
        if not right and r["id"] in base:
            right = sorted((x for x in base[r["id"]]["replies"] if x["correct"]), key=lambda x: x["think_tokens"])
            kind = "keep_going_from_base"
        right = [x for x in right if x["think_tokens"] <= MAX_PAIR_THINK]
        shorter_wrong = [w for w in wrong if right and w["think_tokens"] < right[-1]["think_tokens"]]
        if right and shorter_wrong:
            rejected = shorter_wrong[0]
            chosen = next(x for x in right if x["think_tokens"] > rejected["think_tokens"])
            keep_going.append(_pair(r, chosen, rejected, kind))
    stay_short = _read(Path("/vol/pairs/train.jsonl"))
    random.Random(0).shuffle(stay_short)
    stay_short = [{**p, "kind": "stay_short"} for p in stay_short[: max(len(keep_going), STAY_SHORT)]]
    pairs = keep_going + stay_short
    random.Random(1).shuffle(pairs)
    (HARD / "pairs").mkdir(parents=True, exist_ok=True)
    (HARD / "pairs" / "train.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    volume.commit()

    def median(xs: list[int]) -> int:
        return sorted(xs)[len(xs) // 2] if xs else 0

    stats = {}
    for kind in sorted({p["kind"] for p in pairs}):
        ps = [p for p in pairs if p["kind"] == kind]
        stats[kind] = {
            "pairs": len(ps),
            "median_think_chosen": median([p["chosen_think"] for p in ps]),
            "median_think_rejected": median([p["rejected_think"] for p in ps]),
            "by_source": {s: sum(p["source"] == s for p in ps) for s in sorted({p["source"] for p in ps})},
        }
    stats["enough_keep_going"] = len(keep_going) >= MIN_KEEP_GOING
    return stats


@app.local_entrypoint()
def sample_release(minutes: int = 150, limit: int = 0) -> None:
    """Spawns SHARDS H200 runs of at most --minutes each and returns; --limit N samples N pool problems as a smoke run.
    Worst-case cost is SHARDS x (minutes + 5) H200-minutes; rerunning resumes."""
    fn = sample_shard.with_options(timeout=_timeout(minutes))
    for s in range(SHARDS):
        print(fn.spawn(s, limit, minutes).object_id, flush=True)


@app.local_entrypoint()
def sample_base(minutes: int = 120) -> None:
    print(sample_unsolved_on_base.with_options(timeout=_timeout(minutes)).spawn(minutes).object_id, flush=True)


@app.local_entrypoint()
def build_pairs() -> None:
    print(json.dumps(build_pairs_on_volume.remote(), indent=1), flush=True)
