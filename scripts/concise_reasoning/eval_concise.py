"""Scores one model on concise reasoning: accuracy and reasoning tokens on held-out MATH and GSM8K test problems.

Runs in Halo's public vLLM image with nothing installed. The eval set (1,000 MATH test problems outside MATH-500 and
GSM8K's test problems, minus the ones used to pick checkpoints and any near duplicate of a training prompt) comes
from a HuggingFace dataset, private until the submission: set HF_TOKEN to a token that can read it. One sample
per problem at the release's sampling (temperature 0.7, top-p 0.95), seeded by --seed; --hint appends the brevity
instruction to every problem, the prompt-only baseline.

    docker run --rm --gpus all -e HF_TOKEN -v "$PWD:/workspace" -w /workspace --entrypoint python \
        public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 scripts/concise_reasoning/eval_concise.py \
        --model gabrielfior/Ministral-3-8B-Reasoning-Concise --seed 0

Prints a JSON summary per source and writes every record to --out.
"""

import argparse
import json
from pathlib import Path

from grading import HINT_SUFFIX, is_correct
from huggingface_hub import hf_hub_download
from vllm import LLM, SamplingParams

EVAL_DATASET = "gabrielfior/ministral3-concise-reasoning-eval"
MAX_MODEL_LEN = 16384


def llama_4_scaling_override(model: str) -> dict:
    """The tower's query scale as a vLLM override: the config.json route reads it only from params.json's field."""
    path = Path(model) / "config.json" if Path(model).is_dir() else Path(hf_hub_download(model, "config.json"))
    rope = json.loads(path.read_text())["text_config"]["rope_parameters"]
    scale = {
        "original_max_position_embeddings": rope["original_max_position_embeddings"],
        "beta": rope["llama_4_scaling_beta"],
    }
    return {"text_config": {"llama_4_scaling": scale}}


def _summarize(records: list[dict]) -> dict:
    summary = {}
    for source in sorted({r["source"] for r in records}):
        rs = [r for r in records if r["source"] == source]
        summary[source] = {
            "n": len(rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "mean_tokens": round(sum(r["tokens"] for r in rs) / len(rs), 1),
            "mean_think_tokens": round(sum(r["think_tokens"] for r in rs) / len(rs), 1),
            "truncated": round(sum(r["truncated"] for r in rs) / len(rs), 4),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Hub ID or local path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hint", action="store_true", help="append the brevity instruction to every problem")
    parser.add_argument("--data", default="", help="local eval.jsonl instead of the Hub dataset")
    parser.add_argument("--limit", type=int, default=0, help="score only the first N problems (a smoke test)")
    parser.add_argument(
        "--max-model-len", type=int, default=MAX_MODEL_LEN, help="context window; the reply gets all but 1,024"
    )
    parser.add_argument("--keep-text", action="store_true", help="also record the reasoning and the answer text")
    parser.add_argument("--out", default="", help="records JSONL (default: eval-<model>-seed<seed>[-hint].jsonl)")
    args = parser.parse_args()

    path = args.data or hf_hub_download(EVAL_DATASET, "eval.jsonl", repo_type="dataset")
    problems = [json.loads(line) for line in Path(path).read_text().splitlines()]
    problems = problems[: args.limit] if args.limit else problems
    llm = LLM(
        model=args.model,
        tokenizer_mode="hf",
        config_format="hf",
        load_format="hf",
        max_model_len=args.max_model_len,
        hf_overrides=llama_4_scaling_override(args.model),
        seed=args.seed,
    )
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("[/THINK]")
    params = SamplingParams(
        temperature=0.7, top_p=0.95, max_tokens=args.max_model_len - 1024, seed=args.seed, skip_special_tokens=False
    )
    suffix = HINT_SUFFIX if args.hint else ""
    outputs = llm.chat([[{"role": "user", "content": p["problem"] + suffix}] for p in problems], params)
    records = []
    for p, out in zip(problems, outputs, strict=True):
        comp = out.outputs[0]
        ids = list(comp.token_ids)
        closed = end_think in ids
        think_tokens = ids.index(end_think) if closed else len(ids)
        answer = tok.decode(ids[think_tokens + 1 :], skip_special_tokens=True) if closed else ""
        records.append(
            {
                "model": args.model,
                "seed": args.seed,
                "hint": args.hint,
                "id": p["id"],
                "source": p["source"],
                "level": p["level"],
                "tokens": len(ids),
                "think_tokens": think_tokens,
                "closed": closed,
                "truncated": comp.finish_reason == "length",
                "correct": closed and is_correct(answer, p["answer"]),
                **(
                    {"think_text": tok.decode(ids[:think_tokens], skip_special_tokens=True), "answer_text": answer}
                    if args.keep_text
                    else {}
                ),
            }
        )
    name = args.model.rstrip("/").split("/")[-1]
    out = Path(args.out or f"eval-{name}-seed{args.seed}{'-hint' if args.hint else ''}.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps({"model": args.model, "seed": args.seed, "hint": args.hint, **_summarize(records)}), flush=True)


if __name__ == "__main__":
    main()
