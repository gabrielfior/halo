"""Step 3 teacher solutions: Mistral Large 4 solves hard-pool problems with its reasoning kept, graded with Math-Verify.

Each problem gets one reply through the Mistral API or OpenRouter; the record keeps the reasoning text, the answer text,
the token usage and whether Math-Verify finds the gold answer in the answer text (never the eval's checker). The run
appends as replies arrive, skips ids already in --out, and starts no request once the tallied spend reaches --budget.

    uv run --no-project --python 3.12 --with httpx --with 'math-verify[antlr4_13_2]==0.9.0' \
        python scripts/concise_reasoning/mistral_teacher.py --pool pool.jsonl --out teacher.jsonl \
        --provider mistral --limit 20 --budget 1
"""

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import httpx
from math_verify import parse, verify

PROVIDERS = {
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY", "mistral-large-4-0"),
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
        "mistralai/mistral-large-4-0",
    ),
}
# USD per token (prompt, completion), OpenRouter's listed Large 4 price; reasoning tokens bill as completion.
PRICE = (0.70e-6, 2.10e-6)
SOURCES = ("aime_old", "omni", "amc", "nebius_variant")
# Ministral's 24,576-token training rows leave room for about this much of the teacher's reasoning and answer.
MAX_TOKENS = 22000
SOLVE = "{problem}\n\nPut the final answer in \\boxed{{}}."


def _split(message: dict, provider: str) -> tuple[str, str]:
    """Returns (reasoning, answer) text; Mistral sends typed chunks, OpenRouter a reasoning field beside the content."""
    if provider == "openrouter":
        return message.get("reasoning") or "", message.get("content") or ""
    content = message.get("content") or ""
    if isinstance(content, str):
        return "", content
    thinking = "".join(
        part["text"]
        for chunk in content
        if chunk["type"] == "thinking"
        for part in chunk["thinking"]
        if "text" in part
    )
    return thinking, "".join(chunk["text"] for chunk in content if chunk["type"] == "text")


def _solved(answer: str, gold: str) -> bool:
    return bool(answer) and verify(parse(f"${gold}$"), parse(answer))


async def _solve(client: httpx.AsyncClient, provider: str, problem: dict) -> dict:
    url, key, model = PROVIDERS[provider]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": SOLVE.format(problem=problem["problem"])}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
        "top_p": 0.95,
    }
    if provider == "openrouter":
        body["reasoning"] = {"enabled": True}
    for attempt in range(6):
        response = await client.post(url, json=body, headers={"Authorization": f"Bearer {os.environ[key]}"})
        if response.status_code not in (429, 500, 502, 503, 504, 520):
            break
        await asyncio.sleep(2**attempt * 5)
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    thinking, answer = _split(choice["message"], provider)
    return {
        **{k: problem[k] for k in ("id", "source", "level", "problem", "answer")},
        "provider": provider,
        "model": model,
        "finish_reason": choice.get("finish_reason"),
        "thinking": thinking,
        "answer_text": answer,
        "usage": data["usage"],
        "correct": choice.get("finish_reason") == "stop" and _solved(answer, problem["answer"]),
    }


async def _run(args: argparse.Namespace) -> dict:
    pool = [json.loads(line) for line in Path(args.pool).read_text().splitlines()]
    pool = [r for r in pool if r["source"] in SOURCES]
    random.Random(0).shuffle(pool)
    out = Path(args.out)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [r for r in pool[args.start : args.start + args.limit] if r["id"] not in done]
    spent, gate, lock = [0.0], asyncio.Semaphore(args.concurrency), asyncio.Lock()
    counts = {"replies": 0, "correct": 0, "errors": 0}

    async def one(client: httpx.AsyncClient, problem: dict) -> None:
        async with gate:
            if spent[0] >= args.budget:
                return
            try:
                record = await _solve(client, args.provider, problem)
            except (httpx.HTTPError, KeyError, IndexError) as error:  # a failed call is retried by a later run
                counts["errors"] += 1
                print(f"{problem['id']}: {type(error).__name__} {str(error)[:200]}", flush=True)
                return
            usage = record["usage"]
            async with lock:
                spent[0] += usage["prompt_tokens"] * PRICE[0] + usage["completion_tokens"] * PRICE[1]
                counts["replies"] += 1
                counts["correct"] += record["correct"]
                with out.open("a") as f:
                    f.write(json.dumps(record) + "\n")

    async with httpx.AsyncClient(timeout=httpx.Timeout(1800.0)) as client:
        await asyncio.gather(*(one(client, p) for p in todo))
    return {**counts, "spent_usd_estimate": round(spent[0], 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", required=True, help="pool.jsonl from modal_hard_pool.py")
    parser.add_argument("--out", required=True, help="appended to; ids already there are skipped")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="mistral")
    parser.add_argument("--start", type=int, default=0, help="offset into the shuffled problems")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--budget", type=float, default=1.0, help="USD; no request starts past it")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(_run(args))), flush=True)


if __name__ == "__main__":
    main()
