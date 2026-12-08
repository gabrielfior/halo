"""New hard problems for step 3, written and cross-checked by open models on Nebius Token Factory.

A generator writes a new problem in the style and difficulty of a pool problem, with an integer answer; two solvers
of other model families solve it blind. A problem is kept only when both solvers reach the generator's answer. The
spend is tallied from each response's token usage at the listed prices, and the run stops before --budget.

    NEBIUS_API_KEY=... uv run --with openai python scripts/concise_reasoning/nebius_variants.py \
        --pool pool.jsonl --out variants.jsonl --attempts 1200 --budget 30 [--start 1200]
"""

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path

from openai import AsyncOpenAI

BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
GENERATOR = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
SOLVERS = ("openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash")
# USD per token (prompt, completion), from the Token Factory model list.
PRICES = {
    GENERATOR: (0.30e-6, 1.20e-6),
    "openai/gpt-oss-120b": (0.15e-6, 0.60e-6),
    "zai-org/GLM-5.3-Flash": (0.15e-6, 0.50e-6),
}
SEED_SOURCES = ("aime_old", "omni", "amc")
CONCURRENCY = 24

WRITE = """Here is a competition math problem:

{problem}

Write one NEW problem of the same style and difficulty. Change the setting, the numbers or the structure so that it \
is not a copy and its answer differs. It must be self-contained, unambiguous, and have exactly one answer, an integer \
from 0 to 999. Solve it carefully yourself.

Reply with only a JSON object: {{"problem": "<the new problem, LaTeX allowed>", "answer": <integer>}}"""
SOLVE = "{problem}\n\nGive the final answer as an integer in \\boxed{{}}."


def _boxed_int(text: str) -> int | None:
    found = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text or "")
    return int(found[-1]) if found else None


def _parse(text: str) -> tuple[str, int]:
    """Reads the generator's JSON; raises ValueError or KeyError when it holds no problem and integer answer."""
    # JSON that escapes its backslashes parses as is. LaTeX written with single backslashes would read \frac as a form
    # feed and \times as a tab, so there every backslash not before a quote counts as literal.
    if "\\\\" not in text:
        text = re.sub(r'\\(?!")', r"\\\\", text)
    item = json.loads(text, strict=False)
    return str(item["problem"]).strip(), int(item["answer"])


class Ledger:
    def __init__(self, budget: float) -> None:
        self.budget, self.spent, self.calls = budget, 0.0, 0

    def add(self, model: str, usage) -> None:
        prompt, completion = PRICES[model]
        self.spent += usage.prompt_tokens * prompt + usage.completion_tokens * completion
        self.calls += 1

    @property
    def open(self) -> bool:
        return self.spent < self.budget


async def _chat(client: AsyncOpenAI, ledger: Ledger, model: str, content: str, max_tokens: int) -> str:
    response = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}], max_tokens=max_tokens, temperature=0.6
    )
    ledger.add(model, response.usage)
    return response.choices[0].message.content or ""


async def _attempt(client: AsyncOpenAI, ledger: Ledger, seed: dict, n: int) -> dict:
    record = {"id": f"nebius-variant-{n}", "seed_id": seed["id"], "kept": False}
    reply = await _chat(client, ledger, GENERATOR, WRITE.format(problem=seed["problem"]), 16384)
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        problem, answer = _parse(match.group(0) if match else "")
    except (KeyError, TypeError, ValueError):
        return {**record, "reason": "unparsable", "reply_tail": reply[-400:]}
    if str(answer) == seed["answer"].strip():
        return {**record, "reason": "same_answer_as_seed"}
    solved = await asyncio.gather(*(_chat(client, ledger, m, SOLVE.format(problem=problem), 16384) for m in SOLVERS))
    answers = [_boxed_int(s) for s in solved]
    kept = all(a == answer for a in answers)
    return {
        **record,
        "kept": kept,
        "reason": "agreed" if kept else "disagreed",
        "problem": problem,
        "answer": str(answer),
        "solver_answers": answers,
        "source": "nebius_variant",
        "level": seed["source"],
    }


async def _run(args: argparse.Namespace) -> dict:
    pool = [json.loads(line) for line in Path(args.pool).read_text().splitlines()]
    seeds = [r for r in pool if r["source"] in SEED_SOURCES]
    random.Random(0).shuffle(seeds)
    client = AsyncOpenAI(base_url=BASE_URL, api_key=os.environ["NEBIUS_API_KEY"])
    ledger, gate = Ledger(args.budget), asyncio.Semaphore(CONCURRENCY)

    async def one(n: int) -> dict | None:
        async with gate:
            if not ledger.open:
                return None
            try:
                return await _attempt(client, ledger, seeds[n % len(seeds)], n)
            except Exception as error:  # a failed call costs nothing and must not stop the batch
                return {"id": f"nebius-variant-{n}", "kept": False, "reason": f"error: {type(error).__name__}"}

    numbers = range(args.start, args.start + args.attempts)
    results = [r for r in await asyncio.gather(*(one(n) for n in numbers)) if r]
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in results))
    reasons = {}
    for r in results:
        reasons[r["reason"].split(":")[0]] = reasons.get(r["reason"].split(":")[0], 0) + 1
    return {
        "attempts": len(results),
        "kept": sum(r["kept"] for r in results),
        "reasons": reasons,
        "calls": ledger.calls,
        "spent_usd": round(ledger.spent, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", required=True, help="pool.jsonl from modal_hard_pool.py")
    parser.add_argument("--out", required=True, help="every attempt, kept or not, with its reason")
    parser.add_argument("--attempts", type=int, default=1200)
    parser.add_argument("--start", type=int, default=0, help="first attempt number; a later batch takes new seeds")
    parser.add_argument("--budget", type=float, default=30.0, help="USD; no new attempt starts past it")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(_run(args))), flush=True)


if __name__ == "__main__":
    main()
