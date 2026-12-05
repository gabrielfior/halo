"""Verified length preference pairs: grade a prompt's sampled replies, keep a prompt its model solves reliably, and
pair its shortest correct reply (chosen) with its longest (rejected) as a DPO row, so a pair teaches length, never
correctness. Replies are in Mistral 3 reasoning wire form (``[THINK]...[/THINK]`` then text or native tool calls)."""

import json
import logging
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from halo.rewards.graders.reply_checks import (
    is_ifeval_followed,
    is_json_match,
    is_math_match,
    is_tool_calls_match,
)

logger = logging.getLogger(__name__)

THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"
EOS = "</s>"


@dataclass(frozen=True)
class PairRule:
    """When a prompt's correct replies make a pair. ``max_length`` is the trainer's: a longer pair is dropped, as DPO
    would truncate it keeping its start."""

    min_correct: int = 3
    min_ratio: float = 1.5
    min_gap: int = 100
    max_length: int = 9216


def split_answer(answer: str) -> tuple[str, list[tuple[str, str]]]:
    """The text before the first call, and each ``[TOOL_CALLS]name[ARGS]arguments`` call as written."""
    content, *calls = answer.removesuffix(EOS).split(TOOL_CALLS)
    return content.strip(), [tuple(c.split(ARGS, 1)) if ARGS in c else (c, "") for c in calls]


def is_reply_correct(check: dict, answer: str) -> bool:
    """``answer`` (the reply after its reasoning) graded by the check's kind: ``answer`` (a boxed math or letter
    answer), ``calls`` (native tool calls), ``gold`` (a JSON object) or ``id`` (an IFEval instruction)."""
    content, calls = split_answer(answer)
    if "calls" in check:
        return is_tool_calls_match(calls, check["calls"])
    if calls:
        return False
    if "gold" in check:
        return is_json_match(content, check["gold"])
    if "id" in check:
        return is_ifeval_followed(content, check)
    if "answer" in check:
        return is_math_match(content, check["answer"])
    raise ValueError(f"a check needs one of 'answer', 'calls', 'gold' or 'id'; got {sorted(check)}")


def build_reply_message(text: str) -> dict:
    """The assistant message of a sampled reply, its reasoning in ``reasoning_content`` and its calls as
    ``tool_calls`` whose arguments keep the sampled text."""
    think, answer = text.removeprefix(THINK_OPEN).split(THINK_CLOSE, 1)
    content, calls = split_answer(answer)
    message = {"role": "assistant", "reasoning_content": think, "content": content}
    if calls:
        message["tool_calls"] = [
            {"type": "function", "function": {"name": name.strip(), "arguments": arguments}}
            for name, arguments in calls
        ]
    return message


def select_pair(correct: list[dict], prompt_tokens: int, rule: PairRule) -> tuple[dict, dict] | None:
    """The shortest and longest of a prompt's correct replies by total tokens, or ``None`` when there are too few, they
    differ too little, the shorter one reasons longer, or the longer pair exceeds ``rule.max_length``."""
    if len(correct) < rule.min_correct:
        return None
    short = min(correct, key=lambda x: x["tokens"])
    long = max(correct, key=lambda x: x["tokens"])
    if (
        long["tokens"] >= rule.min_ratio * short["tokens"]
        and long["tokens"] - short["tokens"] >= rule.min_gap
        and short["think_tokens"] <= long["think_tokens"]
        and prompt_tokens + long["tokens"] < rule.max_length
    ):
        return short, long
    return None


def _is_usable(sample: dict) -> bool:
    """A reply that closed its reasoning, finished, and opened the reasoning itself: one without the marker would
    teach skipping it."""
    return sample["closed"] and not sample["truncated"] and sample["text"].startswith(THINK_OPEN)


def build_length_pairs(
    records: Iterable[dict], rule: PairRule, max_pairs: dict[str, int] | None = None, seed: int = 0
) -> tuple[list[dict], dict[str, dict]]:
    """DPO rows from records ``{id, source, prompt, tools?, check, prompt_tokens, samples}``, each sample ``{text,
    answer, tokens, think_tokens, closed, truncated}``, capped per source by ``max_pairs``; and per-source counts."""
    by_source: dict[str, list[dict]] = {}
    stats: dict[str, dict] = {}
    for rec in records:
        s = stats.setdefault(rec["source"], {"prompts": 0, "samples": 0, "correct": 0, "reliable": 0, "pairs": 0})
        s["prompts"] += 1
        s["samples"] += len(rec["samples"])
        correct = [x for x in rec["samples"] if _is_usable(x) and is_reply_correct(rec["check"], x["answer"])]
        s["correct"] += len(correct)
        s["reliable"] += len(correct) >= rule.min_correct
        pair = select_pair(correct, rec["prompt_tokens"], rule)
        if pair is None:
            continue
        short, long = pair
        by_source.setdefault(rec["source"], []).append(
            {
                "id": rec["id"],
                "source": rec["source"],
                "prompt": rec["prompt"],
                "chosen": [build_reply_message(short["text"])],
                "rejected": [build_reply_message(long["text"])],
                "tools": rec.get("tools"),
                "chosen_tokens": short["tokens"],
                "rejected_tokens": long["tokens"],
            }
        )
    pairs = []
    for source, rows in sorted(by_source.items()):
        random.Random(seed).shuffle(rows)
        kept = rows[: (max_pairs or {}).get(source, len(rows))]
        stats[source]["pairs"] = len(kept)
        pairs += kept
    random.Random(seed).shuffle(pairs)
    return pairs, stats


def run_length_pairs(
    input_path: str, output_path: str, rule: PairRule, max_pairs: dict[str, int] | None = None, seed: int = 0
) -> dict[str, dict]:
    """Read records from ``input_path`` (JSONL), write the DPO rows to ``output_path`` (JSONL); returns the counts."""
    with open(input_path, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    pairs, stats = build_length_pairs(records, rule, max_pairs, seed)
    Path(output_path).write_text("".join(json.dumps(p) + "\n" for p in pairs), encoding="utf-8")
    logger.info("wrote %d pairs to %s: %s", len(pairs), output_path, json.dumps(stats))
    return stats
