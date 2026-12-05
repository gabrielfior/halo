"""Checks of one reply against a recorded check, one per domain: a boxed math answer, the exact native tool calls, a
JSON object, and IFEval's instruction checks (lm-eval's, an optional dependency), plus RLVR-IFeval's checker mapping."""

import ast
import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from halo.rewards.graders.matching import extract_last_boxed, is_correct_answer

IFEVAL_EXTRA = "lm-eval[ifeval]"
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _relation(quantifier: str, n: int) -> tuple[str, int] | None:
    """lm-eval knows "at least" and "less than"; RLVR's "around" has no checker."""
    return {"at least": ("at least", n), "at most": ("less than", n + 1)}.get(quantifier)


def _counted(name: str, relation_key: str) -> Callable[[dict], dict | None]:
    def kwargs(ground_truth: dict) -> dict | None:
        rel = _relation(ground_truth["quantifier"], ground_truth["N"])
        return {name: rel[1], relation_key: rel[0]} if rel else None

    return kwargs


# allenai/RLVR-IFeval's checker -> lm-eval's IFEval instruction and its kwargs. Keyword and letter frequency and "choose
# from" are left out: their RLVR wording asks for something lm-eval's checker does not test.
RLVR_IFEVAL_CHECKS: dict[str, tuple[str, Callable[[dict], dict | None]]] = {
    "validate_lowercase": ("change_case:english_lowercase", lambda g: {}),
    "validate_uppercase": ("change_case:english_capital", lambda g: {}),
    "validate_no_commas": ("punctuation:no_comma", lambda g: {}),
    "validate_quotation": ("startend:quotation", lambda g: {}),
    "validate_title": ("detectable_format:title", lambda g: {}),
    "validate_json_format": ("detectable_format:json_format", lambda g: {}),
    "validate_two_responses": ("combination:two_responses", lambda g: {}),
    "verify_paragraph_count": ("length_constraints:number_paragraphs", lambda g: {"num_paragraphs": g["N"]}),
    "validate_paragraphs": (
        "length_constraints:nth_paragraph_first_word",
        lambda g: {"num_paragraphs": g["N"], "nth_paragraph": g["i"], "first_word": g["first_word"]},
    ),
    "validate_highlighted_sections": (
        "detectable_format:number_highlighted_sections",
        lambda g: {"num_highlights": g["N"]},
    ),
    "validate_sections": (
        "detectable_format:multiple_sections",
        lambda g: {"section_spliter": g["section_splitter"], "num_sections": g["N"]},
    ),
    "validate_placeholders": ("detectable_content:number_placeholders", lambda g: {"num_placeholders": g["N"]}),
    "verify_bullet_points": ("detectable_format:number_bullet_lists", lambda g: {"num_bullets": g["N"]}),
    "verify_postscript": ("detectable_content:postscript", lambda g: {"postscript_marker": g["postscript_marker"]}),
    "validate_end": ("startend:end_checker", lambda g: {"end_phrase": g["end_phrase"]}),
    "verify_keywords": ("keywords:existence", lambda g: {"keywords": g["keyword_list"]}),
    "validate_forbidden_words": ("keywords:forbidden_words", lambda g: {"forbidden_words": g["forbidden_words"]}),
    "validate_repeat_prompt": ("combination:repeat_prompt", lambda g: {"prompt_to_repeat": g["original_prompt"]}),
    "validate_word_constraint": ("length_constraints:number_words", _counted("num_words", "relation")),
    "verify_sentence_constraint": ("length_constraints:number_sentences", _counted("num_sentences", "relation")),
    "validate_frequency_capital_words": (
        "change_case:capital_word_frequency",
        _counted("capital_frequency", "capital_relation"),
    ),
}


def resolve_ifeval_check(ground_truth: dict, prompt: str) -> dict | None:
    """The IFEval check of an RLVR-IFeval row (``{"id", "kwargs", "prompt"}``), or ``None`` for a type with no checker."""
    mapped = RLVR_IFEVAL_CHECKS.get(ground_truth["func_name"])
    if mapped is None:
        return None
    instruction_id, kwargs_of = mapped
    kwargs = kwargs_of(ground_truth)
    return None if kwargs is None else {"id": instruction_id, "kwargs": kwargs, "prompt": prompt}


def is_ifeval_followed(answer: str, check: dict) -> bool:
    """lm-eval's strict IFEval check of ``answer`` against ``check`` (:func:`resolve_ifeval_check`'s shape)."""
    try:
        from lm_eval.tasks.ifeval import instructions_registry  # noqa: PLC0415  an optional extra
    except ImportError as e:
        raise ImportError(
            f"Grading instruction following needs lm-eval's IFEval checks: pip install '{IFEVAL_EXTRA}'."
        ) from e
    instruction = instructions_registry.INSTRUCTION_DICT[check["id"]](check["id"])
    instruction.build_description(**check["kwargs"])
    args = instruction.get_instruction_args()
    if args and "prompt" in args:
        instruction.build_description(prompt=check["prompt"])
    return bool(answer.strip()) and bool(instruction.check_following(answer))


def _literal(text: str) -> Any:
    """JSON, else a Python literal: some tool-call references are written with single quotes."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def canonical_arguments(arguments: Any) -> str:
    """A call's arguments as sorted-key JSON, from a mapping or its text; raises ``ValueError`` on unparsable text."""
    try:
        return json.dumps(_literal(arguments) if isinstance(arguments, str) else arguments, sort_keys=True)
    except SyntaxError as e:
        raise ValueError(f"unparsable tool-call arguments: {arguments!r}") from e


def is_tool_calls_match(calls: Sequence[tuple[str, str]], gold: Sequence[Sequence[str]]) -> bool:
    """Whether the ``(name, arguments)`` calls equal ``gold``'s ``(name, canonical arguments)`` as a multiset."""
    try:
        made = sorted((name.strip(), canonical_arguments(arguments)) for name, arguments in calls)
    except ValueError:
        return False
    return made == sorted(tuple(call) for call in gold)


def is_json_match(answer: str, gold: Any) -> bool:
    """Whether ``answer``, a code fence stripped, parses to ``gold``."""
    try:
        return json.loads(_JSON_FENCE_RE.sub("", answer.strip())) == gold
    except json.JSONDecodeError:
        return False


def is_math_match(answer: str, gold: str) -> bool:
    """Whether the last ``\\boxed{}`` of ``answer`` matches ``gold`` (:func:`is_correct_answer`)."""
    boxed = extract_last_boxed(answer)
    return boxed is not None and is_correct_answer(boxed, gold)
