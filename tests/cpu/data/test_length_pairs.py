#!/usr/bin/env python
"""``halo/data/length_pairs.py`` and ``halo/rewards/graders/reply_checks.py``: which sampled replies make a verified
length pair, how each domain grades a reply, and the RLVR-IFeval to lm-eval mapping."""

import json

import pytest

from halo.data.length_pairs import (
    PairRule,
    build_length_pairs,
    build_reply_message,
    is_reply_correct,
    run_length_pairs,
    select_pair,
)
from halo.rewards.graders.reply_checks import (
    RLVR_IFEVAL_CHECKS,
    canonical_arguments,
    is_ifeval_followed,
    is_json_match,
    is_tool_calls_match,
    resolve_ifeval_check,
)


def _sample(tokens: int, think: int | None = None, answer: str = "\\boxed{4}", **flags) -> dict:
    think = tokens - 10 if think is None else think
    return {
        "text": f"[THINK]{'x' * 3}[/THINK]{answer}</s>",
        "answer": answer + "</s>",
        "tokens": tokens,
        "think_tokens": think,
        "closed": flags.get("closed", True),
        "truncated": flags.get("truncated", False),
    }


RULE = PairRule(min_correct=3, min_ratio=1.5, min_gap=100, max_length=9216)


def test_the_pair_is_the_shortest_and_longest_correct_reply():
    correct = [_sample(400), _sample(200), _sample(900), _sample(500)]
    short, long = select_pair(correct, prompt_tokens=50, rule=RULE)
    assert (short["tokens"], long["tokens"]) == (200, 900)


@pytest.mark.parametrize(
    ("correct", "prompt_tokens"),
    [
        ([_sample(200), _sample(900)], 50),  # fewer than min_correct
        ([_sample(200), _sample(250), _sample(290)], 50),  # ratio under 1.5
        ([_sample(100), _sample(150), _sample(190)], 50),  # ratio met, gap under 100
        ([_sample(200, think=500), _sample(300), _sample(900, think=400)], 50),  # chosen reasons longer
        ([_sample(200), _sample(500), _sample(9000)], 300),  # prompt + rejected over max_length
    ],
    ids=["too-few", "ratio", "gap", "think-order", "length-cap"],
)
def test_no_pair_where_the_rule_refuses(correct, prompt_tokens):
    assert select_pair(correct, prompt_tokens, RULE) is None


def test_only_finished_correct_replies_count_toward_the_pair():
    record = {
        "id": "m1",
        "source": "math",
        "prompt": [{"role": "user", "content": "2+2?"}],
        "check": {"answer": "4"},
        "prompt_tokens": 20,
        "samples": [
            _sample(200),
            _sample(700),
            _sample(150, answer="\\boxed{5}"),  # wrong, shortest
            _sample(5000, truncated=True),  # cut off, longest
            _sample(400),
        ],
    }
    pairs, stats = build_length_pairs([record], RULE)
    assert stats["math"] == {"prompts": 1, "samples": 5, "correct": 3, "reliable": 1, "pairs": 1}
    assert (pairs[0]["chosen_tokens"], pairs[0]["rejected_tokens"]) == (200, 700)
    assert pairs[0]["chosen"][0] == {"role": "assistant", "reasoning_content": "xxx", "content": "\\boxed{4}"}


def test_max_pairs_caps_each_source(tmp_path):
    records = [
        {
            "id": f"q{i}",
            "source": "gsm8k",
            "prompt": [{"role": "user", "content": "q"}],
            "check": {"answer": "4"},
            "prompt_tokens": 20,
            "samples": [_sample(200), _sample(300), _sample(700)],
        }
        for i in range(5)
    ]
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    stats = run_length_pairs(str(src), str(out), RULE, max_pairs={"gsm8k": 2})
    assert stats["gsm8k"]["pairs"] == 2 and len(out.read_text().splitlines()) == 2


def test_a_tool_call_reply_keeps_its_calls_as_sampled():
    text = '[THINK]plan[/THINK][TOOL_CALLS]get_x[ARGS]{"a": 1}[TOOL_CALLS]get_y[ARGS]{"b": 2}</s>'
    assert build_reply_message(text) == {
        "role": "assistant",
        "reasoning_content": "plan",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "get_x", "arguments": '{"a": 1}'}},
            {"type": "function", "function": {"name": "get_y", "arguments": '{"b": 2}'}},
        ],
    }


def test_tool_calls_match_as_a_multiset_with_any_key_order():
    gold = [["get_y", canonical_arguments({"b": 2})], ["get_x", canonical_arguments({"a": 1, "c": [1]})]]
    assert is_tool_calls_match([("get_x", '{"c": [1], "a": 1}'), ("get_y", '{"b": 2}')], gold)
    assert not is_tool_calls_match([("get_x", '{"c": [1], "a": 2}'), ("get_y", '{"b": 2}')], gold)
    assert not is_tool_calls_match([("get_x", '{"c": [1], "a": 1}')], gold)
    assert not is_tool_calls_match([("get_x", "{not json"), ("get_y", '{"b": 2}')], gold)


def test_a_check_grades_only_its_own_kind_of_reply():
    """A prose reply to a tool prompt fails, and a call where text was asked fails."""
    calls = {"calls": [["get_x", canonical_arguments({"a": 1})]]}
    assert is_reply_correct(calls, '[TOOL_CALLS]get_x[ARGS]{"a": 1}</s>')
    assert not is_reply_correct(calls, "I called get_x for you.</s>")
    assert not is_reply_correct({"gold": {"a": 1}}, '[TOOL_CALLS]f[ARGS]{"a": 1}')
    with pytest.raises(ValueError, match="needs one of"):
        is_reply_correct({"reference": "x"}, "x")


def test_json_matches_through_a_code_fence_and_not_on_another_value():
    assert is_json_match('```json\n{"a": 1}\n```', {"a": 1})
    assert is_json_match('{"a": 1}', {"a": 1})
    assert not is_json_match('{"a": 2}', {"a": 1})
    assert not is_json_match("not json", {"a": 1})


def test_the_rlvr_quantifiers_map_onto_lm_evals_relations():
    words = RLVR_IFEVAL_CHECKS["validate_word_constraint"][1]
    assert words({"N": 3, "quantifier": "at least"}) == {"num_words": 3, "relation": "at least"}
    assert words({"N": 3, "quantifier": "at most"}) == {"num_words": 4, "relation": "less than"}
    assert resolve_ifeval_check({"func_name": "validate_word_constraint", "N": 3, "quantifier": "around"}, "p") is None
    assert resolve_ifeval_check({"func_name": "verify_letter_frequency", "N": 3, "letter": "a"}, "p") is None


IFEVAL_CASES = [
    ("validate_lowercase", {}, "all lower here", "Not lower"),
    ("validate_uppercase", {}, "THE WEATHER IS VERY NICE TODAY AND WE WILL GO TO THE PARK.", "Mixed Case"),
    ("validate_no_commas", {}, "no commas here", "a, b"),
    ("validate_quotation", {}, '"quoted"', "unquoted"),
    ("validate_title", {}, "<<My Title>>\nbody", "no title"),
    ("validate_json_format", {}, '{"a": 1}', "not json"),
    ("validate_two_responses", {}, "first answer\n******\nsecond answer", "only one"),
    ("verify_paragraph_count", {"N": 2}, "p1\n***\np2", "p1\n***\np2\n***\np3"),
    (
        "validate_paragraphs",
        {"N": 2, "i": 2, "first_word": "banana"},
        "apple pie.\n\nbanana split.",
        "apple pie.\n\ncherry split.",
    ),
    ("validate_highlighted_sections", {"N": 2}, "*one* and *two*", "*one* only"),
    ("validate_sections", {"N": 2, "section_splitter": "Section:"}, "Section: 1\na\nSection: 2\nb", "Section: 1\na"),
    ("validate_placeholders", {"N": 2}, "[name] at [address]", "[name] only"),
    ("verify_bullet_points", {"N": 2}, "* a\n* b", "* a"),
    ("verify_postscript", {"postscript_marker": "P.S."}, "body\nP.S. later", "body"),
    ("validate_end", {"end_phrase": "That's all."}, "body. That's all.", "That's all. body"),
    ("verify_keywords", {"keyword_list": ["apple", "pear"]}, "apple and pear", "apple only"),
    ("validate_forbidden_words", {"forbidden_words": ["apple"]}, "pear", "apple"),
    ("validate_repeat_prompt", {"original_prompt": "Say hi"}, "Say hi\nhi", "hi"),
    ("validate_word_constraint", {"N": 3, "quantifier": "at least"}, "one two three four", "one two"),
    ("validate_word_constraint", {"N": 3, "quantifier": "at most"}, "one two three", "one two three four"),
    ("verify_sentence_constraint", {"N": 2, "quantifier": "at least"}, "One. Two. Three.", "One."),
    ("validate_frequency_capital_words", {"N": 2, "quantifier": "at least"}, "THE BIG dog", "the big dog"),
]


def test_every_mapped_ifeval_type_has_a_case():
    assert {case[0] for case in IFEVAL_CASES} == set(RLVR_IFEVAL_CHECKS)


@pytest.mark.parametrize(("func", "ground_truth", "follows", "breaks"), IFEVAL_CASES, ids=lambda v: str(v)[:40])
def test_each_mapped_ifeval_type_passes_a_following_reply_and_fails_another(func, ground_truth, follows, breaks):
    pytest.importorskip("lm_eval")
    check = resolve_ifeval_check({"func_name": func, **ground_truth}, "Say hi")
    assert is_ifeval_followed(follows, check)
    assert not is_ifeval_followed(breaks, check)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
