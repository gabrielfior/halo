#!/usr/bin/env python
"""``halo/data/decontamination.py`` and ``scripts/before_training/check_eval_overlap.py``: which training prompts
overlap an eval item, whether as a duplicate or a sibling, and the report the check writes."""

import json
import sys

import pytest

from halo.data.decontamination import OverlapIndex, build_overlap_report, prompt_texts, run_overlap_check
from scripts.before_training.check_eval_overlap import main as check_eval_overlap

PAIRS = "Find the number of ordered pairs of positive integers whose sum is less than 12"
LOWERCASE = "your entire response should be in english and in all lowercase letters"


def _words(prefix: str, n: int) -> str:
    """``n`` distinct words with no digits, so a text built from them holds no numbers."""
    return " ".join(f"{prefix}{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(n))


def _find(items: dict[str, str], text: str):
    return OverlapIndex(items, [text]).find(text)


def test_exact_after_whitespace_and_case_folding():
    assert _find(
        {"e1": PAIRS}, "  find THE number of ordered pairs\nof positive integers whose sum is less than 12 "
    ) == (
        "e1",
        "exact",
        "duplicate",
    )


def test_near_copy_with_the_same_numbers_is_a_duplicate():
    text = PAIRS.replace("number", "count")
    assert _find({"e1": PAIRS}, text) == ("e1", "8-gram", "duplicate")


def test_near_copy_with_other_numbers_is_a_sibling():
    assert _find({"e1": PAIRS}, PAIRS.replace("12", "20")) == ("e1", "8-gram", "sibling")


def test_one_shared_13_gram_flags_a_long_prompt():
    text = f"{_words('pad', 30)} {_words('evalword', 13)} {_words('tail', 30)}"
    assert _find({"e1": _words("evalword", 30)}, text) == ("e1", "13-gram", "duplicate")


def test_wording_in_three_eval_rows_is_template_and_flags_nothing():
    items = {f"e{i}": f"Describe topic{i} in detail. {LOWERCASE}" for i in range(3)}
    assert _find(items, f"Write a haiku about cats. {LOWERCASE}") is None
    two_items = {k: v for k, v in items.items() if k != "e2"}
    assert _find(two_items, f"Write a haiku about cats. {LOWERCASE}") is not None


def test_short_prompt_inside_an_eval_item_is_contained():
    text = "Compute the determinant of matrix Mxyzabc quickly"
    item = text + " and show every step of the work please."
    assert _find({"e1": item}, text) == ("e1", "containment", "duplicate")


def test_short_prompts_close_by_characters():
    assert _find({"e1": "What is 2+3?"}, "What is 2 + 3?") == ("e1", "short-text ratio", "duplicate")
    assert _find({"e1": "What is 2+3?"}, "What is 2+4?") == ("e1", "short-text ratio", "sibling")


def test_unrelated_prompt_is_not_flagged():
    assert _find({"e1": PAIRS}, "Translate the following sentence into French and keep its tone formal.") is None


def test_prompt_texts_reads_every_row_form(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"id": "a", "source": "math", "problem": "p1"},
        {"id": "b", "prompt": "p2"},
        {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "p3"}]},
        {"id": "d", "messages": [{"role": "user", "content": "p4"}, {"role": "assistant", "content": "r"}]},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert prompt_texts(path) == {"a#math": "p1", "b#": "p2", "2#": "p3", "d#": "p4"}


def test_prompt_texts_refuses_a_row_without_a_prompt(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"id": "a", "answer": "4"}) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        prompt_texts(path)


def test_report_flags_each_training_set_against_each_eval_set():
    report = build_overlap_report(
        {
            "clean": {"t1#": "Translate this sentence into French, please, and keep it formal."},
            "dirty": {"t2#": PAIRS},
        },
        {"held_out": {"e1": PAIRS}},
    )
    assert report["training_rows"] == {"clean": 1, "dirty": 1}
    assert report["eval_items"] == {"held_out": 1}
    assert report["flagged"]["clean vs held_out"] == []
    [flag] = report["flagged"]["dirty vs held_out"]
    assert (flag["train_id"], flag["eval_id"], flag["reason"], flag["kind"]) == ("t2#", "e1", "exact", "duplicate")


def test_cli_names_files_and_writes_the_report(tmp_path, monkeypatch):
    train, held_out, output = tmp_path / "train.jsonl", tmp_path / "test.jsonl", tmp_path / "report.json"
    train.write_text(json.dumps({"id": "t", "problem": PAIRS.replace("12", "20")}) + "\n")
    held_out.write_text(json.dumps({"id": "e", "problem": PAIRS}) + "\n")
    argv = ["check_eval_overlap.py", "--training", str(train), "--eval", f"math={held_out}", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    check_eval_overlap()
    report = json.loads(output.read_text())
    assert [f["kind"] for f in report["flagged"]["train vs math"]] == ["sibling"]
    assert report == run_overlap_check({"train": str(train)}, {"math": str(held_out)}, str(tmp_path / "again.json"))


def test_cli_refuses_two_files_with_one_name(monkeypatch):
    argv = ["check_eval_overlap.py", "--training", "a/x.jsonl", "b/x.jsonl", "--eval", "e.jsonl", "--output", "o.json"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="share a name"):
        check_eval_overlap()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
