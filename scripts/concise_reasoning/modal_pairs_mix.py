"""Verified preference pairs across Caveling 2 Mini's five domains (step 2, mixed version), and their held-out eval.

Math, GSM8K and ARC come from step 1's prompts; instruction following from allenai/RLVR-IFeval, graded by lm-eval's
IFEval checks on the constraint types whose wording the two share; tool calls (native tools, the exact calls) and JSON
output (the parsed object equals the reference) from NousResearch/hermes-function-calling-v1, minus the tenth
_is_held_out keeps for the eval. A prompt counts when at least MIN_CORRECT of SAMPLES replies are correct: the
shortest correct reply by total tokens is chosen and the longest rejected, the chosen's reasoning no longer.
The pairs leave out instruction following, since IFEval is a reported eval and these rows are graded by its checks,
and every prompt the decontamination audit (modal_eval_data.py::audit) calls a duplicate of an eval item.

    modal run scripts/concise_reasoning/modal_pairs_mix.py::selftest       # the IFEval mapping on pass/fail replies
    modal run scripts/concise_reasoning/modal_pairs_mix.py::prepare
    modal run --detach scripts/concise_reasoning/modal_pairs_mix.py --model /vol/online/run/merged-10
    modal run --detach scripts/concise_reasoning/modal_pairs_mix.py::evaluate_all --models base,released --seeds 0,1,2
"""

import ast
import hashlib
import json
import random
import re
from pathlib import Path

import modal
from grading import is_correct

BASE = "mistralai/Ministral-3-8B-Reasoning-2512"
RELEASED = "/vol/pairs/run2/merged-80"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MAX_MODEL_LEN = 16384
MAX_TOKENS = 8192
# The DPO recipe's max_length: a longer pair would be truncated, keeping its start.
MAX_LENGTH = 9216
SAMPLES = 4
MIN_CORRECT = 3
# A pair whose rejected reply is barely longer teaches noise, not brevity.
MIN_RATIO = 1.5
MIN_GAP = 100
N_IFEVAL = 3000
EXCLUDED_SOURCES = frozenset({"ifeval"})
MAX_PAIRS = {"math": 1000, "gsm8k": 400, "arc": 400, "ifeval": 800, "tools": 600, "json": 600}
NGRAM = 8
NEAR_DUPLICATE = 0.5
OUT = Path("/vol/pairs/mix")

app = modal.App("concise-reasoning-pairs-mix")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
data_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets==5.0.1", "lm-eval[ifeval]==0.4.9", "transformers<5")  # lm-eval 0.4.9 imports a v4 class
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
train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/vol/hf"})
    .add_local_python_source("grading")
)


def _relation(quantifier: str, n: int) -> tuple[str, int] | None:
    """lm-eval knows "at least" and "less than"; RLVR's "around" has no checker."""
    return {"at least": ("at least", n), "at most": ("less than", n + 1)}.get(quantifier)


def _counted(name: str, relation_key: str):
    def kwargs(g: dict) -> dict | None:
        rel = _relation(g["quantifier"], g["N"])
        return {name: rel[1], relation_key: rel[0]} if rel else None

    return kwargs


# RLVR-IFeval's checker -> lm-eval's instruction and its kwargs. Keyword and letter frequency and "choose from" are
# left out: their RLVR wording asks for something lm-eval's checker does not test.
IFEVAL_CHECKS = {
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


def _is_held_out(item_id: str) -> bool:
    return int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 10 == 0


def _literal(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _canonical(arguments) -> str:
    return json.dumps(_literal(arguments) if isinstance(arguments, str) else arguments, sort_keys=True)


def _split_answer(answer: str) -> tuple[str, list[tuple[str, str]]]:
    """The text before the first call, and each [TOOL_CALLS]name[ARGS]arguments call as sampled."""
    content, *calls = answer.split("[TOOL_CALLS]")
    return content.strip(), [tuple(c.split("[ARGS]", 1)) if "[ARGS]" in c else (c, "") for c in calls]


def _tool_calls_correct(answer: str, gold: list[list[str]]) -> bool:
    _, calls = _split_answer(answer)
    try:
        return sorted((n.strip(), _canonical(a)) for n, a in calls) == sorted(map(tuple, gold))
    except (ValueError, SyntaxError):
        return False


def _json_correct(answer: str, gold: dict) -> bool:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer.strip())
    try:
        return json.loads(text) == gold
    except json.JSONDecodeError:
        return False


def _ifeval_correct(answer: str, check: dict) -> bool:
    from lm_eval.tasks.ifeval import instructions_registry  # noqa: PLC0415

    instruction = instructions_registry.INSTRUCTION_DICT[check["id"]](check["id"])
    instruction.build_description(**check["kwargs"])
    args = instruction.get_instruction_args()
    if args and "prompt" in args:
        instruction.build_description(prompt=check["prompt"])
    return bool(answer.strip()) and bool(instruction.check_following(answer))


def _is_correct(row: dict, answer: str) -> bool:
    """The reply after its reasoning, special tokens kept, graded by the row's domain."""
    clean = answer.removesuffix("</s>")
    if row["source"] == "ifeval":
        return _ifeval_correct(clean, row["check"])
    if row["source"] == "tools":
        return _tool_calls_correct(clean, row["check"]["calls"])
    if row["source"] == "json":
        return "[TOOL_CALLS]" not in clean and _json_correct(clean, row["check"]["gold"])
    return is_correct(clean, row["check"]["answer"])


def _reply(text: str) -> dict:
    think, answer = text.removeprefix("[THINK]").split("[/THINK]", 1)
    content, calls = _split_answer(answer.removesuffix("</s>"))
    reply = {"role": "assistant", "reasoning_content": think, "content": content}
    if calls:
        reply["tool_calls"] = [{"type": "function", "function": {"name": n.strip(), "arguments": a}} for n, a in calls]
    return reply


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def _hermes_rows(load_dataset) -> list[dict]:
    rows = []
    calls = load_dataset("NousResearch/hermes-function-calling-v1", data_files="func-calling-singleturn.json")["train"]
    for r in calls:
        turns = {t["from"]: t["value"] for t in r["conversations"]}
        # Some references wrap a call in literal "\n" escapes; a call that still does not parse drops the row, as does one missing its name or arguments.
        found = re.findall(r"<tool_call>(.*?)</tool_call>", turns["gpt"], re.S)
        try:
            gold = [_literal(re.sub(r"^(?:\\n|\s)+|(?:\\n|\s)+$", "", m)) for m in found]
            calls = [[c["name"], _canonical(c["arguments"])] for c in gold]
        except (ValueError, SyntaxError, KeyError, TypeError):
            continue
        if not calls:
            continue
        rows.append(
            {
                "id": f"tools-{r['id']}",
                "source": "tools",
                "messages": [{"role": "user", "content": turns["human"]}],
                "tools": r["tools"] if isinstance(r["tools"], str) else json.dumps(r["tools"]),
                "check": {"calls": calls},
            }
        )
    structured = load_dataset("NousResearch/hermes-function-calling-v1", data_files="json-mode-singleturn.json")[
        "train"
    ]
    for r in structured:
        turns = {t["from"]: t["value"] for t in r["conversations"]}
        try:
            gold = json.loads(turns["gpt"])
        except json.JSONDecodeError:
            continue
        # The schema goes in the user turn: a system message would replace the template's reasoning prompt.
        rows.append(
            {
                "id": f"json-{r['id']}",
                "source": "json",
                "messages": [{"role": "user", "content": f"{turns['system'].strip()}\n\n{turns['human']}"}],
                "check": {"gold": gold},
            }
        )
    return rows


@app.function(image=data_image, volumes={"/vol": volume}, timeout=3600)
def prepare() -> dict:
    """Writes OUT/prompts.jsonl (training prompts of all five domains), OUT/heldout.jsonl and OUT/overlap.json."""
    from datasets import load_dataset  # noqa: PLC0415

    volume.reload()
    rows = []
    for line in Path("/vol/online/prompts.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["answer"]:
            msgs = [{"role": "user", "content": r["prompt"]}]
            rows.append({"id": r["id"], "source": r["source"], "messages": msgs, "check": {"answer": r["answer"]}})

    # Same order and ids as step 1's prompts: the first 1,500 are the ones step 1 trained on.
    ifeval_eval = [r["prompt"] for r in load_dataset("google/IFEval", split="train")]
    counts: dict[tuple[str, ...], int] = {}
    index: dict[tuple[str, ...], set[int]] = {}
    for j, p in enumerate(ifeval_eval):
        for g in _ngrams(p):
            counts[g] = counts.get(g, 0) + 1
            index.setdefault(g, set()).add(j)
    # 8-grams in three or more IFEval prompts are the constraint wording both sets share, not a prompt's task.
    boilerplate = {g for g, c in counts.items() if c >= 3}
    eval_keys = {re.sub(r"\s+", " ", p).strip().lower() for p in ifeval_eval}
    near, exact, unmapped, around = [], [], 0, 0
    rlvr = load_dataset("allenai/RLVR-IFeval", split="train").shuffle(seed=0).select(range(N_IFEVAL))
    for i, r in enumerate(rlvr):
        prompt = r["messages"][0]["content"]
        g = json.loads(r["ground_truth"])
        if g["func_name"] not in IFEVAL_CHECKS:
            unmapped += 1
            continue
        lm_id, kwargs_of = IFEVAL_CHECKS[g["func_name"]]
        kwargs = kwargs_of(g)
        if kwargs is None:
            around += 1
            continue
        if re.sub(r"\s+", " ", prompt).strip().lower() in eval_keys:
            exact.append(f"ifeval-train-{i}")
            continue
        grams = _ngrams(prompt) - boilerplate
        hits: dict[int, int] = {}
        for gram in grams:
            for j in index.get(gram, ()):
                hits[j] = hits.get(j, 0) + 1
        if grams and hits and max(hits.values()) / len(grams) >= NEAR_DUPLICATE:
            near.append(f"ifeval-train-{i}")
            continue
        rows.append(
            {
                "id": f"ifeval-train-{i}",
                "source": "ifeval",
                "messages": [{"role": "user", "content": prompt}],
                "check": {"id": lm_id, "kwargs": kwargs, "prompt": prompt},
            }
        )

    hermes = _hermes_rows(load_dataset)
    heldout = [r for r in hermes if _is_held_out(r["id"])]
    rows += [r for r in hermes if not _is_held_out(r["id"])]
    random.Random(0).shuffle(rows)  # every shard, and a smoke's first rows, then hold every domain
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / "heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in heldout))
    report = {
        "prompts": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})},
        "heldout": {s: sum(r["source"] == s for r in heldout) for s in ("tools", "json")},
        "ifeval_unmapped_type": unmapped,
        "ifeval_around_quantifier": around,
        "ifeval_exact_duplicates_of_ifeval": exact,
        "ifeval_near_duplicates_of_ifeval": near,
        "near_duplicate_rule": f"{NEAR_DUPLICATE} of word {NGRAM}-grams outside those in 3+ IFEval prompts",
    }
    (OUT / "overlap.json").write_text(json.dumps(report, indent=1))
    volume.commit()
    return report


@app.function(image=data_image, timeout=900)
def selftest() -> dict:
    """Every mapped IFEval type passes a reply that follows it and fails one that does not."""
    cases = [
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
        (
            "validate_sections",
            {"N": 2, "section_splitter": "Section:"},
            "Section: 1\na\nSection: 2\nb",
            "Section: 1\na",
        ),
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
    failures = []
    for func, g, good, bad in cases:
        lm_id, kwargs_of = IFEVAL_CHECKS[func]
        check = {"id": lm_id, "kwargs": kwargs_of(g), "prompt": "Say hi"}
        if not _ifeval_correct(good, check) or _ifeval_correct(bad, check):
            failures.append(func)
    untested = sorted(set(IFEVAL_CHECKS) - {c[0] for c in cases})
    gold = [["get_x", _canonical({"a": 1})]]
    tools_ok = _tool_calls_correct('[TOOL_CALLS]get_x[ARGS]{"a": 1}', gold) and not _tool_calls_correct(
        '[TOOL_CALLS]get_x[ARGS]{"a": 2}', gold
    )
    json_ok = _json_correct('```json\n{"a": 1}\n```', {"a": 1}) and not _json_correct('{"a": 2}', {"a": 1})
    result = {"ifeval_failures": failures, "untested": untested, "tools_ok": tools_ok, "json_ok": json_ok}
    if failures or untested or not tools_ok or not json_ok:
        raise RuntimeError(result)
    return result


def _sample(model: str, rows: list[dict], n: int, seed: int) -> list[dict]:
    """n replies per row at the release's sampling; each keeps its raw text and the reply after the reasoning."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    llm = LLM(
        model=model, tokenizer_mode="hf", config_format="hf", load_format="hf", max_model_len=MAX_MODEL_LEN, seed=seed
    )
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("[/THINK]")
    prompts = []
    for r in rows:
        tools = json.loads(r["tools"]) if r.get("tools") else None
        text = tok.apply_chat_template(r["messages"], tools=tools, add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if ids[0] != tok.bos_token_id or ids[1] == tok.bos_token_id:
            raise ValueError(f"{r['id']}: the rendered prompt must start with exactly one BOS token")
        prompts.append({"prompt_token_ids": ids})
    params = SamplingParams(
        n=n, temperature=0.7, top_p=0.95, max_tokens=MAX_TOKENS, seed=seed, skip_special_tokens=False
    )
    records = []
    for r, p, out in zip(rows, prompts, llm.generate(prompts, params), strict=True):
        samples = []
        for comp in out.outputs:
            ids = list(comp.token_ids)
            closed = end_think in ids
            think = ids.index(end_think) if closed else len(ids)
            samples.append(
                {
                    "text": tok.decode(ids, skip_special_tokens=False),
                    "answer": tok.decode(ids[think + 1 :], skip_special_tokens=False) if closed else "",
                    "tokens": len(ids),
                    "think_tokens": think,
                    "closed": closed,
                    "truncated": comp.finish_reason == "length",
                }
            )
        records.append(
            {"id": r["id"], "source": r["source"], "prompt_tokens": len(p["prompt_token_ids"]), "samples": samples}
        )
    return records


@app.function(image=vllm_image, gpu="H200", volumes={"/vol": volume}, timeout=3 * 3600)
def sample(model: str, shard: int, shards: int, limit: int = 0) -> int:
    volume.reload()
    rows = [json.loads(line) for line in (OUT / "prompts.jsonl").read_text().splitlines()]
    rows = rows[shard::shards]
    rows = rows[:limit] if limit else rows
    records = _sample(model, rows, SAMPLES, seed=shard)
    (OUT / f"samples-{shard}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    volume.commit()
    return len(records)


@app.function(image=data_image, volumes={"/vol": volume}, timeout=3600)
def build(shards: int, seed: int = 0) -> dict:
    """Grades every sample and writes OUT/train.jsonl, the pairs, capped per source by MAX_PAIRS."""
    volume.reload()
    rows = {json.loads(line)["id"]: json.loads(line) for line in (OUT / "prompts.jsonl").read_text().splitlines()}
    audit = json.loads(Path("/vol/eval/decontamination.json").read_text())["flagged"]
    duplicates = {f["train_id"].split("#")[0] for flags in audit.values() for f in flags if f["kind"] == "duplicate"}
    by_source: dict[str, list[dict]] = {}
    stats: dict[str, dict] = {}
    for shard in range(shards):
        for line in (OUT / f"samples-{shard}.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if rec["source"] in EXCLUDED_SOURCES or rec["id"] in duplicates:
                continue
            row = rows[rec["id"]]
            s = stats.setdefault(rec["source"], {"prompts": 0, "samples": 0, "correct": 0, "reliable": 0, "pairs": 0})
            s["prompts"] += 1
            s["samples"] += len(rec["samples"])
            # The model opens its reasoning itself; a reply without the marker would teach skipping it.
            correct = [
                x
                for x in rec["samples"]
                if x["closed"]
                and not x["truncated"]
                and x["text"].startswith("[THINK]")
                and _is_correct(row, x["answer"])
            ]
            s["correct"] += len(correct)
            if len(correct) < MIN_CORRECT:
                continue
            s["reliable"] += 1
            short, long = min(correct, key=lambda x: x["tokens"]), max(correct, key=lambda x: x["tokens"])
            if (
                long["tokens"] >= MIN_RATIO * short["tokens"]
                and long["tokens"] - short["tokens"] >= MIN_GAP
                and short["think_tokens"] <= long["think_tokens"]
                and rec["prompt_tokens"] + long["tokens"] < MAX_LENGTH
            ):
                pair = {
                    "id": rec["id"],
                    "source": rec["source"],
                    "prompt": row["messages"],
                    "chosen": [_reply(short["text"])],
                    "rejected": [_reply(long["text"])],
                    "tools": row.get("tools"),
                    "chosen_tokens": short["tokens"],
                    "rejected_tokens": long["tokens"],
                    "chosen_think": short["think_tokens"],
                    "rejected_think": long["think_tokens"],
                }
                by_source.setdefault(rec["source"], []).append(pair)
    pairs = []
    for source, ps in sorted(by_source.items()):
        random.Random(seed).shuffle(ps)
        kept = ps[: MAX_PAIRS[source]]
        stats[source]["pairs"] = len(kept)
        stats[source]["pairs_before_cap"] = len(ps)
        stats[source]["median_tokens_chosen"] = sorted(p["chosen_tokens"] for p in kept)[len(kept) // 2]
        stats[source]["median_tokens_rejected"] = sorted(p["rejected_tokens"] for p in kept)[len(kept) // 2]
        pairs += kept
    random.Random(seed).shuffle(pairs)
    (OUT / "train.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    volume.commit()
    return {"pairs": len(pairs), "excluded_duplicates": sorted(duplicates & set(rows)), **stats}


@app.function(image=train_image, volumes={"/vol": volume}, timeout=1800)
def inspect(model: str = BASE) -> dict:
    """Renders every pair as DPO will (prompt, then prompt + reply, with the row's tools) and counts its tokens."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(model)
    pairs = [json.loads(line) for line in (OUT / "train.jsonl").read_text().splitlines()]
    longest, shown = 0, set()
    for p in pairs:
        tools = json.loads(p["tools"]) if p["tools"] else None
        prompt = tok.apply_chat_template(p["prompt"], tools=tools, tokenize=False, add_generation_prompt=True)
        for side in ("chosen", "rejected"):
            full = tok.apply_chat_template(p["prompt"] + p[side], tools=tools, tokenize=False)
            if not full.startswith(prompt):
                raise ValueError(f"{p['id']}: the rendered {side} conversation does not extend its prompt")
            longest = max(longest, len(tok(full, add_special_tokens=False)["input_ids"]))
        if p["source"] not in shown:
            shown.add(p["source"])
            print(p["source"], "REJECTED tail:", repr(full[len(prompt) :][-300:]))
    print("longest:", longest, "of", len(pairs), "pairs; max_length", MAX_LENGTH)
    return {"pairs": len(pairs), "longest_tokens": longest, "max_length": MAX_LENGTH}


@app.function(image=vllm_image, gpu="H200", volumes={"/vol": volume}, timeout=3600)
def evaluate(model: str, name: str, seed: int) -> dict:
    """One reply per held-out tool and JSON prompt: accuracy, reasoning and total tokens per source."""
    volume.reload()
    rows = [json.loads(line) for line in (OUT / "heldout.jsonl").read_text().splitlines()]
    records = _sample(model, rows, 1, seed)
    out, summary = [], {}
    for r, rec in zip(rows, records, strict=True):
        x = rec["samples"][0]
        ok = x["closed"] and not x["truncated"] and _is_correct(r, x["answer"])
        out.append(
            {
                "id": r["id"],
                "source": r["source"],
                **{k: x[k] for k in ("tokens", "think_tokens", "truncated")},
                "correct": ok,
            }
        )
    for source in ("tools", "json"):
        rs = [r for r in out if r["source"] == source]
        summary[source] = {
            "n": len(rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "think_tokens": round(sum(r["think_tokens"] for r in rs) / len(rs), 1),
            "tokens": round(sum(r["tokens"] for r in rs) / len(rs), 1),
            "truncated": round(sum(r["truncated"] for r in rs) / len(rs), 4),
        }
    path = Path("/vol/general/tools-json") / f"{name}-seed{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in out))
    volume.commit()
    return {"model": model, "name": name, "seed": seed, **summary}


@app.local_entrypoint()
def evaluate_all(models: str = "base,released", seeds: str = "0,1,2", trained: str = "") -> None:
    """--models takes base, released and trained (the model at --trained)."""
    paths = {"base": BASE, "released": RELEASED, "trained": trained}
    jobs = [(paths[m], m, int(s)) for m in models.split(",") for s in seeds.split(",")]
    for result in evaluate.starmap(jobs):
        print(json.dumps(result), flush=True)


@app.local_entrypoint()
def main(model: str, shards: int = 4, limit: int = 0) -> None:
    print("samples:", sum(sample.starmap([(model, s, shards, limit) for s in range(shards)])), flush=True)
    print("pairs:", json.dumps(build.remote(shards)), flush=True)
