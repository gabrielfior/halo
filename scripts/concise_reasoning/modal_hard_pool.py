"""Hard training problems for step 3 (think long when needed), on Modal, with their overlap check and a dev split.

Public competition problems with known answers: MATH level 5 train, AIME 1983-2023, AMC 2022-2023 and Omni-MATH at
difficulty 5 and up with an integer answer. Halo's train/eval overlap check drops every candidate close to an item of
a reported eval set, AIME 2026 and HMMT February 2026 included, and DEV_SIZE problems are held out to pick checkpoints.
Problems written on Nebius join the pool through the same check once uploaded, and never the dev split.

    modal run scripts/concise_reasoning/modal_hard_pool.py                  # /vol/hard/pool.jsonl, dev.jsonl
    modal volume put concise-reasoning variants.jsonl hard/variants.jsonl   # then, to add the written problems:
    modal run scripts/concise_reasoning/modal_hard_pool.py::add_variants
"""

import json
import random
import re
import subprocess
from pathlib import Path

import modal
from grading import last_boxed
from modal_eval_data import EVAL_FILES, REPO

OUT = Path("/vol/hard")
DEV_SIZE = 150
OMNI_MIN_DIFFICULTY = 5.0
# Problems written on Nebius (nebius_variants.py), uploaded as /vol/hard/variants.jsonl.
VARIANT_SOURCE = "nebius_variant"
# Contests held after the base model's release: no candidate may sit close to them either.
FRESH = {"aime_2026": ("MathArena/aime_2026", "aime"), "hmmt_feb_2026": ("MathArena/hmmt_feb_2026", "hmmt")}

app = modal.App("concise-reasoning-hard-pool")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets==5.0.1")
    .add_local_python_source("grading", "modal_eval_data")
)
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/src", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(REPO / "halo", "/src/halo", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts", "/src/scripts", ignore=["**/__pycache__"])
    .add_local_python_source("grading", "modal_eval_data")
)


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _item(id_: str, source: str, level: str, problem: str, answer: str) -> dict:
    return {"id": id_, "source": source, "level": level, "problem": problem.strip(), "answer": answer.strip()}


@app.function(image=image, volumes={"/vol": volume}, timeout=1800, secrets=[modal.Secret.from_name("hf-gabrielfior")])
def build() -> dict:
    """Writes the candidates and the fresh contests' problems; returns the count per source."""
    from datasets import load_dataset  # noqa: PLC0415

    items = []
    math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    for i, r in enumerate(math):
        answer = last_boxed(r["solution"])
        if r["level"] == "Level 5" and answer is not None:
            items.append(_item(f"math-l5-train-{i}", "math_l5", r["type"], r["problem"], answer))
    for r in load_dataset("di-zhang-fdu/AIME_1983_2024", split="train"):
        if int(r["Year"]) <= 2023:
            items.append(_item(f"aime-{r['ID']}", "aime_old", str(r["Year"]), r["Question"], str(r["Answer"])))
    for i, r in enumerate(load_dataset("AI-MO/aimo-validation-amc", split="train")):
        items.append(_item(f"amc-{i}", "amc", "2022-2023", r["problem"], str(int(float(r["answer"])))))
    for i, r in enumerate(load_dataset("KbsdJames/Omni-MATH", split="test")):
        answer = r["answer"].strip().strip("$")
        if float(r["difficulty"]) >= OMNI_MIN_DIFFICULTY and re.fullmatch(r"-?\d+", answer):
            items.append(_item(f"omni-{i}", "omni", str(r["difficulty"]), r["problem"], answer))
    seen, unique = set(), []
    for it in items:
        key = re.sub(r"\s+", " ", it["problem"]).lower()
        if key not in seen:
            seen.add(key)
            unique.append(it)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in unique))
    for name, (repo, source) in FRESH.items():
        rows = load_dataset(repo, split="train")
        fresh = [_item(f"{name}-{i}", source, "2026", r["problem"], str(r["answer"])) for i, r in enumerate(rows)]
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fresh))
    volume.commit()
    return {s: sum(r["source"] == s for r in unique) for s in sorted({r["source"] for r in unique})}


@app.function(image=halo_image, volumes={"/vol": volume}, timeout=1800, cpu=4)
def decontaminate() -> dict:
    """Runs Halo's overlap check, drops every flagged candidate and holds out the dev split."""
    volume.reload()
    written = [r for r in _read(OUT / "variants.jsonl") if r["kept"]]
    # A LaTeX command read as a JSON escape (\frac as a form feed, \times as a tab, \neq as a newline) breaks the text.
    broken = [r["id"] for r in written if re.search(r"[\x00-\x09\x0b-\x1f]|\n(?:eq|abla|u\b|ot\b|eg\b)", r["problem"])]
    variants = [
        {k: r[k] for k in ("id", "source", "level", "problem", "answer")} for r in written if r["id"] not in broken
    ]
    candidates = [r for r in _read(OUT / "candidates.jsonl") if r["source"] != VARIANT_SOURCE] + variants
    (OUT / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in candidates))
    evals = {**EVAL_FILES, **{name: str(OUT / f"{name}.jsonl") for name in FRESH}}
    report_path = OUT / "overlap.json"
    subprocess.run(
        ["python", "scripts/before_training/check_eval_overlap.py", "--output", str(report_path)]
        + ["--training", f"hard_pool={OUT / 'candidates.jsonl'}"]
        + ["--eval", *(f"{n}={p}" for n, p in evals.items())],
        cwd="/src",
        check=True,
    )
    report = json.loads(report_path.read_text())
    flagged = {f["train_id"] for flags in report["flagged"].values() for f in flags}
    candidates = _read(OUT / "candidates.jsonl")
    kept = [r for r in candidates if f"{r['id']}#{r['source']}" not in flagged]
    public = [r for r in kept if r["source"] != VARIANT_SOURCE]
    random.Random(0).shuffle(public)
    sources = sorted({r["source"] for r in public})
    per_source = DEV_SIZE // len(sources)
    # The dev split holds public problems only, so a written problem never picks a checkpoint.
    dev = [r for s in sources for r in [x for x in public if x["source"] == s][:per_source]]
    dev_ids = {r["id"] for r in dev}
    pool = [r for r in public if r["id"] not in dev_ids] + [r for r in kept if r["source"] == VARIANT_SOURCE]
    sources = sorted({r["source"] for r in pool})
    (OUT / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    (OUT / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev))
    volume.commit()
    return {
        "candidates": len(candidates),
        "written_dropped_as_broken": len(broken),
        "dropped_by_overlap": len(candidates) - len(kept),
        "flagged_by_eval": {k: len(v) for k, v in report["flagged"].items() if v},
        "pool": {s: sum(r["source"] == s for r in pool) for s in sources},
        "dev": {s: sum(r["source"] == s for r in dev) for s in sources if s != VARIANT_SOURCE},
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps({"candidates": build.remote()}), flush=True)
    print(json.dumps(decontaminate.remote(), indent=1), flush=True)


@app.local_entrypoint()
def add_variants() -> None:
    print(json.dumps(decontaminate.remote(), indent=1), flush=True)
