"""Online SDPG of Ministral 3 8B Reasoning toward concise reasoning (step 1), in one multi-GPU Modal container.

Weight sync needs IPv4 between the trainer and the vLLM server, which Modal gives two containers only inside a
cluster of one image. So one image carries both stacks: the Hopper training image, plus the vLLM image's Python
packages and patches in a venv without the system site. GPU 0 serves (online GRPO drives one server, and the push
reaches no data-parallel replica); the trainer (this checkout, mounted at /src) takes the rest, over loopback.

    modal run scripts/concise_reasoning/modal_online_sdpg.py::prepare_prompts
    modal run scripts/concise_reasoning/modal_online_sdpg.py::check_config
    modal run scripts/concise_reasoning/modal_online_sdpg.py::merge --run online/run2   # latest
    modal run scripts/concise_reasoning/modal_online_sdpg.py --smoke 1 --hours 1   # 2 full-length steps, saved
    modal run scripts/concise_reasoning/modal_online_sdpg.py --smoke 2 --hours 1   # resume them for a third
    modal run --detach scripts/concise_reasoning/modal_online_sdpg.py --hours 8
    modal run scripts/concise_reasoning/modal_online_sdpg.py::prepare_hinted_prompts    # per-row teacher hints
    modal run --detach scripts/concise_reasoning/modal_online_sdpg.py --hours 2 \
        --config examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise-hinted.yaml
    modal run scripts/concise_reasoning/modal_online_sdpg.py::prepare_hard_prompts    # step 3: GRPO from v1
    modal run --detach scripts/concise_reasoning/modal_online_sdpg.py --hours 6 --model /vol/pairs/run2/merged-80 \
        --config examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise-hard.yaml --run /vol/online/run-hard

Spend is bounded by the run's deadline: a retry after a preemption resumes from the last checkpoint and stops at the
first attempt's deadline, a stalled run is killed, and a failed trainer or server ends the container.
"""

import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GPUS = 4  # GPU 0 serves, the rest train
CONFIG = "examples/grpo/online/ministral3/online-sdpg-ministral3-8b-concise.yaml"
MODEL = "mistralai/Ministral-3-8B-Reasoning-2512"
VLLM_SITE = "/opt/vllm-env/site"
VLLM_PY = "/opt/vllm-env/venv/bin/python"
RUN_DIR = Path("/vol/online/run3")  # run: v1, the released step 1; run2: the gated v2; run3: per-row hints
SMOKE_DIR = Path("/vol/online/smoke")
# A step generates and trains on 48 prompts; no log line for this long means a hang, not a slow step.
STALL_SECONDS = 45 * 60
# KL to the base past this means the policy has left the release behind (the first run collapsed from 0.26 on).
KL_STOP = 0.3
# Inside the container the script sits alone at /root, and the checkout is mounted at /src.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/src")

app = modal.App("concise-reasoning-online-sdpg")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
data_image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("datasets==5.0.1").add_local_python_source("grading")
)
image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
            f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
        ]
    )
    # A venv without the system site keeps the training image's torch and transformers out of the server.
    .run_commands(
        "python3 -m venv --without-pip /opt/vllm-env/venv",
        f"echo {VLLM_SITE} > /opt/vllm-env/venv/lib/python3.12/site-packages/vllm_site.pth",
    )
    .env(
        {
            "HF_HOME": "/vol/hf",
            "HALO_IN_CONTAINER": "1",
            "HF_DATASETS_CACHE": "/tmp/halo/hf/datasets",
            "TMPDIR": "/tmp/halo/tmp",
            "HALO_DATA_ROOT": "/tmp/halo",
        }
    )
    .add_local_dir(REPO / "halo", "/src/halo", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts", "/src/scripts", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "examples", "/src/examples")
    .add_local_dir(REPO / "jinja-templates", "/src/jinja-templates")
)

# Dockerfile.vllm's environment, with the training image's library path dropped so the server loads its own torch.
SERVER_ENV = {
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "LD_LIBRARY_PATH": "/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
    "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "CUDA_VISIBLE_DEVICES": "0",
}
SERVER_ARGS = [
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--config-format",
    "hf",
    "--load-format",
    "hf",
    "--tokenizer-mode",
    "hf",
    "--weight-transfer-config",
    '{"backend":"nccl"}',
    "--return-tokens-as-token-ids",
    "--logprobs-mode",
    "processed_logprobs",
    "--enable-prefix-caching",
]
# As docker/nccl_pin.py resolves it: importing torch first maps the wheel's copy that each process then uses.
NCCL_VERSION = (
    "import ctypes, os, torch; lib = ctypes.CDLL(os.environ.get('VLLM_NCCL_SO_PATH') or 'libnccl.so.2'); "
    "v = ctypes.c_int(); lib.ncclGetVersion(ctypes.byref(v)); print(v.value)"
)
CONCISE_ARC = "\n\nPut the letter of the correct option in \\boxed{}."


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


@app.function(image=data_image, volumes={"/vol": volume}, timeout=3600)
def prepare_prompts(n_math: int = 3000, n_gsm8k: int = 2000, n_ifeval: int = 1500, n_arc: int = 1500) -> dict:
    """Easy and medium prompts of three domains, every eval prompt removed, shuffled into /vol/online/prompts.jsonl."""
    import random  # noqa: PLC0415

    from datasets import concatenate_datasets, load_dataset  # noqa: PLC0415
    from grading import last_boxed  # noqa: PLC0415

    eval_keys = {_key(r["problem"]) for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    eval_keys |= {_key(r["question"]) for r in load_dataset("openai/gsm8k", "main", split="test")}
    eval_keys |= {_key(r["prompt"]) for r in load_dataset("google/IFEval", split="train")}
    eval_keys |= {_key(r["question"]) for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test")}

    rows = []
    # Level 5 is left out: on hard problems Caveling's teacher kept the reasoning, which a self-teacher can't express.
    math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train").shuffle(seed=0)
    math_rows = [
        {"id": f"math-train-{i}", "source": "math", "prompt": r["problem"], "answer": last_boxed(r["solution"])}
        for i, r in enumerate(math)
        if r["level"] != "Level 5"
    ]
    rows += [r for r in math_rows if r["answer"]][:n_math]
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0).select(range(n_gsm8k))
    rows += [
        {
            "id": f"gsm8k-train-{i}",
            "source": "gsm8k",
            "prompt": r["question"],
            "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
        }
        for i, r in enumerate(gsm)
    ]
    ifeval = load_dataset("allenai/RLVR-IFeval", split="train").shuffle(seed=0).select(range(n_ifeval))
    rows += [
        {"id": f"ifeval-train-{i}", "source": "ifeval", "prompt": r["messages"][0]["content"], "answer": ""}
        for i, r in enumerate(ifeval)
    ]
    arc = (
        concatenate_datasets(
            [load_dataset("allenai/ai2_arc", c, split="train") for c in ("ARC-Challenge", "ARC-Easy")]
        )
        .shuffle(seed=0)
        .select(range(n_arc))
    )
    rows += [
        {
            "id": f"arc-train-{r['id']}",
            "source": "arc",
            "prompt": r["question"]
            + "\n\n"
            + "\n".join(
                f"{label}. {text}" for label, text in zip(r["choices"]["label"], r["choices"]["text"], strict=True)
            )
            + CONCISE_ARC,
            "answer": r["answerKey"],
        }
        for r in arc
    ]

    kept = [
        r
        for r in rows
        if _key(r["prompt"]) not in eval_keys and _key(r["prompt"].removesuffix(CONCISE_ARC)) not in eval_keys
    ]
    random.Random(0).shuffle(kept)
    out = Path("/vol/online/prompts.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    volume.commit()
    by_source = {s: sum(r["source"] == s for r in kept) for s in ("math", "gsm8k", "ifeval", "arc")}
    summary = {"rows": len(kept), "dropped_as_eval_overlap": len(rows) - len(kept), **by_source}
    print(summary, flush=True)
    return summary


@app.function(image=data_image, volumes={"/vol": volume}, timeout=3600)
def prepare_hinted_prompts(n_hard: int = 1000) -> dict:
    """prepare_prompts' rows, each with the brevity rules as its teacher hint, plus MATH level 5 rows whose blank hint
    leaves their teacher the plain policy (Caveling's hard-problem rule), into /vol/online/prompts-hinted.jsonl."""
    import random  # noqa: PLC0415

    from datasets import load_dataset  # noqa: PLC0415
    from grading import HINT_SUFFIX, last_boxed  # noqa: PLC0415

    volume.reload()
    rows = [json.loads(line) for line in Path("/vol/online/prompts.jsonl").read_text().splitlines()]
    rows = [{**r, "teacher_hint": HINT_SUFFIX} for r in rows]
    eval_keys = {_key(r["problem"]) for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train").shuffle(seed=0)
    hard = [
        {"id": f"math-train-{i}", "source": "math5", "prompt": r["problem"], "answer": answer, "teacher_hint": ""}
        for i, r in enumerate(math)
        if r["level"] == "Level 5" and (answer := last_boxed(r["solution"])) and _key(r["problem"]) not in eval_keys
    ][:n_hard]
    rows += hard
    random.Random(0).shuffle(rows)
    out = Path("/vol/online/prompts-hinted.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    volume.commit()
    summary = {"rows": len(rows), "hard_unhinted": len(hard)}
    print(summary, flush=True)
    return summary


@app.function(image=data_image, volumes={"/vol": volume}, timeout=1800)
def prepare_hard_prompts(
    n_nebius: int = 300, n_symbolic: int = 300, easy_share: float = 0.25, out: str = "/vol/online/prompts-hard.jsonl"
) -> dict:
    """Step 3's GRPO prompts: the hard pool's integer-answer problems and up to ``n_symbolic`` MATH level 5 problems
    whose answer is a fraction, root or multiple of pi (dev left out), each with a blank teacher hint, plus step 1's
    hinted MATH and GSM8K rows (``easy_share`` of the total) so easy problems keep their brevity teacher, into ``out``.

    The recipe's accuracy term runs with ``normalize_latex``: on the release's own finished probe replies it credits 673
    of the 679 Math-Verify-correct integer answers and 70 of 77 non-integer ones (42 without it), with no false positive."""
    volume.reload()
    pool = [json.loads(line) for line in Path("/vol/hard/pool.jsonl").read_text().splitlines()]
    hard = [
        {
            "id": r["id"],
            "source": r["source"],
            "prompt": r["problem"],
            "answer": str(int(r["answer"])),
            "teacher_hint": "",
        }
        for r in pool
        if r["source"] in ("aime_old", "omni", "amc", "nebius_variant") and re.fullmatch(r"-?\d+", r["answer"].strip())
    ]
    # A short closed form a string match can grade: no words, units, intervals or several answers.
    symbolic = [
        {
            "id": r["id"],
            "source": "math_l5_symbolic",
            "prompt": r["problem"],
            "answer": r["answer"],
            "teacher_hint": "",
        }
        for r in pool
        if r["source"] == "math_l5"
        and re.search(r"\\(?:d?frac|sqrt|pi)", r["answer"])
        and not re.search(r"\\text|\\mbox|\\in|\\cup|[,;<>=]|\\[lg]e", r["answer"])
        and len(r["answer"]) <= 40
    ]
    random.Random(1).shuffle(symbolic)
    hard += symbolic[:n_symbolic]
    rng = random.Random(0)
    rng.shuffle(hard)
    # The release solves most written problems already (87% in the probe), so a group of them rarely differs.
    nebius = [r for r in hard if r["source"] == "nebius_variant"][:n_nebius]
    hard = [r for r in hard if r["source"] != "nebius_variant"] + nebius
    hinted = [json.loads(line) for line in Path("/vol/online/prompts-hinted.jsonl").read_text().splitlines()]
    hard_prompts = {re.sub(r"\s+", " ", r["prompt"]).strip() for r in hard}
    easy = [
        r
        for r in hinted
        if r["source"] in ("math", "gsm8k")
        and r["teacher_hint"]
        and re.sub(r"\s+", " ", r["prompt"]).strip() not in hard_prompts
    ]
    rng.shuffle(easy)
    easy = easy[: round(len(hard) * easy_share / (1 - easy_share))]
    rows = hard + easy
    rng.shuffle(rows)
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    volume.commit()
    summary = {
        "rows": len(rows),
        **{s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})},
    }
    print(summary, flush=True)
    return summary


@app.function(image=image, volumes={"/vol": volume}, timeout=900)
def check_config(config: str = CONFIG) -> str:
    """Parse the config as the online script does, on CPU: a refusal at parse time costs no GPU."""
    script = (
        "import sys; from trl import GRPOConfig; "
        "from halo.configs.grpo_online import OnlineGRPOScriptArguments; "
        "from halo.configs.parallelism_arguments import ParallelismArguments; "
        "from halo.configs.script_arguments import ModelArguments; "
        "from halo.configs.parser import HaloArgumentParser; "
        f"sys.argv = ['online.py', '{config}', '--output_dir=/tmp/halo/check', '--bf16=false']; "
        "p = HaloArgumentParser((OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments)); "
        "a, g, m, d = p.parse_dict(p.load_values()); "
        "print('parsed:', a.use_sdpg, a.sdpg_beta_base, g.beta, g.num_generations, g.max_steps, m.use_peft)"
    )
    out = subprocess.run(
        ["python", "-c", script], cwd="/src", env={**os.environ, "PYTHONPATH": "/src"}, capture_output=True, text=True
    )
    report = f"exit {out.returncode}\n{out.stdout[-2000:]}\n{out.stderr[-4000:]}"
    print(report, flush=True)
    return report


@app.function(image=image, volumes={"/vol": volume}, cpu=8, memory=98304, timeout=3600)
def merge(run: str = "online/run", step: int = 0) -> str:
    """Merge checkpoint-<step> (the latest at 0) of /vol/<run>/checkpoints into its base, as merged-<step>/."""
    volume.reload()
    root = Path("/vol") / run
    latest = max((root / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    chosen = root / "checkpoints" / f"checkpoint-{step}" if step else latest
    out = subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(chosen),
            "--output_dir",
            str(root / f"merged-{chosen.name.split('-')[1]}"),
        ],
        cwd="/src",
        env={**os.environ, "PYTHONPATH": "/src"},
        capture_output=True,
        text=True,
    )
    volume.commit()
    report = f"{chosen.name}: exit {out.returncode}\n{out.stdout[-1500:]}\n{out.stderr[-3000:]}"
    print(report, flush=True)
    return report


def _nccl_version(python: str, env: dict) -> str:
    return subprocess.run([python, "-c", NCCL_VERSION], env=env, capture_output=True, text=True, check=True).stdout


def _wait_for_server(server: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM server exited with {server.returncode} before serving")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/server_info", timeout=5) as r:
                if "VLLM_HALO_PATCHES" not in r.read().decode():
                    raise RuntimeError("the server does not report the toolkit's patches")
            return
        except OSError:
            time.sleep(10)
    raise TimeoutError("vLLM server did not come up")


def _last_kl(log: Path) -> float | None:
    with log.open() as f:
        values = re.findall(r"'kl': '([0-9.e+-]+)'", f.read()[-200_000:])
    return float(values[-1]) if values else None


def _watch(trainer: subprocess.Popen, server: subprocess.Popen, log: Path, deadline: float, stop: threading.Event):
    """Kills the trainer past the deadline, on a stalled log or when the server dies; commits the volume meanwhile."""
    last_commit = time.time()
    while not stop.wait(30):
        reason = None
        if time.time() > deadline:
            reason = "deadline reached"
        elif time.time() - log.stat().st_mtime > STALL_SECONDS:
            reason = f"no trainer output for {STALL_SECONDS // 60} min"
        elif server.poll() is not None:
            reason = f"vLLM server exited with {server.returncode}"
        elif (kl := _last_kl(log)) is not None and kl > KL_STOP:
            reason = f"KL to the base reached {kl:.3f} (> {KL_STOP})"
        if reason:
            print(f"watchdog: {reason}; stopping the trainer", flush=True)
            trainer.terminate()
            return
        if time.time() - last_commit > 600:
            volume.commit()
            last_commit = time.time()


@app.function(
    image=image,
    gpu=f"H200:{GPUS}",
    volumes={"/vol": volume},
    timeout=10 * 3600,
    retries=modal.Retries(max_retries=1, initial_delay=10.0),
    secrets=[modal.Secret.from_name("hf-gabrielfior")],  # the prompts dataset is private until the submission
)
def train(
    hours: float = 8.0, smoke: int = 0, config: str = CONFIG, run: str = str(RUN_DIR), model: str = MODEL
) -> int:
    """``smoke=1`` runs 2 full-length steps, saving after each, into a fresh smoke directory; ``smoke=2`` resumes
    that directory for a third step. ``model`` is what the server loads first: the config's model_name_or_path."""
    for d in ("/tmp/halo/hf/datasets", "/tmp/halo/tmp"):
        Path(d).mkdir(parents=True, exist_ok=True)
    volume.reload()
    run_dir = SMOKE_DIR if smoke else Path(run)
    if smoke == 1:
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    # The first attempt fixes the deadline; a retry after a preemption keeps it, so retries add no hours.
    deadline_file = run_dir / "deadline"
    if not deadline_file.exists():
        deadline_file.write_text(str(time.time() + hours * 3600))
        volume.commit()
    deadline = float(deadline_file.read_text())
    if time.time() > deadline - 900:
        print("past the run's deadline; not starting", flush=True)
        return 0

    server_env = {**os.environ, **SERVER_ENV}
    trainer_env = {
        **os.environ,
        "PYTHONPATH": "/src",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(1, GPUS)),
    }
    # Both ends must load one libnccl, or the weight-transfer group hangs with no error.
    server_nccl, trainer_nccl = _nccl_version(VLLM_PY, server_env), _nccl_version("python3", trainer_env)
    print(f"NCCL server={server_nccl.strip()} trainer={trainer_nccl.strip()}", flush=True)
    if server_nccl != trainer_nccl:
        raise RuntimeError("the server and the trainer load different NCCL builds")

    server_log = (run_dir / "vllm.log").open("a")
    # `python -m` puts the working directory first on sys.path; the image's /workspace holds the real halo package,
    # which would shadow the /opt/nccl_compat shim the engine unpickles the trainer's ncclUniqueId through.
    Path("/tmp/halo/server-cwd").mkdir(parents=True, exist_ok=True)
    # The server's window holds the config's longest prompt plus its longest completion, and never less than the
    # 16,384 tokens the released steps ran with.
    recipe = (Path("/src") / config).read_text()
    lengths = (re.search(rf"^{key}:\s*(\d+)", recipe, re.M) for key in ("max_prompt_length", "max_completion_length"))
    window = max(16384, sum(int(m.group(1)) for m in lengths))
    server = subprocess.Popen(
        [VLLM_PY, "-m", "vllm.entrypoints.cli.main", "serve", model, *SERVER_ARGS, "--max-model-len", str(window)],
        cwd="/tmp/halo/server-cwd",
        env=server_env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
    )
    trainer_log = run_dir / "trainer.log"
    try:
        _wait_for_server(server, timeout=1800)
        checkpoints = run_dir / "checkpoints"
        extra = [f"--output_dir={checkpoints}"]
        if smoke:
            extra += [f"--max_steps={smoke + 1}", "--save_steps=1", "--save_total_limit=2"]
        if any(checkpoints.glob("checkpoint-*/trainer_state.json")):
            extra.append("--resume_from_checkpoint=true")
        cmd = ["torchrun", f"--nproc_per_node={GPUS - 1}", "scripts/training/grpo/online.py", config, *extra]
        print("$", " ".join(cmd), flush=True)
        with trainer_log.open("a") as out:
            trainer = subprocess.Popen(cmd, cwd="/src", env=trainer_env, stdout=out, stderr=subprocess.STDOUT)
            stop = threading.Event()
            watcher = threading.Thread(target=_watch, args=(trainer, server, trainer_log, deadline, stop), daemon=True)
            watcher.start()
            code = trainer.wait()
            stop.set()
        print(f"trainer exited with {code}", flush=True)
        return code
    finally:
        server.terminate()
        if trainer_log.exists():
            print("--- trainer log tail ---\n" + trainer_log.read_text()[-6000:], flush=True)
        print("--- vLLM log tail ---\n" + (run_dir / "vllm.log").read_text()[-3000:], flush=True)
        volume.commit()


@app.local_entrypoint()
def main(
    hours: float = 8.0, smoke: int = 0, config: str = CONFIG, run: str = str(RUN_DIR), model: str = MODEL
) -> None:
    # The deadline stops the run; the cap also bounds a retry that starts a fresh container (2 attempts at most).
    # Spawned, so a lost local client does not cancel the run under --detach.
    call = train.with_options(timeout=int(hours * 3600) + 3600).spawn(hours, smoke, config, run, model)
    print("call:", call.object_id, flush=True)
    print("exit:", call.get())
