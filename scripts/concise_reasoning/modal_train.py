"""Runs one Halo training script and config from this checkout on Modal, on one H200, against the volume.

The checkout is mounted over the 1.3.0 Hopper image, whose installed copy predates the branch's data-pipeline fixes.

    # step 2: DPO on the verified pairs modal_pairs.py wrote
    modal run scripts/concise_reasoning/modal_train.py --smoke     # 5 steps, no save
    modal run --detach scripts/concise_reasoning/modal_train.py
    # offline fallback for step 1, on modal_distill_data.py's rows
    modal run --detach scripts/concise_reasoning/modal_train.py \
        --script scripts/training/distillation/self_distill.py \
        --config examples/distillation/ministral3/self-distill-ministral3-8b-reasoning-concise.yaml
"""

import subprocess
from pathlib import Path

import modal

GPUS = 1
SCRIPT = "scripts/training/preference/dpo.py"
CONFIG = "examples/preference/ministral3/dpo-ministral3-8b-reasoning-concise.yaml"
# Checkpoints stay on the volume; the released DPO run wrote /vol/pairs/run2.
OUTPUT_DIR = "/vol/pairs/run3/checkpoints"
# Inside the container the script sits alone at /root, and the checkout is mounted at /src.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/src")

app = modal.App("concise-reasoning-train")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/src",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/vol/hf",
            "HF_DATASETS_CACHE": "/tmp/halo/hf/datasets",
            "TMPDIR": "/tmp/halo/tmp",
            "HALO_DATA_ROOT": "/tmp/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(REPO / "halo", "/src/halo", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts", "/src/scripts", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "examples", "/src/examples")
    .add_local_dir(REPO / "jinja-templates", "/src/jinja-templates")
)


# The whole checkout (no history) for the house checks, which read tests/, pyproject.toml and the docs.
checks_image = image.add_local_dir(REPO, "/repo", ignore=[".git", "**/__pycache__", "**/.ruff_cache"])


@app.function(image=checks_image, cpu=8, timeout=1800)
def checks() -> int:
    """ruff and the CPU conventions tests, in the image, as the competition's house rules ask."""
    code = 0
    for cmd in (
        ["ruff", "check", "."],
        ["ruff", "format", "--check", "scripts/concise_reasoning"],
        ["pytest", "-q", "-m", "cpu", "tests/cpu/conventions"],
        ["pytest", "-q", "-m", "cpu", "tests/cpu/data/test_decontamination.py", "tests/cpu/data/test_length_pairs.py"],
        ["pytest", "-q", "-m", "cpu", "tests/cpu/grpo/test_rlvr_accuracy_reward.py", "tests/cpu/rewards"],
    ):
        proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True)
        print("$", " ".join(cmd), "->", proc.returncode, "\n", (proc.stdout + proc.stderr)[-3000:], flush=True)
        code = code or proc.returncode
    return code


@app.function(
    image=image,
    gpu=f"H200:{GPUS}",
    volumes={"/vol": volume},
    timeout=4 * 3600,
    secrets=[modal.Secret.from_name("hf-gabrielfior")],  # the model and data repos are private until the submission
)
def train(script: str, config: str, output_dir: str, smoke: bool = False) -> int:
    for d in ("/tmp/halo/hf/datasets", "/tmp/halo/tmp"):
        Path(d).mkdir(parents=True, exist_ok=True)
    launcher = ["python"] if GPUS == 1 else ["torchrun", f"--nproc_per_node={GPUS}"]
    extra = (
        ["--max_steps=5", "--save_strategy=no", "--eval_strategy=no", "--output_dir=/tmp/halo/smoke"]
        if smoke
        else [f"--output_dir={output_dir}"]
    )
    cmd = [*launcher, script, config, *extra]
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd="/src").returncode
    volume.commit()
    return code


@app.local_entrypoint()
def main(script: str = SCRIPT, config: str = CONFIG, output_dir: str = OUTPUT_DIR, smoke: bool = False) -> None:
    print("exit:", train.remote(script, config, output_dir, smoke))
