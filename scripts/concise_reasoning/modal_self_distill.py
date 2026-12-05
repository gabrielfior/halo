"""Self-distillation of Ministral 3 8B Reasoning toward concise reasoning, on Modal.

Runs Halo's self_distill.py from this checkout (mounted over the 1.3.0 Hopper image, whose installed copy predates
the branch's data-pipeline fixes) on the rows modal_distill_data.py wrote to the volume.

    modal run scripts/concise_reasoning/modal_self_distill.py --smoke     # 5 steps, no save
    modal run --detach scripts/concise_reasoning/modal_self_distill.py
"""

import subprocess
from pathlib import Path

import modal

GPUS = 1
CONFIG = "examples/distillation/ministral3/self-distill-ministral3-8b-reasoning-concise.yaml"
# Inside the container the script sits alone at /root, and the checkout is mounted at /src.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/src")

app = modal.App("concise-reasoning-self-distill")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/src",
        "HALO_IN_CONTAINER": "1",
        "HF_HOME": "/vol/hf",
        "HF_DATASETS_CACHE": "/tmp/halo/hf/datasets",
        "TMPDIR": "/tmp/halo/tmp",
        "HALO_DATA_ROOT": "/tmp/halo",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(REPO / "halo", "/src/halo", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts", "/src/scripts", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "examples", "/src/examples")
    .add_local_dir(REPO / "jinja-templates", "/src/jinja-templates")
)


@app.function(image=image, gpu=f"H200:{GPUS}", volumes={"/vol": volume}, timeout=12 * 3600)
def train(smoke: bool = False) -> int:
    for d in ("/tmp/halo/hf/datasets", "/tmp/halo/tmp"):
        Path(d).mkdir(parents=True, exist_ok=True)
    launcher = ["python"] if GPUS == 1 else ["torchrun", f"--nproc_per_node={GPUS}"]
    extra = ["--max_steps=5", "--save_strategy=no", "--eval_strategy=no",
             "--output_dir=/tmp/halo/smoke"] if smoke else []
    cmd = [*launcher, "scripts/training/distillation/self_distill.py", CONFIG, *extra]
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd="/src").returncode
    volume.commit()
    return code


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    print("exit:", train.remote(smoke))
