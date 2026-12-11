"""Runs eval_concise.py on Modal for the three rows (base, base + brevity instruction, trained) at three seeds.

Each run is the eval's own command in Halo's public vLLM image on one H200; records land in /vol/eval/results/
(the held-out set from the Hub), /vol/eval/results/<set>/ for another set on the volume, and a smoke's in smoke/.

    modal run --detach scripts/concise_reasoning/modal_eval.py                 # the trained model on the volume
    modal run --detach scripts/concise_reasoning/modal_eval.py --eval-set hard --seeds 0,1,2,3,4,5,6,7
    modal run --detach scripts/concise_reasoning/modal_eval.py --eval-set hard --max-model-len 40960   # in ctx40960/
    modal run scripts/concise_reasoning/modal_eval.py --seeds 0 --limit 32    # smoke
    modal run scripts/concise_reasoning/modal_eval.py --eval-set card --seeds 1 --max-model-len 40960 --keep-text
    modal run --detach scripts/concise_reasoning/modal_eval.py --trained /vol/pairs/run4/merged-N --name v2 --no-base
"""

import json
import subprocess
from pathlib import Path

import modal

BASE = "mistralai/Ministral-3-8B-Reasoning-2512"
TRAINED = "/vol/pairs/run2/merged-80"  # published as gabrielfior/Ministral-3-8B-Reasoning-Concise
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HERE = Path(__file__).parent
RESULTS = Path("/vol/eval/results")

app = modal.App("concise-reasoning-eval")
volume = modal.Volume.from_name("concise-reasoning", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/vol/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_file(HERE / "eval_concise.py", "/eval/eval_concise.py")
    .add_local_file(HERE / "grading.py", "/eval/grading.py")
)


# The eval set and the published model are public; the secret only avoids anonymous Hub rate limits.
@app.function(
    image=image,
    gpu="H200",
    volumes={"/vol": volume},
    timeout=3 * 3600,
    secrets=[modal.Secret.from_name("hf-gabrielfior")],
)
def run(
    model: str,
    seed: int,
    hint: bool,
    name: str,
    eval_set: str = "eval",
    limit: int = 0,
    max_model_len: int = 0,
    keep_text: bool = False,
) -> str:
    out_dir = RESULTS if eval_set == "eval" else RESULTS / eval_set
    out_dir = out_dir / f"ctx{max_model_len}" if max_model_len else out_dir
    out_dir = out_dir / "smoke" if limit else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}-seed{seed}{'-hint' if hint else ''}.jsonl"
    cmd = [
        "python",
        "/eval/eval_concise.py",
        "--model",
        model,
        "--seed",
        str(seed),
        "--out",
        str(out),
        *(["--hint"] if hint else []),
        *(["--data", f"/vol/eval/{eval_set}.jsonl"] if eval_set != "eval" else []),
        *(["--limit", str(limit)] if limit else []),
        *(["--max-model-len", str(max_model_len)] if max_model_len else []),
        *(["--keep-text"] if keep_text else []),
    ]
    proc = subprocess.run(cmd, cwd="/eval", capture_output=True, text=True)
    volume.commit()
    if proc.returncode:
        raise RuntimeError(f"{' '.join(cmd)} exited {proc.returncode}:\n{proc.stderr[-4000:]}")
    return proc.stdout.strip().splitlines()[-1]


@app.local_entrypoint()
def main(
    trained: str = TRAINED,
    seeds: str = "0,1,2",
    eval_set: str = "eval",
    limit: int = 0,
    max_model_len: int = 0,
    name: str = "trained",
    base: bool = True,
    hint_row: bool = True,
    keep_text: bool = False,
) -> None:
    """--name keeps a candidate's records beside the release's; --no-base skips the base rows already on the volume,
    --no-hint-row the base row told to think efficiently."""
    rows = [(BASE, False, "base"), *([(BASE, True, "base")] if hint_row else [])] if base else []
    rows.append((trained, False, name))
    jobs = [(m, int(s), h, n, eval_set, limit, max_model_len, keep_text) for m, h, n in rows for s in seeds.split(",")]
    # A small set runs in minutes; its cap keeps a stuck run from spending three hours.
    fn = run if eval_set == "eval" else run.with_options(timeout=2 * 3600 if max_model_len else 3600)
    # Spawned, so under --detach a lost local client cancels nothing; each run commits its own records.
    calls = [fn.spawn(*job) for job in jobs]
    print("calls:", " ".join(c.object_id for c in calls), flush=True)
    for call in calls:
        print(json.dumps(json.loads(call.get())), flush=True)
