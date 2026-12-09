"""Runs eval_concise.py on one Daytona GPU sandbox, a second source of GPUs beside Modal, and downloads the records.

The sandbox runs Halo's public vLLM image (modal_eval.VLLM_IMAGE), is ephemeral, and is deleted when the run ends or
--ttl-minutes passes, whichever comes first: the TTL is the run's cost cap. The model must be a public Hub id or one
HF_TOKEN can read (set --hf-token to pass the host's HF_TOKEN into the sandbox).

    DAYTONA_API_KEY=... uv run --no-project --python 3.12 --with 'daytona[v0-sdk]' --with modal \
        python scripts/concise_reasoning/daytona_eval.py --model mistralai/Ministral-3-8B-Reasoning-2512 --seed 2 \
        --data dev.jsonl --max-model-len 40960 --out base-seed2.jsonl
"""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

from daytona import Daytona
from daytona.v0 import CreateSandboxFromImageParams, GpuType, Resources, SessionExecuteRequest
from modal_eval import VLLM_IMAGE

HERE = Path(__file__).parent
WORK = "/workspace"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", required=True, help="local eval jsonl, uploaded to the sandbox")
    parser.add_argument("--max-model-len", type=int, default=0)
    parser.add_argument("--hint", action="store_true")
    parser.add_argument("--out", required=True, help="local path for the records; the log lands beside it")
    parser.add_argument("--gpu", nargs="+", default=["H200", "H100"], help="GPU types in order of preference")
    parser.add_argument("--spot", action="store_true", help="preemptible capacity, about half the price")
    parser.add_argument("--ttl-minutes", type=int, default=120, help="hard wall-clock cap; the sandbox is deleted")
    parser.add_argument("--hf-token", action="store_true", help="pass the host's HF_TOKEN into the sandbox")
    args = parser.parse_args()

    client = Daytona().v0
    env = {"HF_HOME": f"{WORK}/hf", "VLLM_SERVER_DEV_MODE": "0"}
    if args.hf_token:
        env["HF_TOKEN"] = os.environ["HF_TOKEN"]
    started = time.time()
    sandbox = client.create(
        CreateSandboxFromImageParams(
            image=VLLM_IMAGE,
            ephemeral=True,
            spot=args.spot,
            ttl_minutes=args.ttl_minutes,
            env_vars=env,
            labels={"purpose": "concise-reasoning-eval"},
            resources=Resources(cpu=8, memory=64, disk=200, gpu=1, gpu_type=[GpuType(g) for g in args.gpu]),
        ),
        timeout=1800,
    )
    try:
        print(f"sandbox {sandbox.id} up after {time.time() - started:.0f}s", flush=True)
        sandbox.process.exec(f"mkdir -p {WORK}")
        for name in ("eval_concise.py", "grading.py"):
            sandbox.fs.upload_file(str(HERE / name), f"{WORK}/{name}")
        sandbox.fs.upload_file(args.data, f"{WORK}/data.jsonl")
        flags = [
            f"--model {args.model}",
            f"--seed {args.seed}",
            "--data data.jsonl",
            "--out out.jsonl",
            "--keep-text",
            *([f"--max-model-len {args.max_model_len}"] if args.max_model_len else []),
            *(["--hint"] if args.hint else []),
        ]
        session = f"eval-{uuid.uuid4().hex[:8]}"
        sandbox.process.create_session(session)
        command = sandbox.process.execute_session_command(
            session,
            SessionExecuteRequest(
                command=f"cd {WORK} && python3 eval_concise.py {' '.join(flags)} > run.log 2>&1", run_async=True
            ),
        )
        while (code := sandbox.process.get_session_command(session, command.cmd_id).exit_code) is None:
            time.sleep(60)
            tail = sandbox.process.exec(f"tail -c 300 {WORK}/run.log").result.replace("\r", "\n").splitlines()
            print(f"[{(time.time() - started) / 60:.0f} min] {tail[-1] if tail else ''}", flush=True)
        out = Path(args.out)
        out.with_suffix(".log").write_bytes(sandbox.fs.download_file(f"{WORK}/run.log") or b"")
        if code:
            raise SystemExit(f"eval exited {code}; log at {out.with_suffix('.log')}")
        out.write_bytes(sandbox.fs.download_file(f"{WORK}/out.jsonl") or b"")
        records = [json.loads(line) for line in out.read_text().splitlines()]
        print(json.dumps({"records": len(records), "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    finally:
        sandbox.delete()
        print(f"sandbox {sandbox.id} deleted after {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
