"""Runs regrade.py on a Daytona CPU sandbox: uploads the records and the eval set, re-grades, downloads the results.

    DAYTONA_API_KEY=... uv run --no-project --python 3.12 --with 'daytona[v0-sdk]' \
        python scripts/concise_reasoning/daytona_regrade.py --data dev.jsonl --out regraded/ base-seed0.jsonl ...
"""

import argparse
import time
from pathlib import Path

from daytona import Daytona
from daytona.v0 import CreateSandboxFromImageParams, Resources

HERE = Path(__file__).parent
WORK = "/home/daytona/work"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("records", nargs="+")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    started = time.time()
    sandbox = Daytona().v0.create(
        CreateSandboxFromImageParams(
            image="python:3.12-slim",
            ephemeral=True,
            ttl_minutes=60,
            labels={"purpose": "concise-reasoning-regrade"},
            resources=Resources(cpu=4, memory=8, disk=10),
        ),
        timeout=600,
    )
    try:
        print(f"sandbox {sandbox.id} up after {time.time() - started:.0f}s", flush=True)
        sandbox.process.exec(f"mkdir -p {WORK}/in {WORK}/out")
        install = sandbox.process.exec("pip install -q 'math-verify[antlr4_13_2]==0.9.0'", timeout=600)
        if install.exit_code:
            raise SystemExit(f"pip install failed: {install.result[-2000:]}")
        sandbox.fs.upload_file(str(HERE / "regrade.py"), f"{WORK}/regrade.py")
        sandbox.fs.upload_file(args.data, f"{WORK}/data.jsonl")
        names = []
        for record in map(Path, args.records):
            sandbox.fs.upload_file(str(record), f"{WORK}/in/{record.name}")
            names.append(f"in/{record.name}")
        run = sandbox.process.exec(
            f"python regrade.py --data data.jsonl --out out {' '.join(names)}", cwd=WORK, timeout=3000
        )
        if run.exit_code:
            raise SystemExit(f"regrade failed: {run.result[-3000:]}")
        print(run.result, flush=True)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            (out / Path(name).name).write_bytes(sandbox.fs.download_file(f"{WORK}/out/{Path(name).name}") or b"")
    finally:
        sandbox.delete()
        print(f"sandbox {sandbox.id} deleted after {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
