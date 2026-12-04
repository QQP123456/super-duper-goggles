"""Gate B on A's atomic marker and record the only Julia invocation."""

import json
import os
from pathlib import Path
import subprocess
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULT = ROOT / "reports/n12-matched-budget-20261125"
OUT = RESULT / "gradient"
GATE = RESULT / "lowdim/FINISHED.txt"
DEPOT = Path("C:/Users/Administrator/.julia")
JULIA = DEPOT / "juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe"


def main():
    started = time.perf_counter()
    print("Waiting for lowdim/FINISHED.txt", flush=True)
    while not GATE.is_file():
        time.sleep(2)
    gate_contents = GATE.read_text(encoding="utf-8-sig").strip()
    gate_wait_seconds = time.perf_counter() - started
    args = [
        str(JULIA), "--startup-file=no", "--threads=1", "--compiled-modules=existing",
        "--pkgimages=existing", f"--project={DEPOT / 'environments/v1.12'}",
        str(HERE / "train.jl"),
    ]
    env = {**os.environ, "JULIA_DEPOT_PATH": str(DEPOT), "JULIA_PKG_PRECOMPILE_AUTO": "0",
           "JULIA_PKG_OFFLINE": "true", "OPENBLAS_NUM_THREADS": "1"}
    OUT.mkdir(exist_ok=True)
    try:
        with (OUT / "search.log").open("x", encoding="utf-8") as log:
            print(subprocess.list2cmdline(args), file=log, flush=True)
            print(f"lowdim marker: {gate_contents}", file=log, flush=True)
            started = time.perf_counter()
            code = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            wall = time.perf_counter() - started
            print(f"exit={code} process_wall_seconds={wall:.6f}", file=log)
    except FileExistsError:
        raise SystemExit("Existing gradient/search.log; refusing to start a second search")
    info = dict(command=args, lowdim_marker=gate_contents, gate_wait_seconds=gate_wait_seconds,
                process_wall_seconds=wall, exit=code)
    (OUT / "launch.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
