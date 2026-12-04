"""Wait for B to exit before launching the single-threaded C process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "reports/n12-matched-budget-20261125"
OUT = RUN / "vector"
DEPOT = Path("C:/Users/Administrator/.julia")
JULIA = DEPOT / "juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe"
PROJECT = HERE / "environment"


def main():
    released = sys.argv[1:] == ["--released"]
    if sys.argv[1:] and not released:
        raise SystemExit("Only pass --released after an explicit release from the coordinator.")
    gate = RUN / "gradient/launch.json"
    while not released:
        try:
            data = json.loads(gate.read_text(encoding="utf-8"))
            if isinstance(data.get("exit"), int):
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(1)
    env = {
        **os.environ,
        "JULIA_DEPOT_PATH": os.pathsep.join(map(str, (HERE / "depot", DEPOT))),
        "JULIA_LOAD_PATH": os.pathsep.join(("@", "@stdlib")),
        "JULIA_PKG_OFFLINE": "true",
        "JULIA_PKG_PRECOMPILE_AUTO": "0",
        "OPENBLAS_NUM_THREADS": "1",
    }
    args = [str(JULIA), "--startup-file=no", "--threads=1", "--compiled-modules=existing",
            "--pkgimages=existing", "-O1", f"--project={PROJECT}",
            str(HERE / "train.jl")]
    with (OUT / "run.log").open("x", encoding="utf-8") as log:
        print(subprocess.list2cmdline(args), file=log)
        print(f"release={'coordinator' if released else 'gradient/launch.json'}", file=log, flush=True)
        start = time.perf_counter()
        try:
            code = subprocess.run(args, cwd=ROOT, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=1000, check=False).returncode
        except subprocess.TimeoutExpired:
            code = 124
        print(f"exit={code} process_wall_seconds={time.perf_counter() - start:.6f}", file=log)
    return code


if __name__ == "__main__":
    sys.exit(main())
