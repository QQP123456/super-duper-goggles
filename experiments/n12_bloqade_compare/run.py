"""Bounded Julia setup and replay, with a separate writable depot."""
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "reports/n12-bloqade-compare-20261124"
DEFAULT_JULIA = Path(
    "C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe"
)


def main(mode):
    julia = os.environ.get("N12_BLOQADE_JULIA", str(DEFAULT_JULIA))
    env = {
        **os.environ,
        "JULIA_DEPOT_PATH": str(HERE / "depot"),
        "JULIA_LOAD_PATH": "@;@stdlib",
        "JULIA_PKG_PRECOMPILE_AUTO": "0",
        "JULIA_NUM_PRECOMPILE_TASKS": "2",
        "OPENBLAS_NUM_THREADS": "1",
    }
    base = [julia, "--startup-file=no", "--threads=1", f"--project={HERE}"]
    if mode == "setup":
        args = base + ["-e", "using Pkg; Pkg.instantiate(); Pkg.status()"]
        seconds = 420
    elif mode in ("full", "blockade", "full_tight", "blockade_tight", "replay"):
        modes = ["full", "blockade", "full_tight", "blockade_tight"] if mode == "replay" else [mode]
        args = base + ["--compiled-modules=existing", "--pkgimages=existing", "-O1",
                       str(HERE / "replay.jl"), *modes]
        seconds = 420
    else:
        raise ValueError(mode)
    start = time.perf_counter()
    with (OUT / f"{mode}.log").open("a", encoding="utf-8") as log:
        print(subprocess.list2cmdline(args), file=log, flush=True)
        try:
            proc = subprocess.run(
                args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                timeout=seconds, check=False,
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
        elapsed = time.perf_counter() - start
        print(f"exit={code} wall_seconds={elapsed:.6f}", file=log)
    print(f"{mode} exit={code} wall_seconds={elapsed:.6f}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
