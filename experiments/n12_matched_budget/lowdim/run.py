"""Launch one Julia process, writing the A completion marker after it exits."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENVIRONMENT = ROOT / "exp/n12_bloqade_compare_20261124"
RUN = ROOT / "reports/n12-matched-budget-20261125"
OUT = RUN / "lowdim"
GEOMETRY = ROOT / "reports/n12-performance-job-20261112/input/geometry.tsv"
JULIA = "C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe"


def main():
    mode, *inputs = sys.argv[1:]
    if mode == "search":
        assert not inputs and not (OUT / "FINISHED.txt").exists()
        inputs = [str(RUN / "input/start_pulse.csv")]
        if not Path(inputs[0]).is_file():
            raise SystemExit("Waiting for the shared start_pulse.csv")
    elif mode == "replay":
        inputs = inputs or [f"baseline={RUN / 'input/start_pulse.csv'}"]
        labels = set()
        resolved = []
        for item in inputs:
            label, sep, path = item.partition("=")
            assert sep and re.fullmatch(r"[A-Za-z0-9_-]+", label) and label not in labels
            assert Path(path).is_file(), path
            labels.add(label)
            resolved.append(f"{label}={Path(path).resolve()}")
        inputs = resolved
    else:
        raise ValueError(mode)

    env = {
        **os.environ,
        "JULIA_DEPOT_PATH": os.pathsep.join(map(str, (HERE / "depot", ENVIRONMENT / "depot"))),
        "JULIA_LOAD_PATH": os.pathsep.join(("@", "@stdlib")),
        "JULIA_PKG_PRECOMPILE_AUTO": "0",
        "JULIA_PKG_OFFLINE": "true",
        "OPENBLAS_NUM_THREADS": "1",
    }
    args = [os.environ.get("N12_BLOQADE_JULIA", JULIA), "--startup-file=no", "--threads=1",
            f"--project={ENVIRONMENT}", "--compiled-modules=existing", "--pkgimages=existing", "-O1",
            str(HERE / "matched.jl"), mode, str(GEOMETRY), str(OUT), *inputs]
    start = time.perf_counter()
    code = 1
    try:
        with (OUT / f"{mode}.log").open("a", encoding="utf-8") as log:
            print(subprocess.list2cmdline(args), file=log, flush=True)
            try:
                code = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=1200, check=False).returncode
            except subprocess.TimeoutExpired:
                code = 124
            print(f"exit={code} process_wall_seconds={time.perf_counter() - start:.6f}", file=log)
    finally:
        if mode == "search":
            tmp = OUT / "FINISHED.txt.tmp"
            tmp.write_text(f"{'SUCCESS' if code == 0 else 'FAILED'} exit={code}\n", encoding="ascii")
            tmp.replace(OUT / "FINISHED.txt")
    return code


if __name__ == "__main__":
    sys.exit(main())
