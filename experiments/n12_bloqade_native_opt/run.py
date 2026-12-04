"""Run the pilot, then accept a bounded search budget in the same Julia process."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.parent / "n12_bloqade_compare_20261124"
REPORT = ROOT / "reports/n12-bloqade-native-opt-20261124"
GEOMETRY = ROOT / "reports/n12-performance-job-20261112/input/geometry.tsv"
JULIA = Path("C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe")


def hashes(name):
    inputs = (GEOMETRY, BASELINE / "Project.toml", BASELINE / "Manifest.toml")
    data = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    (REPORT / f"sha256_{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


def main():
    before = hashes("before")
    env = {
        **os.environ,
        "JULIA_DEPOT_PATH": os.pathsep.join(map(str, (HERE / "depot", BASELINE / "depot"))),
        "JULIA_LOAD_PATH": os.pathsep.join(("@", "@stdlib")),
        "JULIA_PKG_PRECOMPILE_AUTO": "0",
        "JULIA_PKG_OFFLINE": "true",
        "OPENBLAS_NUM_THREADS": "1",
    }
    args = [os.environ.get("N12_BLOQADE_JULIA", str(JULIA)),
            "--startup-file=no", "--threads=1", f"--project={BASELINE}",
            "--compiled-modules=existing", "--pkgimages=existing", "-O1",
            str(HERE / "benchmark.jl"), str(GEOMETRY), str(REPORT)]
    with (REPORT / "run.log").open("a", encoding="utf-8") as log:
        print(subprocess.list2cmdline(args), file=log, flush=True)
        start = time.perf_counter()
        try:
            code = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=1250, check=False).returncode
        except subprocess.TimeoutExpired:
            code = 124
        print(f"exit={code} wall_seconds={time.perf_counter()-start:.6f}", file=log)
    assert before == hashes("after"), "Geometry or baseline project changed"
    return code


if __name__ == "__main__":
    sys.exit(main())
