import argparse
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("mapping",))
    parser.add_argument("--julia", type=Path, default=Path(
        "C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe"))
    parser.add_argument("--repo", type=Path, default=Path("D:/desktop/code/UnitDiskMapping"))
    parser.add_argument("--log-tag", default="")
    args = parser.parse_args()
    if args.log_tag and not args.log_tag.isalnum():
        parser.error("--log-tag must be alphanumeric")
    here = Path(__file__).resolve().parent
    output = here.parents[1] / "reports" / "abstract-liu-embedding-20261120"
    output.mkdir(parents=True, exist_ok=True)
    temp = here / "tmp"
    temp.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        JULIA_LOAD_PATH="@;@stdlib",
        JULIA_DEPOT_PATH=f"{here / 'depot'};C:/Users/Administrator/.julia",
        JULIA_PKG_PRECOMPILE_AUTO="0",
        JULIA_PKG_USE_CLI_GIT="true",
        OPENBLAS_NUM_THREADS="1",
        TEMP=str(temp),
        TMP=str(temp),
    )
    command = [
        str(args.julia), "--startup-file=no", "--compiled-modules=existing",
        "--pkgimages=existing", "--threads=1", f"--project={args.repo}",
        str(here / "verify_mapping.jl"), str(output),
    ]
    limit = 180
    suffix = f"-{args.log_tag}" if args.log_tag else ""
    path = output / f"{args.stage}{suffix}.log"
    start = time.perf_counter()
    with path.open("w", encoding="utf-8") as log:
        print(subprocess.list2cmdline(command), file=log, flush=True)
        try:
            process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=limit)
            code = process.returncode
        except subprocess.TimeoutExpired:
            code = 124
        message = f"exit={code} elapsed_seconds={time.perf_counter() - start:.3f} timeout={limit}"
        print(message, file=log)
    print(message, path)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
