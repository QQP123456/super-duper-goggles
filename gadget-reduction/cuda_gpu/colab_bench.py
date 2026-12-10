#!/usr/bin/env python3
"""
Colab GPU bootstrap + accuracy & speed benchmark script for planA_v2_mcwf_cuda.jl.
Streams all subprocess stdout/stderr live into IPython/colab-monitor logs.
"""
import os
import subprocess
import sys
import time
import urllib.request
import tarfile

JULIA_VER = "1.12.7"
JULIA_URL = f"https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-{JULIA_VER}-linux-x86_64.tar.gz"
JULIA_DIR = f"/content/julia-{JULIA_VER}"
JULIA_BIN = f"{JULIA_DIR}/bin/julia"


def run(cmd, check=True):
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
    return rc


def ensure_julia():
    if os.path.exists(JULIA_BIN):
        print(f"[OK] Julia already installed at {JULIA_BIN}", flush=True)
        return
    t0 = time.time()
    tgz = f"/content/julia-{JULIA_VER}.tar.gz"
    print(f"[SETUP] Downloading Julia {JULIA_VER} ...", flush=True)
    urllib.request.urlretrieve(JULIA_URL, tgz)
    print(f"[SETUP] Extracting Julia ({time.time()-t0:.1f}s) ...", flush=True)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall("/content", filter="data")
    os.remove(tgz)
    print(f"[OK] Julia ready in {time.time()-t0:.1f}s", flush=True)


def ensure_cuda_pkg():
    t0 = time.time()
    pkg_cmd = (
        f'{JULIA_BIN} -e \'using Pkg; '
        'haskey(Pkg.project().dependencies, "CUDA") || Pkg.add("CUDA"); '
        'using CUDA; CUDA.versioninfo()\''
    )
    run(pkg_cmd)
    print(f"[OK] CUDA.jl ready in {time.time()-t0:.1f}s", flush=True)


def main():
    run("nvidia-smi")
    ensure_julia()
    ensure_cuda_pkg()

    bundle = "/content/cuda_bench_bundle.tar.gz"
    if os.path.exists(bundle):
        run(f"mkdir -p /content/work && tar -xzf {bundle} -C /content/work")

    script = "/content/work/cuda_gpu/planA_v2_mcwf_cuda.jl"
    # 1) Unitary accuracy cross-check against CPU reference (0.5025726711478151)
    run(
        f"{JULIA_BIN} --threads=4 {script} --validate-unitary "
        f"--in-dir /content/work/planA_v2_cyclic "
        f"--pulse-csv /content/work/pulses/grouped_T2/best_atom_detuning_MHz.csv "
        f"--ref-popt 0.5025726711478151"
    )

    # 2) Speed benchmark: K23 gadget_role_T2 Full MCWF with N_cond=80 + 4096 shots
    run(
        f"{JULIA_BIN} --threads=4 {script} --batch-run "
        f"--in-dir /content/work/planA_v2_cyclic "
        f"--runs-root /content/work/pulses "
        f"--runs gadget_role_T2 "
        f"--topology-tag k23 --regime-tag full_mcwf "
        f"--tau-us 150.0 --frac-to-g 0.25 --gamma-deph 0.04 "
        f"--dt 0.025 --n-cond-t2 80 --seed 20261220 --save-shots 4096 "
        f"--out-dir /content/work/bench_out"
    )


if __name__ == "__main__":
    main()
