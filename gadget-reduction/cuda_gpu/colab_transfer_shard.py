#!/usr/bin/env python3
"""
Sharded Phase 3 K23 Transfer Runner on Colab T4 (4 instances = 40 runs per VM).
Pass SHARD_IDS via env var or default to all 16.
"""
import os
import subprocess
import tarfile
import time
import urllib.request

JULIA_VER = "1.12.7"
JULIA_URL = f"https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-{JULIA_VER}-linux-x86_64.tar.gz"
JULIA_DIR = f"/content/julia-{JULIA_VER}"
JULIA_BIN = f"{JULIA_DIR}/bin/julia"
JULIA_PROJ = "/content/gpu_env"
JULIA_CMD = f"{JULIA_BIN} --project={JULIA_PROJ} --threads=4"
WORK_ROOT = "/content/work"


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run(cmd):
    log(f"$ {cmd}")
    proc = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")


def ensure_julia_and_cuda():
    if not os.path.exists(JULIA_BIN):
        t0 = time.time()
        tgz = f"/content/julia-{JULIA_VER}.tar.gz"
        log(f"Downloading Julia {JULIA_VER} ...")
        urllib.request.urlretrieve(JULIA_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall("/content", filter="data")
        os.remove(tgz)
        log(f"Julia ready in {time.time()-t0:.1f}s")
    os.makedirs(JULIA_PROJ, exist_ok=True)
    run(
        f'{JULIA_BIN} --project={JULIA_PROJ} -e \'using Pkg; '
        'haskey(Pkg.project().dependencies, "CUDA") || Pkg.add("CUDA"); '
        'using CUDA; println("CUDA_OK: ", CUDA.name(CUDA.device()))\''
    )


def main():
    t0 = time.time()
    shard_tag = os.environ.get("SHARD_TAG", "shard0")
    inst_ids = os.environ.get("SHARD_IDS", "")
    log(f"=== STARTING TRANSFER SHARD {shard_tag} ({inst_ids}) ===")
    run("nvidia-smi")
    ensure_julia_and_cuda()

    bundle = "/content/cuda_transfer_bundle.tar.gz"
    if os.path.exists(bundle):
        run(f"mkdir -p {WORK_ROOT} && tar -xzf {bundle} -C {WORK_ROOT}")

    mcwf_jl = f"{WORK_ROOT}/cuda_gpu/planA_v2_mcwf_cuda.jl"
    out_dir = f"/content/transfer_out_{shard_tag}"
    os.makedirs(out_dir, exist_ok=True)

    transfer_runs = ",".join([
        "baseline_T2", "per_ancilla_T2", "gadget_role_T2", "parity_role_T2", "all31_T2",
        "baseline_T4", "per_ancilla_T4", "gadget_role_T4", "parity_role_T4", "all31_T4",
    ])
    id_arg = f"--instance-ids {inst_ids}" if inst_ids else ""
    run(
        f"{JULIA_CMD} {mcwf_jl} --transfer-run --resume "
        f"--in-dir {WORK_ROOT}/planA_v2_cyclic "
        f"--runs-root {WORK_ROOT}/pulses_k23 "
        f"--runs {transfer_runs} {id_arg} "
        f"--tau-us 150.0 --frac-to-g 0.25 --gamma-deph 0.04 "
        f"--dt 0.025 --n-cond-t2 64 --n-cond-t4 64 --seed 20261230 "
        f"--out-dir {out_dir}"
    )

    archive_path = f"/content/TRANSFER_{shard_tag}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(out_dir, arcname=f"mcwf_transfer")
    log(f"=== SHARD {shard_tag} DONE in {(time.time()-t0)/60:.1f} min -> {archive_path} ===")


if __name__ == "__main__":
    main()
