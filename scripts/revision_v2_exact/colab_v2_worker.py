#!/usr/bin/env python3
"""
Generic Colab T4 worker for v2_exact CUDA scripts (m3_k23, m3_c5, m4_topo3, m5_crab).
Env vars:
  WORKER_TAG    : e.g. m3_k23, m3_c5, m4_topo3, m5_crab
  WORKER_SCRIPT : e.g. m3_baselines_30seed.jl
  V2_M3_TOPO    : optional (k23 / c5)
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
WORK_ROOT = "/content/work"


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run(cmd, env=None):
    log(f"$ {cmd}")
    proc = subprocess.Popen(
        cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")


def ensure_julia_and_pkgs():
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
        'for p in ("CUDA", "LBFGSB"); haskey(Pkg.project().dependencies, p) || Pkg.add(p); end; '
        'using CUDA, LBFGSB; println("CUDA_OK: ", CUDA.name(CUDA.device()))\''
    )


def main():
    t0 = time.time()
    tag = os.environ["WORKER_TAG"]
    script = os.environ["WORKER_SCRIPT"]
    log(f"=== STARTING COLAB T4 WORKER [{tag}] -> {script} ===")
    run("nvidia-smi")
    ensure_julia_and_pkgs()

    bundle = "/content/v2_exact_bundle.tar.gz"
    run(f"mkdir -p {WORK_ROOT} && tar -xzf {bundle} -C {WORK_ROOT}")

    out_dir = "/content/v2_results"
    data_dir = "/content/v2_data"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    env = os.environ.copy()
    env["V2_BACKEND"] = "cuda"
    env["V2_DATA_ROOT"] = data_dir
    env["V2_RESULTS_DIR"] = out_dir
    env["V2_TOPO_ROOT"] = f"{WORK_ROOT}/topos"

    script_path = f"{WORK_ROOT}/scripts/revision_v2_exact/{script}"
    run(f"{JULIA_BIN} --project={JULIA_PROJ} --threads=4 {script_path}", env=env)

    archive = f"/content/OUT_{tag}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for fn in os.listdir(out_dir):
            tf.add(os.path.join(out_dir, fn), arcname=fn)
    log(f"=== WORKER [{tag}] DONE in {(time.time()-t0)/60:.1f} min -> {archive} ===")


if __name__ == "__main__":
    main()
