#!/usr/bin/env python3
"""
Full GPU Production Pipeline on Colab L4 (No-Drive / Direct CLI Auto-Download Mode).

Phases:
  0. Setup Julia 1.12.7 + CUDA.jl + LBFGSB.jl + verify GPU GRAPE gradient (<1e-6)
  1. GPU GRAPE (iters=40, T=2.0 us):
       k23/parity_role_T2, k23/gadget_role_T2, c5/parity_role_T2, c5/gadget_role_T2
  2. GPU Full MCWF (N_cond=160 + 4096 open-system shots) on all 24 main + ablation runs:
       K23 (14): baseline, per_ancilla, gadget_role, parity_role, grouped, global, all31 x (T2, T4)
       C5  (10): baseline, per_ancilla, gadget_role, parity_role, grouped x (T2, T4)
     -> Saves /content/PHASE1_2_CHECKPOINT.tar.gz
  3. GPU Full MCWF 16-Instance Zero-Shot Cross-Weight Transfer on K23 (160 runs, N_cond=64):
       baseline, per_ancilla, gadget_role, parity_role, all31 x (T2, T4) x 16 instances
  4. Pack /content/ALL_RESULTS_CUDA_PROD.tar.gz for immediate `colab download`.
"""
import os
import shutil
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

OUT_ROOT = "/content/prod_out"
WORK_ROOT = "/content/work"


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run(cmd, check=True):
    log(f"$ {cmd}")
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


def ensure_julia_and_pkgs():
    if not os.path.exists(JULIA_BIN):
        t0 = time.time()
        tgz = f"/content/julia-{JULIA_VER}.tar.gz"
        log(f"Downloading Julia {JULIA_VER} ...")
        urllib.request.urlretrieve(JULIA_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall("/content", filter="data")
        os.remove(tgz)
        log(f"Julia {JULIA_VER} extracted in {time.time()-t0:.1f}s")
    t0 = time.time()
    os.makedirs(JULIA_PROJ, exist_ok=True)
    run(
        f'{JULIA_BIN} --project={JULIA_PROJ} -e \'using Pkg; '
        'for p in ("CUDA", "LBFGSB"); '
        '  haskey(Pkg.project().dependencies, p) || Pkg.add(p); '
        'end; '
        'using CUDA, LBFGSB; println("CUDA_AND_LBFGSB_OK: ", CUDA.name(CUDA.device()))\''
    )
    log(f"Julia packages ready in {time.time()-t0:.1f}s")


def pack_archive(archive_path, subdirs):
    with tarfile.open(archive_path, "w:gz") as tf:
        for sub in subdirs:
            full = os.path.join(OUT_ROOT, sub)
            if os.path.exists(full):
                tf.add(full, arcname=sub)
    sz_mb = os.path.getsize(archive_path) / (1024 * 1024)
    log(f"Packed {archive_path} ({sz_mb:.2f} MB)")


def main():
    t_all = time.time()
    os.makedirs(OUT_ROOT, exist_ok=True)
    log("=== STARTING FULL CUDA PRODUCTION PIPELINE (NO-DRIVE DIRECT MODE) ===")

    run("nvidia-smi")
    ensure_julia_and_pkgs()

    bundle = "/content/cuda_prod_bundle.tar.gz"
    if os.path.exists(bundle):
        run(f"mkdir -p {WORK_ROOT} && tar -xzf {bundle} -C {WORK_ROOT}")

    grape_jl = f"{WORK_ROOT}/cuda_gpu/planA_v2_grape_cuda.jl"
    mcwf_jl = f"{WORK_ROOT}/cuda_gpu/planA_v2_mcwf_cuda.jl"

    pulses_k23 = os.path.join(OUT_ROOT, "pulses_k23")
    pulses_c5 = os.path.join(OUT_ROOT, "pulses_c5")
    os.makedirs(pulses_k23, exist_ok=True)
    os.makedirs(pulses_c5, exist_ok=True)
    for src_dir, dst_dir in [
        (f"{WORK_ROOT}/pulses_k23", pulses_k23),
        (f"{WORK_ROOT}/pulses_c5", pulses_c5),
    ]:
        if os.path.isdir(src_dir):
            for name in os.listdir(src_dir):
                sp = os.path.join(src_dir, name)
                dp = os.path.join(dst_dir, name)
                if os.path.isdir(sp) and not os.path.exists(dp):
                    shutil.copytree(sp, dp)

    # ---- PHASE 0: GPU GRAPE Gradient Verification ----
    log("=== PHASE 0: GPU GRAPE Adjoint Gradient Verification ===")
    run(
        f"{JULIA_CMD} {grape_jl} --grad-check-gpu "
        f"--in-dir {WORK_ROOT}/planA_v2_cyclic "
        f"--role-json {WORK_ROOT}/planA_v2_cyclic/atom_roles.json "
        f"--mode gadget_role"
    )

    # ---- PHASE 1: 4 Missing / Upgraded T=2.0 us Role GRAPE Runs (iters=40) ----
    log("=== PHASE 1: 4 GPU GRAPE T=2.0us (iters=40) Runs ===")
    grape_jobs = [
        ("k23", f"{WORK_ROOT}/planA_v2_cyclic", f"{WORK_ROOT}/planA_v2_cyclic/atom_roles.json", "parity_role", os.path.join(pulses_k23, "parity_role_T2")),
        ("k23", f"{WORK_ROOT}/planA_v2_cyclic", f"{WORK_ROOT}/planA_v2_cyclic/atom_roles.json", "gadget_role", os.path.join(pulses_k23, "gadget_role_T2")),
        ("c5",  f"{WORK_ROOT}/planA_v3_c5",     f"{WORK_ROOT}/planA_v3_c5/atom_roles.json",     "parity_role", os.path.join(pulses_c5,  "parity_role_T2")),
        ("c5",  f"{WORK_ROOT}/planA_v3_c5",     f"{WORK_ROOT}/planA_v3_c5/atom_roles.json",     "gadget_role", os.path.join(pulses_c5,  "gadget_role_T2")),
    ]
    for idx, (topo, in_dir, role_json, mode, out_dir) in enumerate(grape_jobs, 1):
        log(f"Phase 1 [{idx}/4]: {topo}/{mode}_T2 -> {out_dir}")
        run(
            f"{JULIA_CMD} {grape_jl} --run-opt --resume "
            f"--in-dir {in_dir} --role-json {role_json} --mode {mode} "
            f"--t-max 2.0 --dt-opt 0.025 --iters 40 --maxfun 65 "
            f"--out-dir {out_dir}"
        )

    # ---- PHASE 2: 24 Main + Ablation Full MCWF (N_cond=160 + 4096 shots) ----
    log("=== PHASE 2: 24 Main + Ablation Full MCWF (N_cond=160, 4096 shots) ===")
    mcwf_main_dir = os.path.join(OUT_ROOT, "mcwf_main")
    os.makedirs(mcwf_main_dir, exist_ok=True)

    k23_runs = ",".join([
        "baseline_T2", "baseline_T4",
        "per_ancilla_T2", "per_ancilla_T4",
        "gadget_role_T2", "gadget_role_T4",
        "parity_role_T2", "parity_role_T4",
        "grouped_T2", "grouped_T4",
        "global_T2", "global_T4",
        "all31_T2", "all31_T4",
    ])
    run(
        f"{JULIA_CMD} {mcwf_jl} --batch-run --resume "
        f"--in-dir {WORK_ROOT}/planA_v2_cyclic "
        f"--runs-root {pulses_k23} "
        f"--runs {k23_runs} "
        f"--topology-tag k23 --regime-tag full_mcwf "
        f"--tau-us 150.0 --frac-to-g 0.25 --gamma-deph 0.04 "
        f"--dt 0.025 --n-cond-t2 160 --n-cond-t4 160 --seed 20261221 "
        f"--save-shots 4096 --out-dir {mcwf_main_dir}"
    )

    c5_runs = ",".join([
        "baseline_T2", "baseline_T4",
        "per_ancilla_T2", "per_ancilla_T4",
        "gadget_role_T2", "gadget_role_T4",
        "parity_role_T2", "parity_role_T4",
        "grouped_T2", "grouped_T4",
    ])
    run(
        f"{JULIA_CMD} {mcwf_jl} --batch-run --resume "
        f"--in-dir {WORK_ROOT}/planA_v3_c5 "
        f"--runs-root {pulses_c5} "
        f"--runs {c5_runs} "
        f"--topology-tag c5 --regime-tag full_mcwf "
        f"--tau-us 150.0 --frac-to-g 0.25 --gamma-deph 0.04 "
        f"--dt 0.025 --n-cond-t2 160 --n-cond-t4 160 --seed 20261222 "
        f"--save-shots 4096 --out-dir {mcwf_main_dir}"
    )

    pack_archive(
        "/content/PHASE1_2_CHECKPOINT.tar.gz",
        ["pulses_k23/parity_role_T2", "pulses_k23/gadget_role_T2",
         "pulses_c5/parity_role_T2", "pulses_c5/gadget_role_T2",
         "mcwf_main"],
    )

    # ---- PHASE 3: 160-Run 16-Instance Cross-Weight Transfer on K23 (N_cond=64) ----
    log("=== PHASE 3: 160-Run K23 Cross-Weight Transfer Full MCWF (N_cond=64) ===")
    mcwf_transfer_dir = os.path.join(OUT_ROOT, "mcwf_transfer")
    os.makedirs(mcwf_transfer_dir, exist_ok=True)
    transfer_runs = ",".join([
        "baseline_T2", "per_ancilla_T2", "gadget_role_T2", "parity_role_T2", "all31_T2",
        "baseline_T4", "per_ancilla_T4", "gadget_role_T4", "parity_role_T4", "all31_T4",
    ])
    run(
        f"{JULIA_CMD} {mcwf_jl} --transfer-run --resume "
        f"--in-dir {WORK_ROOT}/planA_v2_cyclic "
        f"--runs-root {pulses_k23} "
        f"--runs {transfer_runs} "
        f"--tau-us 150.0 --frac-to-g 0.25 --gamma-deph 0.04 "
        f"--dt 0.025 --n-cond-t2 64 --n-cond-t4 64 --seed 20261230 "
        f"--out-dir {mcwf_transfer_dir}"
    )

    # ---- PHASE 4: Final Archive ----
    log("=== PHASE 4: Archiving /content/ALL_RESULTS_CUDA_PROD.tar.gz ===")
    pack_archive(
        "/content/ALL_RESULTS_CUDA_PROD.tar.gz",
        ["pulses_k23/parity_role_T2", "pulses_k23/gadget_role_T2",
         "pulses_c5/parity_role_T2", "pulses_c5/gadget_role_T2",
         "mcwf_main", "mcwf_transfer"],
    )
    total_min = (time.time() - t_all) / 60.0
    log(f"=== ALL_PHASES_COMPLETED_OK in {total_min:.1f} min ===")


if __name__ == "__main__":
    main()
