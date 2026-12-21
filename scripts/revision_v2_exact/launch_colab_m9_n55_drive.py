#!/usr/bin/env python3
"""
Upload and launch the 55-atom MPS-GRAPE job (ER_n7_m10_t145, gap=0.513 MHz)
on existing Colab High-RAM CPU session `m9-mps-n55` with Google Drive already mounted.

All live logs, per-eval best pulse CSVs, history CSVs, and final JSON summaries
are written directly to:
  /content/drive/MyDrive/gadget_v2_exact_mps/N55_ER_n7_m10_t145/

Detached execution: you can safely close or shut down your local PC once launched.
"""
from __future__ import annotations

import subprocess
import tarfile
import time
from pathlib import Path

SESS = "m9-mps-n55"
REPO_ROOT = Path(r"D:\Desktop\code\super-duper-goggles")
MPS_DIR = REPO_ROOT / "gadget-reduction" / "mps_gpu"
SCRIPT_DIR = REPO_ROOT / "scripts" / "revision_v2_exact"
CAND_DIR = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact\large_mps_candidates\strict2_ER_n7_m10_t145_N55_F5_gap0.51")
BUNDLE_PATH = SCRIPT_DIR / "_m9_n55_bundle.tar.gz"
CLOUD_WORKER_LOCAL = SCRIPT_DIR / "_m9_drive_worker.py"
LOG_DIR = Path.home() / "colab-runs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

DRIVE_OUT_DIR = "/content/drive/MyDrive/gadget_v2_exact_mps/N55_ER_n7_m10_t145"

CLOUD_WORKER_SRC = f'''#!/usr/bin/env python3
import os, subprocess, tarfile, time, urllib.request

JULIA_VER = "1.12.7"
JULIA_URL = f"https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-{{JULIA_VER}}-linux-x86_64.tar.gz"
JULIA_DIR = f"/content/julia-{{JULIA_VER}}"
JULIA_BIN = f"{{JULIA_DIR}}/bin/julia"
JULIA_PROJ = "/content/mps_env"
WORK_DIR = "/content/m9_n55"
DRIVE_OUT = "{DRIVE_OUT_DIR}"

os.makedirs(DRIVE_OUT, exist_ok=True)
LOG_PATH = os.path.join(DRIVE_OUT, "run.log")

def log(msg):
    line = f"[{{time.strftime('%Y-%m-%d %H:%M:%S')}}] {{msg}}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\\n")

def run(cmd, env=None):
    log(f"$ {{cmd}}")
    proc = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    with open(LOG_PATH, "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={{rc}}): {{cmd}}")

def main():
    with open(os.path.join(DRIVE_OUT, "STARTED.txt"), "w", encoding="utf-8") as f:
        f.write(f"Started on {{os.uname().nodename}} CPUs={{os.cpu_count()}} at {{time.strftime('%Y-%m-%d %H:%M:%S')}}\\n")
    log(f"=== M9 N=55 MPS-GRAPE CLOUD WORKER STARTED (CPUs={{os.cpu_count()}}) ===")
    log(f"Drive output verified writable: {{DRIVE_OUT}}")

    os.makedirs(WORK_DIR, exist_ok=True)
    with tarfile.open("/content/m9_n55_bundle.tar.gz", "r:gz") as tf:
        tf.extractall(WORK_DIR, filter="data")
    log("Bundle extracted.")

    if not os.path.exists(JULIA_BIN):
        t0 = time.time()
        tgz = f"/content/julia-{{JULIA_VER}}.tar.gz"
        log(f"Downloading Julia {{JULIA_VER}} ...")
        urllib.request.urlretrieve(JULIA_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall("/content", filter="data")
        os.remove(tgz)
        log(f"Julia ready in {{time.time()-t0:.1f}}s")

    os.makedirs(JULIA_PROJ, exist_ok=True)
    run(
        f'{{JULIA_BIN}} --project={{JULIA_PROJ}} -e \\'using Pkg; '
        'for p in ("ITensors", "ITensorMPS", "LBFGSB"); '
        '  haskey(Pkg.project().dependencies, p) || Pkg.add(p); '
        'end; using ITensors, ITensorMPS, LBFGSB; println("MPS_DEPS_OK")\\''
    )

    env = os.environ.copy()
    env["M9_CAND_DIR"] = os.path.join(WORK_DIR, "cand")
    env["M9_OUT_DIR"] = DRIVE_OUT
    env["M9_MODE"] = "both"
    env["M9_MAX_ITERS"] = "20"
    env["M9_VERIFY"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    n_threads = max(1, os.cpu_count() or 8)
    run(f"{{JULIA_BIN}} --threads={{n_threads}} --project={{JULIA_PROJ}} {{WORK_DIR}}/m9_colab_N55_mps.jl", env=env)
    log("=== ALL DONE SUCCESSFULLY ===")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL ERROR: {{e}}")
        raise
'''


def run_cmd(cmd: list[str], stdin_text: str | None = None, timeout: int = 120) -> tuple[int, str]:
    p = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main():
    with tarfile.open(BUNDLE_PATH, "w:gz") as tf:
        tf.add(MPS_DIR / "mps_core_v2.jl", arcname="mps_core_v2.jl")
        tf.add(MPS_DIR / "mps_hip_runtime.jl", arcname="mps_hip_runtime.jl")
        tf.add(SCRIPT_DIR / "m9_colab_N55_mps.jl", arcname="m9_colab_N55_mps.jl")
        tf.add(CAND_DIR / "kernel_emb.coords.csv", arcname="cand/kernel_emb.coords.csv")
        tf.add(CAND_DIR / "atom_roles.json", arcname="cand/atom_roles.json")
    print(f"[BUNDLE] {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size/1024:.1f} KB)", flush=True)

    CLOUD_WORKER_LOCAL.write_text(CLOUD_WORKER_SRC, encoding="utf-8")

    # 1. Verify Drive is mounted and writable BEFORE uploading/launching
    check_py = f"""
import os
p = "{DRIVE_OUT_DIR}"
assert os.path.exists("/content/drive/MyDrive"), "Drive not mounted!"
os.makedirs(p, exist_ok=True)
tf = os.path.join(p, "_write_test.txt")
open(tf, "w").write("ok\\n")
os.remove(tf)
print("DRIVE_WRITE_OK:", p, "CPUs:", os.cpu_count())
"""
    rc, out = run_cmd(["colab", "exec", "-s", SESS, "--timeout", "30"], stdin_text=check_py)
    print(out.strip(), flush=True)
    if rc != 0 or "DRIVE_WRITE_OK:" not in out:
        raise RuntimeError(f"Drive write verification failed: {out}")

    # 2. Upload bundle + worker
    rc, out = run_cmd(["colab", "upload", "-s", SESS, str(BUNDLE_PATH), "/content/m9_n55_bundle.tar.gz"])
    if rc != 0:
        raise RuntimeError(f"Bundle upload failed: {out}")
    rc, out = run_cmd(["colab", "upload", "-s", SESS, str(CLOUD_WORKER_LOCAL), "/content/m9_drive_worker.py"])
    if rc != 0:
        raise RuntimeError(f"Worker upload failed: {out}")
    print("[UPLOAD] Bundle and worker uploaded.", flush=True)

    # 3. Launch detached worker
    launch_py = """
import subprocess
lf = open("/content/m9_worker_boot.log", "w")
p = subprocess.Popen(["python3", "-u", "/content/m9_drive_worker.py"], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
print("DETACHED_PID:", p.pid)
"""
    rc, out = run_cmd(["colab", "exec", "-s", SESS, "--timeout", "30"], stdin_text=launch_py)
    print(out.strip(), flush=True)
    if rc != 0 or "DETACHED_PID:" not in out:
        raise RuntimeError(f"Launch failed: {out}")

    # Wait 8 seconds and verify STARTED.txt appeared on Drive!
    time.sleep(8)
    verify_py = f"""
import os
p = "{DRIVE_OUT_DIR}"
print("DRIVE_FILES:", sorted(os.listdir(p)))
logp = os.path.join(p, "run.log")
if os.path.exists(logp):
    print("RUN_LOG_HEAD:")
    print("".join(open(logp, errors="replace").readlines()[:15]))
"""
    rc, out = run_cmd(["colab", "exec", "-s", SESS, "--timeout", "30"], stdin_text=verify_py)
    print(out.strip(), flush=True)

    # Record to ~/colab-runs/m9-mps-n55.log for colab-monitor visibility
    with open(LOG_DIR / f"{SESS}.log", "a", encoding="utf-8") as lf:
        lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Launched detached N=55 MPS-GRAPE -> {DRIVE_OUT_DIR}\n")

    # Clean temporary local bundle files
    BUNDLE_PATH.unlink(missing_ok=True)
    CLOUD_WORKER_LOCAL.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
