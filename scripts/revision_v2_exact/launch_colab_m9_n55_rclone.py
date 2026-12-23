#!/usr/bin/env python3
"""
Headless Colab High-RAM CPU + rclone gdrive: launcher for finishing the
55-atom MPS-GRAPE remaining stages:
  1. chi=64 fine-grid verification of saved gadget_role_9ch_best_pulse_MHz.csv
  2. parity_role_6ch (12-iter L-BFGS-B + chi=64 fine-grid verification)

Zero browser auth required: uploads local rclone.conf into the VM, syncs
/content/outputs -> gdrive:gadget_v2_exact_mps/N55_ER_n7_m10_t145 every 3 min
and upon completion, then automatically unassigns the Colab runtime.
"""
from __future__ import annotations

import os
import subprocess
import tarfile
import time
from pathlib import Path

SESS = "m9-mps-n55-fin"
REPO_ROOT = Path(r"D:\Desktop\code\super-duper-goggles")
MPS_DIR = REPO_ROOT / "gadget-reduction" / "mps_gpu"
SCRIPT_DIR = REPO_ROOT / "scripts" / "revision_v2_exact"
CAND_DIR = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact\large_mps_candidates\strict2_ER_n7_m10_t145_N55_F5_gap0.51")
SAVED_9CH = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact\m9_n55_colab_results\gadget_role_9ch_best_pulse_MHz.csv")
RCLONE_CONF = Path(os.environ["APPDATA"]) / "rclone" / "rclone.conf"

BUNDLE_PATH = SCRIPT_DIR / "_m9_n55_fin_bundle.tar.gz"
CLOUD_WORKER_LOCAL = SCRIPT_DIR / "_m9_rclone_worker.py"
LOG_DIR = Path.home() / "colab-runs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

REMOTE_DIR = "gdrive:gadget_v2_exact_mps/N55_ER_n7_m10_t145"

CLOUD_WORKER_SRC = f'''#!/usr/bin/env python3
import os, subprocess, tarfile, threading, time, urllib.request

JULIA_VER = "1.12.7"
JULIA_URL = f"https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-{{JULIA_VER}}-linux-x86_64.tar.gz"
JULIA_BIN = f"/content/julia-{{JULIA_VER}}/bin/julia"
JULIA_PROJ = "/content/mps_env"
WORK_DIR = "/content/m9_n55"
OUT_DIR = "/content/outputs"
REMOTE = "{REMOTE_DIR}"

os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "run_finish.log")

def log(msg):
    line = f"[{{time.strftime('%Y-%m-%d %H:%M:%S')}}] {{msg}}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\\n")

def rclone_sync():
    subprocess.run(["rclone", "copy", OUT_DIR, REMOTE], check=False)

stop_sync = threading.Event()
def sync_loop():
    while not stop_sync.wait(180):
        rclone_sync()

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
    log(f"=== M9 N=55 FINISH WORKER (CPUs={{os.cpu_count()}}) -> {{REMOTE}} ===")
    os.makedirs(WORK_DIR, exist_ok=True)
    with tarfile.open("/content/m9_n55_fin_bundle.tar.gz", "r:gz") as tf:
        tf.extractall(WORK_DIR, filter="data")

    t_sync = threading.Thread(target=sync_loop, daemon=True)
    t_sync.start()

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
    env["M9_OUT_DIR"] = OUT_DIR
    env["M9_SAVED_9CH"] = os.path.join(WORK_DIR, "gadget_role_9ch_best_pulse_MHz.csv")
    env["M9_MAX_ITERS_P6"] = "12"
    env["OPENBLAS_NUM_THREADS"] = "1"

    n_threads = max(1, os.cpu_count() or 8)
    run(f"{{JULIA_BIN}} --threads={{n_threads}} --project={{JULIA_PROJ}} {{WORK_DIR}}/m9_colab_N55_finish.jl", env=env)
    log("=== FINAL RCLONE SYNC TO GOOGLE DRIVE ===")
    rclone_sync()
    log("=== ALL DONE & SYNCED ===")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL ERROR: {{e}}")
        rclone_sync()
        raise
    finally:
        stop_sync.set()
        rclone_sync()
        open("/content/READY_TO_UNASSIGN.flag", "w").write("done\\n")
'''


def run_cmd(cmd: list[str], stdin_text: str | None = None, timeout: int = 180) -> tuple[int, str]:
    p = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main():
    assert RCLONE_CONF.exists(), f"Missing {RCLONE_CONF}"
    assert SAVED_9CH.exists(), f"Missing {SAVED_9CH}"

    with tarfile.open(BUNDLE_PATH, "w:gz") as tf:
        tf.add(MPS_DIR / "mps_core_v2.jl", arcname="mps_core_v2.jl")
        tf.add(MPS_DIR / "mps_hip_runtime.jl", arcname="mps_hip_runtime.jl")
        tf.add(SCRIPT_DIR / "m9_colab_N55_finish.jl", arcname="m9_colab_N55_finish.jl")
        tf.add(CAND_DIR / "kernel_emb.coords.csv", arcname="cand/kernel_emb.coords.csv")
        tf.add(CAND_DIR / "atom_roles.json", arcname="cand/atom_roles.json")
        tf.add(SAVED_9CH, arcname="gadget_role_9ch_best_pulse_MHz.csv")
    print(f"[1/4] Bundle built: {BUNDLE_PATH.stat().st_size/1024:.1f} KB", flush=True)
    CLOUD_WORKER_LOCAL.write_text(CLOUD_WORKER_SRC, encoding="utf-8")

    # 1. Create High-RAM CPU session
    rc, out = run_cmd(["colab", "new", "--high-mem", "-s", SESS])
    if rc != 0:
        raise RuntimeError(f"colab new failed: {out}")
    print(f"[2/4] Created High-RAM CPU session '{SESS}'. Setting up rclone...", flush=True)

    # 2. Upload rclone.conf + bundle + worker
    for src, dst in [
        (RCLONE_CONF, "/content/.rclone.conf"),
        (BUNDLE_PATH, "/content/m9_n55_fin_bundle.tar.gz"),
        (CLOUD_WORKER_LOCAL, "/content/m9_rclone_worker.py"),
    ]:
        rc, out = run_cmd(["colab", "upload", "-s", SESS, str(src), dst])
        if rc != 0:
            raise RuntimeError(f"upload {src.name} failed: {out}")

    setup_py = f"""
import os, shutil, subprocess
os.makedirs('/root/.config/rclone', exist_ok=True)
shutil.move('/content/.rclone.conf', '/root/.config/rclone/rclone.conf')
os.chmod('/root/.config/rclone/rclone.conf', 0o600)
if shutil.which('rclone') is None:
    subprocess.check_call('curl -fsSL https://rclone.org/install.sh | bash', shell=True)
ver = subprocess.check_output(['rclone', 'version'], text=True).splitlines()[0]
ls_out = subprocess.check_output(['rclone', 'ls', '{REMOTE_DIR}'], text=True).strip()
print('RCLONE_VM_OK:', ver, '| CPUs:', os.cpu_count())
print('REMOTE_FILES:', len(ls_out.splitlines()))
"""
    rc, out = run_cmd(["colab", "exec", "-s", SESS, "--timeout", "120"], stdin_text=setup_py)
    print(out.strip(), flush=True)
    if rc != 0 or "RCLONE_VM_OK:" not in out:
        raise RuntimeError(f"rclone setup failed: {out}")

    # 3. Launch detached cloud worker + auto-unassign watcher
    launch_py = """
import subprocess, threading, time, os
lf = open('/content/m9_fin_boot.log', 'w')
p = subprocess.Popen(['python3', '-u', '/content/m9_rclone_worker.py'], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True)
def _watch():
    while not os.path.exists('/content/READY_TO_UNASSIGN.flag'):
        time.sleep(30)
    time.sleep(10)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as e:
        print('unassign err:', e)
threading.Thread(target=_watch, daemon=True).start()
print('DETACHED_PID:', p.pid, '| AUTO_UNASSIGN_ACTIVE')
"""
    rc, out = run_cmd(["colab", "exec", "-s", SESS, "--timeout", "30"], stdin_text=launch_py)
    print("[3/4]", out.strip(), flush=True)
    if rc != 0 or "DETACHED_PID:" not in out:
        raise RuntimeError(f"launch failed: {out}")

    with open(LOG_DIR / f"{SESS}.log", "a", encoding="utf-8") as lf:
        lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Launched N=55 finish worker -> {REMOTE_DIR}\n")

    BUNDLE_PATH.unlink(missing_ok=True)
    CLOUD_WORKER_LOCAL.unlink(missing_ok=True)
    print("[4/4] Launch complete! Syncs to Google Drive every 3 min and auto-stops when done.", flush=True)


if __name__ == "__main__":
    main()
