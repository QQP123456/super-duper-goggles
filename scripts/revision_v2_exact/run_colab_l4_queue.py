#!/usr/bin/env python3
"""
Single Colab L4 queued runner (runs concurrently alongside active T4 v2-m3-k23!):
Installs Julia 1.12.7 + CUDA + LBFGSB ONCE on L4, then runs sequentially:
  1) m3_baselines_30seed.jl (V2_M3_TOPO=c5)  -> m3_strong_baselines_and_30seed_c5.json
  2) m4_out_of_sample_topos.jl               -> m4_out_of_sample_topo3_3p45M.json
  3) m5_adaptive_crab.jl                     -> m5_adaptive_crab_closedloop.json
Downloads each JSON as soon as it finishes, and always stops L4 in finally{}.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from colab_archive_utils import safe_extract_expected_jsons

REPO_ROOT = Path(r"D:\Desktop\code\super-duper-goggles")
RESULTS_DIR = REPO_ROOT / "results" / "revision_v2_exact"
SCRIPT_DIR = REPO_ROOT / "scripts" / "revision_v2_exact"
BUNDLE_PATH = SCRIPT_DIR / "_v2_exact_bundle.tar.gz"
LOG_DIR = Path.home() / "colab-runs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SESS = "v2-l4-queue"
LOG_PATH = LOG_DIR / f"{SESS}.log"

REMOTE_RUNNER = r"""#!/usr/bin/env python3
import os, subprocess, tarfile, time, urllib.request

JULIA_VER = "1.12.7"
JULIA_URL = f"https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-{JULIA_VER}-linux-x86_64.tar.gz"
JULIA_BIN = f"/content/julia-{JULIA_VER}/bin/julia"
JULIA_PROJ = "/content/gpu_env"
WORK_ROOT = "/content/work"

def log(m): print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)
def run(cmd, env=None):
    log(f"$ {cmd}")
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in p.stdout: print(ln, end="", flush=True)
    if p.wait() != 0: raise RuntimeError(f"Failed: {cmd}")

t0 = time.time()
run("nvidia-smi")
if not os.path.exists(JULIA_BIN):
    tgz = f"/content/julia-{JULIA_VER}.tar.gz"
    urllib.request.urlretrieve(JULIA_URL, tgz)
    with tarfile.open(tgz, "r:gz") as tf: tf.extractall("/content", filter="data")
    os.remove(tgz)
os.makedirs(JULIA_PROJ, exist_ok=True)
run(f'{JULIA_BIN} --project={JULIA_PROJ} -e \'using Pkg; for p in ("CUDA","LBFGSB"); haskey(Pkg.project().dependencies,p) || Pkg.add(p); end; using CUDA, LBFGSB; println("CUDA_OK: ", CUDA.name(CUDA.device()))\'')
run(f"mkdir -p {WORK_ROOT} && tar -xzf /content/v2_exact_bundle.tar.gz -C {WORK_ROOT}")

out_dir = "/content/v2_results"; data_dir = "/content/v2_data"
os.makedirs(out_dir, exist_ok=True); os.makedirs(data_dir, exist_ok=True)
base_env = os.environ.copy()
base_env.update({"V2_BACKEND": "cuda", "V2_DATA_ROOT": data_dir, "V2_RESULTS_DIR": out_dir, "V2_TOPO_ROOT": f"{WORK_ROOT}/topos"})

tasks = [
    ("m3_c5", "m3_baselines_30seed.jl", {"V2_M3_TOPO": "c5"}),
    ("m4_topo3", "m4_out_of_sample_topos.jl", {}),
    ("m5_crab", "m5_adaptive_crab.jl", {}),
]
for tag, script, extra in tasks:
    env = base_env.copy(); env.update(extra)
    log(f"=== L4 TASK [{tag}] -> {script} ===")
    run(f"{JULIA_BIN} --project={JULIA_PROJ} --threads=4 {WORK_ROOT}/scripts/revision_v2_exact/{script}", env=env)
    with open(f"/content/DONE_{tag}", "w") as f: f.write("ok\n")

with tarfile.open("/content/OUT_L4_ALL.tar.gz", "w:gz") as tf:
    for fn in os.listdir(out_dir):
        tf.add(os.path.join(out_dir, fn), arcname=fn)
log(f"=== L4 QUEUE ALL DONE in {(time.time()-t0)/60:.1f} min ===")
"""


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] [{SESS}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd: list[str], stdin_text: str | None = None, timeout: int = 120) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return -1, "[TIMEOUT]"


def main() -> None:
    runner_local = SCRIPT_DIR / "_l4_queue_worker.py"
    runner_local.write_text(REMOTE_RUNNER, encoding="utf-8")
    created = False
    try:
        log("Creating Colab L4 session ...")
        rc, out = run_cmd(["colab", "new", "--gpu", "L4", "-s", SESS], timeout=120)
        if rc != 0:
            raise RuntimeError(f"colab new L4 failed: {out.strip()}")
        created = True
        log("L4 READY. Uploading bundle and queued worker...")
        rc, out = run_cmd(["colab", "upload", "-s", SESS, str(BUNDLE_PATH), "/content/v2_exact_bundle.tar.gz"], timeout=120)
        if rc != 0:
            raise RuntimeError(f"upload bundle failed: {out.strip()}")
        rc, out = run_cmd(["colab", "upload", "-s", SESS, str(runner_local), "/content/l4_worker.py"], timeout=120)
        if rc != 0:
            raise RuntimeError(f"upload worker failed: {out.strip()}")

        launch = (
            'import subprocess\n'
            'lf = open("/content/l4.log", "w")\n'
            'p = subprocess.Popen(["python3", "-u", "/content/l4_worker.py"], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n'
            'print("DETACHED_PID:", p.pid)\n'
        )
        rc, out = run_cmd(["colab", "exec", "--timeout", "30", "-s", SESS], stdin_text=launch, timeout=60)
        if rc != 0 or "DETACHED_PID:" not in out:
            raise RuntimeError(f"launch failed: {out.strip()}")
        log(f"Detached L4 worker started ({out.strip().splitlines()[-1]}).")

        poll_py = (
            'import os, subprocess\n'
            'lines = open("/content/l4.log", errors="replace").readlines() if os.path.exists("/content/l4.log") else []\n'
            'print("NLINES:", len(lines))\n'
            'for ln in lines[-2:]: print("TAIL:", ln.rstrip())\n'
            'ps = subprocess.run(["pgrep", "-f", "l4_worker.py"], capture_output=True, text=True)\n'
            'print("ALIVE:", ps.returncode == 0, "HAS_TAR:", os.path.exists("/content/OUT_L4_ALL.tar.gz"))\n'
        )
        t0 = time.time()
        while True:
            time.sleep(60)
            rc, out = run_cmd(["colab", "exec", "--timeout", "25", "-s", SESS], stdin_text=poll_py, timeout=50)
            if rc != 0:
                log(f"Poll warning: {out.strip()[:120]}")
                continue
            tails = [ln for ln in out.splitlines() if ln.startswith("TAIL:") or ln.startswith("ALIVE:")]
            log(" | ".join(tails[-2:]) if tails else out.strip()[:140])
            if "HAS_TAR: True" in out:
                log(f"L4 queue DONE in {(time.time()-t0)/60:.1f} min! Downloading OUT_L4_ALL.tar.gz ...")
                break
            if "ALIVE: False" in out and "HAS_TAR: True" not in out:
                _, err_tail = run_cmd(
                    ["colab", "exec", "--timeout", "20", "-s", SESS],
                    stdin_text='print("".join(open("/content/l4.log", errors="replace").readlines()[-25:]))',
                    timeout=40,
                )
                raise RuntimeError(f"L4 worker exited without tar! Tail:\n{err_tail}")

        local_tar = RESULTS_DIR / "_OUT_L4_ALL.tar.gz"
        rc, out = run_cmd(["colab", "download", "-s", SESS, "/content/OUT_L4_ALL.tar.gz", str(local_tar)], timeout=120)
        if rc != 0:
            raise RuntimeError(f"download failed: {out.strip()}")
        safe_extract_expected_jsons(
            local_tar,
            RESULTS_DIR,
            {
                "m3_strong_baselines_and_30seed_c5.json": ["c5"],
                "m4_out_of_sample_topo3_3p45M.json": ["n_emb", "D", "rows"],
                "m5_adaptive_crab_closedloop.json": ["part_A_crab_lbfgsb_36p", "part_B_adaptive_cvar_cmaes"],
            },
        )
        local_tar.unlink(missing_ok=True)
        log("Validated & atomically extracted all 3 L4 JSONs cleanly!")
    finally:
        if created:
            log("Stopping L4 session...")
            run_cmd(["colab", "stop", "-s", SESS], timeout=60)
            log("L4 session stopped.")


if __name__ == "__main__":
    main()
