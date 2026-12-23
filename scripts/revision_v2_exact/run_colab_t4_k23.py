#!/usr/bin/env python3
"""
Attach/launch Colab T4 session `v2-m3-k23` (reuses already-precompiled Julia+CUDA if active),
runs m3_baselines_30seed.jl (V2_M3_TOPO=k23), downloads JSON, and stops session in finally{}.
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
WORKER_PY = SCRIPT_DIR / "colab_v2_worker.py"
SESS = "v2-m3-k23"
TAG = "m3_k23"
LOG_PATH = Path.home() / "colab-runs" / f"{SESS}.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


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
    created = False
    try:
        _, sess_out = run_cmd(["colab", "sessions"], timeout=30)
        if f"[{SESS}]" in sess_out:
            log("Reusing existing T4 session (killing any old worker, uploading fixed bundle)...")
            created = True
            run_cmd(["colab", "exec", "--timeout", "20", "-s", SESS],
                    stdin_text='import subprocess; subprocess.run(["pkill", "-f", "colab_v2_worker.py"])', timeout=40)
        else:
            log("Creating fresh T4 session...")
            rc, out = run_cmd(["colab", "new", "--gpu", "T4", "-s", SESS], timeout=120)
            if rc != 0:
                raise RuntimeError(f"colab new failed: {out.strip()}")
            created = True

        rc, out = run_cmd(["colab", "upload", "-s", SESS, str(BUNDLE_PATH), "/content/v2_exact_bundle.tar.gz"], timeout=120)
        if rc != 0:
            raise RuntimeError(f"upload bundle failed: {out.strip()}")
        rc, out = run_cmd(["colab", "upload", "-s", SESS, str(WORKER_PY), "/content/colab_v2_worker.py"], timeout=120)
        if rc != 0:
            raise RuntimeError(f"upload worker failed: {out.strip()}")

        launch = f"""
import os, subprocess
env = os.environ.copy()
env["WORKER_TAG"] = "{TAG}"
env["WORKER_SCRIPT"] = "m3_baselines_30seed.jl"
env["V2_M3_TOPO"] = "k23"
lf = open("/content/worker.log", "w")
p = subprocess.Popen(["python3", "-u", "/content/colab_v2_worker.py"], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
print("DETACHED_PID:", p.pid)
"""
        rc, out = run_cmd(["colab", "exec", "--timeout", "30", "-s", SESS], stdin_text=launch, timeout=60)
        if rc != 0 or "DETACHED_PID:" not in out:
            raise RuntimeError(f"launch failed: {out.strip()}")
        log(f"Detached T4 worker started ({out.strip().splitlines()[-1]}).")

        poll_py = f"""
import os, subprocess
lines = open("/content/worker.log", errors="replace").readlines() if os.path.exists("/content/worker.log") else []
print("NLINES:", len(lines))
for ln in lines[-2:]: print("TAIL:", ln.rstrip())
ps = subprocess.run(["pgrep", "-f", "colab_v2_worker.py"], capture_output=True, text=True)
print("ALIVE:", ps.returncode == 0, "HAS_TAR:", os.path.exists("/content/OUT_{TAG}.tar.gz"))
"""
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
                log(f"T4 k23 DONE in {(time.time()-t0)/60:.1f} min! Downloading OUT_{TAG}.tar.gz ...")
                break
            if "ALIVE: False" in out and "HAS_TAR: True" not in out:
                _, err_tail = run_cmd(
                    ["colab", "exec", "--timeout", "20", "-s", SESS],
                    stdin_text='print("".join(open("/content/worker.log", errors="replace").readlines()[-25:]))',
                    timeout=40,
                )
                raise RuntimeError(f"T4 worker exited without tar! Tail:\n{err_tail}")

        local_tar = RESULTS_DIR / f"_OUT_{TAG}.tar.gz"
        rc, out = run_cmd(["colab", "download", "-s", SESS, f"/content/OUT_{TAG}.tar.gz", str(local_tar)], timeout=120)
        if rc != 0:
            raise RuntimeError(f"download failed: {out.strip()}")
        safe_extract_expected_jsons(
            local_tar,
            RESULTS_DIR,
            {"m3_strong_baselines_and_30seed_k23.json": ["k23"]},
        )
        local_tar.unlink(missing_ok=True)
        log("Validated & atomically extracted m3_strong_baselines_and_30seed_k23.json cleanly!")
    finally:
        if created:
            log("Stopping T4 session...")
            run_cmd(["colab", "stop", "-s", SESS], timeout=60)
            log("T4 session stopped.")


if __name__ == "__main__":
    main()
