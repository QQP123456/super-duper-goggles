#!/usr/bin/env python3
"""
Parallel 4x Colab T4 Orchestrator for independent v2_exact stages:
  - v2-m3-k23   : m3_baselines_30seed.jl (V2_M3_TOPO=k23)
  - v2-m3-c5    : m3_baselines_30seed.jl (V2_M3_TOPO=c5)
  - v2-m4-topo3 : m4_out_of_sample_topos.jl
  - v2-m5-crab  : m5_adaptive_crab.jl

Follows colab-monitor conventions (logs to ~/colab-runs/<session>.log),
automatically downloads output JSONs to results/revision_v2_exact/,
and always stops every T4 VM in finally{}.
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import tarfile
import time
from pathlib import Path

from colab_archive_utils import safe_extract_expected_jsons

REPO_ROOT = Path(r"D:\Desktop\code\super-duper-goggles")
RESULTS_DIR = REPO_ROOT / "results" / "revision_v2_exact"
SCRIPT_DIR = REPO_ROOT / "scripts" / "revision_v2_exact"
BUNDLE_PATH = SCRIPT_DIR / "_v2_exact_bundle.tar.gz"
WORKER_PY = SCRIPT_DIR / "colab_v2_worker.py"
LOG_DIR = Path.home() / "colab-runs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOPO_DIRS = {
    "planA_v2_cyclic": Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"),
    "planA_v3_c5": Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"),
    "topo3_large_turn": Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_safe\topo3_large_turn"),
}

JOBS = [
    {
        "session": "v2-m3-k23",
        "tag": "m3_k23",
        "script": "m3_baselines_30seed.jl",
        "extra_env": {"V2_M3_TOPO": "k23"},
        "expected_json": "m3_strong_baselines_and_30seed_k23.json",
        "required_keys": ["k23"],
    },
    {
        "session": "v2-m3-c5",
        "tag": "m3_c5",
        "script": "m3_baselines_30seed.jl",
        "extra_env": {"V2_M3_TOPO": "c5"},
        "expected_json": "m3_strong_baselines_and_30seed_c5.json",
        "required_keys": ["c5"],
    },
    {
        "session": "v2-m4-topo3",
        "tag": "m4_topo3",
        "script": "m4_out_of_sample_topos.jl",
        "extra_env": {},
        "expected_json": "m4_out_of_sample_topo3_3p45M.json",
        "required_keys": ["n_emb", "D", "rows"],
    },
    {
        "session": "v2-m5-crab",
        "tag": "m5_crab",
        "script": "m5_adaptive_crab.jl",
        "extra_env": {},
        "expected_json": "m5_adaptive_crab_closedloop.json",
        "required_keys": ["part_A_crab_lbfgsb_36p", "part_B_adaptive_cvar_cmaes"],
    },
]


def build_bundle() -> None:
    with tarfile.open(BUNDLE_PATH, "w:gz") as tf:
        # CUDA backend
        for fn in ("planA_v2_mcwf_cuda.jl", "planA_v2_grape_cuda.jl"):
            tf.add(REPO_ROOT / "gadget-reduction" / "cuda_gpu" / fn, arcname=f"gadget-reduction/cuda_gpu/{fn}")
        # v2_exact scripts
        for fn in ("common_v2_exact.jl", "m3_baselines_30seed.jl", "m4_out_of_sample_topos.jl", "m5_adaptive_crab.jl"):
            tf.add(SCRIPT_DIR / fn, arcname=f"scripts/revision_v2_exact/{fn}")
        # Tiny topology inputs (only needed metadata/graph files!)
        for name, tdir in TOPO_DIRS.items():
            for fn in ("kernel_emb.coords.tsv", "kernel_emb.metis", "kernel_emb.json", "atom_roles.json"):
                fp = tdir / fn
                if fp.exists():
                    tf.add(fp, arcname=f"topos/{name}/{fn}")
    print(f"[BUNDLE] Built {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size/1024:.1f} KB)", flush=True)


def run_cmd(cmd: list[str], stdin_text: str | None = None, timeout: int = 120) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace"
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return -1, "[TIMEOUT]"


def run_one_job(job: dict) -> tuple[str, bool, str]:
    sess = job["session"]
    tag = job["tag"]
    script = job["script"]
    expected = RESULTS_DIR / job["expected_json"]
    if expected.exists():
        return sess, True, f"SKIP (already exists: {expected.name})"

    log_path = LOG_DIR / f"{sess}.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] [{sess}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    created = False
    try:
        log(f"Creating T4 session for {script} ...")
        rc, out = run_cmd(["colab", "new", "--gpu", "T4", "-s", sess], timeout=120)
        if rc != 0:
            raise RuntimeError(f"colab new failed: {out.strip()}")
        created = True
        log("Session created. Uploading bundle and worker...")

        rc, out = run_cmd(["colab", "upload", "-s", sess, str(BUNDLE_PATH), "/content/v2_exact_bundle.tar.gz"], timeout=120)
        if rc != 0:
            raise RuntimeError(f"upload bundle failed: {out.strip()}")

        rc, out = run_cmd(["colab", "upload", "-s", sess, str(WORKER_PY), "/content/colab_v2_worker.py"], timeout=120)
        if rc != 0:
            raise RuntimeError(f"upload worker failed: {out.strip()}")

        env_lines = "\n".join(f'env["{k}"] = "{v}"' for k, v in job["extra_env"].items())
        launch_py = f"""
import os, subprocess
env = os.environ.copy()
env["WORKER_TAG"] = "{tag}"
env["WORKER_SCRIPT"] = "{script}"
{env_lines}
lf = open("/content/worker.log", "w")
p = subprocess.Popen(["python3", "-u", "/content/colab_v2_worker.py"], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
print("DETACHED_PID:", p.pid)
"""
        rc, out = run_cmd(["colab", "exec", "--timeout", "30", "-s", sess], stdin_text=launch_py, timeout=60)
        if rc != 0 or "DETACHED_PID:" not in out:
            raise RuntimeError(f"launch failed: {out.strip()}")
        log(f"Detached worker started ({out.strip().splitlines()[-1]}).")

        poll_py = f"""
import os, subprocess
lines = open("/content/worker.log", "r", errors="replace").readlines() if os.path.exists("/content/worker.log") else []
print("NLINES:", len(lines))
for ln in lines[-3:]:
    print("TAIL:", ln.rstrip())
ps = subprocess.run(["pgrep", "-f", "colab_v2_worker.py"], capture_output=True, text=True)
print("ALIVE:", ps.returncode == 0, "HAS_TAR:", os.path.exists("/content/OUT_{tag}.tar.gz"))
"""
        t_start = time.time()
        while True:
            time.sleep(60)
            rc, out = run_cmd(["colab", "exec", "--timeout", "25", "-s", sess], stdin_text=poll_py, timeout=50)
            if rc != 0:
                log(f"Poll warning (rc={rc}): {out.strip()[:120]}")
                continue
            tails = [ln for ln in out.splitlines() if ln.startswith("TAIL:") or ln.startswith("ALIVE:") or ln.startswith("NLINES:")]
            log(" | ".join(tails[-2:]) if tails else out.strip()[:140])
            if "HAS_TAR: True" in out:
                log(f"Completed in {(time.time()-t_start)/60:.1f} min! Downloading OUT_{tag}.tar.gz ...")
                break
            if "ALIVE: False" in out and "HAS_TAR: True" not in out:
                # Fetch last 25 lines of worker.log for debugging
                _, err_tail = run_cmd(
                    ["colab", "exec", "--timeout", "20", "-s", sess],
                    stdin_text='print("".join(open("/content/worker.log", errors="replace").readlines()[-25:]))',
                    timeout=40,
                )
                raise RuntimeError(f"Worker exited without tar! Tail:\n{err_tail}")

        local_tar = RESULTS_DIR / f"_OUT_{tag}.tar.gz"
        rc, out = run_cmd(["colab", "download", "-s", sess, f"/content/OUT_{tag}.tar.gz", str(local_tar)], timeout=120)
        if rc != 0:
            raise RuntimeError(f"download failed: {out.strip()}")
        safe_extract_expected_jsons(
            local_tar,
            RESULTS_DIR,
            {job["expected_json"]: job["required_keys"]},
        )
        local_tar.unlink(missing_ok=True)
        log(f"Validated & atomically extracted {expected.name} to {RESULTS_DIR}")
        return sess, True, f"DONE ({(time.time()-t_start)/60:.1f} min)"
    except Exception as exc:
        log(f"ERROR: {exc}")
        return sess, False, str(exc)
    finally:
        if created:
            log("Stopping T4 session...")
            run_cmd(["colab", "stop", "-s", sess], timeout=60)
            log("Session stopped.")


def main() -> None:
    build_bundle()
    t0 = time.time()
    print(f"=== Launching {len(JOBS)} parallel Colab T4 workers ===", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(JOBS)) as ex:
        futs = []
        for idx, j in enumerate(JOBS):
            if idx > 0:
                time.sleep(4)  # stagger colab new slightly to avoid auth/token race
            futs.append(ex.submit(run_one_job, j))
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    print(f"\n=== ALL 4 COLAB T4 WORKERS FINISHED in {(time.time()-t0)/60:.1f} min ===", flush=True)
    for sess, ok, msg in results:
        print(f"  {sess:<14} : {'OK' if ok else 'FAIL'} | {msg}", flush=True)
    if any(not ok for _, ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
