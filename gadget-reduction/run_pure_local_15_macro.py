#!/usr/bin/env python3
"""
run_pure_local_15_macro.py

Compute and verify Pure-Local (no-struction, no tiny_solver) kernelization and
UnitDiskMapping Weighted King's-grid embeddings across all 15 macro benchmark graphs,
reusing already-computed embeddings under D:/Desktop/DATA/gadget-runs/planB_runs/
when present and batch-embedding the remaining non-empty kernels.

Outputs:
  - D:/Desktop/code/super-duper-goggles/gadget-reduction/pure_local_15_summary.json
  - D:/Desktop/code/super-duper-goggles/gadget-reduction/pure_local_15_summary.csv
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from planA_local_reducer import lift as pl_lift, reduce_mwis as pl_reduce_mwis
from route2_reduce_then_gadget import (
    read_metis,
    solve_mwis_milp,
    verify_independent_set,
    write_metis,
)

ROUTE2_SUMMARY_PATH = HERE / "route2_summary.json"
PLANB_SUMMARY_PATH = HERE / "planB_summary.json"
ROUTE2_RUNS_ROOT = Path(r"D:\Desktop\DATA\gadget-runs\route2_runs")
PLANB_RUNS_ROOT = Path(r"D:\Desktop\DATA\gadget-runs\planB_runs")
HELPER_JL = HERE / "route2_udm_helper.jl"

JULIA_EXE = r"C:\Users\Administrator\.julia\juliaup\julia-1.12.7+0.x64.w64.mingw32\bin\julia.exe"
UDM_REPO = r"D:\desktop\code\UnitDiskMapping"
UDM_DEPOT = r"D:\Desktop\code\ARIS-lab\mwis-reduction\exp\abstract_liu_embedding_20261120\depot;C:\Users\Administrator\.julia"


def julia_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        JULIA_LOAD_PATH="@;@stdlib",
        JULIA_DEPOT_PATH=UDM_DEPOT,
        JULIA_PKG_PRECOMPILE_AUTO="0",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


def run_julia_batch(jobs_tsv: Path, summary_json: Path, timeout: float = 600.0) -> dict[str, Any]:
    cmd = [
        JULIA_EXE,
        "--startup-file=no",
        "--compiled-modules=existing",
        "--pkgimages=existing",
        "--threads=1",
        f"--project={UDM_REPO}",
        str(HELPER_JL),
        "--batch-embed",
        str(jobs_tsv),
        str(summary_json),
    ]
    proc = subprocess.run(
        cmd,
        env=julia_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Batch embed failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    for ln in proc.stdout.splitlines():
        if ln.startswith("[embed]"):
            print(" ", ln)
    return json.loads(summary_json.read_text(encoding="utf-8"))


def main() -> None:
    r2_data = json.loads(ROUTE2_SUMMARY_PATH.read_text(encoding="utf-8"))
    planb_data = json.loads(PLANB_SUMMARY_PATH.read_text(encoding="utf-8"))
    existing_abl = planb_data.get("struction_vs_pure_local_ablation", {})

    rows: list[dict[str, Any]] = []
    embed_jobs: list[str] = []

    print("=== Pure-Local Exact Reduction & Embedding Across All 15 Macro Benchmarks ===")
    for r in r2_data["results"]:
        inst = r["instance"]
        orig_metis = ROUTE2_RUNS_ROOT / inst / "orig.metis"
        n0, m0, w0, adj0 = read_metis(orig_metis)
        edges0 = [(u, v) for u in range(n0) for v in adj0[u] if v > u]

        t0 = time.perf_counter()
        pl_res = pl_reduce_mwis(n0, edges0, w0)
        t_reduce = round(time.perf_counter() - t0, 4)

        if pl_res.kernel_n > 0:
            k_adj = [set() for _ in range(pl_res.kernel_n)]
            for u, v in pl_res.kernel_edges:
                k_adj[u].add(v)
                k_adj[v].add(u)
            sol_k = solve_mwis_milp(pl_res.kernel_n, k_adj, pl_res.kernel_weights, time_limit=15.0)
            lifted_bits = pl_lift(pl_res, sol_k["bits"])
            max_w_pl = int(max(pl_res.kernel_weights))
            min_w_pl = int(min(pl_res.kernel_weights))
            det_res_pl = round(1.0 / (2.0 * max_w_pl), 6)
        else:
            lifted_bits = pl_lift(pl_res, [])
            max_w_pl = 0
            min_w_pl = 0
            det_res_pl = 1.0

        indep_ok, conf, lw = verify_independent_set(n0, adj0, w0, lifted_bits)
        exact_ok = bool(indep_ok and conf == 0 and lw == int(r["exact_orig_opt"]))
        assert exact_ok, f"Pure-local verification failed on {inst}: indep={indep_ok}, lw={lw} != {r['exact_orig_opt']}"

        inst_pl_dir = PLANB_RUNS_ROOT / inst / "pure_local"
        inst_pl_dir.mkdir(parents=True, exist_ok=True)
        g_emb_json = inst_pl_dir / "g_emb_pl.json"

        xi_pl = round(100.0 * (1.0 - pl_res.kernel_n / n0), 2)
        rec: dict[str, Any] = {
            "instance": inst,
            "family": r["family"],
            "n_orig": n0,
            "m_orig": m0,
            "exact_orig_opt": int(r["exact_orig_opt"]),
            "n_emb_direct": int(r["n_emb_direct"]),
            "m_emb_direct": int(r["m_emb_direct"]),
            "grid_direct": r["grid_direct"],
            "n_k_route1": int(r["n_k_route1"]),
            "xi_route1_pct": float(r["xi_route1_pct"]),
            "n_k_pl": int(pl_res.kernel_n),
            "m_k_pl": int(pl_res.kernel_m),
            "xi_pl_pct": xi_pl,
            "offset_pl": int(pl_res.offset),
            "n_emb_pl": 0,
            "m_emb_pl": 0,
            "grid_pl": "0x0",
            "atom_saving_pl_pct": 100.0,
            "max_w_pl": max_w_pl,
            "min_w_pl": min_w_pl,
            "detuning_res_pl": det_res_pl,
            "t_reduce_pl_sec": t_reduce,
            "exact_match_pl": exact_ok,
        }

        if pl_res.kernel_n == 0:
            pass
        elif g_emb_json.exists() and (inst_pl_dir / "g_emb_pl.coords.tsv").exists():
            meta = json.loads(g_emb_json.read_text(encoding="utf-8"))
            rec["n_emb_pl"] = int(meta["n_emb"])
            rec["m_emb_pl"] = int(meta["m_emb"])
            rec["grid_pl"] = f"{meta['grid_rows']}x{meta['grid_cols']}"
            rec["atom_saving_pl_pct"] = round(100.0 * (1.0 - rec["n_emb_pl"] / rec["n_emb_direct"]), 2)
        else:
            k_adj = [set() for _ in range(pl_res.kernel_n)]
            for u, v in pl_res.kernel_edges:
                k_adj[u].add(v)
                k_adj[v].add(u)
            k_metis = inst_pl_dir / "k_pl.metis"
            write_metis(k_metis, pl_res.kernel_n, k_adj, pl_res.kernel_weights)
            emb_prefix = inst_pl_dir / "g_emb_pl"
            embed_jobs.append(f"{inst}__pl\t{k_metis}\t{emb_prefix}\t22")

        rows.append(rec)

    if embed_jobs:
        jobs_tsv = PLANB_RUNS_ROOT / "pl_all15_embed_jobs.tsv"
        sum_json = PLANB_RUNS_ROOT / "pl_all15_embed_summary.json"
        jobs_tsv.write_text("\n".join(embed_jobs) + "\n", encoding="utf-8")
        print(f"Batch-embedding {len(embed_jobs)} remaining Pure-Local kernels...")
        emb_res = run_julia_batch(jobs_tsv, sum_json, timeout=600.0)
        for rec in rows:
            key = f"{rec['instance']}__pl"
            if key in emb_res:
                info = emb_res[key]
                assert info.get("udg_verified", True), f"UDG verify failed on {rec['instance']}"
                rec["n_emb_pl"] = int(info["n_emb"])
                rec["m_emb_pl"] = int(info["m_emb"])
                rec["grid_pl"] = f"{info['grid_rows']}x{info['grid_cols']}"
                rec["atom_saving_pl_pct"] = round(100.0 * (1.0 - rec["n_emb_pl"] / rec["n_emb_direct"]), 2)

    # Cross-check against planB_summary overlap instances
    for inst, ab in existing_abl.items():
        match_rows = [r for r in rows if r["instance"] == inst]
        assert len(match_rows) == 1
        r = match_rows[0]
        exp_n = int(ab["route2_pure_local"]["n_emb"])
        assert r["n_emb_pl"] == exp_n, f"Mismatch on {inst}: {r['n_emb_pl']} != {exp_n}"

    out_json = HERE / "pure_local_15_summary.json"
    out_csv = HERE / "pure_local_15_summary.csv"
    out_json.write_text(json.dumps({"results": rows}, indent=2) + "\n", encoding="utf-8")

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print("\nSummary (Pure-Local across 15 macro graphs):")
    for r in rows:
        print(
            f"  {r['instance']:20s} | n_orig={r['n_orig']:2d}->n_k={r['n_k_pl']:2d} ({r['xi_pl_pct']:5.1f}%) | "
            f"Direct={r['n_emb_direct']:4d} -> PL={r['n_emb_pl']:4d} ({r['atom_saving_pl_pct']:5.1f}%) | grid={r['grid_pl']}"
        )
    print(f"\nWrote {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
