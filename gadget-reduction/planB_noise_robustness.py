#!/usr/bin/env python3
"""
planB_noise_robustness.py

Plan B: Macro-Scale Hardware Noise Survival & Monte Carlo Defect-Injection
Decoding Robustness for Route 0 (Direct Weighted Gadget), Route 2 (Unrestricted
Reduce-First w/ struction -> Weighted Gadget), and Route 2 (Pure-Local
Reduce-First w/o struction -> Weighted Gadget).

Produces:
  - D:/Desktop/code/super-duper-goggles/gadget-reduction/planB_summary.json
  - D:/Desktop/code/super-duper-goggles/gadget-reduction/planB_summary.csv
  - Large intermediate artifacts stored under D:/Desktop/DATA/gadget-runs/planB_runs/
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from planA_local_reducer import ReductionResult, lift as pl_lift, reduce_mwis as pl_reduce_mwis
from route2_reduce_then_gadget import (
    read_metis,
    solve_mwis_milp,
    verify_independent_set,
    write_metis,
)

ROUTE2_SUMMARY_PATH = HERE / "route2_summary.json"
ROUTE2_RUNS_ROOT = Path(r"D:\Desktop\DATA\gadget-runs\route2_runs")
PLANB_RUNS_ROOT = Path(r"D:\Desktop\DATA\gadget-runs\planB_runs")

REDUCE_EXE = Path(r"D:\Desktop\code\super-duper-goggles\full-pipeline\src\classical\reduce_and_lift.exe")
HELPER_JL = HERE / "route2_udm_helper.jl"
DECODE_BATCH_JL = HERE / "planB_decode_batch.jl"

JULIA_EXE = r"C:\Users\Administrator\.julia\juliaup\julia-1.12.7+0.x64.w64.mingw32\bin\julia.exe"
UDM_REPO = r"D:\desktop\code\UnitDiskMapping"
UDM_DEPOT = r"D:\Desktop\code\ARIS-lab\mwis-reduction\exp\abstract_liu_embedding_20261120\depot;C:\Users\Administrator\.julia"

EPS_GRID = [1e-4, 5e-4, 1e-3, 2e-3, 5e-3]
BBR_TAU_US = 150.0  # 87Rb 70S_{1/2} blackbody-limited lifetime at 300 K
BBR_T_US = 4.0      # Typical adiabatic Rydberg evolution duration

ABLATION_INSTANCES = [
    "core30_periph36_w",
    "core30_periph24_w",
    "er_n35_p22_w",
    "er_n45_p18_w",
    "ba_n30_m2_w",
]

P_ERR_GRID = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02]
N_TRIALS_PER_RATE = 200
BASE_SEED = 20261205


def julia_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        JULIA_LOAD_PATH="@;@stdlib",
        JULIA_DEPOT_PATH=UDM_DEPOT,
        JULIA_PKG_PRECOMPILE_AUTO="0",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


def run_julia(script: Path, args: list[str], timeout: float = 600.0) -> str:
    cmd = [
        JULIA_EXE,
        "--startup-file=no",
        "--compiled-modules=existing",
        "--pkgimages=existing",
        "--threads=1",
        f"--project={UDM_REPO}",
        str(script),
        *args,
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
        raise RuntimeError(f"Julia {script.name} failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def survival_Metrics(n_emb: int) -> dict[str, Any]:
    """Compute analytical no-defect survival S(eps) and 87Rb 70S_{1/2} BBR survival."""
    s_eps = {f"{eps:.0e}": (1.0 if n_emb == 0 else (1.0 - eps) ** n_emb) for eps in EPS_GRID}
    s_bbr = 1.0 if n_emb == 0 else math.exp(-n_emb * BBR_T_US / BBR_TAU_US)
    return {"s_eps": s_eps, "s_bbr": s_bbr}


def solve_center_pinned_emb_opt(
    emb_metis_path: Path,
    emb_json_path: Path,
    in_opt_bits: list[int],
    in_opt_weight: int,
) -> tuple[list[int], int, float]:
    """Solve exact optimal configuration on King's-grid gadget by pinning center atoms to in_opt_bits."""
    meta = json.loads(emb_json_path.read_text(encoding="utf-8"))
    en, em, ew, eadj = read_metis(emb_metis_path)
    centers = meta["center_atoms"]
    if len(centers) != len(in_opt_bits):
        raise ValueError(f"center_atoms len {len(centers)} != in_opt_bits len {len(in_opt_bits)}")

    lb = np.zeros(en, dtype=float)
    ub = np.ones(en, dtype=float)
    for c_idx, b in zip(centers, in_opt_bits):
        lb[c_idx] = float(b)
        ub[c_idx] = float(b)

    edges = [(u, v) for u in range(en) for v in eadj[u] if v > u]
    A = lil_matrix((len(edges), en), dtype=float)
    for r, (u, v) in enumerate(edges):
        A[r, u] = 1.0
        A[r, v] = 1.0

    t0 = time.perf_counter()
    res = milp(
        c=-np.asarray(ew, dtype=float),
        integrality=np.ones(en, dtype=int),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A.tocsc(), -np.inf, np.ones(len(edges), dtype=float)),
        options={"time_limit": 30.0},
    )
    dt = round(time.perf_counter() - t0, 4)
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"Center-pinned MILP failed on {emb_metis_path}: status={res.status} ({res.message})")

    bits = [int(round(v)) for v in res.x]
    indep_ok, conf, emb_w = verify_independent_set(en, eadj, ew, bits)
    expected_emb_w = int(in_opt_weight) + int(meta["mis_overhead"]) * int(meta["weight_scale"])
    if not indep_ok or conf != 0:
        raise RuntimeError(f"Embedded solution not independent on {emb_metis_path}: conf={conf}")
    if emb_w != expected_emb_w:
        raise RuntimeError(
            f"Embedded weight mismatch on {emb_metis_path}: got {emb_w}, expected {expected_emb_w}"
        )
    return bits, emb_w, dt


def lift_via_reduce_exe(orig_metis: Path, k_bits: tuple[int, ...]) -> list[int]:
    """Lift one valid kernel solution back to original graph via reduce_and_lift.exe."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td_str:
        td = Path(td_str)
        kp = td / "k"
        out_sol = td / "lifted.sol"
        ksol_path = td / "ksol.txt"
        ksol_path.write_text("\n".join(str(b) for b in k_bits) + "\n", encoding="utf-8")
        cmd = [
            str(REDUCE_EXE),
            str(orig_metis),
            "--gnn_filter=never",
            "--reduction_config=no_gnn_reductions",
            "--time_limit=5",
            "--seed=0",
            f"--kernel={kp}",
            f"--output={out_sol}",
        ]
        env = dict(os.environ, OMP_NUM_THREADS="1")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        try:
            ready_path = td / "k.ready.json"
            deadline = time.time() + 15.0
            while not ready_path.is_file():
                if proc.poll() is not None:
                    out_txt = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"reduce_and_lift.exe exited ({proc.returncode}) early: {out_txt}")
                if time.time() > deadline:
                    raise TimeoutError("Timed out waiting for k.ready.json")
                time.sleep(0.01)
            assert proc.stdin is not None
            proc.stdin.write(str(ksol_path) + "\n")
            proc.stdin.flush()
            proc.stdin.close()
            code = proc.wait(timeout=15.0)
            if code != 0 or not out_sol.is_file():
                out_txt = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"reduce_and_lift.exe lift failed (code={code}): {out_txt}")
            return [int(tok) for tok in out_sol.read_text(encoding="utf-8").split()]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def step1_analytical_survival(route2_results: list[dict]) -> list[dict]:
    print("=== Step 1: Analytical Hardware Survival Comparison (all 15 Route 2 instances) ===")
    rows: list[dict] = []
    for r in route2_results:
        name = r["instance"]
        n0 = int(r["n_emb_direct"])
        n2 = int(r["n_emb_route2"])
        m0 = survival_Metrics(n0)
        m2 = survival_Metrics(n2)
        gain_eps = {k: (m2["s_eps"][k] / m0["s_eps"][k] if m0["s_eps"][k] > 0 else float("inf")) for k in m0["s_eps"]}
        gain_bbr = m2["s_bbr"] / m0["s_bbr"] if m0["s_bbr"] > 0 else float("inf")
        rows.append(
            {
                "instance": name,
                "family": r["family"],
                "n_orig": r["n_orig"],
                "n_k_orig": r["n_k_orig"],
                "n_emb_direct": n0,
                "n_emb_route2": n2,
                "atom_saving_pct": r["atom_saving_pct"],
                "s_eps_route0": m0["s_eps"],
                "s_eps_route2": m2["s_eps"],
                "gain_eps": gain_eps,
                "s_bbr_route0": m0["s_bbr"],
                "s_bbr_route2": m2["s_bbr"],
                "gain_bbr": gain_bbr,
            }
        )
        print(
            f"  {name:20s} | R0={n0:4d} R2={n2:4d} | S_R0(1e-3)={m0['s_eps']['1e-03']:.4f} "
            f"S_R2(1e-3)={m2['s_eps']['1e-03']:.4f} (gain={gain_eps['1e-03']:.2f}x) | "
            f"BBR_R0={m0['s_bbr']:.4e} BBR_R2={m2['s_bbr']:.4e} (gain={gain_bbr:.2e}x)"
        )
    return rows


def step2_fast_exact_15_verification(route2_results: list[dict]) -> dict[str, Any]:
    print("\n=== Step 2: Fast Exact 15/15 Verification (Kernel HiGHS MILP + reduce_and_lift.exe) ===")
    records: list[dict] = []
    verified = 0
    for r in route2_results:
        name = r["instance"]
        orig_metis = ROUTE2_RUNS_ROOT / name / "orig.metis"
        n0, m0, w0, adj0 = read_metis(orig_metis)
        exact_opt = int(r["exact_orig_opt"])
        nk = int(r["n_k_orig"])
        if nk == 0:
            verified += 1
            rec = {
                "instance": name,
                "n_k_orig": 0,
                "exact_orig_opt": exact_opt,
                "kernel_milp_t_sec": 0.0,
                "kernel_opt_w": 0,
                "offset_orig": int(r["offset_orig"]),
                "lifted_w": exact_opt,
                "lifted_independent": True,
                "exact_match": True,
            }
            records.append(rec)
            print(f"  {name:20s} | nk= 0 | empty_kernel -> exact_opt={exact_opt} [OK]")
            continue

        k_metis = ROUTE2_RUNS_ROOT / name / "route2" / "k_orig.kernel_graph"
        kn, km, kw, kadj = read_metis(k_metis)
        sol_k = solve_mwis_milp(kn, kadj, kw, time_limit=10.0)
        lifted_bits = lift_via_reduce_exe(orig_metis, tuple(sol_k["bits"]))
        indep_ok, conf, lw = verify_independent_set(n0, adj0, w0, lifted_bits)
        match = indep_ok and (lw == exact_opt)
        if match:
            verified += 1
        rec = {
            "instance": name,
            "n_k_orig": kn,
            "m_k_orig": km,
            "exact_orig_opt": exact_opt,
            "kernel_milp_t_sec": sol_k["t_sec"],
            "kernel_opt_w": sol_k["weight"],
            "offset_orig": int(r["offset_orig"]),
            "lifted_w": lw,
            "lifted_independent": indep_ok,
            "exact_match": match,
        }
        records.append(rec)
        print(
            f"  {name:20s} | nk={kn:2d} | k_milp={sol_k['t_sec']:.4f}s | "
            f"k_w={sol_k['weight']:3d} + off={r['offset_orig']:3d} -> lifted_w={lw:3d} vs {exact_opt:3d} [exact={match}]"
        )
    print(f"  => Verified exact: {verified}/{len(route2_results)}")
    return {"verified_count": verified, "total_count": len(route2_results), "instances": records}


def step3_struction_vs_pure_local_ablation(route2_by_name: dict[str, dict]) -> tuple[dict[str, dict], dict[str, ReductionResult]]:
    print("\n=== Step 3: Pure-Local (no struction) vs Unrestricted (struction on) Ablation ===")
    ablation_data: dict[str, dict] = {}
    pl_results: dict[str, ReductionResult] = {}
    embed_jobs: list[str] = []

    for name in ABLATION_INSTANCES:
        r2_row = route2_by_name[name]
        orig_metis = ROUTE2_RUNS_ROOT / name / "orig.metis"
        n0, m0, w0, adj0 = read_metis(orig_metis)
        edges0 = [(u, v) for u in range(n0) for v in adj0[u] if v > u]

        t0 = time.perf_counter()
        pl_res = pl_reduce_mwis(n0, edges0, w0)
        t_pl = round(time.perf_counter() - t0, 4)
        pl_results[name] = pl_res

        # Verify Pure-Local exactness via kernel MILP + pl_lift
        if pl_res.kernel_n > 0:
            pl_k_adj = [set() for _ in range(pl_res.kernel_n)]
            for u, v in pl_res.kernel_edges:
                pl_k_adj[u].add(v)
                pl_k_adj[v].add(u)
            sol_pl_k = solve_mwis_milp(pl_res.kernel_n, pl_k_adj, pl_res.kernel_weights, time_limit=10.0)
            pl_k_opt_bits = sol_pl_k["bits"]
            pl_k_opt_w = sol_pl_k["weight"]
            lifted_pl = pl_lift(pl_res, pl_k_opt_bits)
        else:
            pl_k_opt_bits = []
            pl_k_opt_w = 0
            lifted_pl = pl_lift(pl_res, [])
        indep_ok, _, lw = verify_independent_set(n0, adj0, w0, lifted_pl)
        assert indep_ok and lw == int(r2_row["exact_orig_opt"]), f"Pure-local lift mismatch on {name}"

        # Unrestricted kernel stats
        nk_unr = int(r2_row["n_k_orig"])
        mk_unr = int(r2_row["m_k_orig"])
        if nk_unr > 0:
            _, _, kw_unr, _ = read_metis(ROUTE2_RUNS_ROOT / name / "route2" / "k_orig.kernel_graph")
            unr_max_w = max(kw_unr)
            unr_min_w = min(kw_unr)
            unr_detuning_res = 1.0 / (2.0 * unr_max_w)
        else:
            unr_max_w = 0
            unr_min_w = 0
            unr_detuning_res = 1.0  # empty kernel: no quantum evolution needed

        # Pure-local kernel stats & schedule embedding
        inst_pl_dir = PLANB_RUNS_ROOT / name / "pure_local"
        inst_pl_dir.mkdir(parents=True, exist_ok=True)
        if pl_res.kernel_n > 0:
            pl_k_adj = [set() for _ in range(pl_res.kernel_n)]
            for u, v in pl_res.kernel_edges:
                pl_k_adj[u].add(v)
                pl_k_adj[v].add(u)
            pl_k_metis = inst_pl_dir / "k_pl.metis"
            write_metis(pl_k_metis, pl_res.kernel_n, pl_k_adj, pl_res.kernel_weights)
            pl_emb_prefix = inst_pl_dir / "g_emb_pl"
            embed_jobs.append(f"{name}__pure_local\t{pl_k_metis}\t{pl_emb_prefix}\t22")
            pl_max_w = max(pl_res.kernel_weights)
            pl_min_w = min(pl_res.kernel_weights)
            pl_detuning_res = 1.0 / (2.0 * pl_max_w)
        else:
            pl_max_w = 0
            pl_min_w = 0
            pl_detuning_res = 1.0

        r0_max_w = max(w0)
        r0_min_w = min(w0)
        r0_detuning_res = 1.0 / (2.0 * r0_max_w)

        ablation_data[name] = {
            "instance": name,
            "exact_orig_opt": int(r2_row["exact_orig_opt"]),
            "route0": {
                "n_in": n0,
                "m_in": m0,
                "max_w": r0_max_w,
                "min_w": r0_min_w,
                "detuning_res": r0_detuning_res,
                "n_emb": int(r2_row["n_emb_direct"]),
                "m_emb": int(r2_row["m_emb_direct"]),
                "grid": r2_row["grid_direct"],
                "emb_weight_ratio": float(r2_row["w_ratio_direct"]),
            },
            "route2_unrestricted": {
                "n_k": nk_unr,
                "m_k": mk_unr,
                "offset": int(r2_row["offset_orig"]),
                "max_w": unr_max_w,
                "min_w": unr_min_w,
                "k_weight_ratio": round(unr_max_w / unr_min_w, 4) if unr_min_w > 0 else 1.0,
                "detuning_res": unr_detuning_res,
                "n_emb": int(r2_row["n_emb_route2"]),
                "m_emb": int(r2_row["m_emb_route2"]),
                "grid": r2_row["grid_route2"],
                "emb_weight_ratio": float(r2_row["w_ratio_route2"]),
            },
            "route2_pure_local": {
                "n_k": pl_res.kernel_n,
                "m_k": pl_res.kernel_m,
                "offset": pl_res.offset,
                "max_w": pl_max_w,
                "min_w": pl_min_w,
                "k_weight_ratio": round(pl_max_w / pl_min_w, 4) if pl_min_w > 0 else 1.0,
                "detuning_res": pl_detuning_res,
                "rule_counts": pl_res.rule_counts,
                "t_reduce_sec": t_pl,
                "k_opt_w": pl_k_opt_w,
                "k_opt_bits": pl_k_opt_bits,
                "n_emb": 0,
                "m_emb": 0,
                "grid": "0x0",
                "emb_weight_ratio": 0.0,
            },
        }

    # Batch-embed all non-empty Pure-Local kernels in one Julia invocation
    if embed_jobs:
        embed_tsv = PLANB_RUNS_ROOT / "pl_embed_jobs.tsv"
        embed_sum = PLANB_RUNS_ROOT / "pl_embed_summary.json"
        embed_tsv.write_text("\n".join(embed_jobs) + "\n", encoding="utf-8")
        out_emb = run_julia(HELPER_JL, ["--batch-embed", str(embed_tsv), str(embed_sum)], timeout=600.0)
        for ln in out_emb.splitlines():
            if ln.startswith("[embed]"):
                print(" ", ln)
        emb_res = json.loads(embed_sum.read_text(encoding="utf-8"))
        for name in ABLATION_INSTANCES:
            key = f"{name}__pure_local"
            if key in emb_res:
                info = emb_res[key]
                ablation_data[name]["route2_pure_local"].update(
                    {
                        "n_emb": int(info["n_emb"]),
                        "m_emb": int(info["m_emb"]),
                        "grid": f"{info['grid_rows']}x{info['grid_cols']}",
                        "emb_weight_ratio": float(info["emb_weight_ratio"]),
                        "t_map_sec": float(info["t_map_sec"]),
                    }
                )

    for name in ABLATION_INSTANCES:
        d = ablation_data[name]
        r0, r2u, r2p = d["route0"], d["route2_unrestricted"], d["route2_pure_local"]
        r0_surv = survival_Metrics(r0["n_emb"])
        r2u_surv = survival_Metrics(r2u["n_emb"])
        r2p_surv = survival_Metrics(r2p["n_emb"])
        r0["survival"] = r0_surv
        r2u["survival"] = r2u_surv
        r2p["survival"] = r2p_surv
        print(
            f"  {name:20s} | R0: n_emb={r0['n_emb']:4d} res={r0['detuning_res']:.4f} | "
            f"R2(struction): nk={r2u['n_k']:2d} mk={r2u['m_k']:3d} n_emb={r2u['n_emb']:4d} maxw={r2u['max_w']:2d} res={r2u['detuning_res']:.4f} | "
            f"R2(PureLocal): nk={r2p['n_k']:2d} mk={r2p['m_k']:3d} n_emb={r2p['n_emb']:4d} maxw={r2p['max_w']:2d} res={r2p['detuning_res']:.4f}"
        )

    return ablation_data, pl_results


def generate_noisy_trials(
    opt_bits: list[int],
    p_rates: list[float],
    n_trials: int,
    rng_seed: int,
    loss_only: bool = False,
) -> tuple[list[tuple[float, int]], list[str]]:
    """Generate deterministic noisy trial bitstrings across all p_rates."""
    rng = random.Random(rng_seed)
    n = len(opt_bits)
    meta: list[tuple[float, int]] = []
    lines: list[str] = []
    for p in p_rates:
        for t in range(n_trials):
            if p == 0.0:
                noisy = opt_bits
            elif loss_only:
                noisy = [0 if (b == 1 and rng.random() < p) else b for b in opt_bits]
            else:
                noisy = [(1 - b if rng.random() < p else b) for b in opt_bits]
            meta.append((p, t))
            lines.append("".join("1" if x else "0" for x in noisy))
    return meta, lines


def step4_monte_carlo_defects(
    ablation_data: dict[str, dict],
    pl_results: dict[str, ReductionResult],
) -> tuple[list[dict], list[dict]]:
    print("\n=== Step 4: Real Monte Carlo Defect-Injection Decoding Robustness ===")
    # 1. Prepare exact optimal embedded configs & generate trial files for all non-empty gadgets
    jobs: list[dict[str, Any]] = []
    tsv_lines: list[str] = []

    for inst_idx, name in enumerate(ABLATION_INSTANCES):
        orig_metis = ROUTE2_RUNS_ROOT / name / "orig.metis"
        n0, m0, w0, adj0 = read_metis(orig_metis)
        sol_orig = solve_mwis_milp(n0, adj0, w0, time_limit=10.0)
        exact_opt = int(ablation_data[name]["exact_orig_opt"])
        assert sol_orig["weight"] == exact_opt

        # Route 0 (Direct)
        r0_dir = ROUTE2_RUNS_ROOT / name / "route0_direct"
        r0_metis = r0_dir / "g_emb_direct.metis"
        r0_json = r0_dir / "g_emb_direct.json"
        r0_jls = r0_dir / "g_emb_direct.mapping.jls"
        r0_emb_opt, _, r0_t = solve_center_pinned_emb_opt(r0_metis, r0_json, sol_orig["bits"], exact_opt)

        # Route 2 (Unrestricted)
        r2u_nk = ablation_data[name]["route2_unrestricted"]["n_k"]
        r2u_n_emb = ablation_data[name]["route2_unrestricted"]["n_emb"]
        if r2u_n_emb > 0:
            r2u_dir = ROUTE2_RUNS_ROOT / name / "route2"
            kn, km, kw, kadj = read_metis(r2u_dir / "k_orig.kernel_graph")
            sol_k_unr = solve_mwis_milp(kn, kadj, kw, time_limit=10.0)
            r2u_emb_opt, _, r2u_t = solve_center_pinned_emb_opt(
                r2u_dir / "g_emb_k.metis",
                r2u_dir / "g_emb_k.json",
                sol_k_unr["bits"],
                sol_k_unr["weight"],
            )
            r2u_jls = r2u_dir / "g_emb_k.mapping.jls"
        else:
            r2u_emb_opt, r2u_t, r2u_jls = [], 0.0, None

        # Route 2 (Pure Local)
        r2p_n_emb = ablation_data[name]["route2_pure_local"]["n_emb"]
        if r2p_n_emb > 0:
            r2p_dir = PLANB_RUNS_ROOT / name / "pure_local"
            r2p_emb_opt, _, r2p_t = solve_center_pinned_emb_opt(
                r2p_dir / "g_emb_pl.metis",
                r2p_dir / "g_emb_pl.json",
                ablation_data[name]["route2_pure_local"]["k_opt_bits"],
                ablation_data[name]["route2_pure_local"]["k_opt_w"],
            )
            r2p_jls = r2p_dir / "g_emb_pl.mapping.jls"
        else:
            r2p_emb_opt, r2p_t, r2p_jls = [], 0.0, None

        print(
            f"  [opt_emb] {name:20s} | R0({len(r0_emb_opt)}, {r0_t:.3f}s) | "
            f"R2_unr({len(r2u_emb_opt)}, {r2u_t:.3f}s) | R2_pl({len(r2p_emb_opt)}, {r2p_t:.3f}s)"
        )

        # Register symmetric bit-flip jobs
        route_specs = [
            ("route0_direct", r0_jls, r0_emb_opt, 100),
            ("route2_unrestricted", r2u_jls, r2u_emb_opt, 200),
            ("route2_pure_local", r2p_jls, r2p_emb_opt, 300),
        ]
        for route_name, jls_path, emb_opt, seed_off in route_specs:
            if not emb_opt or jls_path is None:
                # Empty kernel: analytically 100% legal & 100% exact optimal across all p_err!
                jobs.append(
                    {
                        "job_id": f"{name}__{route_name}__bitflip",
                        "instance": name,
                        "route": route_name,
                        "noise_model": "bitflip",
                        "empty_kernel": True,
                        "n_emb": 0,
                        "exact_opt": exact_opt,
                    }
                )
                continue
            job_id = f"{name}__{route_name}__bitflip"
            job_dir = PLANB_RUNS_ROOT / name / "mc" / route_name
            job_dir.mkdir(parents=True, exist_ok=True)
            trials_path = job_dir / "trials_bitflip.txt"
            decoded_path = job_dir / "decoded_bitflip.txt"
            sum_path = job_dir / "decode_summary_bitflip.json"
            meta, lines = generate_noisy_trials(
                emb_opt,
                P_ERR_GRID,
                N_TRIALS_PER_RATE,
                rng_seed=BASE_SEED + inst_idx * 1000 + seed_off,
                loss_only=False,
            )
            trials_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tsv_lines.append(f"{job_id}\t{jls_path}\t{trials_path}\t{decoded_path}\t{sum_path}")
            jobs.append(
                {
                    "job_id": job_id,
                    "instance": name,
                    "route": route_name,
                    "noise_model": "bitflip",
                    "empty_kernel": False,
                    "n_emb": len(emb_opt),
                    "exact_opt": exact_opt,
                    "meta": meta,
                    "decoded_path": decoded_path,
                    "sum_path": sum_path,
                }
            )

        # Complementary 1->0 atom-loss experiment on core30_periph36_w
        if name == "core30_periph36_w":
            for route_name, jls_path, emb_opt, seed_off in route_specs:
                job_id = f"{name}__{route_name}__loss"
                job_dir = PLANB_RUNS_ROOT / name / "mc" / route_name
                trials_path = job_dir / "trials_loss.txt"
                decoded_path = job_dir / "decoded_loss.txt"
                sum_path = job_dir / "decode_summary_loss.json"
                meta, lines = generate_noisy_trials(
                    emb_opt,
                    P_ERR_GRID,
                    N_TRIALS_PER_RATE,
                    rng_seed=BASE_SEED + 9000 + seed_off,
                    loss_only=True,
                )
                trials_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                tsv_lines.append(f"{job_id}\t{jls_path}\t{trials_path}\t{decoded_path}\t{sum_path}")
                jobs.append(
                    {
                        "job_id": job_id,
                        "instance": name,
                        "route": route_name,
                        "noise_model": "loss",
                        "empty_kernel": False,
                        "n_emb": len(emb_opt),
                        "exact_opt": exact_opt,
                        "meta": meta,
                        "decoded_path": decoded_path,
                        "sum_path": sum_path,
                    }
                )

    # 2. Run ONE batched Julia decoding job across all trials!
    mc_tsv = PLANB_RUNS_ROOT / "mc_decode_jobs.tsv"
    mc_sum = PLANB_RUNS_ROOT / "mc_decode_summary.json"
    mc_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    print(f"\n  Running batched Julia UnitDiskMapping.map_config_back on {len(tsv_lines)} job streams...")
    t_jl0 = time.perf_counter()
    out_dec = run_julia(DECODE_BATCH_JL, [str(mc_tsv), str(mc_sum)], timeout=900.0)
    for ln in out_dec.splitlines():
        if ln.startswith("[planB_decode]"):
            print(" ", ln)
    print(f"  Batched Julia decoding finished in {time.perf_counter() - t_jl0:.2f}s")

    # 3. Lift decoded kernel configurations back to original graph & aggregate metrics
    orig_cache: dict[str, tuple[int, list[int], list[set[int]], Path]] = {}
    for name in ABLATION_INSTANCES:
        om = ROUTE2_RUNS_ROOT / name / "orig.metis"
        n0, _, w0, adj0 = read_metis(om)
        orig_cache[name] = (n0, w0, adj0, om)

    # Cache reduce_and_lift.exe lifting across unique legal kernel bitstrings per instance
    unr_lift_cache: dict[tuple[str, tuple[int, ...]], tuple[bool, int]] = {}
    to_lift_tasks: list[tuple[str, tuple[int, ...]]] = []

    parsed_jobs: list[tuple[dict[str, Any], list[tuple[bool, tuple[int, ...]]]]] = []
    for job in jobs:
        if job["empty_kernel"]:
            parsed_jobs.append((job, []))
            continue
        name = job["instance"]
        route = job["route"]
        trial_rows: list[tuple[bool, tuple[int, ...]]] = []
        unique_legal_k: set[tuple[int, ...]] = set()
        for ln in job["decoded_path"].read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            toks = ln.split("\t")
            dec_ok = int(toks[0]) == 1
            bin_ok = int(toks[1]) == 1
            in_valid = int(toks[2]) == 1
            cfg = tuple(int(x) for x in toks[5:])
            k_legal = dec_ok and bin_ok and in_valid
            trial_rows.append((k_legal, cfg))
            if route == "route2_unrestricted" and k_legal:
                key = (name, cfg)
                if key not in unr_lift_cache:
                    unique_legal_k.add(cfg)
        for cfg in sorted(unique_legal_k):
            to_lift_tasks.append((name, cfg))
        parsed_jobs.append((job, trial_rows))

    # Deduplicate to_lift_tasks across bitflip + loss jobs
    unique_tasks = sorted(set(to_lift_tasks))
    if unique_tasks:
        print(f"  Lifting {len(unique_tasks)} unique legal kernel configs via reduce_and_lift.exe (6 workers)...")
        t_lift0 = time.perf_counter()

        def _do_lift(item: tuple[str, tuple[int, ...]]) -> tuple[tuple[str, tuple[int, ...]], tuple[bool, int]]:
            iname, k_bits = item
            n0, w0, adj0, om = orig_cache[iname]
            lifted = lift_via_reduce_exe(om, k_bits)
            indep, _, lw = verify_independent_set(n0, adj0, w0, lifted)
            return item, (indep, lw)

        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_do_lift, it) for it in unique_tasks]
            for fut in as_completed(futs):
                k_item, res_val = fut.result()
                unr_lift_cache[k_item] = res_val
        print(f"  Completed {len(unique_tasks)} exact unrestricted lifts in {time.perf_counter() - t_lift0:.2f}s")

    bitflip_rows: list[dict] = []
    loss_rows: list[dict] = []

    for job, trial_rows in parsed_jobs:
        name = job["instance"]
        route = job["route"]
        n_emb = job["n_emb"]
        exact_opt = job["exact_opt"]
        n0, w0, adj0, _ = orig_cache[name]

        if job["empty_kernel"]:
            for p in P_ERR_GRID:
                bitflip_rows.append(
                    {
                        "instance": name,
                        "route": route,
                        "noise_model": "bitflip",
                        "n_emb": 0,
                        "p_err": p,
                        "n_trials": N_TRIALS_PER_RATE,
                        "n_legal": N_TRIALS_PER_RATE,
                        "n_opt": N_TRIALS_PER_RATE,
                        "legality_rate": 1.0,
                        "exact_opt_rate": 1.0,
                        "cond_approx_ratio_mean": 1.0,
                        "cond_approx_ratio_std": 0.0,
                        "uncond_expected_ratio": 1.0,
                    }
                )
            continue

        # Aggregate per p_err
        buckets: dict[float, list[tuple[bool, int]]] = {p: [] for p in P_ERR_GRID}
        pl_res = pl_results[name]
        for (p, _), (k_legal, cfg) in zip(job["meta"], trial_rows):
            if not k_legal:
                buckets[p].append((False, 0))
                continue
            if route == "route0_direct":
                indep, _, ow = verify_independent_set(n0, adj0, w0, list(cfg))
                buckets[p].append((indep, ow))
            elif route == "route2_unrestricted":
                indep, ow = unr_lift_cache[(name, cfg)]
                buckets[p].append((indep, ow))
            elif route == "route2_pure_local":
                lifted = pl_lift(pl_res, list(cfg))
                indep, _, ow = verify_independent_set(n0, adj0, w0, lifted)
                buckets[p].append((indep, ow))
            else:
                raise ValueError(route)

        target_list = loss_rows if job["noise_model"] == "loss" else bitflip_rows
        for p in P_ERR_GRID:
            outcomes = buckets[p]
            n_t = len(outcomes)
            legal_ratios = [ow / exact_opt for ok, ow in outcomes if ok]
            n_legal = len(legal_ratios)
            n_opt = sum(1 for ok, ow in outcomes if ok and ow == exact_opt)
            legality_rate = n_legal / n_t
            exact_opt_rate = n_opt / n_t
            if n_legal > 0:
                cond_mean = float(np.mean(legal_ratios))
                cond_std = float(np.std(legal_ratios))
            else:
                cond_mean = None
                cond_std = None
            uncond_ratio = float(sum(legal_ratios) / n_t)
            row = {
                "instance": name,
                "route": route,
                "noise_model": job["noise_model"],
                "n_emb": n_emb,
                "p_err": p,
                "n_trials": n_t,
                "n_legal": n_legal,
                "n_opt": n_opt,
                "legality_rate": round(legality_rate, 6),
                "exact_opt_rate": round(exact_opt_rate, 6),
                "cond_approx_ratio_mean": round(cond_mean, 6) if cond_mean is not None else None,
                "cond_approx_ratio_std": round(cond_std, 6) if cond_std is not None else None,
                "uncond_expected_ratio": round(uncond_ratio, 6),
            }
            target_list.append(row)

        # Sanity check p=0.0
        r_p0 = [r for r in target_list if r["instance"] == name and r["route"] == route and r["p_err"] == 0.0][0]
        assert r_p0["legality_rate"] == 1.0 and r_p0["exact_opt_rate"] == 1.0, f"Noiseless check failed: {r_p0}"

    # Print concise summary table at p=0.005 and p=0.01
    print("\n  [Bit-Flip MC Summary at p_err = 0.005 and 0.010]")
    for name in ABLATION_INSTANCES:
        for p in (0.005, 0.01):
            sub = {
                r["route"]: r
                for r in bitflip_rows
                if r["instance"] == name and abs(r["p_err"] - p) < 1e-12
            }
            r0, r2u, r2p = sub["route0_direct"], sub["route2_unrestricted"], sub["route2_pure_local"]
            print(
                f"    {name:18s} p={p:.3f} | "
                f"R0: leg={r0['legality_rate']:.3f} uncond={r0['uncond_expected_ratio']:.3f} | "
                f"R2_unr: leg={r2u['legality_rate']:.3f} uncond={r2u['uncond_expected_ratio']:.3f} | "
                f"R2_pl: leg={r2p['legality_rate']:.3f} uncond={r2p['uncond_expected_ratio']:.3f}"
            )

    return bitflip_rows, loss_rows


def main() -> None:
    if not ROUTE2_SUMMARY_PATH.is_file():
        raise FileNotFoundError(ROUTE2_SUMMARY_PATH)
    if not REDUCE_EXE.is_file():
        raise FileNotFoundError(REDUCE_EXE)
    PLANB_RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    route2_json = json.loads(ROUTE2_SUMMARY_PATH.read_text(encoding="utf-8"))
    route2_results = route2_json["results"]
    route2_by_name = {r["instance"]: r for r in route2_results}

    analytical_rows = step1_analytical_survival(route2_results)
    exact_15_verif = step2_fast_exact_15_verification(route2_results)
    ablation_data, pl_results = step3_struction_vs_pure_local_ablation(route2_by_name)
    bitflip_rows, loss_rows = step4_monte_carlo_defects(ablation_data, pl_results)

    # Strip large bitvectors from ablation_data JSON summary for compactness
    ablation_compact = {}
    for name, d in ablation_data.items():
        dc = json.loads(json.dumps(d))
        dc["route2_pure_local"].pop("k_opt_bits", None)
        ablation_compact[name] = dc

    summary_payload = {
        "experiment": "Plan B: Macro-Scale Hardware Noise Survival & Monte Carlo Defect-Injection Decoding Robustness",
        "constants": {
            "eps_grid": EPS_GRID,
            "bbr_species": "87Rb 70S_{1/2} at 300 K",
            "bbr_tau_us": BBR_TAU_US,
            "bbr_evolution_T_us": BBR_T_US,
            "mc_p_err_grid": P_ERR_GRID,
            "mc_trials_per_rate": N_TRIALS_PER_RATE,
            "ablation_instances": ABLATION_INSTANCES,
        },
        "fast_exact_15_verification": exact_15_verif,
        "analytical_survival_15_instances": analytical_rows,
        "struction_vs_pure_local_ablation": ablation_compact,
        "monte_carlo_bitflip": bitflip_rows,
        "monte_carlo_loss_core30_periph36_w": loss_rows,
    }

    json_out = HERE / "planB_summary.json"
    json_out.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_out = HERE / "planB_summary.csv"
    all_mc = bitflip_rows + loss_rows
    fieldnames = list(all_mc[0].keys())
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_mc)

    print(f"\nSaved JSON: {json_out}")
    print(f"Saved CSV:  {csv_out}")


if __name__ == "__main__":
    main()
