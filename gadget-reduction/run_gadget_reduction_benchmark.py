#!/usr/bin/env python3
"""
run_gadget_reduction_benchmark.py

End-to-end feasibility test of:
    Original Graph G
      --[UnitDiskMapping.jl King's-grid gadget]--> G_emb (UDG on integer grid, Rb=1.5)
      --[全流程测试/src/classical/bridge.py + reduce_and_lift.exe --preserve_udg]--> Kernel K (induced subgraph on SAME grid)
      --[Solve K: exact MILP/BnB (or greedy fallback for huge kernels)]--> S_K
      --[bridge.py lift]--> S_emb (on G_emb)
      --[UnitDiskMapping.map_config_back]--> S_G (on original graph G)

Also compares:
  - Unweighted vs Weighted UnitDiskMapping gadgets
  - Native UDG reduction (when G is already a grid UDG) vs Gadget + UDG reduction
  - Exact kernel solution vs Approximate (greedy) kernel solution double-lift recovery!
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL_PIPELINE = Path(r"D:\Desktop\code\全流程测试")
CLASSICAL = FULL_PIPELINE / "src" / "classical"
sys.path.insert(0, str(CLASSICAL))
import bridge  # noqa: E402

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


def run_julia(script: Path, args: list[str], timeout: float = 300) -> subprocess.CompletedProcess:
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
    proc = subprocess.run(cmd, env=julia_env(), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Julia failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


def solve_mwis_exact_or_greedy(g: bridge.MetisGraph, max_milp_seconds: float = 10.0) -> tuple[list[int], str, int]:
    """Solve MWIS on kernel graph g. Uses SciPy MILP (HiGHS) for exactness; falls back to greedy if needed."""
    n = g.n
    if n == 0:
        return [], "empty", 0
    if g.m == 0:
        vec = [1 if w > 0 else 0 for w in g.weights]
        return vec, "edgeless_exact", sum(w for w, b in zip(g.weights, vec) if b)

    # Try SciPy HiGHS MILP (exact!)
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix

        edges = [(i, j) for i in range(n) for j in g.adj[i] if j > i]
        c = -np.array(g.weights, dtype=float)
        A = lil_matrix((len(edges), n), dtype=float)
        for row, (u, v) in enumerate(edges):
            A[row, u] = 1.0
            A[row, v] = 1.0
        res = milp(
            c=c,
            integrality=np.ones(n, dtype=int),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A.tocsc(), -np.inf, np.ones(len(edges))),
            options={"time_limit": max_milp_seconds, "mip_rel_gap": 0.0},
        )
        if res.success and res.x is not None:
            vec = [int(round(v)) for v in res.x]
            if all(not (vec[u] and vec[v]) for u, v in edges):
                val = sum(g.weights[i] for i, b in enumerate(vec) if b)
                return vec, "milp_exact", val
    except Exception as exc:
        print(f"  [warn] MILP failed/unavailable ({exc}); falling back to greedy")

    # Weighted greedy fallback
    order = sorted(range(n), key=lambda v: (-g.weights[v] / (1 + len(g.adj[v])), -g.weights[v], v))
    vec = [0] * n
    for v in order:
        if all(not vec[u] for u in g.adj[v]):
            vec[v] = 1
    val = sum(g.weights[i] for i, b in enumerate(vec) if b)
    return vec, "greedy_approx", val


def greedy_solution(g: bridge.MetisGraph) -> tuple[list[int], int]:
    """Deliberately simple greedy feasible solution on kernel (to test approximate double-lift)."""
    n = g.n
    order = sorted(range(n), key=lambda v: (-g.weights[v], len(g.adj[v]), v))
    vec = [0] * n
    for v in order:
        if all(not vec[u] for u in g.adj[v]):
            vec[v] = 1
    val = sum(g.weights[i] for i, b in enumerate(vec) if b)
    return vec, val


def write_solution_atomic(path: Path, vec: list[int]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(str(int(v)) for v in vec) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_bridge_reduce_and_lift(graph_path: Path, coords_path: Path, rb: float, out_dir: Path,
                               solver_mode: str = "exact", time_limit: float = 5.0) -> dict:
    """Drive 全流程测试/src/classical/bridge.py exactly as workflow.py does."""
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cmd = [
        sys.executable,
        str(CLASSICAL / "bridge.py"),
        "run",
        "--backend", "native",
        "--graph", str(graph_path),
        "--coords", str(coords_path),
        "--rb", str(rb),
        "--out-dir", str(out_dir),
        "--time-limit", str(time_limit),
        "--threads", "2",
        "--wait-seconds", "120",
    ]
    log_path = out_dir.parent / f"{out_dir.name}.driver.stdout.log"
    t0 = time.perf_counter()
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(CLASSICAL))
        try:
            # Wait for kernel.ready.json
            deadline = time.time() + 60.0
            ready_path = out_dir / "kernel.ready.json"
            while not ready_path.is_file() and proc.poll() is None and time.time() < deadline:
                time.sleep(0.05)
            if not ready_path.is_file():
                proc.kill()
                proc.wait()
                raise RuntimeError(f"bridge did not produce kernel.ready.json:\n{log_path.read_text(errors='replace')}")

            t_reduce = time.perf_counter() - t0
            kernel = bridge.read_metis(out_dir / "kernel.kernel_graph")
            meta = json.loads((out_dir / "kernel.metadata.json").read_text(encoding="utf-8"))

            if kernel.n > 0:
                # Wait for kernel.coords.tsv (bridge writes it after verifying induced UDG!)
                cd_deadline = time.time() + 30.0
                while not (out_dir / "kernel.coords.tsv").is_file() and proc.poll() is None and time.time() < cd_deadline:
                    time.sleep(0.05)

                if solver_mode == "exact":
                    kvec, ksolver, kval = solve_mwis_exact_or_greedy(kernel)
                else:
                    kvec, kval = greedy_solution(kernel)
                    ksolver = "greedy_subopt_test"
                write_solution_atomic(out_dir / "kernel_solution.txt", kvec)
            else:
                kvec, ksolver, kval = [], "empty_kernel", 0

            code = proc.wait(timeout=60)
            res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
            if code != 0 or res.get("status") != "ok":
                raise RuntimeError(f"bridge failed (code={code}): {res}")

            return {
                "t_reduce_sec": round(t_reduce, 3),
                "kernel_n": kernel.n,
                "kernel_m": kernel.m,
                "kernel_weights_unique": sorted(set(kernel.weights)) if kernel.n > 0 else [],
                "kernel_solver": ksolver,
                "kernel_val": kval,
                "offset": meta.get("offset"),
                "udg_input_verified": res.get("checks", {}).get("input_udg", {}).get("verified"),
                "udg_kernel_verified": res.get("checks", {}).get("kernel_coords", {}).get("verified"),
                "induced_verified": res.get("checks", {}).get("kernel_induced", {}).get("verified"),
                "lifted_valid": bool(
                    res.get("checks", {}).get("lifted_independent")
                    and res.get("checks", {}).get("weight_identity")
                ),
                "lifted_weight": res.get("lifted", {}).get("weight_original"),
                "lifted_size": res.get("lifted", {}).get("selected"),
                "lifted_sol_path": str(out_dir / "lifted.sol"),
                "out_dir": str(out_dir),
            }
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def main():
    inst_root = HERE / "instances"
    runs_root = HERE / "bridge_runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    print("Step 1: Generating grid UDG & non-UDG gadget instances via UnitDiskMapping.jl ...")
    p_emb = run_julia(HERE / "embed_to_grid.jl", [str(inst_root)], timeout=600)
    print(p_emb.stdout)

    manifest = json.loads((inst_root / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    decode_jobs = []

    print("\nStep 2: Running 全流程测试 UDG-preserving reduction + exact kernel solve + bridge lift ...")
    for rec in manifest:
        inst_id = rec["id"]
        prefix = Path(rec["prefix"])
        graph_path = Path(str(prefix) + ".metis")
        coords_path = Path(str(prefix) + ".coords.tsv")
        rb = float(rec["rb"])
        out_dir = runs_root / f"{inst_id}__exact"

        try:
            binfo = run_bridge_reduce_and_lift(graph_path, coords_path, rb, out_dir, solver_mode="exact")
        except Exception as exc:
            print(f"  [FAIL] {inst_id}: {exc}")
            continue

        n_orig = rec["n_orig"]
        n_emb = rec["n_emb"]
        n_k = binfo["kernel_n"]
        xi = 1.0 - (n_k / n_emb) if n_emb > 0 else 0.0
        net_ratio_vs_orig = n_k / n_orig if n_orig > 0 else 0.0

        row = {
            "id": inst_id,
            "name": rec["name"],
            "family": rec["family"],
            "mode": rec["mode"],
            "n_orig": n_orig,
            "m_orig": rec["m_orig"],
            "n_emb": n_emb,
            "m_emb": rec["m_emb"],
            "emb_blowup": round(n_emb / n_orig, 2),
            "kernel_n": n_k,
            "kernel_m": binfo["kernel_m"],
            "reduction_xi_pct": round(100.0 * xi, 2),
            "kernel_over_orig": round(net_ratio_vs_orig, 2),
            "kernel_solver": binfo["kernel_solver"],
            "udg_kernel_verified": binfo["udg_kernel_verified"],
            "lifted_valid": binfo["lifted_valid"],
            "lifted_weight": binfo["lifted_weight"],
            "expected_emb_opt": rec.get("expected_emb_opt_weight"),
            "exact_orig_opt": rec.get("exact_orig_opt_weight"),
            "t_reduce_sec": binfo["t_reduce_sec"],
            "kernel_weights_unique": str(binfo["kernel_weights_unique"][:8]),
        }
        rows.append(row)

        if rec["mode"] != "native":
            map_jls = str(prefix) + ".mapping.jls"
            dec_out = str(out_dir / "decoded.json")
            decode_jobs.append((inst_id, map_jls, binfo["lifted_sol_path"], dec_out))

            # Also run a greedy-kernel test on non-empty kernels to check approximate double-lift!
            if n_k > 0:
                g_dir = runs_root / f"{inst_id}__greedy"
                ginfo = run_bridge_reduce_and_lift(graph_path, coords_path, rb, g_dir, solver_mode="greedy")
                decode_jobs.append((f"{inst_id}__greedy", map_jls, ginfo["lifted_sol_path"], str(g_dir / "decoded.json")))

        print(f"  {inst_id:34s} | orig={n_orig:2d} -> emb={n_emb:4d} ({n_emb/n_orig:5.1f}x) -> kernel={n_k:4d} "
              f"(xi={100*xi:5.1f}%, K/orig={net_ratio_vs_orig:5.2f}x) | solver={binfo['kernel_solver']:12s} | udg_ok={binfo['udg_kernel_verified']}")

    print(f"\nStep 3: Batch decoding {len(decode_jobs)} lifted King's-grid solutions via UnitDiskMapping.map_config_back ...")
    batch_tsv = runs_root / "decode_jobs.tsv"
    batch_tsv.write_text("\n".join("\t".join(j) for j in decode_jobs) + "\n", encoding="utf-8")
    dec_summary_path = runs_root / "decode_summary.json"
    p_dec = run_julia(HERE / "decode_back.jl", ["--batch", str(batch_tsv), str(dec_summary_path)], timeout=300)
    print(p_dec.stdout.strip())
    decoded = json.loads(dec_summary_path.read_text(encoding="utf-8"))

    # Merge decoded metrics into rows
    for row in rows:
        inst_id = row["id"]
        if inst_id in decoded:
            d = decoded[inst_id]
            row["orig_valid"] = d["orig_valid"]
            row["orig_weight"] = d["orig_weight"]
            row["exact_orig_match"] = d["exact_orig_match"]
            row["emb_opt_match"] = d["emb_opt_match"]
            row["center_matches_decode"] = d["center_matches_decode"]
        elif row["mode"] == "native":
            row["orig_valid"] = row["lifted_valid"]
            row["orig_weight"] = row["lifted_weight"]
            row["exact_orig_match"] = (
                None if row["exact_orig_opt"] is None or row["exact_orig_opt"] < 0
                else (row["lifted_weight"] == row["exact_orig_opt"])
            )
            row["emb_opt_match"] = row["exact_orig_match"]
            row["center_matches_decode"] = True

        gkey = f"{inst_id}__greedy"
        if gkey in decoded:
            gd = decoded[gkey]
            row["greedy_orig_valid"] = gd["orig_valid"]
            row["greedy_orig_weight"] = gd["orig_weight"]
            row["greedy_exact_match"] = gd["exact_orig_match"]
        else:
            row["greedy_orig_valid"] = ""
            row["greedy_orig_weight"] = ""
            row["greedy_exact_match"] = ""

    # Save summary CSV & JSON
    csv_path = HERE / "benchmark_summary.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    (HERE / "benchmark_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== SUMMARY TABLE ===")
    for r in rows:
        print(f"{r['id']:34s} | N={r['n_orig']:2d} -> Emb={r['n_emb']:4d} -> K={r['kernel_n']:4d} "
              f"(xi={r['reduction_xi_pct']:5.1f}%, K/N={r['kernel_over_orig']:5.2f}x) | "
              f"decode_ok={r['orig_valid']} exact={r['exact_orig_match']} | greedy_ok={r['greedy_orig_valid']} greedy_w={r['greedy_orig_weight']}")
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
