#!/usr/bin/env python3
"""
route2_reduce_then_gadget.py

End-to-end benchmark of Route 2:
    Original Non-UDG Graph G
      --[reduce_and_lift.exe (UNRESTRICTED)]--> Weighted Kernel K_orig
      --[UnitDiskMapping.jl Weighted() King's-Grid Gadget]--> G_emb(K_orig) (Rb = 1.5)
      --[SciPy HiGHS Exact MILP]--> S_emb
      --[UnitDiskMapping.map_config_back]--> S_{K_orig}
      --[reduce_and_lift.exe live stdin lift]--> S_G

Compares against:
  - Route 0: Direct Weighted Gadget G_emb(G)
  - Route 1: Direct Weighted Gadget G_emb(G) -> reduce_and_lift.exe --preserve_udg
  - Route 2: Unrestricted Reduce First -> Weighted Gadget G_emb(K_orig) -> Solve -> Double-Lift

Also verifies that a compact Route 2 King's-grid gadget plugs cleanly into
D:\\Desktop\\code\\全流程测试\\src\\workflow.py --prepare-only as a valid UDG.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

HERE = Path(__file__).resolve().parent
RUNS_ROOT = HERE / "route2_runs"
HELPER_JL = HERE / "route2_udm_helper.jl"

FULL_PIPELINE = Path(r"D:\Desktop\code\全流程测试")
REDUCE_EXE = FULL_PIPELINE / "src" / "classical" / "reduce_and_lift.exe"
WORKFLOW_PY = FULL_PIPELINE / "src" / "workflow.py"

JULIA_EXE = r"C:\Users\Administrator\.julia\juliaup\julia-1.12.7+0.x64.w64.mingw32\bin\julia.exe"
UDM_REPO = r"D:\desktop\code\UnitDiskMapping"
UDM_DEPOT = r"D:\Desktop\code\ARIS-lab\mwis-reduction\exp\abstract_liu_embedding_20261120\depot;C:\Users\Administrator\.julia"


@dataclass
class SimpleGraphData:
    name: str
    family: str
    n: int
    edges: list[tuple[int, int]]
    weights: list[int]
    adj: list[set[int]]


def build_adj(n: int, edges: list[tuple[int, int]]) -> tuple[list[set[int]], list[tuple[int, int]]]:
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    clean_edges = [(u, v) for u in range(n) for v in sorted(adj[u]) if v > u]
    return adj, clean_edges


def write_metis(path: Path, n: int, adj: list[set[int]], weights: list[int]) -> None:
    m = sum(len(a) for a in adj) // 2
    lines = [f"{n} {m} 10"]
    for i in range(n):
        nb = " ".join(str(j + 1) for j in sorted(adj[i]))
        lines.append((f"{weights[i]} " + nb).strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_metis(path: Path) -> tuple[int, int, list[int], list[set[int]]]:
    raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = []
    for ln in raw:
        s = ln.strip()
        if s.startswith("%") or s.startswith("#") or (not s and not lines):
            continue
        lines.append(s)
    head = lines[0].split()
    n, m_decl = int(head[0]), int(head[1])
    fmt = int(head[2]) if len(head) > 2 else 0
    read_nw = fmt in (10, 11)
    read_ew = fmt in (1, 11)
    weights = [1] * n
    adj = [set() for _ in range(n)]
    for i in range(n):
        toks = lines[i + 1].split()
        pos = 0
        if read_nw:
            weights[i] = int(toks[0])
            pos = 1
        while pos < len(toks):
            nbr = int(toks[pos]) - 1
            pos += 1
            if read_ew:
                pos += 1
            adj[i].add(nbr)
    m_actual = sum(len(a) for a in adj) // 2
    return n, m_actual, weights, adj


def read_solution_vec(path: Path) -> list[int]:
    bits: list[int] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("%"):
            continue
        for tok in s.split():
            bits.append(int(tok))
    return bits


# ---------- Non-UDG Mathematical Certification ----------

def find_non_udg_witness(n: int, adj: list[set[int]]) -> dict:
    """Return a mathematical certificate proving the graph is NOT a 2D UDG."""
    m = sum(len(a) for a in adj) // 2

    # 1. Induced K_{1,6}: any vertex with 6 pairwise non-adjacent neighbors
    for v in range(n):
        nbrs = sorted(adj[v])
        if len(nbrs) < 6:
            continue
        if len(nbrs) <= 15:
            for sub in combinations(nbrs, 6):
                if all(sub[j] not in adj[sub[i]] for i in range(6) for j in range(i + 1, 6)):
                    return {"type": "K_1_6", "center": v, "leaves": list(sub)}
        else:
            rng = random.Random(v + 17)
            for _ in range(400):
                cand = nbrs[:]
                rng.shuffle(cand)
                ind = []
                for u in cand:
                    if all(u not in adj[x] for x in ind):
                        ind.append(u)
                        if len(ind) == 6:
                            return {"type": "K_1_6", "center": v, "leaves": ind}

    # 2. Induced K_{2,3}: two non-adjacent vertices with >= 3 pairwise non-adjacent common neighbors
    for u in range(n):
        for v in range(u + 1, n):
            if v in adj[u]:
                continue
            common = sorted(adj[u] & adj[v])
            if len(common) < 3:
                continue
            for sub in combinations(common, 3):
                if (sub[1] not in adj[sub[0]]
                        and sub[2] not in adj[sub[0]]
                        and sub[2] not in adj[sub[1]]):
                    return {"type": "K_2_3", "pair": [u, v], "common": list(sub)}

    # 3. Girth >= 5 and m > (5/3)*(n - 2) on the graph OR its 2-core (UDG is hereditary!)
    def check_girth5_nonplanar(verts: list[int]) -> dict | None:
        if len(verts) < 5:
            return None
        vset = set(verts)
        sub_adj = {u: (adj[u] & vset) for u in verts}
        m_sub = sum(len(sub_adj[u]) for u in verts) // 2
        has_c3 = any(sub_adj[u] & sub_adj[v] for u in verts for v in sub_adj[u] if v > u)
        if has_c3:
            return None
        has_c4 = False
        for u in verts:
            seen = set()
            for v in sub_adj[u]:
                for w in sub_adj[v]:
                    if w != u:
                        if w in seen:
                            has_c4 = True
                            break
                        seen.add(w)
                if has_c4:
                    break
            if has_c4:
                break
        if not has_c4 and m_sub > (5.0 / 3.0) * (len(verts) - 2):
            return {
                "type": "girth>=5_nonplanar_core",
                "core_n": len(verts),
                "core_m": m_sub,
                "planar_girth5_bound": round((5.0 / 3.0) * (len(verts) - 2), 2),
            }
        return None

    res_full = check_girth5_nonplanar(list(range(n)))
    if res_full is not None:
        return res_full

    # Peel degree <= 1 vertices to obtain 2-core (induced subgraph!)
    rem = set(range(n))
    deg = {u: len(adj[u]) for u in rem}
    changed = True
    while changed:
        changed = False
        for u in list(rem):
            if deg[u] <= 1:
                rem.remove(u)
                for v in adj[u]:
                    if v in rem:
                        deg[v] -= 1
                changed = True
    res_core = check_girth5_nonplanar(sorted(rem))
    if res_core is not None:
        return res_core

    raise RuntimeError(f"Could not certify non-UDG for graph (n={n}, m={m})")


# ---------- Graph Generators ----------

def gen_ba(n: int, m0: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    edges = [(i, j) for i in range(m0 + 1) for j in range(i + 1, m0 + 1)]
    targets = [u for e in edges for u in e]
    for v in range(m0 + 1, n):
        chosen: set[int] = set()
        while len(chosen) < m0:
            chosen.add(rng.choice(targets))
        for u in chosen:
            edges.append((u, v))
            targets.extend([u, v])
    return edges


def gen_er(n: int, p: float, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]


def gen_reg(n: int, d: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    for _ in range(10000):
        stubs = [i for i in range(n) for _ in range(d)]
        rng.shuffle(stubs)
        adj = [set() for _ in range(n)]
        ok = True
        for k in range(0, len(stubs), 2):
            u, v = stubs[k], stubs[k + 1]
            if u == v or v in adj[u]:
                ok = False
                break
            adj[u].add(v)
            adj[v].add(u)
        if ok:
            return [(i, j) for i in range(n) for j in adj[i] if j > i]
    raise RuntimeError(f"Failed gen_reg({n}, {d})")


def gen_reg_with_k33(n: int, d: int, seed: int) -> list[tuple[int, int]]:
    """d-regular graph containing an explicit induced K_{3,3} on vertices 0..5."""
    rng = random.Random(seed)
    for _ in range(10000):
        adj = [set() for _ in range(n)]
        for u in range(3):
            for v in range(3, 6):
                adj[u].add(v)
                adj[v].add(u)
        stubs = [i for i in range(6) for _ in range(d - 3)] + [i for i in range(6, n) for _ in range(d)]
        rng.shuffle(stubs)
        ok = True
        for k in range(0, len(stubs), 2):
            u, v = stubs[k], stubs[k + 1]
            if u == v or v in adj[u] or (u < 6 and v < 6):
                ok = False
                break
            adj[u].add(v)
            adj[v].add(u)
        if ok and all(len(adj[i]) == d for i in range(n)):
            return [(i, j) for i in range(n) for j in adj[i] if j > i]
    raise RuntimeError(f"Failed gen_reg_with_k33({n}, {d})")


def gen_reg4_girth5(n: int, seed: int = 1, max_steps: int = 60000) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    for _ in range(1000):
        stubs = [i for i in range(n) for _ in range(4)]
        rng.shuffle(stubs)
        adj = [set() for _ in range(n)]
        ok = True
        for k in range(0, len(stubs), 2):
            u, v = stubs[k], stubs[k + 1]
            if u == v or v in adj[u]:
                ok = False
                break
            adj[u].add(v)
            adj[v].add(u)
        if ok:
            break
    edges = [(u, v) for u in range(n) for v in adj[u] if u < v]

    def bad_score() -> int:
        c3 = sum(len(adj[u] & adj[v]) for u, v in edges) // 3
        c4 = 0
        for u in range(n):
            cnt: dict[int, int] = {}
            for v in adj[u]:
                for w in adj[v]:
                    if w > u:
                        cnt[w] = cnt.get(w, 0) + 1
            for val in cnt.values():
                c4 += val * (val - 1) // 2
        return c3 * 10 + (c4 // 2)

    cur = bad_score()
    for step in range(max_steps):
        if cur == 0:
            return edges
        i = rng.randrange(len(edges))
        j = rng.randrange(len(edges))
        if i == j:
            continue
        u1, v1 = edges[i]
        u2, v2 = edges[j]
        if rng.random() < 0.5:
            u2, v2 = v2, u2
        if len({u1, v1, u2, v2}) < 4 or u2 in adj[u1] or v2 in adj[v1]:
            continue
        adj[u1].remove(v1); adj[v1].remove(u1)
        adj[u2].remove(v2); adj[v2].remove(u2)
        adj[u1].add(u2); adj[u2].add(u1)
        adj[v1].add(v2); adj[v2].add(v1)
        edges[i] = (min(u1, u2), max(u1, u2))
        edges[j] = (min(v1, v2), max(v1, v2))
        nxt = bad_score()
        if nxt <= cur or (step < max_steps * 0.7 and rng.random() < 0.05):
            cur = nxt
        else:
            adj[u1].remove(u2); adj[u2].remove(u1)
            adj[v1].remove(v2); adj[v2].remove(v1)
            adj[u1].add(v1); adj[v1].add(u1)
            adj[u2].add(v2); adj[v2].add(u2)
            edges[i] = (u1, v1)
            edges[j] = (u2, v2)
    raise RuntimeError(f"Failed gen_reg4_girth5({n}, seed={seed})")


def attach_star_periphery(core_n: int, core_edges: list[tuple[int, int]],
                          n_stars: int, seed: int, weighted: bool) -> tuple[int, list[tuple[int, int]], list[int]]:
    """Attach n_stars 2-leaf stars (3 vertices each) to core vertices."""
    rng = random.Random(seed)
    edges = list(core_edges)
    w_core = [rng.randint(3, 10) for _ in range(core_n)] if weighted else [1] * core_n
    w_periph: list[int] = []
    for k in range(n_stars):
        c = (k * 3) % core_n
        idx = core_n + k * 3
        edges.extend([(c, idx), (idx, idx + 1), (idx, idx + 2)])
        if weighted:
            w_periph.extend([rng.randint(1, 3), rng.randint(4, 10), rng.randint(4, 10)])
        else:
            w_periph.extend([1, 1, 1])
    return core_n + 3 * n_stars, edges, w_core + w_periph


def attach_mixed_periphery(core_n: int, core_edges: list[tuple[int, int]],
                           periph_n: int, seed: int, weighted: bool) -> tuple[int, list[tuple[int, int]], list[int]]:
    """Attach 2-leaf stars + trailing branch to core vertices."""
    rng = random.Random(seed)
    edges = list(core_edges)
    n = core_n + periph_n
    weights = [rng.randint(3, 10) for _ in range(core_n)] if weighted else [1] * core_n
    idx = core_n
    while idx < n:
        c = rng.randrange(core_n)
        rem = n - idx
        if rem >= 3:
            h, l1, l2 = idx, idx + 1, idx + 2
            edges.extend([(c, h), (h, l1), (h, l2)])
            weights.extend([rng.randint(1, 3), rng.randint(4, 10), rng.randint(4, 10)] if weighted else [1, 1, 1])
            idx += 3
        elif rem == 2:
            h, l1 = idx, idx + 1
            edges.extend([(c, h), (h, l1)])
            weights.extend([1, 5] if weighted else [1, 1])
            idx += 2
        else:
            edges.append((c, idx))
            weights.append(1)
            idx += 1
    return n, edges, weights


def build_benchmark_suite() -> list[SimpleGraphData]:
    suite: list[SimpleGraphData] = []

    def add(name: str, family: str, n: int, edges: list[tuple[int, int]], weights: list[int]) -> None:
        adj, clean_edges = build_adj(n, edges)
        suite.append(SimpleGraphData(name=name, family=family, n=n, edges=clean_edges, weights=weights, adj=adj))

    # 1. Scale-free / BA non-UDGs (strong K_{1,6} hubs; complete reduction under unrestricted rules)
    e_ba30 = gen_ba(30, 2, seed=1)
    add("ba_n30_m2_unw", "BA_scale_free", 30, e_ba30, [1] * 30)
    add("ba_n30_m2_w", "BA_scale_free", 30, e_ba30, [random.Random(101).randint(1, 10) for _ in range(30)])

    e_ba45 = gen_ba(45, 3, seed=2)
    add("ba_n45_m3_unw", "BA_scale_free", 45, e_ba45, [1] * 45)
    add("ba_n45_m3_w", "BA_scale_free", 45, e_ba45, [random.Random(102).randint(1, 10) for _ in range(45)])

    e_ba60 = gen_ba(60, 3, seed=3)
    add("ba_n60_m3_w", "BA_scale_free", 60, e_ba60, [random.Random(103).randint(1, 10) for _ in range(60)])

    # 2. Moderate Erdos-Renyi non-UDGs (non-empty partial kernels!)
    e_er35 = gen_er(35, 0.22, seed=27)
    add("er_n35_p22_unw", "ER_moderate", 35, e_er35, [1] * 35)
    add("er_n35_p22_w", "ER_moderate", 35, e_er35, [random.Random(527).randint(1, 10) for _ in range(35)])

    e_er45_u = gen_er(45, 0.20, seed=11)
    add("er_n45_p20_unw", "ER_moderate", 45, e_er45_u, [1] * 45)

    e_er45_w = gen_er(45, 0.18, seed=11)
    add("er_n45_p18_w", "ER_moderate", 45, e_er45_w, [random.Random(211).randint(1, 10) for _ in range(45)])

    e_er55_w = gen_er(55, 0.14, seed=9)
    add("er_n55_p14_w", "ER_moderate", 55, e_er55_w, [random.Random(309).randint(1, 10) for _ in range(55)])

    # 3. Core + Periphery Non-UDGs (partial reduction ~40%-53%, non-empty hard non-UDG core)
    c30_g5_s2 = gen_reg4_girth5(30, seed=2)
    n1, e1, w1 = attach_star_periphery(30, c30_g5_s2, 8, seed=202, weighted=True)
    add("core30_periph24_w", "Core_Periphery", n1, e1, w1)

    # 36-vertex periphery (12 stars attached across 30 core vertices) -> 66 -> 31 (xi=53.0%)
    rng_36 = random.Random(202)
    edges_36 = list(c30_g5_s2)
    w_36 = [rng_36.randint(3, 10) for _ in range(30)]
    for k in range(12):
        c = (k * 2) % 30
        idx = 30 + k * 3
        edges_36.extend([(c, idx), (idx, idx + 1), (idx, idx + 2)])
        w_36.extend([rng_36.randint(1, 3), rng_36.randint(4, 10), rng_36.randint(4, 10)])
    add("core30_periph36_w", "Core_Periphery", 66, edges_36, w_36)

    c30_d5_s2 = gen_reg(30, 5, seed=12)
    n3, e3, w3 = attach_mixed_periphery(30, c30_d5_s2, 25, seed=22, weighted=True)
    add("core30d5_periph25_w", "Core_Periphery", n3, e3, w3)

    # 4. Hard Random 4-Regular / 5-Regular Non-UDGs (stress tests, barely reduce)
    e_r4 = gen_reg4_girth5(30, seed=1)
    add("reg4_n30_w", "Hard_Regular", 30, e_r4, [random.Random(101).randint(1, 10) for _ in range(30)])

    e_r5 = gen_reg_with_k33(30, 5, seed=1)
    add("reg5_n30_unw", "Hard_Regular", 30, e_r5, [1] * 30)

    return suite


# ---------- Exact MWIS Solver (SciPy HiGHS MILP) ----------

def solve_mwis_milp(n: int, adj: list[set[int]], weights: list[int], time_limit: float = 30.0) -> dict:
    if n == 0:
        return {"bits": [], "weight": 0, "status": "empty", "proven_optimal": True, "t_sec": 0.0}
    edges = [(i, j) for i in range(n) for j in adj[i] if j > i]
    if not edges:
        bits = [1 if w > 0 else 0 for w in weights]
        return {
            "bits": bits,
            "weight": sum(w for w, b in zip(weights, bits) if b),
            "status": "edgeless_exact",
            "proven_optimal": True,
            "t_sec": 0.0,
        }

    t0 = time.perf_counter()
    c = -np.array(weights, dtype=float)
    A = lil_matrix((len(edges), n), dtype=float)
    for row, (u, v) in enumerate(edges):
        A[row, u] = 1.0
        A[row, v] = 1.0

    res = milp(
        c=c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A.tocsc(), -np.inf, np.ones(len(edges))),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    dt = round(time.perf_counter() - t0, 4)

    if res.x is not None:
        bits = [int(round(v)) for v in res.x]
        conflicts = sum(1 for u, v in edges if bits[u] and bits[v])
        if conflicts == 0:
            val = sum(w for w, b in zip(weights, bits) if b)
            proven = (res.status == 0)
            return {
                "bits": bits,
                "weight": int(val),
                "status": "milp_optimal" if proven else f"milp_feasible_status_{res.status}",
                "proven_optimal": proven,
                "t_sec": dt,
            }

    # Greedy fallback if MILP timed out with no incumbent
    order = sorted(range(n), key=lambda v: (-weights[v] / (1 + len(adj[v])), -weights[v], v))
    bits = [0] * n
    for v in order:
        if all(not bits[u] for u in adj[v]):
            bits[v] = 1
    return {
        "bits": bits,
        "weight": sum(w for w, b in zip(weights, bits) if b),
        "status": f"greedy_fallback_status_{res.status}",
        "proven_optimal": False,
        "t_sec": dt,
    }


def verify_independent_set(n: int, adj: list[set[int]], weights: list[int], bits: list[int]) -> tuple[bool, int, int]:
    if len(bits) != n or any(b not in (0, 1) for b in bits):
        return False, -1, -1
    conflicts = sum(1 for u in range(n) for v in adj[u] if v > u and bits[u] == 1 and bits[v] == 1)
    total_w = sum(w for w, b in zip(weights, bits) if b)
    return (conflicts == 0), conflicts, int(total_w)


# ---------- Subprocess Helpers ----------

def julia_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        JULIA_LOAD_PATH="@;@stdlib",
        JULIA_DEPOT_PATH=UDM_DEPOT,
        JULIA_PKG_PRECOMPILE_AUTO="0",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


def run_julia_helper(args: list[str], timeout: float = 600.0) -> str:
    cmd = [
        JULIA_EXE,
        "--startup-file=no",
        "--compiled-modules=existing",
        "--pkgimages=existing",
        "--threads=1",
        f"--project={UDM_REPO}",
        str(HELPER_JL),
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
        raise RuntimeError(f"Julia helper failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def wait_for_file(path: Path, proc: subprocess.Popen | None = None, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.is_file():
            # Ensure JSON is fully flushed & valid
            try:
                json.loads(path.read_text(encoding="utf-8"))
                return
            except Exception:
                pass
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Process exited ({proc.returncode}) before writing {path}")
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


def run_route1_preserve_udg(metis_path: Path, out_dir: Path) -> dict:
    """Run reduce_and_lift.exe --preserve_udg on G_emb(G) to measure Route 1 kernel size."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kp = out_dir / "r1_kernel"
    out_sol = out_dir / "r1_lifted.sol"
    cmd = [
        str(REDUCE_EXE),
        str(metis_path),
        "--preserve_udg",
        "--gnn_filter=never",
        "--time_limit=5",
        "--seed=0",
        f"--kernel={kp}",
        f"--output={out_sol}",
    ]
    env = dict(os.environ, OMP_NUM_THREADS="2")
    t0 = time.perf_counter()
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
        ready_path = out_dir / "r1_kernel.ready.json"
        wait_for_file(ready_path, proc=proc, timeout=60.0)
        t_red = round(time.perf_counter() - t0, 4)
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        # Close/terminate cleanly since Route 1 only measures kernel size on G_emb(G)
        if not ready.get("awaiting_external_solution", False):
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=30.0)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        return {
            "n_k_route1": int(ready["kernel_vertices"]),
            "m_k_route1": int(ready["kernel_edges"]),
            "offset_route1": int(ready["offset"]),
            "t_reduce_route1_sec": t_red,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def main() -> None:
    if not REDUCE_EXE.is_file():
        raise FileNotFoundError(f"Missing executable: {REDUCE_EXE}")
    if RUNS_ROOT.exists():
        shutil.rmtree(RUNS_ROOT)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Generating 15 TRUE NON-UDG graphs & solving exact ground truth ===")
    suite = build_benchmark_suite()
    inst_records: dict[str, dict] = {}
    for g in suite:
        witness = find_non_udg_witness(g.n, g.adj)
        gt = solve_mwis_milp(g.n, g.adj, g.weights, time_limit=30.0)
        if not gt["proven_optimal"]:
            raise RuntimeError(f"Ground truth MILP did not prove optimality on {g.name}: {gt}")
        idir = RUNS_ROOT / g.name
        idir.mkdir(parents=True, exist_ok=True)
        orig_metis = idir / "orig.metis"
        write_metis(orig_metis, g.n, g.adj, g.weights)
        m_orig = len(g.edges)
        inst_records[g.name] = {
            "graph": g,
            "dir": idir,
            "orig_metis": orig_metis,
            "m_orig": m_orig,
            "witness": witness,
            "exact_orig_opt": gt["weight"],
            "exact_orig_t_sec": gt["t_sec"],
        }
        print(
            f"  {g.name:22s} | n={g.n:2d} m={m_orig:3d} | witness={witness['type']:18s} | "
            f"exact_opt={gt['weight']:4d} ({gt['t_sec']:.3f}s)"
        )

    # Keep all live unrestricted reduce_and_lift.exe processes inside try...finally
    live_procs: dict[str, subprocess.Popen] = {}
    try:
        print("\n=== Step 2: Launching Route 2 unrestricted reduce_and_lift.exe on all 15 graphs ===")
        embed_jobs: list[str] = []
        for g in suite:
            rec = inst_records[g.name]
            r2_dir = rec["dir"] / "route2"
            r2_dir.mkdir(parents=True, exist_ok=True)
            kprefix = r2_dir / "k_orig"
            lifted_sol = r2_dir / "lifted.sol"
            log_path = r2_dir / "reduce_and_lift.log"
            cmd = [
                str(REDUCE_EXE),
                str(rec["orig_metis"]),
                "--gnn_filter=never",
                "--reduction_config=no_gnn_reductions",
                "--time_limit=5",
                "--seed=0",
                f"--kernel={kprefix}",
                f"--output={lifted_sol}",
            ]
            env = dict(os.environ, OMP_NUM_THREADS="1")
            lf = log_path.open("w", encoding="utf-8")
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=lf,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            rec["r2_dir"] = r2_dir
            rec["r2_kprefix"] = kprefix
            rec["r2_lifted_sol"] = lifted_sol
            rec["r2_log_fh"] = lf
            live_procs[g.name] = proc

            # Wait immediately for k_orig.ready.json (zero CPU contention; process blocks on stdin)
            ready_path = r2_dir / "k_orig.ready.json"
            wait_for_file(ready_path, proc=proc, timeout=60.0)
            t_red = round(time.perf_counter() - t0, 4)
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            nk = int(ready["kernel_vertices"])
            mk = int(ready["kernel_edges"])
            off = int(ready["offset"])
            rec["n_k_orig"] = nk
            rec["m_k_orig"] = mk
            rec["offset_orig"] = off
            rec["t_reduce_orig_sec"] = t_red
            rec["xi_orig_pct"] = round(100.0 * (g.n - nk) / g.n, 2)

            # Always schedule direct Route 0 embedding of G
            r0_prefix = rec["dir"] / "route0_direct" / "g_emb_direct"
            rec["r0_prefix"] = r0_prefix
            embed_jobs.append(f"{g.name}__direct\t{rec['orig_metis']}\t{r0_prefix}\t22")

            if nk == 0:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
                code = proc.wait(timeout=30.0)
                if code != 0:
                    raise RuntimeError(f"Route 2 empty-kernel lift failed for {g.name} (code={code})")
                rec["k_orig_weights"] = []
                rec["k_weight_ratio"] = 1.0
                rec["n_emb_route2"] = 0
                rec["m_emb_route2"] = 0
                rec["grid_route2"] = "0x0"
                rec["w_ratio_route2"] = 0.0
                rec["milp_route2_status"] = "empty_kernel"
                rec["t_milp_route2_sec"] = 0.0
                rec["decode_orig_valid"] = True
                print(f"  {g.name:22s} | {g.n:2d} -> nk= 0 (100.0% reduced, off={off}) [lifted automatically]")
            else:
                k_metis = r2_dir / "k_orig.kernel_graph"
                kn, km, kw, kadj = read_metis(k_metis)
                assert kn == nk and km == mk
                rec["k_orig_metis"] = k_metis
                rec["k_orig_weights"] = kw
                rec["k_orig_adj"] = kadj
                rec["k_weight_ratio"] = round(max(kw) / min(kw), 4)
                r2_emb_prefix = r2_dir / "g_emb_k"
                rec["r2_emb_prefix"] = r2_emb_prefix
                embed_jobs.append(f"{g.name}__route2\t{k_metis}\t{r2_emb_prefix}\t22")
                print(
                    f"  {g.name:22s} | {g.n:2d} -> nk={nk:2d} mk={mk:3d} "
                    f"(xi={rec['xi_orig_pct']:5.1f}%, k_w_ratio={rec['k_weight_ratio']:.2f}, off={off}) [waiting]"
                )

        print(f"\n=== Step 3: Running ONE batched Julia embed ({len(embed_jobs)} graphs: Route 0 + Route 2) ===")
        embed_tsv = RUNS_ROOT / "batch_embed_jobs.tsv"
        embed_summary_json = RUNS_ROOT / "batch_embed_summary.json"
        embed_tsv.write_text("\n".join(embed_jobs) + "\n", encoding="utf-8")
        out_emb = run_julia_helper(["--batch-embed", str(embed_tsv), str(embed_summary_json)], timeout=600.0)
        for ln in out_emb.splitlines():
            if ln.startswith("[embed]"):
                print(" ", ln)
        embed_summary = json.loads(embed_summary_json.read_text(encoding="utf-8"))

        print("\n=== Step 4: Route 1 (--preserve_udg on G_emb(G)) & Route 2 MILP Solve on G_emb(K_orig) ===")
        decode_jobs: list[str] = []
        for g in suite:
            rec = inst_records[g.name]
            d_info = embed_summary[f"{g.name}__direct"]
            rec["n_emb_direct"] = int(d_info["n_emb"])
            rec["m_emb_direct"] = int(d_info["m_emb"])
            rec["grid_direct"] = f"{d_info['grid_rows']}x{d_info['grid_cols']}"
            rec["w_ratio_direct"] = float(d_info["emb_weight_ratio"])
            rec["t_map_direct_sec"] = float(d_info["t_map_sec"])

            # Route 1: --preserve_udg on G_emb(G)
            r1 = run_route1_preserve_udg(Path(str(rec["r0_prefix"]) + ".metis"), rec["dir"] / "route1_preserve_udg")
            rec.update(r1)
            rec["xi_route1_pct"] = round(100.0 * (rec["n_emb_direct"] - rec["n_k_route1"]) / rec["n_emb_direct"], 2)

            if rec["n_k_orig"] > 0:
                k_info = embed_summary[f"{g.name}__route2"]
                rec["n_emb_route2"] = int(k_info["n_emb"])
                rec["m_emb_route2"] = int(k_info["m_emb"])
                rec["grid_route2"] = f"{k_info['grid_rows']}x{k_info['grid_cols']}"
                rec["w_ratio_route2"] = float(k_info["emb_weight_ratio"])
                rec["t_map_route2_sec"] = float(k_info["t_map_sec"])

                emb_metis = Path(str(rec["r2_emb_prefix"]) + ".metis")
                en, em, ew, eadj = read_metis(emb_metis)
                sol = solve_mwis_milp(en, eadj, ew, time_limit=60.0)
                emb_sol_path = rec["r2_dir"] / "emb_sol.txt"
                emb_sol_path.write_text("\n".join(str(b) for b in sol["bits"]) + "\n", encoding="utf-8")
                rec["t_milp_route2_sec"] = sol["t_sec"]
                rec["milp_route2_status"] = sol["status"]
                rec["milp_route2_proven"] = sol["proven_optimal"]
                rec["emb_sol_weight"] = sol["weight"]

                ksol_path = rec["r2_dir"] / "k_sol.txt"
                dec_rep_path = rec["r2_dir"] / "decode_report.json"
                map_jls = Path(str(rec["r2_emb_prefix"]) + ".mapping.jls")
                decode_jobs.append(f"{g.name}\t{map_jls}\t{emb_sol_path}\t{ksol_path}\t{dec_rep_path}")
                rec["r2_ksol_path"] = ksol_path
                rec["r2_decode_report"] = dec_rep_path
                print(
                    f"  {g.name:22s} | R0_emb={rec['n_emb_direct']:4d} | R1_k={rec['n_k_route1']:4d} | "
                    f"R2_emb={rec['n_emb_route2']:4d} | MILP={sol['status']} ({sol['t_sec']:.3f}s)"
                )
            else:
                print(
                    f"  {g.name:22s} | R0_emb={rec['n_emb_direct']:4d} | R1_k={rec['n_k_route1']:4d} | "
                    f"R2_emb=   0 | [complete reduction]"
                )

        if decode_jobs:
            print(f"\n=== Step 5: Running ONE batched Julia decode ({len(decode_jobs)} kernels) ===")
            decode_tsv = RUNS_ROOT / "batch_decode_jobs.tsv"
            decode_summary_json = RUNS_ROOT / "batch_decode_summary.json"
            decode_tsv.write_text("\n".join(decode_jobs) + "\n", encoding="utf-8")
            out_dec = run_julia_helper(["--batch-decode", str(decode_tsv), str(decode_summary_json)], timeout=300.0)
            for ln in out_dec.splitlines():
                if ln.startswith("[decode]"):
                    print(" ", ln)
            decode_summary = json.loads(decode_summary_json.read_text(encoding="utf-8"))
        else:
            decode_summary = {}

        print("\n=== Step 6: Feeding decoded kernel solutions to live reduce_and_lift.exe & verifying ===")
        for g in suite:
            rec = inst_records[g.name]
            skip_lift = False
            if rec["n_k_orig"] > 0:
                drep = decode_summary[g.name]
                rec["decode_orig_valid"] = bool(drep["orig_valid"])
                rec["decode_emb_valid"] = bool(drep["emb_valid"])
                rec["decode_weight_identity_match"] = bool(drep["weight_identity_match"])
                proc = live_procs[g.name]
                if not drep["orig_valid"]:
                    skip_lift = True
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                else:
                    assert proc.stdin is not None
                    proc.stdin.write(str(rec["r2_ksol_path"]) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    code = proc.wait(timeout=30.0)
                    if code != 0:
                        raise RuntimeError(f"Lift failed for {g.name} (exit={code})")

            if skip_lift:
                indep_ok, conflicts, lifted_w = False, -1, -1
                exact_ok = False
            else:
                lifted_bits = read_solution_vec(rec["r2_lifted_sol"])
                indep_ok, conflicts, lifted_w = verify_independent_set(g.n, g.adj, g.weights, lifted_bits)
                exact_ok = indep_ok and (lifted_w == rec["exact_orig_opt"])
            rec["lifted_independent"] = indep_ok
            rec["lifted_conflicts"] = conflicts
            rec["lifted_weight"] = lifted_w
            rec["exact_recovery_ok"] = exact_ok
            rec["atom_saving_pct"] = round(100.0 * (1.0 - rec["n_emb_route2"] / rec["n_emb_direct"]), 2)
            rec["expected_quadratic_ratio"] = round((rec["n_k_orig"] / g.n) ** 2, 4)
            rec["actual_emb_ratio"] = round(rec["n_emb_route2"] / rec["n_emb_direct"], 4)
            print(
                f"  {g.name:22s} | indep={indep_ok} | lifted_w={lifted_w:4d} vs exact={rec['exact_orig_opt']:4d} | "
                f"exact_ok={exact_ok} | saving={rec['atom_saving_pct']:6.2f}%",
                flush=True,
            )
    finally:
        for name, proc in live_procs.items():
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            fh = inst_records[name].get("r2_log_fh")
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

    # Step 7: Verify --prepare-only compatibility with 全流程测试/src/workflow.py
    print("\n=== Step 7: Verifying 全流程测试/src/workflow.py --prepare-only on one compact Route 2 King's-grid gadget ===")
    nonempty_cands = [
        inst_records[g.name] for g in suite
        if 0 < inst_records[g.name]["n_k_orig"] < g.n
    ]
    prep_target = min(nonempty_cands, key=lambda r: r["n_emb_route2"])
    prep_g = prep_target["graph"]
    prep_out = RUNS_ROOT / f"e2e_prepare_check__{prep_g.name}"
    if prep_out.exists():
        shutil.rmtree(prep_out)
    emb_prefix = Path(str(prep_target["r2_emb_prefix"]))
    prep_cmd = [
        sys.executable,
        str(WORKFLOW_PY),
        "--prepare-only",
        "--graph", str(emb_prefix) + ".metis",
        "--coords", str(emb_prefix) + ".coords.tsv",
        "--rb", "1.5",
        "--out-dir", str(prep_out),
    ]
    prep_proc = subprocess.run(prep_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120.0)
    auto_res_path = prep_out / "auto_result.json"
    auto_res = json.loads(auto_res_path.read_text(encoding="utf-8")) if auto_res_path.is_file() else {}
    workflow_prepare_check = {
        "instance": prep_g.name,
        "n_emb_route2": prep_target["n_emb_route2"],
        "exit_code": prep_proc.returncode,
        "status": auto_res.get("status"),
        "out_dir": str(prep_out),
        "udg_verified": (prep_proc.returncode == 0 and auto_res.get("status") == "prepared"),
    }
    print(
        f"  workflow.py --prepare-only on {prep_g.name} (n_emb={prep_target['n_emb_route2']}): "
        f"exit={prep_proc.returncode}, status={auto_res.get('status')}"
    )

    # Save CSV and JSON summaries
    summary_rows: list[dict] = []
    for g in suite:
        r = inst_records[g.name]
        summary_rows.append({
            "instance": g.name,
            "family": g.family,
            "non_udg_witness": r["witness"]["type"],
            "n_orig": g.n,
            "m_orig": r["m_orig"],
            "exact_orig_opt": r["exact_orig_opt"],
            "n_k_orig": r["n_k_orig"],
            "m_k_orig": r["m_k_orig"],
            "xi_orig_pct": r["xi_orig_pct"],
            "offset_orig": r["offset_orig"],
            "k_weight_ratio": r["k_weight_ratio"],
            "n_emb_direct": r["n_emb_direct"],
            "m_emb_direct": r["m_emb_direct"],
            "grid_direct": r["grid_direct"],
            "w_ratio_direct": r["w_ratio_direct"],
            "n_k_route1": r["n_k_route1"],
            "m_k_route1": r["m_k_route1"],
            "xi_route1_pct": r["xi_route1_pct"],
            "n_emb_route2": r["n_emb_route2"],
            "m_emb_route2": r["m_emb_route2"],
            "grid_route2": r["grid_route2"],
            "w_ratio_route2": r["w_ratio_route2"],
            "atom_saving_pct": r["atom_saving_pct"],
            "expected_quadratic_ratio": r["expected_quadratic_ratio"],
            "actual_emb_ratio": r["actual_emb_ratio"],
            "t_reduce_orig_sec": r["t_reduce_orig_sec"],
            "t_milp_route2_sec": r["t_milp_route2_sec"],
            "milp_route2_status": r["milp_route2_status"],
            "decode_orig_valid": r["decode_orig_valid"],
            "lifted_independent": r["lifted_independent"],
            "lifted_weight": r["lifted_weight"],
            "exact_recovery_ok": r["exact_recovery_ok"],
        })

    csv_path = HERE / "route2_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = HERE / "route2_summary.json"
    json_payload = {
        "pipeline": "Route 2: Unrestricted Reduce First -> UnitDiskMapping Weighted King's-Grid Gadget -> Solve -> Double-Lift",
        "reduce_exe": str(REDUCE_EXE),
        "helper_jl": str(HELPER_JL),
        "workflow_prepare_check": workflow_prepare_check,
        "results": summary_rows,
        "witnesses": {g.name: inst_records[g.name]["witness"] for g in suite},
    }
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
