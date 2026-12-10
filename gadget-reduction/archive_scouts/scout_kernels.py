#!/usr/bin/env python3
"""Scout small non-UDG irreducible kernels (5-8v) for Plan A."""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, differential_evolution


def is_local_irreducible(n: int, adj: list[set[int]]) -> tuple[bool, str]:
    """Check:
    - connected
    - min_deg >= 3
    - no simplicial vertex (N(v) is not a clique)
    - no neighborhood domination N[u] subseteq N[v]
    - no false twins N(u) == N(v) or true twins N[u] == N[v]
    """
    # Connected
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    if len(seen) != n:
        return False, "disconnected"

    # min_deg >= 3
    min_d = min(len(adj[u]) for u in range(n))
    if min_d < 3:
        return False, f"min_deg={min_d}<3"

    # simplicial vertex: N(v) is a clique
    for v in range(n):
        nbrs = list(adj[v])
        is_clique = True
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                if nbrs[j] not in adj[nbrs[i]]:
                    is_clique = False
                    break
            if not is_clique:
                break
        if is_clique:
            return False, f"simplicial(v={v})"

    # twins & domination
    for u in range(n):
        nu = adj[u]
        cu = nu | {u}
        for v in range(u + 1, n):
            nv = adj[v]
            cv = nv | {v}
            if nu == nv:
                return False, f"false_twin({u},{v})"
            if cu == cv:
                return False, f"true_twin({u},{v})"
            if cu <= cv:
                return False, f"dom({u} in {v})"
            if cv <= cu:
                return False, f"dom({v} in {u})"

    return True, "irreducible"


def check_udg_optimization(n: int, adj: list[set[int]], restarts: int = 40, seed: int = 42):
    """Try hard to find a UDG realization with margin (edges <= 1.0 - eps or <= 1.0, non-edges > 1.0).
    Returns (is_udg_found, best_margin, best_loss).
    We maximize margin: min_{non-edge} d - max_{edge} d.
    If there exists a layout with max_{edge} d < min_{non-edge} d, then scaling puts threshold at 1.0 -> exact UDG!
    """
    rng = np.random.default_rng(seed)
    ii, jj = np.triu_indices(n, 1)
    is_edge = np.array([int(j) in adj[int(i)] for i, j in zip(ii, jj)], dtype=bool)

    def margin_loss(flat):
        pos = flat.reshape(n, 2)
        delta = pos[ii] - pos[jj]
        d = np.sqrt(np.sum(delta * delta, axis=1) + 1e-16)
        # Want max_edge < 1 - eps and min_non_edge > 1 + eps, or simply:
        # minimize sum(relu(d[edge] - 0.98)^2) + sum(relu(1.02 - d[~edge])^2) + collision
        e_viol = np.maximum(d[is_edge] - 0.98, 0.0)
        ne_viol = np.maximum(1.02 - d[~is_edge], 0.0)
        col = np.maximum(0.1 - d, 0.0)
        return float(np.sum(e_viol**2) + np.sum(ne_viol**2) + 0.1 * np.sum(col**2))

    best_margin = -1e9
    best_loss = 1e9

    for r in range(restarts):
        x0 = rng.normal(scale=0.8, size=2 * n)
        res = minimize(margin_loss, x0, method="BFGS", options={"maxiter": 400, "gtol": 1e-10})
        pos = res.x.reshape(n, 2)
        delta = pos[ii] - pos[jj]
        d = np.sqrt(np.sum(delta * delta, axis=1))
        max_e = float(np.max(d[is_edge])) if np.any(is_edge) else 0.0
        min_ne = float(np.min(d[~is_edge])) if np.any(~is_edge) else 1e9
        margin = min_ne - max_e
        if margin > best_margin:
            best_margin = margin
        if res.fun < best_loss:
            best_loss = float(res.fun)
        if margin > 1e-5:
            return True, margin, best_loss

    # Also try differential evolution for small n <= 8
    bounds = [(-2.5, 2.5)] * (2 * n)
    de = differential_evolution(margin_loss, bounds, seed=seed, maxiter=150, popsize=12, tol=1e-8)
    pos = de.x.reshape(n, 2)
    delta = pos[ii] - pos[jj]
    d = np.sqrt(np.sum(delta * delta, axis=1))
    max_e = float(np.max(d[is_edge])) if np.any(is_edge) else 0.0
    min_ne = float(np.min(d[~is_edge])) if np.any(~is_edge) else 1e9
    margin = min_ne - max_e
    best_margin = max(best_margin, margin)
    best_loss = min(best_loss, float(de.fun))
    return (best_margin > 1e-5), best_margin, best_loss


def has_induced_k23(n: int, adj: list[set[int]]) -> bool:
    for a, b in itertools.combinations(range(n), 2):
        if b in adj[a]:
            continue
        common = list(adj[a] & adj[b])
        if len(common) < 3:
            continue
        for c1, c2, c3 in itertools.combinations(common, 3):
            if c2 not in adj[c1] and c3 not in adj[c1] and c3 not in adj[c2]:
                return True
    return False


def has_induced_k16(n: int, adj: list[set[int]]) -> bool:
    for c in range(n):
        if len(adj[c]) < 6:
            continue
        for leaves in itertools.combinations(adj[c], 6):
            ok = True
            for i in range(6):
                for j in range(i + 1, 6):
                    if leaves[j] in adj[leaves[i]]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return True
    return False


def make_graph(n: int, edges: list[tuple[int, int]]) -> list[set[int]]:
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    return adj


def canon_key(n: int, adj: list[set[int]]):
    # Simple degree-sequence + sorted-neighbor-degree invariant for fast dedup (not exact iso, good enough for small scan)
    degs = sorted(len(adj[i]) for i in range(n))
    sig = tuple(sorted((len(adj[i]), tuple(sorted(len(adj[j]) for j in adj[i]))) for i in range(n)))
    return (tuple(degs), sig)


def main():
    candidates = []

    # Famous candidates
    # 1. K_{2,3}
    k23_e = [(a, b) for a in (0, 1) for b in (2, 3, 4)]
    candidates.append(("k23", 5, k23_e))

    # 2. K_{3,3}
    k33_e = [(a, b) for a in (0, 1, 2) for b in (3, 4, 5)]
    candidates.append(("k33", 6, k33_e))

    # 3. K_{3,3} - e
    candidates.append(("k33_minus_e", 6, k33_e[:-1]))

    # 4. K_{1,6}
    k16_e = [(0, i) for i in range(1, 7)]
    candidates.append(("k16", 7, k16_e))

    # 5. W_6 (C6 + hub)
    w6_e = [(0, i) for i in range(1, 7)] + [(i, 1 + (i % 6)) for i in range(1, 7)]
    candidates.append(("wheel_w6", 7, w6_e))

    # 6. W_7 (C7 + hub)
    w7_e = [(0, i) for i in range(1, 8)] + [(i, 1 + (i % 7)) for i in range(1, 8)]
    candidates.append(("wheel_w7", 8, w7_e))

    # 7. Petersen (10v, 15e)
    pet_e = [(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)] + [(i, 5 + i) for i in range(5)]
    candidates.append(("petersen", 10, pet_e))

    print("=== Famous Candidates ===")
    for name, n, edges in candidates:
        adj = make_graph(n, edges)
        irred, reason = is_local_irreducible(n, adj)
        k23 = has_induced_k23(n, adj)
        k16 = has_induced_k16(n, adj)
        is_udg, margin, loss = check_udg_optimization(n, adj, restarts=50)
        print(f"{name:14s} n={n:2d} m={len(edges):2d} irred={str(irred):5s} ({reason:18s}) k23={str(k23):5s} k16={str(k16):5s} udg={str(is_udg):5s} margin={margin:+.5f} loss={loss:.2e}")

    # Exhaustive check on n=6 (only 2^15 = 32768 graphs! Can check ALL!)
    print("\n=== Exhaustive n=6 scan (all 32768 graphs) ===")
    all_pairs_6 = list(itertools.combinations(range(6), 2))
    seen_sigs = set()
    n6_irred = []
    for mask in range(1 << 15):
        edges = [all_pairs_6[k] for k in range(15) if (mask >> k) & 1]
        if len(edges) < 9:  # min_deg >= 3 => m >= 9
            continue
        adj = make_graph(6, edges)
        irred, _ = is_local_irreducible(6, adj)
        if not irred:
            continue
        sig = canon_key(6, adj)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        k23 = has_induced_k23(6, adj)
        is_udg, margin, loss = check_udg_optimization(6, adj, restarts=30)
        n6_irred.append((len(edges), k23, is_udg, margin, loss, edges))
    for m, k23, is_udg, margin, loss, edges in sorted(n6_irred):
        print(f"n=6 m={m:2d} k23={str(k23):5s} udg={str(is_udg):5s} margin={margin:+.5f} loss={loss:.2e} edges={edges}")

    # Sample/search n=7 (2^21 = 2,097,152 graphs, or enumerate with min_deg >= 3 and induced K2,3!)
    print("\n=== Exhaustive n=7 containing induced K2,3 (0,1 vs 2,3,4) with irred ===")
    # Fix induced K2,3 on {0,1} x {2,3,4}:
    # Edges among {0..4} are fixed: (0,2),(0,3),(0,4),(1,2),(1,3),(1,4).
    # Remaining pairs involving 5 or 6: (5,i) for i in 0..4 (5 pairs), (6,i) for i in 0..4 (5 pairs), (5,6) (1 pair) => 2^11 = 2048!
    fixed_e = [(a, b) for a in (0, 1) for b in (2, 3, 4)]
    rem_pairs = [(i, 5) for i in range(5)] + [(i, 6) for i in range(5)] + [(5, 6)]
    seen7 = set()
    n7_found = []
    for mask in range(1 << len(rem_pairs)):
        edges = fixed_e + [rem_pairs[k] for k in range(len(rem_pairs)) if (mask >> k) & 1]
        adj = make_graph(7, edges)
        irred, _ = is_local_irreducible(7, adj)
        if not irred:
            continue
        sig = canon_key(7, adj)
        if sig in seen7:
            continue
        seen7.add(sig)
        is_udg, margin, loss = check_udg_optimization(7, adj, restarts=30)
        n7_found.append((len(edges), is_udg, margin, loss, edges))
    print(f"Found {len(n7_found)} distinct signature-classes of n=7 irred with induced K2,3:")
    for m, is_udg, margin, loss, edges in sorted(n7_found)[:15]:
        print(f"n=7 m={m:2d} udg={str(is_udg):5s} margin={margin:+.5f} loss={loss:.2e} edges={edges}")


if __name__ == "__main__":
    main()
