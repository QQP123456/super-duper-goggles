#!/usr/bin/env python3
"""Check all n=7 locally irreducible graphs and small n=8 non-UDG irreducible candidates."""
from __future__ import annotations
import itertools
import time
from scout_kernels import is_local_irreducible, check_udg_optimization, has_induced_k23, has_induced_k16, make_graph, canon_key

def scan_n7_all():
    # Enumerate n=7 graphs with min_deg >= 3 efficiently via backtracking on vertex degrees or checking masks?
    # Better: generate graphs with n=7 by adding edges per vertex? Or iterate 2^21 = 2,097,152 masks?
    # Wait: in Python, 2^21 with bitmask neighbor masks is fast (~3s)!
    # Let's represent adj[i] as a 7-bit int!
    t0 = time.perf_counter()
    pairs = list(itertools.combinations(range(7), 2))
    # Precompute pair -> bit for u and v
    # Actually we can recurse over vertices 0..6, choosing neighbors of v among >v such that deg(v) >= 3!
    # At v=0: choose >=3 neighbors from 1..6 (sum_{k=3}^6 C(6,k) = 42 choices)
    # That prunes 99% immediately!
    seen = set()
    irred_classes = []

    def backtrack(v: int, adj_mask: list[int]):
        if v == 7:
            # Check local irreducibility using bitmasks!
            # Check simplicial
            for u in range(7):
                nu = adj_mask[u]
                # is nu a clique? For each w in nu, (nu & ~ (1<<w)) must be subset of adj_mask[w]
                is_clq = True
                tmp = nu
                while tmp:
                    lsb = tmp & -tmp
                    w = lsb.bit_length() - 1
                    tmp ^= lsb
                    if (nu ^ lsb) & ~adj_mask[w]:
                        is_clq = False
                        break
                if is_clq:
                    return
            # Check twins and domination
            for a in range(7):
                na = adj_mask[a]
                ca = na | (1 << a)
                for b in range(a + 1, 7):
                    nb = adj_mask[b]
                    cb = nb | (1 << b)
                    if na == nb or ca == cb:
                        return
                    if (ca & cb) == ca or (ca & cb) == cb:
                        return
            # Connected check
            vis = 1
            q = 1
            while q:
                lsb = q & -q
                u = lsb.bit_length() - 1
                q ^= lsb
                nxt = adj_mask[u] & ~vis
                vis |= nxt
                q |= nxt
            if vis != 127:
                return
            # Dedup by canon_key
            adj = [{j for j in range(7) if (adj_mask[i] >> j) & 1} for i in range(7)]
            sig = canon_key(7, adj)
            if sig not in seen:
                seen.add(sig)
                edges = [(i, j) for i in range(7) for j in range(i + 1, 7) if (adj_mask[i] >> j) & 1]
                irred_classes.append((edges, adj))
            return

        cur = adj_mask[v]
        cur_deg = cur.bit_count()
        rem = 6 - v
        need = max(0, 3 - cur_deg)
        if rem < need:
            return
        # Check if any already-decided vertex u < v? No, only u > v can gain edges, so check future feasibility for w > v:
        # Vertex w > v can get at most (6 - v) more edges from v..6.
        for add_mask in range(1 << rem):
            if add_mask.bit_count() < need:
                continue
            # apply edges (v, v+1+k)
            new_adj = adj_mask.copy()
            v_add = 0
            ok = True
            for k in range(rem):
                if (add_mask >> k) & 1:
                    w = v + 1 + k
                    v_add |= (1 << w)
                    new_adj[w] |= (1 << v)
            new_adj[v] |= v_add
            # Check if any w > v now cannot reach deg 3
            rem_after = 6 - (v + 1)
            for w in range(v + 1, 7):
                if new_adj[w].bit_count() + (6 - v) - 1 < 3:
                    # Wait: vertex w can still get edges from (v+1 .. w-1) and (w+1 .. 6), total (6 - (v+1)) potential edges!
                    if new_adj[w].bit_count() + rem_after < 3:
                        ok = False
                        break
            if ok:
                backtrack(v + 1, new_adj)

    backtrack(0, [0] * 7)
    print(f"n=7 exhaustive backtracking took {time.perf_counter()-t0:.2f}s, found {len(irred_classes)} signature classes")
    non_udg = []
    for edges, adj in irred_classes:
        k23 = has_induced_k23(7, adj)
        k16 = has_induced_k16(7, adj)
        is_udg, margin, loss = check_udg_optimization(7, adj, restarts=30)
        if not is_udg:
            non_udg.append((len(edges), k23, k16, margin, loss, edges))
    print(f"Non-UDG locally irreducible n=7 graphs: {len(non_udg)}")
    for m, k23, k16, margin, loss, edges in sorted(non_udg):
        print(f"  n=7 m={m:2d} k23={k23} k16={k16} margin={margin:+.5f} loss={loss:.2e} edges={edges}")

    # Also build an 8-vertex K1,6-containing irreducible graph!
    # Wait: K1,6 has 7v (0 center, 1..6 leaves). If we add vertex 7, can leaves have deg>=3?
    # Each leaf only connects to 0 and 7 => deg=2 < 3! So K1,6 needs >= 2 extra vertices (9v) to have min_deg >= 3!
    # What about 8v containing K_{3,3} or K_{2,3}?
    # Take K_{3,3} on {0,1,2} x {3,4,5}, add 6,7 to break false twins!
    # E.g., 6 connected to {0, 3, 7}, 7 connected to {1, 4, 6}, plus (6, 2)? Let's test a few 8v extensions!
    print("\n=== Testing 8v locally irreducible non-UDG candidates ===")
    cand8 = [
        # K33 + {6,7} breaking all twins
        ("8v_k33_ext1", [(a, b) for a in (0, 1, 2) for b in (3, 4, 5)] + [(0, 6), (3, 6), (1, 7), (4, 7), (6, 7), (2, 6), (5, 7)]),
        ("8v_k33_ext2", [(a, b) for a in (0, 1, 2) for b in (3, 4, 5)] + [(0, 6), (1, 6), (3, 6), (1, 7), (2, 7), (4, 7), (6, 7)]),
        # 7v_m12 + vertex 7 connected to (1, 3, 5)
        ("8v_k23_ext", [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (0, 5), (2, 5), (4, 5), (2, 6), (3, 6), (5, 6), (1, 7), (3, 7), (5, 7)]),
        # 9v K1,6 irreducible (center 0, leaves 1..6, extra 7,8,9? Let's test 9v with 7,8)
        ("9v_k16_ext", [(0, i) for i in range(1, 7)] + [(1, 7), (2, 7), (3, 7), (4, 7), (3, 8), (4, 8), (5, 8), (6, 8), (1, 9), (2, 9), (5, 9), (6, 9), (7, 8), (8, 9), (7, 9)]),
    ]
    for name, edges in cand8:
        n = max(max(u, v) for u, v in edges) + 1
        adj = make_graph(n, edges)
        irred, reason = is_local_irreducible(n, adj)
        k23 = has_induced_k23(n, adj)
        k16 = has_induced_k16(n, adj)
        is_udg, margin, loss = check_udg_optimization(n, adj, restarts=35)
        print(f"  {name:12s} n={n} m={len(edges):2d} irred={str(irred):5s} ({reason:15s}) k23={str(k23):5s} k16={str(k16):5s} udg={str(is_udg):5s} margin={margin:+.5f}")

if __name__ == "__main__":
    scan_n7_all()
