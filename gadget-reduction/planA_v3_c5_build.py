#!/usr/bin/env python3
r"""
planA_v3_c5_build.py

Mines an authentic 2-connected, leaf-free (min_deg = 2) random Erdos-Renyi
non-UDG (verified induced K_{2,3} witness) whose pure local MWIS reduction
(NO tiny_solver, NO struction) yields an irreducible 5-vertex weighted odd-cycle
C_5 kernel (distinct from K_{2,3}) via edge-preserving pure-local rules
(enable_fold2=False, 0 fold2 rules) and a unique exact C_5 optimum (gap >= 2).

Exports METIS + JSON into D:\Desktop\DATA\gadget-runs\planA_v3_c5\ and
D:\Desktop\code\super-duper-goggles\gadget-reduction\planA_v3_c5\.
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import planA_local_reducer as plr  # noqa: E402


def write_metis(path: Path, n: int, edges: list[tuple[int, int]], weights: list[int]) -> None:
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    m = sum(len(a) for a in adj) // 2
    lines = [f"{n} {m} 10"]
    for i in range(n):
        nbrs = " ".join(str(v + 1) for v in sorted(adj[i]))
        lines.append(f"{weights[i]} {nbrs}".strip())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def is_2_connected(n: int, adj: list[set[int]]) -> bool:
    for skip in range(n):
        start = 1 if skip == 0 else 0
        seen = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v != skip and v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(seen) != n - 1:
            return False
    return True


def find_induced_k23(n: int, adj: list[set[int]]) -> tuple[list[int], list[int]] | None:
    for a, b in itertools.combinations(range(n), 2):
        if b in adj[a]:
            continue
        common = [c for c in (adj[a] & adj[b])]
        if len(common) < 3:
            continue
        for c1, c2, c3 in itertools.combinations(common, 3):
            if c2 not in adj[c1] and c3 not in adj[c1] and c3 not in adj[c2]:
                return [a, b], [c1, c2, c3]
    return None


def is_c5_and_cycle_order(n: int, edges: list[tuple[int, int]]) -> list[int] | None:
    if n != 5 or len(edges) != 5:
        return None
    adj = [set() for _ in range(5)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    if any(len(a) != 2 for a in adj):
        return None
    # Walk canonical cycle 0 -> ...
    order = [0]
    prev = -1
    cur = 0
    for _ in range(4):
        nxts = [v for v in sorted(adj[cur]) if v != prev]
        nxt = nxts[0]
        if nxt in order:
            return None
        order.append(nxt)
        prev, cur = cur, nxt
    if order[0] not in adj[order[-1]]:
        return None
    return order


def count_exact_optima(n: int, edges: list[tuple[int, int]], weights: list[int]) -> tuple[int, int, int, list[int]]:
    adj, _ = plr.build_adj(n, edges)
    adj_mask = [0] * n
    for u, v in edges:
        adj_mask[u] |= 1 << v
        adj_mask[v] |= 1 << u

    best_w = -1
    second_w = -1
    cnt = 0
    best_bits = [0] * n
    for mask in range(1 << n):
        ok = True
        for i in range(n):
            if ((mask >> i) & 1) and (mask & adj_mask[i]):
                ok = False
                break
        if not ok:
            continue
        w = sum(weights[i] for i in range(n) if (mask >> i) & 1)
        if w > best_w:
            second_w = best_w
            best_w = w
            cnt = 1
            best_bits = [(mask >> i) & 1 for i in range(n)]
        elif w == best_w:
            cnt += 1
        elif w > second_w:
            second_w = w
    return best_w, best_w - second_w, cnt, best_bits


def mine_c5_instance(max_trials: int = 120000) -> dict:
    rng = random.Random(20261206)
    for trial in range(max_trials):
        n = rng.choice([18, 20, 22])
        p = rng.uniform(0.18, 0.30)
        cand_edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
        adj, clean_edges = plr.build_adj(n, cand_edges)
        if min(len(a) for a in adj) < 2:
            continue
        weights = [rng.randint(1, 7) for _ in range(n)]
        res = plr.reduce_mwis(n, clean_edges, weights, enable_fold2=False)
        cyc = is_c5_and_cycle_order(res.kernel_n, res.kernel_edges)
        if cyc is None:
            continue
        if res.rule_counts["nbr_dom"] < 2:
            continue
        if res.rule_counts["pendant_fold"] + res.rule_counts["simplicial_fold"] < 2:
            continue
        if not is_2_connected(n, adj):
            continue
        k23 = find_induced_k23(n, adj)
        if k23 is None:
            continue
        # Canonicalize cycle order 0-1-2-3-4-0
        k_weights_can = [res.kernel_weights[old_k] for old_k in cyc]
        k_edges_can = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
        kw, k_gap, k_deg, k_bits = count_exact_optima(5, k_edges_can, k_weights_can)
        if k_deg != 1 or k_gap < 2:
            continue
        ow, o_gap, o_deg, o_bits = count_exact_optima(n, clean_edges, weights)
        assert ow == kw + res.offset
        return {
            "trial": trial,
            "n": n,
            "edges": clean_edges,
            "weights": weights,
            "adj": adj,
            "k23": k23,
            "res": res,
            "cyc_new_to_old": cyc,
            "k_weights_can": k_weights_can,
            "k_edges_can": k_edges_can,
            "kw": kw,
            "k_gap": k_gap,
            "k_bits": k_bits,
            "ow": ow,
            "o_gap": o_gap,
            "o_deg": o_deg,
            "o_bits": o_bits,
        }
    raise RuntimeError(f"Failed to mine a C5 instance within {max_trials} trials")


def main() -> None:
    info = mine_c5_instance()
    n = info["n"]
    clean_edges = info["edges"]
    weights = info["weights"]
    adj = info["adj"]
    res = info["res"]
    cyc = info["cyc_new_to_old"]
    k_weights = info["k_weights_can"]
    k_edges = info["k_edges_can"]
    k_internal = [res.kernel_to_internal[old_k] for old_k in cyc]

    # Verify ALL 11 independent sets on C_5 lift cleanly to original graph
    k_adj, _ = plr.build_adj(5, k_edges)
    verified_all = 0
    for mask in range(1 << 5):
        kbits_can = [(mask >> i) & 1 for i in range(5)]
        if not plr.is_independent_set(k_adj, kbits_can):
            continue
        old_kbits = [0] * 5
        for new_k, b in enumerate(kbits_can):
            old_kbits[cyc[new_k]] = b
        lifted = plr.lift(res, old_kbits)
        assert plr.is_independent_set(adj, lifted)
        w_k = sum(k_weights[i] * kbits_can[i] for i in range(5))
        w_o = sum(weights[i] * lifted[i] for i in range(n))
        assert w_o == w_k + res.offset
        verified_all += 1

    # Verify lifted optimum matches exact optimum
    old_opt = [0] * 5
    for new_k, b in enumerate(info["k_bits"]):
        old_opt[cyc[new_k]] = b
    lifted_opt = plr.lift(res, old_opt)
    assert plr.is_independent_set(adj, lifted_opt)
    assert sum(weights[i] * lifted_opt[i] for i in range(n)) == info["ow"]

    degs = [len(a) for a in adj]
    orig_json = {
        "name": f"er{n}_cyclic_to_c5",
        "source": f"natural Erdos-Renyi G({n}, p), RNG seed 20261206 trial {info['trial']} (zero hand-crafted motifs)",
        "is_2_connected": True,
        "min_degree": min(degs),
        "max_degree": max(degs),
        "mean_degree": round(sum(degs) / n, 3),
        "induced_K23_witness": {"part_A": info["k23"][0], "part_B": info["k23"][1]},
        "n": n,
        "m": len(clean_edges),
        "edges": [list(e) for e in clean_edges],
        "weights": weights,
        "opt_weight": info["ow"],
        "opt_vertices": [i for i, b in enumerate(lifted_opt) if b == 1],
        "opt_degeneracy": info["o_deg"],
        "opt_gap": info["o_gap"],
    }

    fold2_info = []
    for op in res.ops:
        if op[0] == "fold2":
            _, v_mid, u1, u2, new_id = op
            fold2_info.append({"super_vertex": f"z{new_id}", "v_mid": v_mid, "u1": u1, "u2": u2})

    kernel_json = {
        "name": f"er{n}_cyclic_to_c5_kernel",
        "topology": "C_5 (5-vertex odd cycle)",
        "n": 5,
        "m": 5,
        "edges": [list(e) for e in k_edges],
        "weights": k_weights,
        "kernel_to_internal": k_internal,
        "perm_new_to_old": cyc,
        "merged_super_vertices": fold2_info,
        "offset": res.offset,
        "reduction_ratio": round(res.reduction_ratio, 6),
        "rule_counts": res.rule_counts,
        "opt_weight": info["kw"],
        "opt_gap": info["k_gap"],
        "opt_bits": info["k_bits"],
        "opt_vertices": [i for i, b in enumerate(info["k_bits"]) if b == 1],
        "opt_unique": True,
        "all_legal_lifted_verified": verified_all,
    }

    data_dir = Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5")
    repo_dir = HERE / "planA_v3_c5"
    for d in (data_dir, repo_dir):
        d.mkdir(parents=True, exist_ok=True)
        write_metis(d / "orig_graph.metis", n, clean_edges, weights)
        (d / "orig_graph.json").write_text(json.dumps(orig_json, indent=2) + "\n", encoding="utf-8")
        write_metis(d / "kernel_graph.metis", 5, k_edges, k_weights)
        (d / "kernel_graph.json").write_text(json.dumps(kernel_json, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "name": orig_json["name"],
        "orig": f"N={n}, M={len(clean_edges)}, 2-connected, min_deg={min(degs)}, max_deg={max(degs)}, opt W={info['ow']} (deg={info['o_deg']})",
        "kernel": f"N=5, M=5 (C_5), weights={k_weights}, internal={k_internal}, offset={res.offset}, unique opt W={info['kw']} (gap={info['k_gap']})",
        "rules": res.rule_counts,
        "merged_super_vertices": fold2_info,
        "all_legal_lifted_verified": verified_all,
    }, indent=2))


if __name__ == "__main__":
    main()
