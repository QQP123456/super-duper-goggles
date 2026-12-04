#!/usr/bin/env python3
"""
planA_build_instance.py

Constructs the 16-vertex true Non-UDG showcase instance `planA_nonudg_16v`,
verifies its induced K_{2,3} and K_{1,6} Non-UDG witnesses, verifies its unique
exact MWIS via brute force, applies `planA_local_reducer.reduce_mwis`, and
writes METIS & JSON artifacts to `planA_showcase/`.
"""
from __future__ import annotations

import json
from pathlib import Path

from planA_local_reducer import (
    brute_force_mwis,
    build_adj,
    is_independent_set,
    lift,
    reduce_mwis,
)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "planA_showcase"


def build_planA_nonudg_16v() -> tuple[int, list[tuple[int, int]], list[int], dict]:
    n = 16
    weights = [
        # Core K_{2,3} (0..4): left {0,1} w=4, right {2,3,4} w=3
        4, 4, 3, 3, 3,
        # Motif 1 (5..10): K_{1,6} star hub 5 (w=2) attached to core 0, leaves 6..10 (w=3)
        2, 3, 3, 3, 3, 3,
        # Motif 2 (11..13): simplicial triangle {11,12,13} attached to core 1 via 11
        3, 3, 5,
        # Motif 3 (14..15): pendant path attached to core 2
        2, 3,
    ]
    edges = [
        # Core K_{2,3}
        (0, 2), (0, 3), (0, 4),
        (1, 2), (1, 3), (1, 4),
        # Motif 1: hub 5 connected to core 0 and leaves 6..10
        (0, 5), (5, 6), (5, 7), (5, 8), (5, 9), (5, 10),
        # Motif 2: triangle {11,12,13} attached to core 1 via 11
        (1, 11), (11, 12), (11, 13), (12, 13),
        # Motif 3: path 2 - 14 - 15
        (2, 14), (14, 15),
    ]
    meta = {
        "name": "planA_nonudg_16v",
        "core_vertices": [0, 1, 2, 3, 4],
        "k16_witness": {"center": 5, "leaves": [0, 6, 7, 8, 9, 10]},
        "motifs": {
            "motif1_k16_star": [5, 6, 7, 8, 9, 10],
            "motif2_simplicial_clique": [11, 12, 13],
            "motif3_pendant_path": [14, 15],
        },
    }
    return n, edges, weights, meta


def write_metis(path: Path, n: int, edges: list[tuple[int, int]], weights: list[int]) -> None:
    adj, clean_edges = build_adj(n, edges)
    m = len(clean_edges)
    lines = [f"{n} {m} 10"]
    for i in range(n):
        nbrs = " ".join(str(j + 1) for j in sorted(adj[i]))
        lines.append((f"{weights[i]} " + nbrs).strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_induced_witnesses(n: int, edges: list[tuple[int, int]]) -> dict:
    adj, _ = build_adj(n, edges)
    # 1. Induced K_{2,3} on {0,1} vs {2,3,4}
    left = [0, 1]
    right = [2, 3, 4]
    k23_ok = (
        1 not in adj[0]
        and all(b not in adj[a] for i, a in enumerate(right) for b in right[i + 1 :])
        and all(b in adj[a] for a in left for b in right)
    )
    # 2. Induced K_{1,6} on center 5 and leaves {0,6,7,8,9,10}
    leaves = [0, 6, 7, 8, 9, 10]
    k16_ok = (
        all(v in adj[5] for v in leaves)
        and all(b not in adj[a] for i, a in enumerate(leaves) for b in leaves[i + 1 :])
    )
    assert k23_ok, "Induced K_{2,3} witness check failed!"
    assert k16_ok, "Induced K_{1,6} witness check failed!"
    return {"induced_K23_verified": k23_ok, "induced_K16_verified": k16_ok}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n, edges, weights, meta = build_planA_nonudg_16v()
    adj, clean_edges = build_adj(n, edges)
    witness_info = verify_induced_witnesses(n, clean_edges)

    # Brute-force exact MWIS on original 16-vertex graph
    opt_orig_w, opt_orig_bits = brute_force_mwis(n, clean_edges, weights)
    # Verify uniqueness of optimal MWIS on original 16-vertex graph
    opt_count = 0
    for mask in range(1 << n):
        bits = [(mask >> i) & 1 for i in range(n)]
        if is_independent_set(adj, bits):
            if sum(bits[i] * weights[i] for i in range(n)) == opt_orig_w:
                opt_count += 1

    # Run Pure Local Reduction
    res = reduce_mwis(n, clean_edges, weights)
    assert res.kernel_n == 5 and res.kernel_m == 6, f"Unexpected kernel size: {res.kernel_n}, {res.kernel_m}"
    assert res.kernel_weights == [4, 4, 3, 3, 3], f"Unexpected kernel weights: {res.kernel_weights}"

    opt_k_w, opt_k_bits = brute_force_mwis(res.kernel_n, res.kernel_edges, res.kernel_weights)
    lifted_bits = lift(res, opt_k_bits)
    assert lifted_bits == opt_orig_bits
    assert sum(lifted_bits[i] * weights[i] for i in range(n)) == opt_orig_w == opt_k_w + res.offset

    # Write METIS files for Julia UnitDiskMapping
    write_metis(OUT_DIR / "orig_graph.metis", n, clean_edges, weights)
    write_metis(OUT_DIR / "kernel_graph.metis", res.kernel_n, res.kernel_edges, res.kernel_weights)

    orig_json = {
        **meta,
        **witness_info,
        "n": n,
        "m": len(clean_edges),
        "edges": [list(e) for e in clean_edges],
        "weights": weights,
        "opt_weight": opt_orig_w,
        "opt_bits": opt_orig_bits,
        "opt_vertices": [i for i, b in enumerate(opt_orig_bits) if b == 1],
        "opt_unique": (opt_count == 1),
        "opt_degeneracy": opt_count,
    }
    kernel_json = {
        "n": res.kernel_n,
        "m": res.kernel_m,
        "edges": [list(e) for e in res.kernel_edges],
        "weights": res.kernel_weights,
        "kernel_to_internal": res.kernel_to_internal,
        "offset": res.offset,
        "reduction_ratio": round(res.reduction_ratio, 6),
        "rule_counts": res.rule_counts,
        "ops": [list(op) for op in res.ops],
        "opt_weight": opt_k_w,
        "opt_bits": opt_k_bits,
        "opt_vertices": [i for i, b in enumerate(opt_k_bits) if b == 1],
    }

    (OUT_DIR / "orig_graph.json").write_text(json.dumps(orig_json, indent=2), encoding="utf-8")
    (OUT_DIR / "kernel_graph.json").write_text(json.dumps(kernel_json, indent=2), encoding="utf-8")
    print("orig_graph:", json.dumps({k: orig_json[k] for k in ["n", "m", "opt_weight", "opt_vertices", "opt_unique", "induced_K23_verified", "induced_K16_verified"]}))
    print("kernel_graph:", json.dumps({k: kernel_json[k] for k in ["n", "m", "weights", "offset", "reduction_ratio", "opt_weight", "opt_vertices", "rule_counts"]}))


if __name__ == "__main__":
    main()
