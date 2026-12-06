#!/usr/bin/env python3
"""
planA_local_reducer.py

Exact, transparent, auditable Pure Local MWIS Reducer for Plan A:
  - NO tiny_solver
  - NO struction
  - NO false-twin merge

Implements 5 exact weighted local reduction rules iteratively until fixpoint,
records an auditable reduction stack, and provides exact lift(kernel_bits) -> orig_bits.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReductionResult:
    orig_n: int
    orig_m: int
    orig_edges: list[tuple[int, int]]
    orig_weights: list[int]
    kernel_n: int
    kernel_m: int
    kernel_edges: list[tuple[int, int]]
    kernel_weights: list[int]
    kernel_to_internal: list[int]
    offset: int
    ops: list[tuple[Any, ...]]
    rule_counts: dict[str, int] = field(default_factory=dict)

    @property
    def reduction_ratio(self) -> float:
        if self.orig_n == 0:
            return 0.0
        return 1.0 - (self.kernel_n / self.orig_n)


def build_adj(n: int, edges: list[tuple[int, int]]) -> tuple[list[set[int]], list[tuple[int, int]]]:
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    clean_edges = [(u, v) for u in range(n) for v in sorted(adj[u]) if v > u]
    return adj, clean_edges


def is_independent_set(adj: list[set[int]], bits: list[int]) -> bool:
    for u, nbrs in enumerate(adj):
        if bits[u]:
            for v in nbrs:
                if bits[v]:
                    return False
    return True


def is_clique(verts: list[int], adj: dict[int, set[int]]) -> bool:
    k = len(verts)
    for i in range(k):
        u = verts[i]
        nu = adj[u]
        for j in range(i + 1, k):
            if verts[j] not in nu:
                return False
    return True


def reduce_mwis(
    n: int,
    edges: list[tuple[int, int]],
    weights: list[int],
    *,
    enable_fold2: bool = True,
) -> ReductionResult:
    """Apply exact weighted local MWIS reduction rules until fixpoint."""
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}")
    _, clean_edges = build_adj(n, edges)

    active: set[int] = set(range(n))
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for u, v in clean_edges:
        adj[u].add(v)
        adj[v].add(u)
    w: dict[int, int] = {i: int(weights[i]) for i in range(n)}

    offset = 0
    next_id = n
    ops: list[tuple[Any, ...]] = []
    rule_counts: dict[str, int] = {
        "isolated": 0,
        "pendant_dom": 0,
        "pendant_fold": 0,
        "nbr_dom": 0,
        "simplicial_dom": 0,
        "simplicial_fold": 0,
        "fold2": 0,
    }

    def delete_vertex(v: int) -> None:
        active.remove(v)
        for nb in list(adj[v]):
            adj[nb].discard(v)
        del adj[v]

    while True:
        changed = False
        ordered = sorted(active)

        # Rule 1: Isolated vertex (deg == 0)
        for v in ordered:
            if v in active and len(adj[v]) == 0:
                if w[v] > 0:
                    offset += w[v]
                    ops.append(("isolated_pos", v))
                else:
                    ops.append(("isolated_nonpos", v))
                delete_vertex(v)
                rule_counts["isolated"] += 1
                changed = True
                break
        if changed:
            continue

        # Rule 2: Pendant / degree-1 fold (deg == 1)
        for v in ordered:
            if v in active and len(adj[v]) == 1:
                u = next(iter(adj[v]))
                if w[v] >= w[u]:
                    offset += w[v]
                    ops.append(("pendant_dom", v, u))
                    delete_vertex(v)
                    delete_vertex(u)
                    rule_counts["pendant_dom"] += 1
                else:
                    offset += w[v]
                    w[u] -= w[v]
                    ops.append(("pendant_fold", v, u))
                    delete_vertex(v)
                    rule_counts["pendant_fold"] += 1
                changed = True
                break
        if changed:
            continue

        # Rule 3: Neighborhood weight dominance
        for v in ordered:
            if v in active:
                nbrs = sorted(adj[v])
                if w[v] >= sum(w[u] for u in nbrs):
                    offset += w[v]
                    ops.append(("nbr_dom", v, nbrs))
                    delete_vertex(v)
                    for u in nbrs:
                        delete_vertex(u)
                    rule_counts["nbr_dom"] += 1
                    changed = True
                    break
        if changed:
            continue

        # Rule 4: Simplicial / clique vertex (N(v) is a clique)
        for v in ordered:
            if v in active:
                nbrs = sorted(adj[v])
                if len(nbrs) >= 1 and is_clique(nbrs, adj):
                    c_le = [u for u in nbrs if w[u] <= w[v]]
                    c_gt = [u for u in nbrs if w[u] > w[v]]
                    if not c_gt:
                        offset += w[v]
                        ops.append(("simplicial_dom", v, nbrs))
                        delete_vertex(v)
                        for u in nbrs:
                            delete_vertex(u)
                        rule_counts["simplicial_dom"] += 1
                    else:
                        offset += w[v]
                        for u in c_gt:
                            w[u] -= w[v]
                        ops.append(("simplicial_fold", v, c_le, c_gt))
                        delete_vertex(v)
                        for u in c_le:
                            delete_vertex(u)
                        rule_counts["simplicial_fold"] += 1
                    changed = True
                    break
        if changed:
            continue

        # Rule 5: Weighted degree-2 fold (deg == 2, non-adjacent u, x, w[v] >= max(w[u], w[x]))
        if enable_fold2:
            for v in ordered:
                if v in active and len(adj[v]) == 2:
                    u, x = sorted(adj[v])
                    if x not in adj[u] and w[v] >= w[u] and w[v] >= w[x]:
                        w_z = w[u] + w[x] - w[v]
                        assert w_z > 0, f"Expected positive merged weight, got {w_z} (Rule 3 should have fired)"
                        z = next_id
                        next_id += 1
                        new_nbrs = (adj[u] | adj[x]) - {u, v, x}
                        offset += w[v]
                        w[z] = w_z
                        ops.append(("fold2", v, u, x, z))
                        delete_vertex(v)
                        delete_vertex(u)
                        delete_vertex(x)
                        active.add(z)
                        adj[z] = set(new_nbrs)
                        for nb in new_nbrs:
                            adj[nb].add(z)
                        rule_counts["fold2"] += 1
                        changed = True
                        break
            if changed:
                continue

        break

    kernel_to_internal = sorted(active)
    internal_to_kernel = {vid: idx for idx, vid in enumerate(kernel_to_internal)}
    kernel_n = len(kernel_to_internal)
    kernel_weights = [w[vid] for vid in kernel_to_internal]
    kernel_edges: list[tuple[int, int]] = []
    for i, vid in enumerate(kernel_to_internal):
        for nb in sorted(adj[vid]):
            j = internal_to_kernel[nb]
            if j > i:
                kernel_edges.append((i, j))
    kernel_edges.sort()

    return ReductionResult(
        orig_n=n,
        orig_m=len(clean_edges),
        orig_edges=clean_edges,
        orig_weights=[int(x) for x in weights],
        kernel_n=kernel_n,
        kernel_m=len(kernel_edges),
        kernel_edges=kernel_edges,
        kernel_weights=kernel_weights,
        kernel_to_internal=kernel_to_internal,
        offset=offset,
        ops=ops,
        rule_counts=rule_counts,
    )


def lift(result: ReductionResult, kernel_bits: list[int]) -> list[int]:
    """Lift a valid independent set on the kernel back to the original graph."""
    if len(kernel_bits) != result.kernel_n:
        raise ValueError(f"Expected {result.kernel_n} kernel bits, got {len(kernel_bits)}")

    vals: dict[int, int] = {}
    for k_idx, internal_id in enumerate(result.kernel_to_internal):
        vals[internal_id] = int(kernel_bits[k_idx])

    for op in reversed(result.ops):
        kind = op[0]
        if kind == "isolated_pos":
            _, v = op
            vals[v] = 1
        elif kind == "isolated_nonpos":
            _, v = op
            vals[v] = 0
        elif kind == "pendant_dom":
            _, v, u = op
            vals[v] = 1
            vals[u] = 0
        elif kind == "pendant_fold":
            _, v, u = op
            vals[v] = 1 - vals[u]
        elif kind == "nbr_dom":
            _, v, nbrs = op
            vals[v] = 1
            for u in nbrs:
                vals[u] = 0
        elif kind == "simplicial_dom":
            _, v, nbrs = op
            vals[v] = 1
            for u in nbrs:
                vals[u] = 0
        elif kind == "simplicial_fold":
            _, v, c_le, c_gt = op
            for u in c_le:
                vals[u] = 0
            vals[v] = 1 if all(vals[u] == 0 for u in c_gt) else 0
        elif kind == "fold2":
            _, v, u, x, z = op
            if vals[z] == 1:
                vals[u] = 1
                vals[x] = 1
                vals[v] = 0
            else:
                vals[u] = 0
                vals[x] = 0
                vals[v] = 1
        else:
            raise ValueError(f"Unknown op kind: {kind}")

    return [vals[i] for i in range(result.orig_n)]


def brute_force_mwis(n: int, edges: list[tuple[int, int]], weights: list[int]) -> tuple[int, list[int]]:
    """Exact exhaustive brute-force MWIS solver for small graphs (n <= 20)."""
    if n == 0:
        return 0, []
    adj_mask = [0] * n
    for u, v in edges:
        if u != v:
            adj_mask[u] |= (1 << v)
            adj_mask[v] |= (1 << u)

    best_w = -1
    best_mask = 0
    for mask in range(1 << n):
        valid = True
        cur_w = 0
        for i in range(n):
            if (mask >> i) & 1:
                if adj_mask[i] & mask:
                    valid = False
                    break
                cur_w += weights[i]
        if valid and cur_w > best_w:
            best_w = cur_w
            best_mask = mask

    bits = [(best_mask >> i) & 1 for i in range(n)]
    return best_w, bits


def run_self_test(num_graphs: int = 200, seed: int = 20261205) -> dict[str, Any]:
    """Exhaustive self-test against brute-force MWIS on 200 random weighted graphs."""
    rng = random.Random(seed)
    passed = 0
    total_rule_counts: dict[str, int] = {}
    kernel_sum = 0
    orig_sum = 0

    for idx in range(num_graphs):
        n = rng.randint(6, 13)
        p = rng.uniform(0.15, 0.70)
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < p:
                    edges.append((u, v))
        weights = [rng.randint(1, 10) for _ in range(n)]

        orig_adj, _ = build_adj(n, edges)
        opt_orig_w, _ = brute_force_mwis(n, edges, weights)

        res = reduce_mwis(n, edges, weights)
        k_opt_w, k_opt_bits = brute_force_mwis(res.kernel_n, res.kernel_edges, res.kernel_weights)
        lifted_bits = lift(res, k_opt_bits)

        assert is_independent_set(orig_adj, lifted_bits), f"Graph {idx}: lifted solution is not independent!"
        lifted_w = sum(weights[i] * lifted_bits[i] for i in range(n))
        assert lifted_w == k_opt_w + res.offset, (
            f"Graph {idx}: weight identity failed: {lifted_w} != {k_opt_w} + {res.offset}"
        )
        assert lifted_w == opt_orig_w, (
            f"Graph {idx}: optimal weight mismatch: lifted={lifted_w} != brute_force={opt_orig_w}"
        )

        passed += 1
        orig_sum += n
        kernel_sum += res.kernel_n
        for k, val in res.rule_counts.items():
            total_rule_counts[k] = total_rule_counts.get(k, 0) + val

    return {
        "num_graphs": num_graphs,
        "passed": passed,
        "seed": seed,
        "avg_orig_n": round(orig_sum / num_graphs, 3),
        "avg_kernel_n": round(kernel_sum / num_graphs, 3),
        "total_rule_counts": total_rule_counts,
    }


if __name__ == "__main__":
    stats = run_self_test(200, seed=20261205)
    print(json.dumps(stats, indent=2))
