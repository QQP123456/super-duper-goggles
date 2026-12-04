#!/usr/bin/env python
"""Abstract UDG preflight: bounded induced-K1,6 necessary condition.

Usage as a library (no bridge/driver import):

    import udg_geometry
    result = udg_geometry.analyze_graph(metis_graph, budget_seconds=2.0)

Status contract:
  * "non_udg": a validated induced K1,6 witness was found; this is a proof
    that the graph is not a unit-disk graph.
  * "unknown": no witness was found, or the bounded search stopped early.
    This is NOT a proof of UDG.

Coordinate-based Rb inference is intentionally delegated to
``bridge.verify_udg(graph, coords, None)`` (it returns max_edge_distance and
min_nonedges_distance); this module never invents coordinates or a layout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import namedtuple

DEFAULT_BUDGET_SECONDS = 2.0
DEFAULT_LEAF_COUNT = 6
_CHECK_EVERY_STEPS = 512

GraphView = namedtuple("GraphView", "n adj")


def _normalize_adj(adj, n):
    if len(adj) != n:
        raise ValueError(f"adjacency has {len(adj)} rows, expected n={n}")
    out = []
    for i, row in enumerate(adj):
        s = set(int(v) for v in row)
        if i in s:
            raise ValueError(f"self-loop at vertex {i}")
        if any(v < 0 or v >= n for v in s):
            raise ValueError(f"neighbor out of range at vertex {i}")
        out.append(s)
    return out


def validate_witness(adj, center, leaves):
    """Return True iff center is adjacent to all leaves and leaves are pairwise non-adjacent."""
    if len(leaves) != DEFAULT_LEAF_COUNT or len(set(leaves)) != len(leaves):
        return False
    if center in leaves:
        return False
    if any(v not in adj[center] for v in leaves):
        return False
    for i, u in enumerate(leaves):
        for v in leaves[i + 1:]:
            if v in adj[u]:
                return False
    return True


def find_induced_k16(adj, budget_seconds=DEFAULT_BUDGET_SECONDS,
                     leaf_count=DEFAULT_LEAF_COUNT):
    """Search for a center with `leaf_count` pairwise non-adjacent neighbors.

    Exact backtracking per neighborhood, with a wall-clock budget.  Returns a
    JSON-ready dict.  A found witness is independently validated before it is
    returned; a timeout or a complete miss is "unknown", never "UDG".
    """
    if budget_seconds is None:
        budget_seconds = DEFAULT_BUDGET_SECONDS
    budget_seconds = float(budget_seconds)
    start = time.monotonic()
    deadline = start + max(0.0, budget_seconds)
    steps = 0
    timed_out = False
    centers_considered = 0
    centers_completed = 0
    if budget_seconds <= 0:
        return {
            "status": "unknown", "witness": None,
            "reason": "budget_seconds <= 0; no search performed",
            "complete": False, "timed_out": True,
            "budget_seconds": budget_seconds,
            "elapsed_seconds": 0.0, "checked_vertices": 0,
            "centers_considered": 0, "steps": 0,
        }

    # First use the old checker's cheap neighborhood greedy search. A miss is
    # inconclusive: the exact bounded search below still runs with the same deadline.
    for center, neighbors in enumerate(adj):
        if time.monotonic() > deadline:
            break
        if len(neighbors) < leaf_count:
            continue
        remaining = set(neighbors)
        chosen = []
        while remaining and time.monotonic() <= deadline:
            u = min(remaining, key=lambda v: (len(adj[v] & remaining), v))
            chosen.append(u)
            remaining.difference_update(adj[u] | {u})
            if len(chosen) == leaf_count:
                if not validate_witness(adj, center, chosen):
                    raise AssertionError("invalid greedy K1,6 witness")
                return {
                    "status": "non_udg", "witness": {"center": center,
                        "leaves": sorted(chosen), "index_base": 0,
                        "why": "center adjacent to all leaves; leaves pairwise non-adjacent"},
                    "reason": "induced K1,6 found by greedy prepass",
                    "complete": True, "timed_out": False,
                    "budget_seconds": budget_seconds,
                    "elapsed_seconds": time.monotonic() - start,
                    "checked_vertices": center, "centers_considered": center + 1,
                    "steps": 0, "search_stage": "greedy",
                }

    def tick():
        nonlocal steps
        steps += 1
        if steps % _CHECK_EVERY_STEPS == 0 and time.monotonic() > deadline:
            raise TimeoutError

    for center in range(len(adj)):
        if time.monotonic() > deadline:
            timed_out = True
            break
        if len(adj[center]) < leaf_count:
            continue
        centers_considered += 1
        # Low-degree neighbors first tends to find a witness quickly; the
        # recursion is still exhaustive within the budget.
        candidates = sorted(adj[center], key=lambda v: (len(adj[v]), v))
        chosen = []

        def rec(cands):
            tick()
            if len(chosen) == leaf_count:
                return True
            if len(cands) + len(chosen) < leaf_count:
                return False
            for idx, u in enumerate(cands):
                chosen.append(u)
                nxt = [w for w in cands[idx + 1:] if w not in adj[u]]
                if rec(nxt):
                    return True
                chosen.pop()
            return False

        try:
            found = rec(candidates)
        except TimeoutError:
            timed_out = True
            break
        if found:
            leaves = sorted(chosen)
            if not validate_witness(adj, center, leaves):
                raise AssertionError("internal error: invalid K1,6 witness")
            return {
                "status": "non_udg",
                "witness": {
                    "center": center,
                    "leaves": leaves,
                    "center_degree": len(adj[center]),
                    "index_base": 0,
                    "why": "center adjacent to all leaves; leaves pairwise non-adjacent",
                },
                "reason": "induced K1,6 found; unit-disk graphs cannot contain it",
                "complete": True,
                "timed_out": False,
                "budget_seconds": budget_seconds,
                "elapsed_seconds": time.monotonic() - start,
                "checked_vertices": centers_completed,
                "centers_considered": centers_considered,
                "steps": steps,
            }
        centers_completed += 1

    elapsed = time.monotonic() - start
    if timed_out:
        reason = "budget exhausted before a witness or a complete scan"
    else:
        reason = ("no induced K1,6 found; necessary condition not violated, "
                  "so UDG is NOT proven")
    return {
        "status": "unknown",
        "witness": None,
        "reason": reason,
        "complete": not timed_out,
        "timed_out": timed_out,
        "budget_seconds": budget_seconds,
        "elapsed_seconds": elapsed,
        "checked_vertices": centers_completed,
        "centers_considered": centers_considered,
        "steps": steps,
    }


def analyze_graph(g, budget_seconds=DEFAULT_BUDGET_SECONDS):
    """Analyze a bridge.MetisGraph-like object (duck-typed, no bridge import).

    Required attributes: ``n`` (int) and ``adj`` (list of neighbor sets/lists).
    Returns a JSON-serializable dict with status ``non_udg`` or ``unknown``.
    """
    n = int(getattr(g, "n"))
    adj = _normalize_adj(getattr(g, "adj"), n)
    result = find_induced_k16(adj, budget_seconds=budget_seconds)
    result["input"] = {
        "n": n,
        "m": sum(len(a) for a in adj) // 2,
        "max_degree": max((len(a) for a in adj), default=0),
    }
    result["method"] = "greedy_then_bounded_exact_induced_k16"
    result["coords_used"] = False
    return result


def _graph_from_json(data):
    n = int(data["n"])
    adj = [set() for _ in range(n)]
    for e in data.get("edges", []):
        if len(e) != 2:
            raise ValueError("each edge must be [u,v]")
        u, v = int(e[0]), int(e[1])
        if u == v or not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"bad edge {e!r}")
        adj[u].add(v)
        adj[v].add(u)
    return GraphView(n, adj)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Abstract UDG preflight (K1,6)")
    ap.add_argument("--json", help="input JSON: {n, edges:[[u,v],...]} (0-based)")
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET_SECONDS)
    ap.add_argument("--output", help="write JSON here instead of stdout")
    a = ap.parse_args(argv)
    if not a.json:
        ap.error("--json is required")
    data = json.loads(open(a.json, encoding="utf-8").read())
    result = analyze_graph(_graph_from_json(data), budget_seconds=a.budget)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if a.output:
        open(a.output, "w", encoding="utf-8").write(text)
    else:
        sys.stdout.write(text)
    return 0 if result["status"] == "non_udg" else 2


if __name__ == "__main__":
    raise SystemExit(main())
