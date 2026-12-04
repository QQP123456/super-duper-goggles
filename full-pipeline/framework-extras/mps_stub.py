#!/usr/bin/env python
"""Stand-in for an external MPS solver (demo / testing only).

Reads the exported kernel METIS file, produces a 0/1 vector with the same
vertex order, and writes it atomically (tmp + rename).  It is explicitly NOT a
proof of optimality: `greedy` is a feasible heuristic and `zero` is trivially
feasible.  Use `bridge.py run --solution-file <path>` while this runs, or point
`--solution-file` at the path this tool writes.

    python tools/mps_stub.py --kernel <run>/kernel.kernel_graph \
        --out <run>/kernel_solution.txt --mode greedy|zero
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def read_metis(path: Path):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.strip().startswith(("%", "#"))]
    n, m, *rest = lines[0].split()
    n = int(n)
    fmt = int(rest[0]) if rest else 0
    read_w = fmt in (10, 11)
    read_ew = fmt in (1, 11)
    weights, adj = [], []
    for i in range(n):
        toks = lines[i + 1].split()
        pos = 0
        if read_w:
            weights.append(int(toks[0]))
            pos = 1
        else:
            weights.append(1)
        nb = []
        while pos < len(toks):
            nb.append(int(toks[pos]) - 1)
            pos += 1 + (1 if read_ew else 0)
        adj.append(nb)
    if len(weights) != n:
        raise ValueError("vertex count mismatch")
    return weights, adj


def greedy(weights, adj):
    n = len(weights)
    order = sorted(range(n), key=lambda v: (-weights[v], len(adj[v]), v))
    blocked = [False] * n
    vec = [0] * n
    for v in order:
        if blocked[v]:
            continue
        vec[v] = 1
        for u in adj[v]:
            blocked[u] = True
    return vec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["greedy", "zero"], default="greedy")
    a = ap.parse_args()
    weights, adj = read_metis(Path(a.kernel))
    vec = greedy(weights, adj) if a.mode == "greedy" else [0] * len(weights)
    out = Path(a.out)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("\n".join(map(str, vec)) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    print(f"[mps_stub] {a.mode}: {sum(vec)}/{len(vec)} selected -> {out} (feasible, not proven)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
