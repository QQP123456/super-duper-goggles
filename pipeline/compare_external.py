#!/usr/bin/env python
"""在【别人的同一批图】上跑【我们的缩减器】，做同图对比。

背景
----
`mwis-reduction/udg-400-800-20261019/` 是一份独立完成的 1000 图实验
（400–800 原子、配对权重、独立复核）。本脚本读它的 inputs/*.csv，
在对**完全相同**的图上跑我们 `udg_reduce.py` 的规则，然后并排比较缩减率。

这样比较才是公平的：不是拿两批不同的图比，而是同一张图、两套规则。

用法
----
  python compare_external.py --dir ../../udg-400-800-20261019/data --cases 24
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from udg_reduce import reduce_graph, reduce_reversible   # noqa: E402


def read_case(data: Path, case_id: str):
    vpath = data / "inputs" / f"case_{case_id}.vertices.csv"
    epath = data / "inputs" / f"case_{case_id}.edges.csv"
    verts = []
    for r in csv.DictReader(open(vpath, encoding="utf-8-sig")):
        verts.append((int(r["vertex"]), int(r["x_scaled"]), int(r["y_scaled"]), int(r["weight"])))
    verts.sort()
    idx = {v[0]: i for i, v in enumerate(verts)}
    n = len(verts)
    w = [v[3] for v in verts]
    adj = [set() for _ in range(n)]
    for r in csv.DictReader(open(epath, encoding="utf-8-sig")):
        a, b = idx[int(r["source"])], idx[int(r["target"])]
        adj[a].add(b)
        adj[b].add(a)
    return n, adj, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="udg-400-800-.../data 目录")
    ap.add_argument("--cases", type=int, default=24, help="抽样案例数")
    ap.add_argument("--weight-fold", action="store_true")
    ap.add_argument("--include-all", action="store_true", help="纳入空核及超时样本")
    ap.add_argument("--max-n", type=int, default=800)
    a = ap.parse_args()
    data = Path(a.dir)
    rows = list(csv.DictReader(open(data / "results.csv", encoding="utf-8-sig")))

    # 默认条件抽样：对方非空且未超时；空核不能假定本工具也削空。
    pool = [r for r in rows
            if int(r["n"]) <= a.max_n and (a.include_all or
                (r["kernel_n"] not in ("0", "") and r["timeout"] == "0"))]
    if a.cases<=0 or not pool: raise SystemExit("样本数必须为正且筛选结果非空")
    print("统计口径:", "全部图" if a.include_all else "仅对方非空、未超时；不代表总体")
    step = max(1, len(pool) // a.cases)
    sample = pool[::step][:a.cases]

    print(f"{'case':>5} {'n':>4} {'疏密':>4} {'权重':>8} {'平均度':>7} "
          f"{'他们ξ':>8} {'我们ξ':>8} {'差':>8}")
    print("-" * 70)
    mine, theirs, diffs = [], [], []
    for r in sample:
        c = r["case_id"]
        n, adj, w = read_case(data, c)
        if a.weight_fold:
            alive, included, excluded, stats, *_ = reduce_reversible(adj,w)
        else:
            alive, included, excluded, stats, _ = reduce_graph(adj, w, use_lp=False)
        xi_ours = 1.0 - len(alive) / n
        xi_theirs = float(r["vertex_reduction"])
        md = sum(len(s) for s in adj) / n
        mine.append(xi_ours)
        theirs.append(xi_theirs)
        diffs.append(xi_ours - xi_theirs)
        print(f"{c:>5} {n:>4} {r['density_parameter']:>4} {r['weight_mode']:>8} "
              f"{md:>7.2f} {xi_theirs:>8.4f} {xi_ours:>8.4f} {xi_ours - xi_theirs:>+8.4f}")

    print("-" * 70)
    print(f"样本 {len(sample)} 个")
    print(f"  他们平均 ξ = {statistics.mean(theirs):.4f}")
    print(f"  我们平均 ξ = {statistics.mean(mine):.4f}")
    print(f"  平均差      = {statistics.mean(diffs):+.4f}")
    print("\n注：他们开启了 15 条规则（含 unconfined / critical_set / heavy_set 等）+ 权重改写；")
    print("    本工具 R0–R4" + (" + 可恢复叶子权重转移" if a.weight_fold else "，不改权重"))


if __name__ == "__main__":
    main()
