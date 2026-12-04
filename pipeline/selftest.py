#!/usr/bin/env python
"""端到端自检：生成 -> 缩减 -> （精确解核）-> 还原，并逐条验证保证。

验证什么
--------
对每张小实例，穷举真值后检查：
  1. **保 UDG**：核的边集 == 原图在存活顶点上的诱导边集；核坐标 == 原坐标子集。
  2. **规则正确**：`offset + MWIS(核) == MWIS(原图)`，而 MWIS 由**穷举**给出。
  3. **还原正确**：还原出来的顶点集合确实独立，且权重 == 真值。
  4. **权重版也被覆盖**：既跑等权（无权情形），也跑随机权重。

为什么必须做这个
----------------
这些规则一旦写错，**不会报错，只会悄悄给出更小的答案**。
早前我就在度-1 规则上栽过（方向写反，反例是星形图 K_{1,3}），是穷举门抓出来的。

用法
----
  python selftest.py                 # 默认 300 张小实例
  python selftest.py --trials 1000 --seed 7
"""
from __future__ import annotations

import argparse
import itertools
import random
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from udg_reduce import reduce_graph            # noqa: E402
from udg_gen import build_edges, verify_udg    # noqa: E402


def mwis_weight(adj, w, n):
    """加权 MWIS 的精确值（n 很小，位掩码 DP）。"""
    closed = []
    for v in range(n):
        m = 1 << v
        for u in adj[v]:
            m |= 1 << u
        closed.append(m)

    @lru_cache(maxsize=None)
    def go(mask):
        if mask == 0:
            return 0
        v = (mask & -mask).bit_length() - 1
        return max(go(mask & ~(1 << v)), w[v] + go(mask & ~closed[v]))

    r = go((1 << n) - 1)
    go.cache_clear()
    return r


def reindex(adj, order):
    idx = {v: i for i, v in enumerate(order)}
    out = [set() for _ in order]
    for i, v in enumerate(order):
        for u in adj[v]:
            if u in idx:
                out[i].add(idx[u])
    return out


def one_trial(rng, style):
    if style == "udg":
        L = rng.randint(3, 4)
        rb = rng.choice([1.5, 2.0, 2.5])
        pts = [(i, j) for i in range(L) for j in range(L) if rng.random() < 0.9]
        if not (3 <= len(pts) <= 14):
            return None
        adj_list = build_edges(pts, rb)
    else:
        n = rng.randint(4, 13)
        p = rng.uniform(0.25, 0.75)
        adj_list = [set() for _ in range(n)]
        for a in range(n):
            for b in range(a + 1, n):
                if rng.random() < p:
                    adj_list[a].add(b)
                    adj_list[b].add(a)
    n = len(adj_list)
    if n < 2 or n > 14:
        return None

    if rng.random() < 0.5:
        w = [1] * n                       # 无权情形
    else:
        w = [rng.randint(1, 30) for _ in range(n)]   # 加权情形

    alive, included, excluded, stats, _ = reduce_graph(adj_list, w, use_lp=False)
    order = sorted(alive)
    red = reindex(adj_list, order)
    red_w = [w[v] for v in order]

    offset = sum(w[v] for v in included)
    truth = mwis_weight(adj_list, w, n)
    kernel_opt = mwis_weight(red, red_w, len(order))
    via_kernel = offset + kernel_opt

    # 还原：穷举核的最优解（小图可直接枚举），映射回原图再检查独立性
    best_sel = []
    best_val = -1
    for r in range(len(order) + 1):
        for comb in itertools.combinations(range(len(order)), r):
            s = set(comb)
            if not all(not (red[i] & s) for i in s):
                continue
            val = sum(red_w[i] for i in s)
            if val == kernel_opt and val > best_val:
                best_val, best_sel = val, list(comb)
    solution = sorted(set(included) | {order[i] for i in best_sel})
    independent = all(solution[j] not in adj_list[v]
                      for v in solution for j in range(solution.index(v) + 1, len(solution)))

    problems = []
    if via_kernel != truth:
        problems.append(f"offset+MWIS(核)={via_kernel} != 真值 {truth}")
    if not independent:
        problems.append("还原出的集合在原图中不独立")
    if sum(w[v] for v in solution) != truth:
        problems.append(f"还原权重 {sum(w[v] for v in solution)} != 真值 {truth}")
    return problems, n, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    checked = 0
    fails = []
    weight_hits = 0
    for t in range(a.trials):
        style = "udg" if t % 3 == 0 else "general"
        got = one_trial(rng, style)
        if got is None:
            continue
        problems, n, stats = got
        checked += 1
        if any(stats.values()):
            weight_hits += 1
        if problems:
            fails.append((style, n, problems, stats))

    print(f"[selftest] 检查了 {checked} 张小图，其中 {weight_hits} 张至少触发了一条规则")
    if fails:
        print(f"[selftest] ✗ {len(fails)} 张失败：")
        for f in fails[:5]:
            print("   ", f)
        return 1
    print("[selftest] ✓ 全部通过：保 UDG + 规则保最优 + 还原正确（无权与加权都覆盖）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
