#!/usr/bin/env python
"""E3 —— 核到底还是不是 UDG？（`udg_preserving` 配置是否真·纯删除）

背景：`udg_preserving` 是我们唯一的「零辅助原子」候选配置。它若是**纯删除**，
核就是原图的**诱导子图** ⇒ 在原坐标下仍是 UDG ⇒ 嵌入代价为零。
但 dump 出来的核文件**不含原顶点编号**，无法直接验证诱导性。

于是用两条**严格必要条件**（都可计算）：

1. **团数单调性**。诱导子图的团数不可能超过原图：ω(K) ≤ ω(G)。
   若 ω(K) > ω(G)，则 K **绝不可能是** G 的诱导子图 ⇒ `udg_preserving` 不是纯删除。
   （这是硬证书；反向通过只是必要条件，不是充分条件。）

2. **UDG 邻域界**。在单位圆盘图中，任取顶点 v，其邻域 N(v) 里的顶点两两距离 > 1
   且都在 v 周围半径 1 内 ⇒ 最多 6 个（把圆盘按 60° 分成 6 扇，同扇内两点距离 ≤ 1）。
   所以 **α(N(v)) ≤ 6** 对每个 v 成立。若某个 v 的 α(N(v)) ≥ 7，则该图不是 UDG。
   （这是**表示无关**的判据，但注意：它判「不是 UDG」，不能判「是 UDG」。）

用法：python exp/check_kernel_udg.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

E7 = Path(__file__).resolve().parent.parent / "data" / "e7"


def read_metis(path: Path):
    """Read METIS (weighted or not). Returns (n, m, adj[list[set]], weights)."""
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if ln.strip() and not ln.lstrip().startswith("%")]
    head = lines[0].split()
    n, m = int(head[0]), int(head[1])
    weighted = len(head) > 2 and head[2] == "10"
    adj = [set() for _ in range(n)]
    w = [1] * n
    for i, ln in enumerate(lines[1:n + 1]):
        toks = ln.split()
        if weighted:
            w[i] = int(toks[0])
            toks = toks[1:]
        for t in toks:
            j = int(t) - 1
            if 0 <= j < n and j != i:
                adj[i].add(j)
                adj[j].add(i)
    return n, m, adj, w


def max_clique(adj, n, cap=30):
    """Bron-Kerbosch with pivoting; returns clique number. Fine for small omega."""
    best = 0

    def bk(R, P, X):
        nonlocal best
        if not P and not X:
            best = max(best, len(R))
            return
        if len(R) + len(P) <= best:
            return
        # pivot
        u = max(P | X, key=lambda v: len(P & adj[v])) if (P or X) else None
        for v in list(P - (adj[u] if u is not None else set())):
            bk(R | {v}, P & adj[v], X & adj[v])
            P = P - {v}
            X = X | {v}
            if len(R) + len(P) <= best:
                return

    bk(set(), set(range(n)), set())
    return best


def alpha_neighborhood(adj, n):
    """max over v of alpha(N(v)); N(v) is small so brute force is fine."""
    worst = 0
    worst_v = -1
    hist = {}
    for v in range(n):
        nb = list(adj[v])
        k = len(nb)
        if k == 0:
            a = 0
        else:
            idx = {u: i for i, u in enumerate(nb)}
            nbadj = [0] * k
            for i, u in enumerate(nb):
                m = 0
                for x in adj[u]:
                    if x in idx:
                        m |= 1 << idx[x]
                nbadj[i] = m
            best = 0

            def go(mask, cnt):
                nonlocal best
                if cnt + bin(mask).count("1") <= best:
                    return
                if mask == 0:
                    best = max(best, cnt)
                    return
                i = (mask & -mask).bit_length() - 1
                go(mask & ~(1 << i), cnt)                       # skip i
                go(mask & ~(nbadj[i] | (1 << i)), cnt + 1)      # take i
            go((1 << k) - 1, 0)
            a = best
        hist[a] = hist.get(a, 0) + 1
        if a > worst:
            worst, worst_v = a, v
    return worst, worst_v, hist


def main():
    pairs = [
        ("L20_r10_Rb2", "L20_r10_Rb2.metis", "L20_r10_Rb2.udgpres.kernel.kernel_graph"),
        ("L20_r10_Rb3", "L20_r10_Rb3.metis", "L20_r10_Rb3.udgpres.kernel.kernel_graph"),
    ]
    print(f"{'instance':<14} {'who':<8} {'n':>5} {'m':>6} {'omega':>6} "
          f"{'max alpha(N(v))':>16} {'判定':>22}")
    print("-" * 82)
    for name, orig_f, kern_f in pairs:
        po, pk = E7 / orig_f, E7 / kern_f
        if not po.exists() or not pk.exists():
            print(f"{name}: 缺文件（{po.exists()=} {pk.exists()=}）")
            continue
        no, mo, ao, _ = read_metis(po)
        nk, mk, ak, _ = read_metis(pk)
        wo = max_clique(ao, no)
        wk = max_clique(ak, nk)
        awo, _, _ = alpha_neighborhood(ao, no)
        awk, _, _ = alpha_neighborhood(ak, nk)

        # 判定
        verdict = []
        if wk > wo:
            verdict.append("!! 团数上升 ⇒ 非诱导子图 ⇒ 不保 UDG")
        else:
            verdict.append(f"团数未升 (<= {wo}) ✓")
        if awk > 6:
            verdict.append(f"!! α(N(v))={awk} > 6 ⇒ 非 UDG")
        else:
            verdict.append(f"α(N(v))<=6 ✓")
        for who, nn, mm, ww, aa in (("原图", no, mo, wo, awo), ("核", nk, mk, wk, awk)):
            print(f"{name:<14} {who:<8} {nn:>5} {mm:>6} {ww:>6} {aa:>16} "
                  f"{(verdict[0] if who == '核' else ''):>22}")
        print(f"{'':<14} {'':<8} {'':>5} {'':>6} {'':>6} {'':>16} | 核判定: {' / '.join(verdict)}")
        print()

    print("注：团数检验是【硬证书】——超标即证伪；通过仅为必要条件。")
    print("    α(N(v)) <= 6 是表示无关的 UDG 必要条件，只能证伪不能证实。")


if __name__ == "__main__":
    main()
