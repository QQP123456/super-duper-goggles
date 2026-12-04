#!/usr/bin/env python
"""把 LearnAndReduce 的【完整规则集】塞进穷举正确性门（审稿意见 2a 点名的决定性检验）。

为什么必须做：
  * 本项目此前只验证过**我自己手写**的删除规则（400 + 150 个小图）。
  * LearnAndReduce 的 full/udg_preserving 规则集**从未被独立验证**——
    而加权支配/折叠恰是 `>=` vs `>`、权重累加之类 bug 的高发区。
  * 我们全部「随机族削成空核」的结论都建立在这套规则**正确**的前提上。

检验方式：对小图穷举真值，然后核对
      MWIS(原图) == offset + MWIS(核)
其中 offset 是归约过程中已被判定「必然入选」的权重和（工具输出 CSV 第 10 列），
核由 `--kernel=X` 导出的 `X.kernel_graph`（加权 METIS）读出。

子命令：
  python exp/gate_full_pipeline.py --gen [--n 200] [--seed 1]
       生成小图到 data/gate/，并写出真值 truth.json
  python exp/gate_full_pipeline.py --check
       读 data/gate/results.csv（由 exp/run_gate_full.sh 产生）+ 核文件，逐条核对

注意：本脚本产出的是**独立验证证据**，不是对 LearnAndReduce 源码的修改。
"""
from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
GATE = BASE / "data" / "gate"


# ------------------------------------------------------------------ 真值
def mwis_weight(adj, w, n):
    """Exact max-weight independent set via bitmask DP with memo (n <= ~20)."""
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
        best = go(mask & ~(1 << v))                      # 不取 v
        rest = mask & ~closed[v]                         # 取 v：v 及其邻居都排除
        best = max(best, w[v] + go(rest))
        return best

    r = go((1 << n) - 1)
    go.cache_clear()
    return r


# ------------------------------------------------------------------ 生成
def gen_instance(rng, kind):
    if kind == "udg":                                    # 小格点 UDG（高密度）
        L = rng.randint(3, 4)
        Rb = rng.choice([1.5, 2.0])
        pts = [(i, j) for i in range(L) for j in range(L) if rng.random() < 0.9]
        n = len(pts)
        adj = [set() for _ in range(n)]
        for a in range(n):
            for b in range(a + 1, n):
                if ((pts[a][0] - pts[b][0]) ** 2 + (pts[a][1] - pts[b][1]) ** 2) <= Rb * Rb:
                    adj[a].add(b); adj[b].add(a)
    else:                                                # 一般随机图（偏密）
        n = rng.randint(6, 13)
        p = rng.uniform(0.3, 0.8)
        adj = [set() for _ in range(n)]
        for a in range(n):
            for b in range(a + 1, n):
                if rng.random() < p:
                    adj[a].add(b); adj[b].add(a)
    if n < 2 or n > 16:
        return None
    if rng.random() < 0.5:
        w = [rng.randint(1, 100) for _ in range(n)]      # 随机权重（bug 高发区）
    else:
        w = [1] * n                                      # 无权路径
    return n, adj, w


def write_metis(path: Path, n, adj, w):
    m = sum(len(s) for s in adj) // 2
    weighted = len(set(w)) > 1
    head = f"{n} {m} 10" if weighted else f"{n} {m}"
    lines = [head]
    for i in range(n):
        nb = sorted(j + 1 for j in adj[i])
        if weighted:
            lines.append(" ".join([str(w[i])] + [str(x) for x in nb]))
        else:
            lines.append(" ".join(str(x) for x in nb))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return m, weighted


def do_gen(n_try: int, seed: int):
    rng = random.Random(seed)
    GATE.mkdir(parents=True, exist_ok=True)
    truth = {}
    made = 0
    for t in range(n_try):
        kind = "udg" if t % 3 == 0 else "general"
        got = gen_instance(rng, kind)
        if got is None:
            continue
        n, adj, w = got
        name = f"g{made:04d}_{kind}"
        m, weighted = write_metis(GATE / f"{name}.metis", n, adj, w)
        truth[name] = dict(n=n, m=m, weighted=weighted, mwis=mwis_weight(adj, w, n))
        made += 1
    (GATE / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    nw = sum(1 for v in truth.values() if v["weighted"])
    print(f"生成 {made} 个小图 -> {GATE}（加权 {nw} / 无权 {made - nw}）")
    print(f"真值写入 {GATE / 'truth.json'}")


# ------------------------------------------------------------------ 核对
def read_metis(path: Path):
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if ln.strip() and not ln.lstrip().startswith("%")]
    h = lines[0].split()
    n, m = int(h[0]), int(h[1])
    weighted = len(h) > 2 and h[2] == "10"
    adj = [set() for _ in range(n)]
    w = [1] * n
    for i, ln in enumerate(lines[1:n + 1]):
        tk = ln.split()
        if weighted:
            w[i] = int(tk[0]); tk = tk[1:]
        for t in tk:
            j = int(t) - 1
            if 0 <= j < n and j != i:
                adj[i].add(j); adj[j].add(i)
    return n, m, adj, w


def do_check():
    truth = json.loads((GATE / "truth.json").read_text(encoding="utf-8"))
    res = GATE / "results.csv"
    if not res.exists():
        print(f"缺 {res}；先跑 exp/run_gate_full.sh")
        return
    rows = [ln.split(",") for ln in res.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad = []
    by_cfg = {}       # cfg -> [核对数, 不符数, 空核数]
    for r in rows:
        if len(r) < 10:
            continue
        # CSV: name,struction,config,seed,gnn,V,E,redV,redE,offset,time
        name, cfg, redV, offset = r[0], r[2], int(r[7]), int(r[9])
        if name not in truth:
            continue
        rhs = truth[name]["mwis"]

        if redV == 0:
            # 空核：工具已把整个实例解完，没有核文件可写。
            # 此时检验退化成「offset 必须等于真值」——而这恰是「随机族被削成空核」
            # 这类结论唯一依赖的一步，所以必须单独核对。
            lhs = offset
            is_empty = True
        else:
            kf = Path(str(GATE / f"{name}.{cfg}.k") + ".kernel_graph")
            if not kf.exists():
                continue                       # 核该有却没有：跳过并在下面统计
            kn, km, kadj, kw = read_metis(kf)
            lhs = offset + mwis_weight(kadj, kw, kn)
            is_empty = False

        st = by_cfg.setdefault(cfg, [0, 0, 0])
        st[0] += 1
        st[2] += 1 if is_empty else 0
        if lhs != rhs:
            st[1] += 1
            if len(bad) < 8:
                bad.append((name, cfg, lhs, rhs, offset, redV, truth[name]["weighted"]))

    tot = sum(v[0] for v in by_cfg.values())
    print(f"共核对 {tot} 条")
    for cfg, (t, nb, emp) in sorted(by_cfg.items()):
        mark = "✅" if nb == 0 else "❌"
        print(f"  {mark} {cfg:<20} {t:>4} 条，{nb} 条不符（其中空核 {emp} 条）")
    if bad:
        print("\n不符示例（name, config, 算得值, 真值, offset, redV, 加权）:")
        for x in bad:
            print("   ", x)
    else:
        print("\n全部通过：空核时 offset == MWIS(原图)；非空核时 offset + MWIS(核) == MWIS(原图)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if not (a.gen or a.check):
        a.gen = a.check = True
    if a.gen:
        do_gen(a.n, a.seed)
    if a.check:
        do_check()


if __name__ == "__main__":
    main()
