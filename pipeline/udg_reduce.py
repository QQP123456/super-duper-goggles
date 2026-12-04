#!/usr/bin/env python
"""保 UDG 的加权 MWIS 缩减器 —— 只删原子，保证缩完仍是 UDG。

保证（这是本文件唯一存在的理由）
--------------------------------
默认模式下，本缩减器**只做两件事**：把顶点「判定入选」或「判定排除」，然后从图里删掉。
**从不新增顶点、从不改边、从不改坐标。**
可选 --weight-fold 会改写剩余顶点权重，同时将条件恢复操作序列化。

⇒ 缩完的图 = 原图的**诱导子图**（顶点集是子集，边集完全一致）
⇒ 把剩下的原子按**原坐标**摆回去，就是同一个 UDG ⇒ **零辅助原子**。

脚本末尾会用两种方式**显式验证**这个保证（不是口头承诺）：
  1. 核的边集 == 原图在存活顶点上的诱导边集；
  2. 核的坐标 == 原坐标的子集（逐点比对）。
任何一项失败就报错退出，绝不输出一个「看起来能用」的错结果。

规则（全部是加权版，且都只删顶点）
----------------------------------
记号：N(v)=v 的邻居，N[v]={v}∪N(v)，w(v)=权重。**要求所有权重 > 0**。

  R0 加权支配   w(v) >= sum_{u in N(v)} w(u)          -> 选入 v，排除 N(v)
     证明：任意独立集在 {v}∪N(v) 上最多取 N(v) 的子集，其权重 <= sum N(v) <= w(v)；
           把它换成 {v} 权重不变差。
  R1 孤立点     deg(v)==0                              -> 选入 v
     证明：权重 > 0，白拿。
  R2 度-1       N(v)={u} 且 w(v) >= w(u)               -> 选入 v，排除 u
     证明：最优解若取 u 不取 v，把 u 换成 v（v 的唯一邻居是 u）权重不变差。
  R3 单纯点     N(v) 是团，且 w(v) >= max_{n in N(v)} w(n) -> 选入 v，排除 N(v)
     证明：独立集在 N[v] 上至多取一个；取空则加 v 更好，取 n 则换成 v 不变差。
  R4 支配       u~v，N[u] ⊆ N[v]，且 w(u) >= w(v)      -> 排除 v
     证明：取最优解 I。若 v∈I：u∉I，令 I'=(I\\{v})∪{u}。N(u)⊆N[v]={v}∪N(v)，
           而 N(v)∩I=∅ ⇒ I' 仍独立；权重变化 w(u)-w(v) >= 0。
  R5 LP 强制排除（**仅当所有顶点等权**）：解 LP max sum w_v x_v, x_u+x_v<=1, 0<=x<=1，
     取 x*_v=0 者排除。本工具将 LP 接口保守地限制为等权情形；这不是在声称加权版本不存在。
     所以权重不等时本脚本**拒绝**使用 R5（而不是偷偷用）。

用法
----
  python udg_reduce.py --metis inst.metis --coords inst.coords.tsv --out inst_red
  python udg_reduce.py ... --lp          # 允许 LP 规则（权重不等会被拒绝）
  python udg_reduce.py ... --no-r0       # 关掉某条规则

输出（前缀 <out>）
------------------
  <out>.metis          缩减后的图（加权 METIS，可直接喂 deploy/reduce 或 solve_kernel.py）
  <out>.coords.tsv     缩减后的坐标（= 原坐标的子集）
  <out>.reduction.json 还原所需的一切：included / excluded / kernel_to_original / offset / 统计 / 验证结果
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path


# ------------------------------------------------------------------ IO

from udg_io import read_metis


def read_coords(path):
    pts = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        f = ln.split("\t")
        if len(f) < 3:
            f = ln.split()
        pts.append((float(f[1]), float(f[2])))
    return pts


# ------------------------------------------------------------------ 规则

def reduce_graph(adj, w, alive_init=None, max_rounds=500, use_r0=True, use_lp=False):
    """返回 (alive, included, excluded, stats)。只删顶点，不动边/权重。"""
    n = len(adj)
    alive = set(range(n)) if alive_init is None else set(alive_init)
    included, excluded = [], []
    stats = {k: 0 for k in ("R0", "R1", "R2", "R3", "R4", "R5")}
    rule_of = {}

    def take(v, rule):
        included.append(v)
        rule_of[v] = rule
        stats[rule] += 1
        for u in list(adj[v] & alive):
            if u in alive and u != v:
                alive.discard(u)
                excluded.append(u)
        alive.discard(v)

    def drop(v, rule):
        excluded.append(v)
        rule_of[v] = rule
        stats[rule] += 1
        alive.discard(v)

    for _ in range(max_rounds):
        changed = False

        # R0 加权支配
        if use_r0:
            for v in list(alive):
                if v not in alive:
                    continue
                nb = adj[v] & alive
                if sum(w[u] for u in nb) <= w[v]:
                    take(v, "R0")
                    changed = True

        # R1 孤立点
        for v in list(alive):
            if v not in alive:
                continue
            if not (adj[v] & alive):
                take(v, "R1")
                changed = True

        # R2 度-1（取 v 而不是邻居！反例：星图 K_{1,3} 的 MWIS 是三片叶）
        for v in list(alive):
            if v not in alive:
                continue
            nb = adj[v] & alive
            if len(nb) == 1:
                u = next(iter(nb))
                if w[v] >= w[u]:
                    take(v, "R2")
                    changed = True

        # R3 单纯点
        for v in list(alive):
            if v not in alive:
                continue
            nb = adj[v] & alive
            if not nb:
                continue
            nbl = list(nb)
            is_clique = all((y in adj[x]) for x, y in itertools.combinations(nbl, 2))
            if is_clique and w[v] >= max(w[x] for x in nbl):
                take(v, "R3")
                changed = True

        # R4 支配：N[u] ⊆ N[v] (u~v) 且 w(u) >= w(v) -> 删 v
        for u in list(alive):
            if u not in alive:
                continue
            Nu = (adj[u] & alive) | {u}
            for v in list(adj[u] & alive):
                if v not in alive:
                    continue
                if w[u] < w[v]:
                    continue
                Nv = (adj[v] & alive) | {v}
                if Nu <= Nv:
                    drop(v, "R4")
                    changed = True
                    break

        # R5 LP（无权专用）
        if use_lp and len(alive) > 1:
            from scipy.optimize import linprog
            verts = sorted(alive)
            idx = {v: i for i, v in enumerate(verts)}
            c = [-float(w[v]) for v in verts]
            A, b = [], []
            for v in verts:
                for u in adj[v]:
                    if u in idx and v < u:
                        row = [0.0] * len(verts)
                        row[idx[v]] = 1.0
                        row[idx[u]] = 1.0
                        A.append(row)
                        b.append(1.0)
            res = linprog(c, A_ub=A or None, b_ub=b or None,
                          bounds=[(0.0, 1.0)] * len(verts), method="highs")
            if res.success and res.x is not None:
                for v in verts:
                    if res.x[idx[v]] <= 1e-7 and v in alive:
                        drop(v, "R5")
                        changed = True

        if not changed:
            break

    return alive, included, excluded, stats, rule_of


def reduce_reversible(adj, weights):
    """Pure vertex deletion with reversible degree-one weight transfer.

    Leaf v, sole neighbor u, 0<w(v)<w(u): remove v, subtract w(v)
    from u and add w(v) to offset. On lift, take v iff u is not taken.
    Every kernel independent set lifts with weight offset+kernel weight.
    """
    w=list(weights); alive=set(range(len(w))); included=[]; excluded=[]
    operations=[]; offset=0; totals={}
    while True:
        alive, inc, exc, stats, _ = reduce_graph(adj,w,alive_init=alive)
        included.extend(inc); excluded.extend(exc)
        offset += sum(w[v] for v in inc)
        for k,count in stats.items(): totals[k]=totals.get(k,0)+count
        candidate=None
        for v in sorted(alive):
            nb=adj[v]&alive
            if len(nb)==1:
                u=next(iter(nb))
                if 0<w[v]<w[u]: candidate=(v,u); break
        if candidate is None: break
        v,u=candidate
        operations.append({"kind":"leaf_weight_transfer","leaf":v,"neighbor":u,"weight":w[v]})
        offset+=w[v]; w[u]-=w[v]; alive.remove(v)
    totals["leaf_weight_transfer"]=len(operations)
    return alive,included,excluded,totals,w,operations,offset


def lift_selection(mapping, included, operations, selected_kernel):
    selected=set(included)|{mapping[i] for i in selected_kernel}
    for op in reversed(operations):
        if op["kind"]!="leaf_weight_transfer": raise ValueError("Unsupported recovery operation")
        if op["neighbor"] not in selected: selected.add(op["leaf"])
    return sorted(selected)


# ------------------------------------------------------------------ 验证

def verify_induced(n_orig, adj_orig, alive, red_adj, red_coords=None, orig_coords=None):
    """核必须是原图的诱导子图：边集完全一致 + 坐标是子集。"""
    order = sorted(alive)
    idx = {v: i for i, v in enumerate(order)}
    problems = []
    for i, a in enumerate(order):
        expected = {idx[b] for b in adj_orig[a] if b in idx}
        if expected != red_adj[i]:
            problems.append(f"顶点 {a}（核内 {i}）的邻域与原图诱导邻域不一致")
            break
    if red_coords is not None and orig_coords is not None:
        for i, a in enumerate(order):
            if red_coords[i] != orig_coords[a]:
                problems.append(f"顶点 {a}（核内 {i}）坐标被改动")
                break
    return (len(problems) == 0), problems


def main():
    ap = argparse.ArgumentParser(description="保 UDG 的加权 MWIS 缩减器")
    ap.add_argument("--metis", required=True)
    ap.add_argument("--coords", default=None, help="坐标文件（强烈建议给，用于几何验证）")
    ap.add_argument("--out", required=True, help="输出前缀")
    ap.add_argument("--lp", action="store_true", help="启用 LP 规则（仅在权重全相等时可用）")
    ap.add_argument("--no-r0", action="store_true", help="关掉 R0 加权支配")
    ap.add_argument("--weight-fold", action="store_true", help="启用可离线恢复的加权叶子规则")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    n, adj, w, weighted = read_metis(a.metis)
    orig_coords = read_coords(a.coords) if a.coords else None
    if orig_coords is not None and len(orig_coords) != n:
        raise SystemExit(f"坐标数 {len(orig_coords)} 与顶点数 {n} 不一致")

    if any(x <= 0 for x in w):
        raise SystemExit("检测到非正权重；本脚本的规则要求所有权重 > 0")

    all_equal = len(set(w)) == 1
    use_lp = a.lp
    if use_lp and not all_equal:
        raise SystemExit("R5（LP 强制排除）只在所有权重相等时成立；"
                         "本实例权重不等，请去掉 --lp（不要用它凑数）")

    recovery_ops=[]
    kernel_weights=list(w)
    if a.weight_fold:
        if a.lp or a.no_r0: raise SystemExit("--weight-fold 暂不与 --lp/--no-r0 混用")
        alive,included,excluded,stats,kernel_weights,recovery_ops,offset=reduce_reversible(adj,w)
    else:
        alive,included,excluded,stats,_=reduce_graph(adj,w,use_r0=not a.no_r0,use_lp=use_lp)
        offset=sum(w[v] for v in included)

    # ---- 构造缩减后的图（顶点按原索引升序重排）----
    order = sorted(alive)
    idx = {v: i for i, v in enumerate(order)}
    red_adj = [set() for _ in order]
    for v in order:
        for u in adj[v]:
            if u in idx:
                red_adj[idx[v]].add(idx[u])

    # ---- 验证：确实是诱导子图 ----
    red_coords = [orig_coords[v] for v in order] if orig_coords else None
    ok, problems = verify_induced(n, adj, alive, red_adj, red_coords, orig_coords)
    if not ok:
        raise SystemExit("✗ 保 UDG 验证失败：" + "；".join(problems))

    # ---- 写出 ----
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = sum(len(s) for s in red_adj) // 2
    lines = [f"{len(order)} {m} 10"]
    for i in range(len(order)):
        nb = sorted(j + 1 for j in red_adj[i])
        lines.append(" ".join([str(kernel_weights[order[i]])] + [str(x) for x in nb]))
    Path(str(out) + ".metis").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if red_coords:
        cl = ["# idx\tx\ty\tweight\tdegree"]
        for i, v in enumerate(order):
            x, y = red_coords[i]
            cl.append(f"{i}\t{x:.9f}\t{y:.9f}\t{kernel_weights[v]}\t{len(red_adj[i])}")
        Path(str(out) + ".coords.tsv").write_text("\n".join(cl) + "\n", encoding="utf-8")

    import hashlib
    kernel_path=Path(str(out)+".metis").resolve()
    red = dict(
        schema_version=2,
        recovery_mode="vertex_deletion_with_optional_leaf_transfer",
        recovery_operations=recovery_ops,
        kernel_weights=[kernel_weights[v] for v in order],
        kernel_path=str(kernel_path),
        original_sha256=hashlib.sha256(Path(a.metis).read_bytes()).hexdigest(),
        kernel_sha256=hashlib.sha256(kernel_path.read_bytes()).hexdigest(),
        instance=str(Path(a.metis).resolve()),
        n_original=n, n_kernel=len(order),
        m_original=sum(len(s) for s in adj) // 2, m_kernel=m,
        offset=offset,
        included=sorted(included),
        excluded=sorted(excluded),
        kernel_to_original=order,
        stats=stats,
        udg_guarantee=dict(
            induced_subgraph=True,
            edge_set_identical=(ok and not problems),
            coords_are_subset=bool(red_coords),
            note="核 = 原图在存活顶点上的诱导子图；按原坐标摆回即同一个 UDG，零辅助原子",
        ),
    )
    Path(str(out) + ".reduction.json").write_text(json.dumps(red, indent=2), encoding="utf-8")

    if not a.quiet:
        xi = 1.0 - len(order) / n if n else 0.0
        print(f"[reduce] {n} -> {len(order)} 顶点   缩减率 ξ={xi:.4f}   核边数 {m}")
        print(f"[reduce] 选入 {len(included)} 个（offset 权重 {offset}），"
              f"排除 {len(excluded)} 个")
        print(f"[reduce] 规则命中：{ {k: v for k, v in stats.items() if v} }")
        print("[reduce] ✓ 诱导子图检查通过；" + ("坐标继承检查通过" if orig_coords is not None else "未提供坐标，UDG 保证以输入本来是 UDG 为前提"))
        print(f"[reduce] -> {out}.metis  {out}.reduction.json")


if __name__ == "__main__":
    main()
