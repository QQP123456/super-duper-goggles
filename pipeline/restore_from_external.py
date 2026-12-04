#!/usr/bin/env python
"""用【别人的核 + 别人的核解】做还原，映射靠坐标恢复。

背景
----
`udg-400-800-20261019/` 那份实验的缩减器比我们强（15 条规则 + 权重改写），
它的 HANDOFF 里说「mapping 和 offset 不足以替代完整恢复栈」——因为它**没把映射存下来**。

但我们的检查发现：它的核 **顶点是原顶点的子集、坐标完全一致、边集完全等于诱导边集**。
⇒ 映射可以**按坐标**无损恢复。本脚本就是干这个，并逐项核对能否复现它的 lifted 解。

它证明了什么
-----------
1. 两份工作的**结果可互相验证**（不是各说各话）；
2. 「只删顶点 + 改权重」这类缩减，**mapping + offset 其实够用来还原顶点集合与总权重**
   （前提是顶点/边真的只被删除——这需要按本脚本的方式验一遍，不能假设）；
3. 权重是被改写的，所以**还原时必须从原图取原始权重**，不能用核里的权重。

用法
----
  python restore_from_external.py --dir ../../udg-400-800-20261019/data --cases 8
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_vertices(p):
    out = []
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        out.append((int(r["vertex"]), int(r["x_scaled"]), int(r["y_scaled"]), int(r["weight"])))
    return out


def read_edges(p):
    s = set()
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        a, b = int(r["source"]), int(r["target"])
        s.add((min(a, b), max(a, b)))
    return s


def read_sel(p):
    sel, w = set(), {}
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        v = int(r["vertex"])
        w[v] = int(r["weight"])
        if r["selected"] == "1":
            sel.add(v)
    return sel, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cases", type=int, default=8)
    a = ap.parse_args()
    data = Path(a.dir)
    rows = list(csv.DictReader(open(data / "results.csv", encoding="utf-8-sig")))
    pool = [r for r in rows if r["kernel_n"] not in ("0", "") and r["lift_ok"] == "1"
            and int(r["kernel_n"]) > 40]
    step = max(1, len(pool) // a.cases)
    sample = pool[::step][:a.cases]

    print(f"{'case':>5} {'核点':>5} {'映射':>6} {'核边=诱导':>9} "
          f"{'解集合相同':>10} {'权重相同':>8} {'offset+核解=lift':>15}")
    print("-" * 76)
    ok_all = True
    for r in sample:
        c = r["case_id"]
        ov = read_vertices(data / "inputs" / f"case_{c}.vertices.csv")
        kv = read_vertices(data / "kernels" / f"case_{c}.vertices.csv")
        oe = read_edges(data / "inputs" / f"case_{c}.edges.csv")
        ke = read_edges(data / "kernels" / f"case_{c}.edges.csv")

        by_xy = {(x, y): (i, w) for i, x, y, w in ov}
        if any((x, y) not in by_xy for _, x, y, _ in kv):
            print(f"{c:>5}  坐标匹配失败"); ok_all = False; continue
        mp = {i: by_xy[(x, y)][0] for i, x, y, _ in kv}

        ke_o = {(min(mp[s], mp[t]), max(mp[s], mp[t])) for s, t in ke}
        keep = set(mp.values())
        induced = {(s, t) for s, t in oe if s in keep and t in keep}
        edges_ok = (ke_o == induced)

        ksel, kw = read_sel(data / "solutions" / f"case_{c}.kernel.csv")
        lsel, lw = read_sel(data / "solutions" / f"case_{c}.lifted.csv")
        mapped_sel = {mp[v] for v in ksel if v in mp}
        set_ok = (mapped_sel == lsel)

        orig_w = {i: w for i, _, _, w in ov}
        w_mapped = sum(orig_w[v] for v in mapped_sel)
        w_lifted = sum(orig_w[v] for v in lsel)
        w_ok = (w_mapped == w_lifted == int(r["lifted_weight"]))

        offset = int(r["offset"])
        pred = offset + sum(kw[v] for v in ksel)
        pred_ok = (pred == int(r["lifted_weight"]))

        ok_all = ok_all and edges_ok and set_ok and w_ok and pred_ok
        print(f"{c:>5} {len(kv):>5} {'OK':>6} {str(edges_ok):>9} "
              f"{str(set_ok):>10} {str(w_ok):>8} {str(pred_ok):>15}")

    print("-" * 76)
    print(("✓ 全部复现：坐标映射无损，我们的还原逻辑与他们的 lift 结果一致"
           if ok_all else "✗ 有不一致，需细查"))


if __name__ == "__main__":
    main()
