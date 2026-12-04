#!/usr/bin/env python
"""对 udg-400-800 那批数据做**全局**判定：核是不是原图的诱导子图。

为什么值得单独跑一遍
--------------------
对方报告里 `kernel_geometry_ok=1`，但那是**它自己**的口径。
我们关心的是更硬的一条：**核的顶点是不是原原子的子集、坐标有没有动、边集是不是完全等于诱导边集**。
只要这三条成立，核就是原图的诱导子图 ⇒ 按原坐标摆回去还是同一个 UDG ⇒ 零辅助原子。

注意：核的顶点编号是**重新编号**的（1..k），所以必须**按坐标**匹配，不能按编号。

用法
----
  python check_external_udg.py --dir ../../udg-400-800-20261019/data
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_vertices(p):
    return [(int(r["vertex"]), int(r["x_scaled"]), int(r["y_scaled"]))
            for r in csv.DictReader(open(p, encoding="utf-8-sig"))]


def read_edges(p):
    s = set()
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        a, b = int(r["source"]), int(r["target"])
        s.add((min(a, b), max(a, b)))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    rows = list(csv.DictReader(open(d / "results.csv", encoding="utf-8-sig")))

    tot = coord_ok = edge_ok = empty = 0
    fails = []
    for r in rows:
        c = r["case_id"]
        kv = read_vertices(d / "kernels" / ("case_%s.vertices.csv" % c))
        tot += 1
        if not kv:                      # 空核：没有顶点，视为通过
            empty += 1
            coord_ok += 1
            edge_ok += 1
            continue
        ov = read_vertices(d / "inputs" / ("case_%s.vertices.csv" % c))
        by = {(x, y): i for i, x, y in ov}
        if any((x, y) not in by for _, x, y in kv):
            fails.append((c, "坐标不是原坐标的子集"))
            continue
        mp = {i: by[(x, y)] for i, x, y in kv}
        coord_ok += 1

        oe = read_edges(d / "inputs" / ("case_%s.edges.csv" % c))
        ke = read_edges(d / "kernels" / ("case_%s.edges.csv" % c))
        ko = {(min(mp[s], mp[t]), max(mp[s], mp[t])) for s, t in ke}
        keep = set(mp.values())
        ind = {(s, t) for s, t in oe if s in keep and t in keep}
        if ko == ind:
            edge_ok += 1
        else:
            fails.append((c, "边差 多 %d 缺 %d" % (len(ko - ind), len(ind - ko))))

    print("检查 %d 个案例（其中空核 %d 个）" % (tot, empty))
    print("  核坐标是原坐标子集 : %d/%d" % (coord_ok, tot))
    print("  核边集 == 诱导边集 : %d/%d" % (edge_ok, tot))
    if fails:
        print("  失败样例：", fails[:5])
        print("\n⇒ 不是纯删除，不能直接按原坐标嵌回")
    else:
        print("\n⇒ 全部是诱导子图 ⇒ 顶点/边只被删除（权重可能被改写）⇒ 零辅助原子成立")


if __name__ == "__main__":
    main()
