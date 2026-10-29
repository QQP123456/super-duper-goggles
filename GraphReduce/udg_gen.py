#!/usr/bin/env python
"""UDG 实例生成器 —— 不限于方格，输出 LearnAndReduce 兼容的 METIS + 坐标。

为什么要有坐标文件
------------------
「缩完还是不是 UDG」这件事**只能靠坐标验证**：只要核里的原子坐标是原坐标的子集，
它就一定还是 UDG（否则得证明核能被重新摆成一个单位圆盘图）。
所以本生成器**永远同时输出坐标**，后面的缩减/还原都拿它当锚。

三种排布
--------
  poisson   随机撒点（就是你们结论里「随机撒」那一族；硬件不重排即可实现）
  lattice   L×L 格点、按密度 rho 随机占据（重排后的阵列）
  jitter    lattice + 坐标抖动（重排但不完美的实际情形）

输出（--out 是前缀）
--------------------
  <out>.metis       加权 METIS：首行 "n m 10"，每行 "weight nbr1 nbr2 ..."（1-indexed、升序）
                    ⇒ 可直接喂给 ./deploy/reduce 和 solve_kernel.py
  <out>.coords.tsv  每行 "idx<TAB>x<TAB>y<TAB>weight"（idx 从 0 开始）
  <out>.json        参数 + 统计 + UDG 自检结果

用法示例
--------
  python udg_gen.py --mode poisson --n 400 --density 1.0 --rb 2.0 --seed 1 --out inst
  python udg_gen.py --mode lattice --L 20 --rho 1.0 --rb 2.0 --seed 1 --out lat
  python udg_gen.py --mode jitter  --L 20 --rho 1.0 --rb 2.0 --jitter 0.15 --out jit
  python udg_gen.py --mode poisson --n 400 --rb 2.0 --min-dist 0.5 --out lam   # 强制 λ-precision

约定
----
* **长度单位任意**，只要你记得 R_b 和坐标同单位（硬件上就是 µm）。
* 距离判据：`d <= R_b`（含端点）。这与 D:\\Desktop\\LearnAndReduce\\gen_udg_lattice.sh 一致。
* 权重：`uniform` = 1..wmax 均匀整数；`unit` = 全 1（无权）；`file` 不适用（本脚本生成）。
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


# ------------------------------------------------------------------ 生成

def _grid_key(x, y, cell):
    return (int(math.floor(x / cell)), int(math.floor(y / cell)))


def gen_poisson(n_target, side, rb, min_dist, rng):
    """泊松点 + 可选最小间距（拒绝采样，用网格加速）。"""
    pts = []
    if min_dist <= 0:
        for _ in range(n_target):
            pts.append((rng.uniform(0.0, side), rng.uniform(0.0, side)))
        return pts

    cell = min_dist
    grid = {}
    attempts = 0
    limit = n_target * 200 + 1000
    while len(pts) < n_target and attempts < limit:
        attempts += 1
        x, y = rng.uniform(0.0, side), rng.uniform(0.0, side)
        cx, cy = _grid_key(x, y, cell)
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (px, py) in grid.get((cx + dx, cy + dy), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < min_dist * min_dist:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            pts.append((x, y))
            grid.setdefault((cx, cy), []).append((x, y))
    if len(pts) < n_target:
        print(f"# 警告：最小间距 {min_dist} 下只放下 {len(pts)}/{n_target} 个点")
    return pts


def gen_lattice(L, rho, rb, jitter, rng):
    pts = []
    for i in range(L):
        for j in range(L):
            if rng.random() < rho:
                x, y = float(i), float(j)
                if jitter > 0:
                    x += rng.gauss(0.0, jitter)
                    y += rng.gauss(0.0, jitter)
                pts.append((x, y))
    return pts


def build_edges(pts, rb):
    n = len(pts)
    adj = [set() for _ in range(n)]
    rb2 = rb * rb
    # 网格加速：格子边长取 rb
    grid = {}
    cell = rb if rb > 0 else 1.0
    for i, (x, y) in enumerate(pts):
        grid.setdefault(_grid_key(x, y, cell), []).append(i)
    for i, (x, y) in enumerate(pts):
        cx, cy = _grid_key(x, y, cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((cx + dx, cy + dy), ()):
                    if j <= i:
                        continue
                    xj, yj = pts[j]
                    if (x - xj) ** 2 + (y - yj) ** 2 <= rb2:
                        adj[i].add(j)
                        adj[j].add(i)
    return adj


# ------------------------------------------------------------------ 输出

def write_metis(path: Path, pts, adj, weights):
    n = len(pts)
    m = sum(len(s) for s in adj) // 2
    lines = [f"{n} {m} 10"]
    for i in range(n):
        nb = sorted(j + 1 for j in adj[i])
        lines.append(" ".join([str(weights[i])] + [str(x) for x in nb]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return m


def write_coords(path: Path, pts, weights, adj):
    lines = ["# idx\tx\ty\tweight\tdegree"]
    for i, (x, y) in enumerate(pts):
        lines.append(f"{i}\t{x:.9f}\t{y:.9f}\t{weights[i]}\t{len(adj[i])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_udg(pts, adj, rb, tol=1e-9):
    """从坐标重新算一遍边，和给定邻接表比对。相等 ⇒ 这确实是一张 UDG。"""
    n = len(pts)
    bad = 0
    rb2 = rb * rb
    for i in range(n):
        recomputed = set()
        xi, yi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, yj = pts[j]
            if (xi - xj) ** 2 + (yi - yj) ** 2 <= rb2 + tol:
                recomputed.add(j)
        if recomputed != adj[i]:
            bad += 1
    return bad == 0, bad


def main():
    ap = argparse.ArgumentParser(description="UDG 实例生成器（输出 METIS + 坐标）")
    ap.add_argument("--mode", choices=["poisson", "lattice", "jitter"], default="poisson")
    ap.add_argument("--out", required=True, help="输出前缀，例如 data/inst")
    ap.add_argument("--n", type=int, default=400, help="poisson 目标点数")
    ap.add_argument("--density", type=float, default=1.0, help="poisson 密度（点/单位面积）")
    ap.add_argument("--L", type=int, default=20, help="lattice/jitter 的边长")
    ap.add_argument("--rho", type=float, default=1.0, help="lattice/jitter 占据概率")
    ap.add_argument("--jitter", type=float, default=0.0, help="jitter 模式下坐标抖动标准差")
    ap.add_argument("--rb", type=float, required=True, help="阻塞半径（与坐标同单位）")
    ap.add_argument("--min-dist", type=float, default=0.0,
                    help="强制最小间距（λ-precision）；0 = 不强制")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--weights", choices=["uniform", "unit"], default="uniform")
    ap.add_argument("--wmax", type=int, default=100)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    if a.mode == "poisson":
        side = math.sqrt(max(a.n, 1) / max(a.density, 1e-12))
        pts = gen_poisson(a.n, side, a.rb, a.min_dist, rng)
        if a.min_dist > 0 and a.min_dist > a.rb:
            print("# 提示：min_dist > rb，图会是空边集（每个点都是孤立点）")
    else:
        jitter = a.jitter if a.mode == "jitter" else 0.0
        if a.mode == "jitter" and jitter <= 0:
            print("# 警告：jitter 模式但 --jitter=0，等价于 lattice")
        pts = gen_lattice(a.L, a.rho, a.rb, jitter, rng)

    adj = build_edges(pts, a.rb)
    if a.weights == "unit":
        weights = [1] * len(pts)
    else:
        weights = [rng.randint(1, a.wmax) for _ in pts]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = write_metis(Path(str(out) + ".metis"), pts, adj, weights)
    write_coords(Path(str(out) + ".coords.tsv"), pts, weights, adj)

    ok, bad = verify_udg(pts, adj, a.rb)
    n = len(pts)
    info = dict(mode=a.mode, n=n, m=m, rb=a.rb, seed=a.seed,
                weights=a.weights, wmax=a.wmax if a.weights == "uniform" else 1,
                density=(n / (a.L * a.L) if a.mode != "poisson" else a.density),
                mean_degree=(2 * m / n if n else 0.0),
                min_dist_enforced=a.min_dist,
                udg_verified=ok, udg_mismatched_vertices=bad)
    Path(str(out) + ".json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"[gen] {a.mode} n={n} m={m} 平均度={info['mean_degree']:.2f} "
          f"rb={a.rb} seed={a.seed} weights={a.weights}")
    print(f"[gen] UDG 自检: {'通过' if ok else f'失败（{bad} 个顶点）'}")
    print(f"[gen] -> {out}.metis  {out}.coords.tsv  {out}.json")
    if a.min_dist > 0:
        d = min((math.dist(pts[i], pts[j]) for i in range(n) for j in range(i + 1, n)),
                default=float("nan"))
        print(f"[gen] 实测最小间距 d_min={d:.4f}  =>  lambda=d_min/rb={d / a.rb:.4f}")


if __name__ == "__main__":
    main()
