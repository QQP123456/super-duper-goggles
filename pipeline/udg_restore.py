#!/usr/bin/env python
"""把「缩减后图上的解」还原成「原始图上的解」。

为什么还原这么简单
------------------
因为缩减器**只删顶点**，没有折叠、没有造点、没有改边。所以：

    原始解 = (缩减时判定入选的顶点)  ∪  (核上解出来的顶点，按其原始编号映射回去)

不存在需要「撤销折叠」的栈——这正是只用删除型规则的额外好处：
**LearnAndReduce 的还原器要处理折叠栈，我们不需要。**

安全网
------
索引错位（0-based vs 1-based）是这类脚本最常见的致命错误，所以本脚本
**永远**在原始图上跑一次独立性检查，并核对总权重：

    总权重 = offset + 核上解的权重
    选出的顶点在**原始图**中两两不相邻

任何一项不符就报错退出。

用法
----
  1) 用你自己的求解器（solve_kernel.py）直接把核解出来并还原：
     python udg_restore.py --reduction inst_red.reduction.json --reduced inst_red.metis \
                           --solve --solver-path D:/Desktop/LearnAndReduce/solve_kernel.py

  2) 用别的求解器（例如你的 MPS 求解器）把核解出来，只把「选了哪些顶点」交给我：
     python udg_restore.py --reduction inst_red.reduction.json --solution sol.txt
     （sol.txt 里是**核的局部索引**，一行一个或空格/逗号分隔；默认 0-based，用 --base 1 切到 1-based）

输出
----
  <out>.solution.tsv   原始图的选中顶点：idx<TAB>x<TAB>y<TAB>weight
  <out>.solution.json  选中集合 + 总权重 + 各项校验结果
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


from udg_io import read_metis
from udg_reduce import lift_selection


def parse_solution(path, base, fmt="indices", n=None):
    tokens=[]
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        tokens.extend(line.split("#",1)[0].replace(","," ").split())
    vals=list(map(int,tokens))
    if fmt=="vector":
        if len(vals)!=n or any(v not in (0,1) for v in vals):
            raise ValueError("0/1 向量长度必须等于核顶点数")
        return [i for i,v in enumerate(vals) if v]
    if len(set(vals))!=len(vals): raise ValueError("解包含重复顶点")
    return [v-base for v in vals]


def main():
    ap = argparse.ArgumentParser(description="把核上的解还原成原始图的解")
    ap.add_argument("--reduction", required=True, help="udg_reduce.py 产出的 .reduction.json")
    ap.add_argument("--reduced", default=None, help="缩减后的 .metis（--solve 时需要）")
    ap.add_argument("--solution", default=None, help="核的局部索引文件")
    ap.add_argument("--solution-format", choices=["indices","vector"], default="indices")
    ap.add_argument("--base", type=int, default=0, choices=[0, 1],
                    help="--solution 文件的索引起点（默认 0-based）")
    ap.add_argument("--solve", action="store_true",
                    help="直接 import 你现有的 solve_kernel.py 来解核")
    ap.add_argument("--solver-path", default="D:/Desktop/LearnAndReduce/solve_kernel.py")
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--method", default="auto", choices=["auto", "highs", "bb"])
    ap.add_argument("--out", required=True, help="输出前缀")
    a = ap.parse_args()

    red = json.loads(Path(a.reduction).read_text(encoding="utf-8"))
    k2o = red["kernel_to_original"]
    included = red["included"]
    offset = red["offset"]
    n_orig = red["n_original"]
    n_kern = red["n_kernel"]

    # 读原始图的边与权重，用于最终校验
    inst = Path(red["instance"])
    import hashlib
    if red.get("original_sha256") and hashlib.sha256(inst.read_bytes()).hexdigest()!=red["original_sha256"]:
        raise SystemExit("原图已变化，与恢复记录不匹配")
    nn,adj,w,_=read_metis(inst)
    if nn!=n_orig: raise SystemExit("原图顶点数与恢复记录不符")
    if len(k2o)!=n_kern or len(set(k2o))!=n_kern or any(v<0 or v>=nn for v in k2o):
        raise SystemExit("恢复映射无效")
    kp=Path(a.reduced or red.get("kernel_path", ""))
    if red.get("kernel_sha256"):
        if not kp.is_file() or hashlib.sha256(kp.read_bytes()).hexdigest()!=red["kernel_sha256"]:
            raise SystemExit("核文件与恢复记录不匹配")
    kw=red.get("kernel_weights",[w[v] for v in k2o])

    # ---- 取得核上的解 ----
    kernel_opt = None
    timed_out = False
    source = None
    if a.solve:
        if not a.reduced:
            raise SystemExit("--solve 需要 --reduced <缩减后的 .metis>")
        sp = Path(a.solver_path)
        if not sp.exists():
            raise SystemExit(f"找不到求解器 {sp}")
        sys.path.insert(0, str(sp.parent))
        import solve_kernel as sk  # noqa: E402  （只 import，不修改）
        nk, wk, ak, _ek = sk.read_metis(str(a.reduced))
        if nk != n_kern:
            raise SystemExit(f"核的顶点数不一致：metis={nk}, reduction.json={n_kern}")
        kernel_opt, chosen, timed_out = sk.solve_mwis(nk, wk, ak, a.time_limit, a.method)
        # solve_kernel 的 chosen 是 1-indexed
        sel_kernel = [v - 1 for v in chosen]
        source = f"solve_kernel.py ({a.method})"
    elif a.solution:
        sel_kernel = parse_solution(a.solution, a.base, a.solution_format, n_kern)
        source = f"file {a.solution} (base={a.base})"
    else:
        raise SystemExit("要么给 --solution，要么给 --solve")

    bad = [i for i in sel_kernel if not (0 <= i < n_kern)]
    if bad:
        raise SystemExit(f"解里的索引越界（核只有 {n_kern} 个顶点）：{bad[:5]}")

    # ---- 映射回原图 ----
    mapped = [k2o[i] for i in sel_kernel]
    solution = lift_selection(k2o,included,red.get("recovery_operations",[]),sel_kernel)

    # ---- 校验 ----
    problems = []
    for idx, v in enumerate(solution):
        if v < 0 or v >= n_orig:
            problems.append(f"索引越界 {v}")
            break
    if not problems:
        for i, v in enumerate(solution):
            for u in solution[i + 1:]:
                if u in adj[v]:
                    problems.append(f"选出的 {v} 与 {u} 在原图中相邻（不独立）")
                    break
            if problems:
                break

    total = sum(w[v] for v in solution)
    kernel_value = sum(kw[i] for i in set(sel_kernel))
    expect = offset + kernel_value
    if expect is not None and total != expect:
        problems.append(f"权重不符：还原得到 {total}，但 offset+核最优 = {expect}")
    # 若没给参考最优值（--solution 分支），就只能靠上面的独立性校验。

    if problems:
        raise SystemExit("✗ 还原校验失败：" + "；".join(problems[:5]))

    # ---- 写输出 ----
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sol_tsv = Path(str(out) + ".solution.tsv")
    rows = ["# idx\tweight\tfrom"]
    inc_set = set(included)
    for v in solution:
        rows.append(f"{v}\t{w[v]}\t{'included' if v in inc_set else 'kernel'}")
    sol_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    info = dict(
        n_original=n_orig, n_kernel=n_kern,
        n_selected=len(solution),
        total_weight=total,
        offset=offset,
        kernel_opt=kernel_opt if not timed_out else None,
        kernel_solution_weight=kernel_value,
        optimality_proved=bool(a.solve and not timed_out),
        selected_original=solution,
        source=source,
        timed_out=timed_out,
        verification=dict(independent_in_original=True,
                          weight_matches_offset_plus_kernel=(expect is None or total == expect)),
    )
    Path(str(out) + ".solution.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"[restore] 核 {n_kern} 顶点 -> 解出 {len(sel_kernel)} 个；"
          f"还原后原图共选 {len(solution)} 个顶点")
    print(f"[restore] 总权重 {total}"
          + (f"  （= offset {offset} + 核解权重 {kernel_value} ✓）" if expect is not None else ""))
    print(f"[restore] ✓ 独立性校验通过（在**原始图**中两两不相邻）")
    if timed_out:
        print("[restore] ⚠️ 核求解超时，结果不保证最优")
    print(f"[restore] -> {out}.solution.tsv  {out}.solution.json")


if __name__ == "__main__":
    main()
