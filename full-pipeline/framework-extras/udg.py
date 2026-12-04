"""Windows UDG toolbox. Uses Python's standard library and a native EXE."""
from pathlib import Path
import json
import os
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def invoke(script, args):
    sys.argv = [str(ROOT / script)] + args
    runpy.run_path(str(ROOT / script), run_name="__main__")


def _flag_value(args, name):
    """Return --name VALUE or --name=VALUE, else None."""
    prefix = name + "="
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(prefix):
            return a[len(prefix):]
    return None


def _has_flag(args, name):
    return any(a == name or a.startswith(name + "=") for a in args)


def _sibling_rb(graph):
    """Return True if a sibling JSON provides a usable rb."""
    j = Path(graph).with_suffix(".json")
    if not j.is_file():
        return False
    try:
        return json.loads(j.read_text(encoding="utf-8")).get("rb") is not None
    except Exception:
        return False


def auto(args):
    """Run the automatic reduce -> GRAPE -> MPS -> lift pipeline.

    - no --graph: prompt once;
    - no --out-dir: create ROOT/runs/auto_<unique>;
    - no --rb: pipeline reads metadata or infers from supplied coordinates;
    - explicit --graph/--out-dir/--rb are preserved.
    """
    args = list(args)
    if "--help" in args or "-h" in args:
        return subprocess.call([sys.executable, str(ROOT / "mps_pipeline.py")] + args)

    graph = _flag_value(args, "--graph")
    if graph is None:
        graph = input("输入或粘贴 .metis 图文件路径：").strip().strip('"')
        args = ["--graph", graph] + args

    if not _has_flag(args, "--out-dir"):
        out = ROOT / "runs" / ("auto_" + str(time.time_ns()))
        args += ["--out-dir", str(out)]

    if not _has_flag(args, "--rb"):
        rb = input("请输入 Rb（正数为指定值，0 自动读取/推断；默认0）：").strip() or "0"
        args += ["--rb", rb]
    return subprocess.call([sys.executable, str(ROOT / "mps_pipeline.py")] + args)


def demo():
    """Small, real end-to-end demo: N=25 graph with a non-empty kernel."""
    folder = ROOT / "runs" / ("demo_" + str(time.time_ns()))
    folder.mkdir(parents=True)
    graph = folder / "original"
    subprocess.run([sys.executable, str(ROOT / "udg_gen.py"), "--mode", "poisson",
                    "--n", "25", "--density", "1", "--rb", "2", "--seed", "2",
                    "--weights", "uniform", "--wmax", "5", "--out", str(graph)],
                   check=True)
    out = folder / "auto"
    print("演示：生成 25 点 UDG（Rb=2, seed=2）→ 缩减 → GRAPE → 真实 MPS → lift")
    code = auto(["--graph", str(graph) + ".metis", "--out-dir", str(out),
                 "--rb", "2", "--grape-iters", "2", "--samples", "16",
                 "--dt-fine", "0.01", "--maxdim", "32"])
    if code != 0:
        raise SystemExit(code)
    result = json.loads((out / "auto_result.json").read_text(encoding="utf-8"))
    kernel = result.get("bridge_result", {}).get("kernel", {})
    lifted = result.get("lifted", {})
    print("\n演示完成：原图 →", kernel.get("vertices"), "点核；lift 后选择",
          lifted.get("selected"), "点，权重", lifted.get("weight_original"))
    print("注意：这是 MPS 采样 + 加权修复得到的可行解，不证明最优。")
    print("结果目录：", out)


def menu():
    print("UDG 工具：生成/输入 → 保UDG缩减 → GRAPE 优化脉冲 → 真实MPS → 原图lift")
    print("1. 自动求解已有图（推荐）")
    print("2. 生成小图并自动求解（演示，约2分钟）")
    print("3. 仅缩减，等待手动 MPS（保留手动文件接口）")
    print("4. 生成自己的随机 UDG")
    choice = input("输入 1 / 2 / 3 / 4 [1]：").strip() or "1"
    if choice == "1":
        graph = input("输入或粘贴 .metis 图文件路径：").strip().strip('"')
        rb = input("距离阈值 Rb（留空则读同名 JSON）：").strip()
        out = ROOT / "runs" / ("auto_" + str(time.time_ns()))
        args = ["--graph", graph, "--out-dir", str(out)]
        if rb:
            args += ["--rb", rb]
        raise SystemExit(auto(args))
    if choice == "2":
        demo()
    elif choice == "3":
        graph = input("输入或粘贴 .metis 图文件路径：").strip().strip('"')
        output = ROOT / "runs" / ("mps_" + str(time.time_ns()))
        print("缩减后将等待MPS；将0/1解写入：", output / "kernel_solution.txt")
        invoke("bridge.py", ["run", "--backend", "native", "--graph", graph,
                             "--out-dir", str(output), "--wait-seconds", "86400"])
    elif choice == "4":
        n = input("顶点数 [400]：").strip() or "400"
        rb = input("连边距离阈值 [2]：").strip() or "2"
        seed = input("随机种子 [1]：").strip() or "1"
        prefix = ROOT / "data" / ("graph_" + str(time.time_ns()))
        invoke("udg_gen.py", ["--mode", "poisson", "--n", n, "--rb", rb,
                              "--density", "1", "--seed", seed, "--out", str(prefix)])
    else:
        raise SystemExit("未选择有效操作")


if __name__ == "__main__":
    args = sys.argv[1:]
    command = args.pop(0) if args else "menu"
    if command == "auto":
        raise SystemExit(auto(args))
    elif command == "generate":
        invoke("udg_gen.py", args)
    elif command == "reduce":
        invoke("bridge.py", ["run", "--backend", "native"] + args)
    elif command == "verify":
        invoke("bridge.py", ["verify"] + args)
    elif command == "demo":
        demo()
    elif command == "menu":
        menu()
    else:
        raise SystemExit("用法：python udg.py [auto 参数 | menu | demo | generate 参数 | reduce 参数 | verify 参数]")
