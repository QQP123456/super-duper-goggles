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


def demo():
    folder = ROOT / "runs" / ("demo_" + str(time.time_ns()))
    folder.mkdir(parents=True)
    original = folder / "original"
    subprocess.run([sys.executable, str(ROOT / "udg_gen.py"), "--mode", "poisson",
                    "--n", "400", "--density", "1", "--rb", "2", "--seed", "1",
                    "--weights", "uniform", "--wmax", "10", "--out", str(original)], check=True)
    output = folder / "reduced"
    child = subprocess.Popen([sys.executable, str(ROOT / "bridge.py"), "run", "--backend", "native",
                              "--graph", str(original) + ".metis", "--out-dir", str(output),
                              "--time-limit", "2", "--wait-seconds", "60"])
    try:
        deadline = time.monotonic() + 90
        while not (output / "kernel.ready.json").exists():
            if child.poll() is not None:
                raise RuntimeError("缩减程序提前结束，请查看运行日志")
            if time.monotonic() > deadline:
                raise TimeoutError("等待缩减完成超时")
            time.sleep(0.1)
        ready = json.loads((output / "kernel.ready.json").read_text())
        if ready["kernel_vertices"]:
            subprocess.run([sys.executable, str(ROOT / "mps_stub.py"), "--kernel",
                            str(output / "kernel.kernel_graph"), "--out",
                            str(output / "kernel_solution.txt"), "--mode", "greedy"], check=True)
        if child.wait(timeout=90):
            raise RuntimeError("恢复失败，请查看 result.json")
    except BaseException:
        if child.poll() is None:
            # Request cancellation so the controller also cleans up its engine.
            (output / "CANCEL").touch()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    print("\n演示完成：400 个顶点 →", result["kernel"]["vertices"], "个顶点。")
    print("已恢复原图可行解；演示使用贪心解，不代表你的 MPS，也不保证最优。")
    print("结果目录：", output)


def menu():
    print("UDG Windows 工具：生成图 → 保UDG缩减 → 接收MPS解 → 恢复原图")
    print("1. 一键演示（自动生成400点图、缩减并恢复）")
    print("2. 生成自己的随机UDG图")
    print("3. 缩减已有图，等待你的MPS解")
    choice = input("输入 1 / 2 / 3：").strip()
    if choice == "1":
        demo()
    elif choice == "2":
        n = input("顶点数 [400]：").strip() or "400"
        rb = input("连边距离阈值 [2]：").strip() or "2"
        seed = input("随机种子 [1]：").strip() or "1"
        prefix = ROOT / "data" / ("graph_" + str(time.time_ns()))
        invoke("udg_gen.py", ["--mode", "poisson", "--n", n, "--rb", rb,
                              "--density", "1", "--seed", seed, "--out", str(prefix)])
    elif choice == "3":
        graph = input("输入或粘贴 .metis 图文件路径：").strip().strip('"')
        output = ROOT / "runs" / ("mps_" + str(time.time_ns()))
        print("缩减后将等待MPS；将0/1解写入：", output / "kernel_solution.txt")
        invoke("bridge.py", ["run", "--backend", "native", "--graph", graph,
                             "--out-dir", str(output), "--wait-seconds", "86400"])
    else:
        raise SystemExit("未选择有效操作")


if __name__ == "__main__":
    args = sys.argv[1:]
    command = args.pop(0) if args else "menu"
    if command == "generate":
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
        raise SystemExit("用法：python udg.py [menu | demo | generate 参数 | reduce 参数 | verify 参数]")
