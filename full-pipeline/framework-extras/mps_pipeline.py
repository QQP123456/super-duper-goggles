#!/usr/bin/env python
"""Automatic UDG -> reduce -> GRAPE pulse -> real MPS -> repair -> lift.

The bridge process keeps the C++ recovery stack alive; this driver only
watches ``kernel.ready.json``, runs the Julia adapter, writes a feasible 0/1
vector, and finally checks the bridge's ``result.json``.

Usage (from MPS-UDG-Framework):
  python mps_pipeline.py --graph data/mygraph.metis --out-dir runs/auto1 \
      --rb 2 --r-target 6 --grape-iters 5 --samples 64

It never writes into the external MPS/GRAPE tree.  External source hashes are
checked before and after if ``../mps-source-baseline.json`` is present.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bridge  # noqa: E402
from stage_runner import StageRunner

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REDUCE = 5
EXIT_SOLVE = 6
EXIT_TIMEOUT = 7
EXIT_CANCELLED = 130


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.f = path.open("a", encoding="utf-8")

    def __call__(self, msg: str):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tail(path: Path, n: int = 30) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def read_kv(path: Path) -> dict[str, str]:
    d = {}
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        d[k.strip()] = v.strip()
    return d


def write_kv(path: Path, items: dict):
    with path.open("w", encoding="utf-8") as f:
        for k, v in items.items():
            f.write(f"{k}={v}\n")


def parse_kernel_coords(path: Path, n: int, mapping: list[int],
                        orig_coords: bridge.Coords, orig: bridge.MetisGraph
                        ) -> list[tuple[float, float]]:
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("%"):
            continue
        fields = bridge._split_fields(s)
        if len(fields) < 5:
            raise ValueError(f"{path}: expected 5 columns, got {ln!r}")
        kv, ov = int(fields[0]), int(fields[1])
        x, y, w = float(fields[2]), float(fields[3]), int(float(fields[4]))
        if kv != len(rows):
            raise ValueError(f"{path}: kernel_vertex {kv}, expected {len(rows)}")
        if ov != mapping[len(rows)]:
            raise ValueError(f"{path}: original_vertex {ov}, expected {mapping[len(rows)]}")
        if w != orig.weights[ov]:
            raise ValueError(f"{path}: original_weight {w}, expected {orig.weights[ov]}")
        rows.append((x, y))
    if len(rows) != n:
        raise ValueError(f"{path}: {len(rows)} rows, expected {n}")
    return rows


def write_geometry(path: Path, kernel: bridge.MetisGraph,
                   kxy: list[tuple[float, float]], rb: float,
                   r_target: float) -> dict:
    if kernel.m <= 0:
        mean_edge = 0.0
        scale = 1.0
    else:
        total = 0.0
        for i in range(kernel.n):
            for j in kernel.adj[i]:
                if j > i:
                    dx = kxy[i][0] - kxy[j][0]
                    dy = kxy[i][1] - kxy[j][1]
                    total += (dx * dx + dy * dy) ** 0.5
        mean_edge = total / kernel.m
        if mean_edge <= 0:
            raise ValueError("kernel mean edge length is zero")
        scale = r_target / mean_edge
    lines = [
        "# aris udg kernel geometry v1",
        "# positions are kernel-order original coordinates; GRAPE/MPS scale them by SCALE",
        f"N {kernel.n}",
        "LABEL kernel",
        f"RB {rb}",
        f"R_TARGET {r_target}",
        f"SCALE {scale:.17g}",
        f"EDGES {kernel.m}",
    ]
    for i in range(kernel.n):
        x, y = kxy[i]
        lines.append(f"V {i} {kernel.weights[i]} {x:.17g} {y:.17g}")
    for i in range(kernel.n):
        for j in sorted(kernel.adj[i]):
            if j > i:
                lines.append(f"E {i} {j}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"mean_edge": mean_edge, "scale": scale, "n": kernel.n,
            "edges": kernel.m, "sha256": sha256(path)}


def compute_cost(bitstring: str, weights: list[int],
                 edges: list[tuple[int, int]], lam: float) -> float:
    w = sum(weights[i] for i, c in enumerate(bitstring) if c == "1")
    pen = sum(1 for u, v in edges if bitstring[u] == "1" and bitstring[v] == "1")
    return -float(w) + lam * float(pen)


def independent(bits: list[int], adj: list[set[int]]) -> bool:
    return not any(bits[i] and bits[j] for i in range(len(bits)) for j in adj[i] if j > i)


def greedy_from_order(order: list[int], adj: list[set[int]]) -> list[int]:
    vec = [0] * len(adj)
    for v in order:
        if all(not vec[u] for u in adj[v]):
            vec[v] = 1
    return vec


def repair(bits: list[int], weights: list[int], adj: list[set[int]]
           ) -> tuple[list[int], str, int]:
    """Candidate-based repair; never solves the problem exactly."""
    n = len(bits)
    candidates = [v for v in range(n) if bits[v]]
    methods = []
    # (a) keep candidate vertices, highest weight first, then fill
    methods.append(("candidate_weight",
                    greedy_from_order(sorted(candidates, key=lambda v: (-weights[v], v)) +
                                      sorted((v for v in range(n) if not bits[v]),
                                             key=lambda v: (-weights[v], v)), adj)))
    # (b) candidate vertices by weight/(1+degree), then fill
    methods.append(("candidate_weight_degree",
                    greedy_from_order(
                        sorted(candidates, key=lambda v: (-weights[v] / (1 + len(adj[v])), v)) +
                        sorted((v for v in range(n) if not bits[v]),
                               key=lambda v: (-weights[v] / (1 + len(adj[v])), v)), adj)))
    # (c) pure weighted greedy (candidate ignored; still a valid feasible repair)
    methods.append(("weight_greedy",
                    greedy_from_order(sorted(range(n), key=lambda v: (-weights[v], v)), adj)))
    best = None
    for name, vec in methods:
        if not independent(vec, adj):
            raise AssertionError(f"repair method {name} produced a conflicting set")
        val = sum(weights[i] for i, b in enumerate(vec) if b)
        if best is None or val > best[2]:
            best = (vec, name, val)
    assert best is not None
    return best


def read_samples(path: Path, n: int) -> list[list[int]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        names = [f"b{i}" for i in range(n)]
        for r in reader:
            rows.append([int(r[k]) for k in names])
    return rows


def run_logged(cmd, log_path, timeout, env=None):
    """Compatibility entry; all process handling lives in StageRunner."""
    return StageRunner().run(cmd, log_path, timeout, env)


def wait_for(path: Path, proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.is_file():
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.2)
    return False


def stop_bridge(out_dir: Path, proc: subprocess.Popen | None, log: Logger):
    if proc is None or proc.poll() is not None:
        return
    (out_dir / "CANCEL").touch()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log("bridge process stopped (CANCEL)")


def check_core_hashes(baseline: Path, log: Logger) -> dict:
    if not baseline.is_file():
        log(f"core hash baseline missing: {baseline}")
        return {"checked": False}
    data = json.loads(baseline.read_text(encoding="utf-8"))
    root = Path(data["root"])
    if not root.is_absolute():
        root = baseline.resolve().parent / root
    bad = []
    missing = []
    for rel, expected in data["sha256"].items():
        p = root / rel.replace("\\", "/")
        if not p.is_file():
            missing.append(rel)
            continue
        got = sha256(p)
        if got != expected:
            bad.append({"file": rel, "expected": expected, "actual": got})
    result = {"checked": True, "root": str(root), "files": len(data["sha256"]),
              "missing": missing, "mismatch": bad,
              "verified": not missing and not bad}
    log(f"core hash check: {result['files']} files, missing={len(missing)}, mismatch={len(bad)}")
    return result


def resolve_julia(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("JULIA_EXE")
    if env and Path(env).is_file():
        return env
    known = Path("C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe")
    if known.is_file():
        return str(known)
    found = shutil.which("julia")
    if found:
        return found
    raise FileNotFoundError("julia not found; pass --julia or set JULIA_EXE")


def failure_explanation(record):
    """User-facing reason/action; numeric exit codes remain machine metadata."""
    error = str(record.get("error") or "")
    if record.get("status") == "cancelled":
        return "你已取消本次运行。", "输入和日志已保留，需要时使用新的输出目录重新运行。"
    if record.get("udg_preflight", {}).get("status") == "non_udg":
        return ("输入图已确认不是UDG，无法保持原连边直接生成二维原子坐标。",
                "请换用UDG图（可先试 examples/seven.graph）；调大Rb或延长搜索不能解决这个反例。原图需另做等价编码。")
    if record.get("layout_search", {}).get("status") == "unknown":
        return ("未在坐标搜索预算内找到合法布局；这不表示已证明该图不是UDG。",
                "请提供配套坐标，或增加 --layout-seconds 后重试；具体原因见 layout_search.json。")
    if "Rb" in error or "threshold" in error:
        return ("Rb无效，或指定Rb不能正确表示图的连接关系。",
                "Rb应为有限正数；输入0可自动读取/推断。已有坐标时，请检查边与非边的距离。")
    if "不存在" in error or "not found" in error:
        return "找不到所需文件或程序。", "请检查图、坐标或Julia路径；详细缺失路径已写入结果记录。"
    if "coords" in error or "coordinate" in error or "坐标" in error:
        return ("坐标文件格式、编号或权重与图不匹配。",
                "请按使用说明检查坐标列、顶点数和权重；详细原因见结果记录的error字段。")
    if "max-grape-n" in error or "dense GRAPE" in error:
        return "缩减后的核仍超过自动GRAPE的规模上限。", "请使用更小的核或手动求解接口；直接调大上限可能耗时很长。"
    if "timed out" in error or "timeout=True" in error or "deadline" in error or "total timeout" in error:
        return "本次计算超过设置的时间预算。", "查看最后一个阶段的日志，确认进度后再调整该阶段预算。"
    stages = record.get("stages", [])
    last = stages[-1].get("stage", "") if stages else "输入准备"
    last = {"grape_exit": "GRAPE脉冲优化", "mps_exit": "MPS量子模拟"}.get(last, last)
    return f"程序在“{last}”阶段未能完成。", "输入和日志已保留；请查看结果记录中的error，或把记录路径发给我。"


def main(argv=None, *, runner=None, bridge_factory=None) -> int:
    ap = argparse.ArgumentParser(description="Automatic UDG reduction + GRAPE + MPS + lift")
    ap.add_argument("--graph", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--coords", default=None)
    ap.add_argument("--layout-seconds", type=float, default=5.0)
    ap.add_argument("--prepare-only", action="store_true", help="archive/verify/export coordinates without starting solvers")
    ap.add_argument("--diagnostic-probs", action="store_true", help="small-kernel dense probability diagnostics (not enabled by default)")
    ap.add_argument("--rb", type=float, default=None)
    ap.add_argument("--r-target", type=float, default=6.0)
    ap.add_argument("--grape-iters", type=int, default=5)
    ap.add_argument("--initial-pulse", default=None, help="CSV初始脉冲；仅MPS优化后端，复制到运行目录后按本图成本优化")
    ap.add_argument("--line-search-trials", type=int, default=8, help="单候选GRAPE每轮线搜索次数上限")
    ap.add_argument("--grape-workers", type=int, default=1,
                    help="并行候选脉冲评估数；设20并搭配--julia-threads 20，BLAS建议1")
    ap.add_argument("--grape-dt", type=float, default=0.01)
    ap.add_argument("--grape-backend", choices=("mps", "dense"), default="mps",
                    help="MPS伴随梯度优化（默认）；dense保留旧稠密实现作对照")
    ap.add_argument("--mps-optimizer", choices=("legacy-pgd", "lbfgsb-fullcapacity"), default="legacy-pgd",
                    help="Explicit optimizer: validated full-capacity route requires a 12-vertex kernel")
    ap.add_argument("--mps-phase-backend", choices=("svd", "qr"), default="qr",
                    help="phase gauge method for lbfgsb-fullcapacity only")
    ap.add_argument("--mps-replay", action="store_true",
                    help="独立TDVP回放；默认MPS后端直接采样已优化的真实MPS态，避免重复演化")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--maxdim", type=int, default=64)
    ap.add_argument("--adaptive-maxdim", type=int, default=None,
                    help="optimization bond ceiling; default 2 * maxdim; actual ranks follow cutoff")
    ap.add_argument("--site-order", choices=("rcm", "nearest"), default="rcm")
    ap.add_argument("--skip-pulse-verification", action="store_true",
                    help="sample optimizer state without independent accuracy comparison")
    ap.add_argument("--verify-maxdim", type=int, default=None)
    ap.add_argument("--verify-dt", type=float, default=None)
    ap.add_argument("--cutoff", type=float, default=1e-10)
    ap.add_argument("--dt-fine", type=float, default=0.002)
    ap.add_argument("--max-grape-n", type=int, default=None,
                    help="核规模运行限制；默认MPS为64、dense为10，并非已验证容量")
    ap.add_argument("--julia", default=None)
    ap.add_argument("--julia-project", default="@v1.12")
    local_core = HERE / "mps_core"
    ap.add_argument("--mps-core", default=os.environ.get("MPS_CORE_DIR") or
                    str(local_core if local_core.is_dir() else Path("D:/Desktop/code/张量优化/MPS")))
    local_baseline = HERE / "mps-source-baseline.json"
    ap.add_argument("--core-baseline", default=str(local_baseline if local_baseline.is_file()
                    else HERE.parent / "mps-source-baseline.json"))
    ap.add_argument("--time-limit", type=float, default=5.0)
    ap.add_argument("--threads", type=int, default=2,
                    help="C++ reduction engine threads (not Julia)")
    ap.add_argument("--julia-threads", type=int, default=1,
                    help="JULIA_NUM_THREADS for adapter scripts")
    ap.add_argument("--blas-threads", type=int, default=1,
                    help="OPENBLAS/MKL/OMP threads for adapter scripts")
    ap.add_argument("--reduce-timeout", type=float, default=120.0)
    ap.add_argument("--grape-timeout", type=float, default=1800.0)
    ap.add_argument("--mps-timeout", type=float, default=1800.0)
    ap.add_argument("--lift-timeout", type=float, default=180.0)
    ap.add_argument("--total-timeout", type=float, default=7200.0)
    ap.add_argument("--keep-going-on-hash", action="store_true",
                    help="report but do not fail if external core hashes changed")
    a = ap.parse_args(argv)
    if a.line_search_trials < 1:
        ap.error("--line-search-trials must be positive")
    if a.initial_pulse and (a.grape_backend != "mps" or not Path(a.initial_pulse).is_file()):
        ap.error("--initial-pulse needs an existing CSV and --grape-backend mps")
    fullcapacity = a.mps_optimizer == "lbfgsb-fullcapacity"
    if fullcapacity and (a.grape_backend != "mps" or a.maxdim != 64 or a.cutoff != 0):
        ap.error("lbfgsb-fullcapacity requires --grape-backend mps --maxdim 64 --cutoff 0")
    if fullcapacity and a.grape_workers != 1:
        ap.error("full-capacity LBFGSB uses sequential line search; set --grape-workers 1")
    if fullcapacity and a.mps_replay:
        ap.error("full-capacity route uses fixed-pulse MPS verification or saved-state sampling")
    a.adaptive_maxdim = a.adaptive_maxdim or (64 if fullcapacity else 2 * a.maxdim)
    a.verify_maxdim = a.verify_maxdim or (64 if fullcapacity else 2 * a.adaptive_maxdim)
    a.verify_dt = a.verify_dt or a.grape_dt / 2
    if a.adaptive_maxdim < a.maxdim:
        ap.error("--adaptive-maxdim must be >= --maxdim")
    verify_pulse = a.grape_backend == "mps" and not a.skip_pulse_verification and not a.mps_replay
    if fullcapacity and (a.adaptive_maxdim != 64 or a.verify_maxdim != 64):
        ap.error("N12 full-capacity optimization and verification both use cap64")
    if verify_pulse and ((not fullcapacity and a.verify_maxdim <= a.adaptive_maxdim) or not 0 < a.verify_dt < a.grape_dt):
        ap.error("verification needs a higher bond ceiling and smaller time step than optimization")
    if a.max_grape_n is None:
        a.max_grape_n = 64 if a.grape_backend == "mps" else 10

    graph = Path(a.graph).resolve()
    out_dir = Path(a.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"无法开始：输出目录已有文件。请换一个新目录，原有资料不会被覆盖。\n目录：{out_dir}")
        return EXIT_USAGE
    out_dir.mkdir(parents=True, exist_ok=True)
    bridge_dir = out_dir / "bridge"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "auto.log")
    started = time.time()
    runner = runner or StageRunner(deadline=time.monotonic() + a.total_timeout)
    record = {"started": now(), "status": "running", "stages": [], "commands": [],
              "lifted": None, "checks": {}, "solver": None, "error": None}

    def stage(name: str, **kw):
        item = {"stage": name, "time": now(), **kw}
        record["stages"].append(item)
        log(name + ("" if not kw else " " + json.dumps(kw, ensure_ascii=False)))

    def finish(status: str, code: int, **kw):
        if record.get("bridge_result"):
            record["lifted"] = record["bridge_result"].get("lifted")
            record["checks"] = record["bridge_result"].get("checks", {})
        record.update(status=status, exit_code=code, finished=now(),
                      total_seconds=round(time.time() - started, 3), **kw)
        if status in ("failed", "cancelled"):
            reason, action = failure_explanation(record)
            record["user_message"] = {"reason": reason, "next_step": action}
        (out_dir / "auto_result.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if status in ("failed", "cancelled"):
            log(f"【本次未完成】{reason}")
            witness = record.get("udg_preflight", {}).get("witness")
            if witness:
                base = witness.get("index_base", 0)
                center = witness["center"] + (1 if base == 0 else 0)
                leaves = [i + (1 if base == 0 else 0) for i in witness["leaves"]]
                log(f"判定依据：顶点{center}连接了{leaves}，但这6个邻居两两不相连（按图文件1起编号）。")
            if not record.get("stages"):
                log("尚未执行缩减、GRAPE或MPS，也没有生成求解结果。")
            log(f"下一步：{action}")
            log(f"诊断编号：{code}（供程序定位使用；具体原因见上方中文说明）")
        elif status == "prepared":
            log("【坐标准备完成】已验证并保存坐标，尚未执行量子求解。")
        else:
            log("【完成】本次流程成功；原图解与检查结果已保存。")
            accuracy_status = record.get("accuracy", {}).get("status")
            if accuracy_status:
                log("精度对照：" + ({"consistent_at_checked_settings": "当前两档设置下结果一致，尚非严格误差保证。",
                    "not_checked": "本次未执行两档固定脉冲对照，量子演化精度未检查。"}.get(accuracy_status,
                    "尚未收敛；已保存可行解，但不能认定量子演化准确。")))
        log(f"结果记录：{out_dir / 'auto_result.json'}")
        log.close()
        return code

    try:
        if not graph.is_file():
            raise FileNotFoundError(f"图文件不存在：{graph}")
        # Preserve the user's original file and provenance before any solver starts.
        original_graph = graph
        inputs = out_dir / "input"
        inputs.mkdir()
        graph = inputs / original_graph.name
        shutil.copy2(original_graph, graph)
        source_coords = Path(a.coords).resolve() if a.coords else next(
            (p for p in (original_graph.with_suffix(".coords.tsv"),
                         original_graph.with_suffix(".vertices.csv"),
                         original_graph.with_name(original_graph.stem + "_coords.csv"),
                         original_graph.with_name(original_graph.stem + "_pos.csv")) if p.is_file()), None)
        if a.coords and not source_coords.is_file():
            raise FileNotFoundError(f"指定坐标文件不存在：{source_coords}")
        if a.rb is not None and (not math.isfinite(a.rb) or a.rb < 0):
            raise ValueError("Rb必须为有限正数，或输入0自动处理。")
        source_json = original_graph.with_suffix(".json")
        if source_json.is_file():
            shutil.copy2(source_json, graph.with_suffix(".json"))
        record["input"] = {"source_graph": str(original_graph), "saved_graph": str(graph),
                           "sha256": sha256(graph)}
        if source_json.is_file():
            record["input"]["metadata_sha256"] = sha256(graph.with_suffix(".json"))
            record["input"]["source_metadata"] = str(source_json)
        if source_coords is not None and source_coords.is_file():
            saved_coords = inputs / (original_graph.stem + ".coords.tsv")
            if source_coords.name.endswith(("_coords.csv", "_pos.csv")):
                import udg_layout
                shutil.copy2(source_coords, inputs / source_coords.name)
                imported_graph = bridge.read_metis(graph)
                points = udg_layout.import_legacy_coords(source_coords, imported_graph)
                udg_layout.write_coords(saved_coords, imported_graph, points)
            else:
                shutil.copy2(source_coords, saved_coords)
            a.coords = str(saved_coords)
            record["input"].update(source_coords=str(source_coords), saved_coords=str(saved_coords))
            record["input"]["source_coords_sha256"] = sha256(source_coords)
            record["input"]["coords_sha256"] = sha256(saved_coords)
        else:
            import udg_geometry
            diagnosis = udg_geometry.analyze_graph(bridge.read_metis(graph), budget_seconds=2.0)
            record["udg_preflight"] = diagnosis
            (out_dir / "udg_preflight.json").write_text(
                json.dumps(diagnosis, ensure_ascii=False, indent=2), encoding="utf-8")
            if diagnosis["status"] == "non_udg":
                return finish("failed", EXIT_USAGE, error="已找到非UDG反例，不能保持原连边生成坐标。")
            import udg_layout
            layout = udg_layout.find_layout(bridge.read_metis(graph),
                                            seconds=runner.remaining(a.layout_seconds), seed=a.seed) if a.layout_seconds > 0 else {
                                                "status": "unknown", "reason": "layout search disabled"}
            record["layout_search"] = {k: v for k, v in layout.items() if k != "points"}
            (out_dir / "layout_search.json").write_text(json.dumps(record["layout_search"], ensure_ascii=False, indent=2), encoding="utf-8")
            if layout["status"] != "verified":
                return finish("failed", EXIT_USAGE, error="未在预算内找到可验证坐标；这不证明非UDG。见layout_search.json。")
            a.rb = a.rb if a.rb and a.rb > 0 else 1.0
            points = [[x * a.rb, y * a.rb] for x, y in layout["points"]]
            generated = inputs / (original_graph.stem + ".coords.tsv")
            udg_layout.write_coords(generated, bridge.read_metis(graph), points)
            a.coords = str(generated)
            generated_meta = graph.with_suffix(".json")
            if generated_meta.exists():
                shutil.copy2(generated_meta, graph.with_name(graph.stem + ".source.json"))
                record["input"]["source_metadata_sha256"] = record["input"].get("metadata_sha256")
            generated_meta.write_text(json.dumps({"rb": a.rb, "coordinate_origin": "new_certified_layout",
                                                  "not_hardware_calibration": True}, indent=2), encoding="utf-8")
            record["input"]["metadata_sha256"] = sha256(generated_meta)
            record["input"].update(saved_coords=str(generated), coords_sha256=sha256(generated),
                                    coordinate_origin="new_certified_layout_not_historical")

        rb = None if a.rb == 0 else a.rb
        if rb is not None and rb < 0:
            return finish("failed", EXIT_USAGE, error="Rb必须为正数，或输入0自动读取/推断。")
        if rb is None:
            j = graph.with_suffix(".json")
            if j.is_file():
                rb = json.loads(j.read_text(encoding="utf-8")).get("rb")
        if rb is not None:
            rb = float(rb)
            if not math.isfinite(rb) or rb < 0:
                raise ValueError("元数据Rb必须为有限正数，或0自动推断。")
        if rb == 0:
            rb = None
        if rb is None:
            geometry_check = bridge.verify_udg(bridge.read_metis(graph), bridge.read_coords(Path(a.coords)), None)
            if not geometry_check["verified"]:
                return finish("failed", EXIT_USAGE, error="Coordinates admit no common UDG threshold")
            lo, hi = geometry_check["max_edge_distance"], geometry_check["min_nonedges_distance"]
            rb = ((lo + hi) / 2 if lo is not None and hi is not None else
                  lo if lo is not None else hi / 2 if hi is not None and hi > 0 else 1.0)
            record["inferred_rb"] = {"value": rb, "max_edge": lo, "min_nonedge": hi,
                                      "meaning": "coordinate-unit threshold, not hardware calibration"}
            log(f"Rb inferred from coordinates: {rb}")
        # Pass the resolved threshold to the bridge even when it was inferred.
        a.rb = rb
        geometry_check = bridge.verify_udg(bridge.read_metis(graph),
                                           bridge.read_coords(Path(a.coords)), rb)
        record["input_geometry_check"] = geometry_check
        if not geometry_check["verified"]:
            return finish("failed", EXIT_USAGE, error="输入坐标与图的连边关系/Rb不一致，尚未启动Julia。")

        if a.prepare_only:
            return finish("prepared", EXIT_OK)
        julia = resolve_julia(a.julia)
        ver = subprocess.run([julia, "--version"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=runner.remaining(30))
        if ver.returncode != 0:
            raise RuntimeError(f"julia --version failed: {ver.stderr.strip()}")
        record["julia"] = ver.stdout.strip()
        record["threads"] = {"cpp": a.threads, "julia": a.julia_threads,
                             "blas": a.blas_threads}
        record["thread_configuration"] = {"julia": a.julia_threads,
                                          "blas": a.blas_threads}
        log(f"julia: {record['julia']}")

        core_before = check_core_hashes(Path(a.core_baseline), log)
        record["core_hashes_before"] = core_before
        if core_before.get("checked") and not core_before.get("verified") and not a.keep_going_on_hash:
            raise RuntimeError("external MPS core hashes changed before the run")

        # ---- reduction: keep the bridge alive so its recovery stack survives
        bridge_cmd = [sys.executable, str(HERE / "bridge.py"), "run",
                      "--backend", "native", "--graph", str(graph),
                      "--out-dir", str(bridge_dir), "--time-limit", str(a.time_limit),
                      "--threads", str(a.threads),
                      "--wait-seconds", str(int(a.total_timeout))]
        if a.coords:
            bridge_cmd += ["--coords", str(Path(a.coords).resolve())]
        if a.rb is not None:
            bridge_cmd += ["--rb", str(a.rb)]
        record["commands"].append({"name": "bridge_reduce", "cmd": bridge_cmd})
        stage("1/5 缩减（保持恢复栈进程）")
        with (out_dir / "bridge.stdout.log").open("wb") as bridge_stdout:
            proc = runner.own((bridge_factory or subprocess.Popen)(bridge_cmd, stdout=bridge_stdout,
                                    stderr=subprocess.STDOUT, cwd=str(HERE)))
        record["bridge_pid"] = proc.pid
        if not wait_for(bridge_dir / "kernel.ready.json", proc, runner.remaining(a.reduce_timeout)):
            raise RuntimeError("reduction failed/timed out; see bridge.log\n" +
                               tail(bridge_dir / "bridge.log"))
        ready = json.loads((bridge_dir / "kernel.ready.json").read_text(encoding="utf-8"))
        orig = bridge.read_metis(bridge_dir / "input.metis")
        kernel = bridge.read_metis(bridge_dir / "kernel.kernel_graph")
        mapping = bridge.read_mapping(bridge_dir / "kernel.mapping.csv")
        stage("2/5 核已导出", kernel_vertices=kernel.n, kernel_edges=kernel.m,
              original_vertices=orig.n)

        if kernel.n == 0:
            stage("empty kernel: no GRAPE/MPS needed")
            code = proc.wait(timeout=runner.remaining(a.lift_timeout))
            res = json.loads((bridge_dir / "result.json").read_text(encoding="utf-8"))
            record["bridge_result"] = res
            ok = code == 0 and res.get("status") == "ok"
            record["solver"] = {"kind": "classical_empty_kernel", "optimality_proven": False}
            return finish("ok" if ok else "failed", EXIT_OK if ok else EXIT_SOLVE)

        # kernel.ready.json is written by the child; the bridge writes
        # kernel.coords.tsv only after its own coordinate/UDG check.
        deadline = time.time() + runner.remaining(60)
        while (not (bridge_dir / "kernel.coords.tsv").is_file()
               and time.time() < deadline and proc.poll() is None):
            time.sleep(0.1)
        if not (bridge_dir / "kernel.coords.tsv").is_file():
            raise RuntimeError("bridge did not export kernel.coords.tsv; see bridge.log\n" +
                               tail(bridge_dir / "bridge.log"))
        orig_coords = bridge.read_coords(bridge_dir / "input.coords.tsv")
        kxy = parse_kernel_coords(bridge_dir / "kernel.coords.tsv", kernel.n, mapping,
                                  orig_coords, orig)

        if fullcapacity and kernel.n != 12:
            raise RuntimeError(f"lbfgsb-fullcapacity requires a 12-vertex kernel; actual kernel N={kernel.n}")
        if kernel.n > a.max_grape_n:
            raise RuntimeError(f"kernel N={kernel.n} > --max-grape-n={a.max_grape_n}; "
                               f"backend={a.grape_backend}; increase the limit only with an appropriate bond/memory budget")

        if kernel.m == 0:
            vec = [1 if w > 0 else 0 for w in kernel.weights]
            _write_solution(bridge_dir, vec)
            record["solver"] = {"kind": "trivial_edgeless_kernel", "selected": sum(vec),
                                "weights_in_objective": False, "weights_in_evolution": False}
            stage("edgeless kernel: wrote all-positive-weight solution")
        else:
            geom = write_geometry(out_dir / "geometry.tsv", kernel, kxy, rb, a.r_target)
            record["geometry"] = geom
            physical = ["kernel_vertex\toriginal_vertex\tx\ty\tkernel_weight"]
            physical += [f"{i}\t{mapping[i]}\t{x * geom['scale']:.17g}\t{y * geom['scale']:.17g}\t{kernel.weights[i]}"
                         for i, (x, y) in enumerate(kxy)]
            (out_dir / "physical_coords.tsv").write_text("\n".join(physical) + "\n", encoding="utf-8")
            stage("3/5 GRAPE 按当前核与权重优化脉冲", N=kernel.n, edges=kernel.m,
                  scale=round(geom["scale"], 6), weights_in_evolution=False)

            env = dict(os.environ)
            env["MPS_CORE_DIR"] = a.mps_core
            env["JULIA_NUM_THREADS"] = str(a.julia_threads)
            env["OPENBLAS_NUM_THREADS"] = str(a.blas_threads)
            env["MKL_NUM_THREADS"] = str(a.blas_threads)
            env["OMP_NUM_THREADS"] = str(a.blas_threads)
            env["PYTHONIOENCODING"] = "utf-8"
            grape_cmd = [julia, f"--project={a.julia_project}",
                         str(HERE / ("grape_fullcapacity_optimize.jl" if fullcapacity else "grape_mps_optimize.jl" if a.grape_backend == "mps" else "grape_optimize.jl")),
                         "--geometry", str(out_dir / "geometry.tsv"),
                         "--out-dir", str(out_dir),
                         "--iters", str(a.grape_iters),
                         "--dt-opt", str(a.grape_dt),
                         "--seed", str(a.seed),
                         "--max-n", str(a.max_grape_n)]
            if fullcapacity:
                grape_cmd += ["--phase-backend", a.mps_phase_backend]
            if a.grape_backend == "mps":
                grape_cmd += ["--maxdim", str(a.maxdim), "--cutoff", str(a.cutoff),
                              "--workers", str(a.grape_workers),
                              "--line-search-trials", str(a.line_search_trials),
                              "--adaptive-maxdim", str(a.adaptive_maxdim),
                              "--site-order", a.site_order]
                if a.initial_pulse:
                    initial_copy = out_dir / "initial_pulse.csv"
                    shutil.copy2(Path(a.initial_pulse).resolve(), initial_copy)
                    record["initial_pulse_sha256"] = sha256(initial_copy)
                    grape_cmd += ["--initial-pulse", str(initial_copy)]
            record["commands"].append({"name": "grape_optimize", "cmd": grape_cmd})
            code, timed_out, secs = runner.run(grape_cmd, out_dir / "grape.log",
                                               a.grape_timeout, env)
            record["stages"].append({"stage": "grape_exit", "code": code,
                                     "timed_out": timed_out, "seconds": round(secs, 3)})
            if code != 0 or timed_out:
                raise RuntimeError(f"GRAPE failed (code={code}, timeout={timed_out}); "
                                   f"see grape.log\n{tail(out_dir / 'grape.log')}")

            pmeta = read_kv(out_dir / "pulse_meta.txt")
            for key in ("geometry_sha256", "weights_in_objective", "weights_in_evolution",
                        "control_channels"):
                if key not in pmeta:
                    raise RuntimeError(f"pulse_meta.txt missing {key}")
            if pmeta["geometry_sha256"] != geom["sha256"]:
                raise RuntimeError("pulse_meta geometry hash does not match geometry.tsv")
            if pmeta["weights_in_evolution"] != "false":
                raise RuntimeError("pulse_meta claims weights_in_evolution != false")
            record["pulse_meta"] = pmeta
            record["pulse_sha256"] = sha256(out_dir / "pulse.csv")
            record["pulse_rows"] = int(pmeta.get("pulse_rows", "0"))

            # independent Python re-computation of the weighted cost diagonal
            edges = [(i, j) for i in range(kernel.n) for j in kernel.adj[i] if j > i]
            lam = float(pmeta["lambda"])
            max_diff = 0.0
            if (out_dir / "cost_diag.csv").is_file():
                with (out_dir / "cost_diag.csv").open(encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        got = float(row["cost"])
                        exp = compute_cost(row["bitstring"], kernel.weights, edges, lam)
                        max_diff = max(max_diff, abs(got - exp))
                record["cost_diag_max_abs_diff"] = max_diff
            if max_diff > 1e-9:
                raise RuntimeError(f"GRAPE cost diagonal differs from Python: {max_diff}")

            reuse_state = a.grape_backend == "mps" and not a.mps_replay and not verify_pulse
            if verify_pulse:
                stage("4/5 固定脉冲高精度验算后采样", adaptive_maxdim=a.verify_maxdim, dt=a.verify_dt)
            if not verify_pulse:
                stage("4/5 复用优化后的真实MPS态采样" if reuse_state else "4/5 独立MPS传播与采样", maxdim=a.maxdim, samples=a.samples,
                      dt_fine=a.dt_fine)
            mps_cmd = [julia, f"--project={a.julia_project}",
                       str(HERE / "mps_solve.jl"),
                       "--geometry", str(out_dir / "geometry.tsv"),
                       "--pulse", str(out_dir / "pulse.csv"),
                       "--pulse-meta", str(out_dir / "pulse_meta.txt"),
                       "--out-dir", str(out_dir),
                       "--samples", str(a.samples),
                       "--seed", str(a.seed),
                       "--maxdim", str(a.maxdim),
                       "--cutoff", str(a.cutoff),
                       "--dt-fine", str(a.dt_fine)]
            if reuse_state:
                mps_cmd += ["--reuse-optimized-state", str(out_dir / "optimized_state.jls")]
            if verify_pulse:
                mps_cmd += ["--verify-fixed-pulse", "--verify-maxdim", str(a.verify_maxdim),
                            "--optimizer-state", str(out_dir / "optimized_state.jls")]
                mps_cmd[mps_cmd.index("--dt-fine") + 1] = str(a.verify_dt)
                mps_cmd[mps_cmd.index("--cutoff") + 1] = str(a.cutoff / 10)
            if a.diagnostic_probs and kernel.n <= 10:
                mps_cmd.append("--write-probs")
            record["commands"].append({"name": "mps_solve", "cmd": mps_cmd})
            code, timed_out, secs = runner.run(mps_cmd, out_dir / "mps.log",
                                               a.mps_timeout, env)
            record["stages"].append({"stage": "mps_exit", "code": code,
                                     "timed_out": timed_out, "seconds": round(secs, 3)})
            if code != 0 or timed_out:
                raise RuntimeError(f"MPS failed (code={code}, timeout={timed_out}); "
                                   f"see mps.log\n{tail(out_dir / 'mps.log')}")

            mmeta = read_kv(out_dir / "mps_meta.txt")
            record["mps_meta"] = mmeta
            if verify_pulse:
                record["accuracy"] = read_kv(out_dir / "pulse_verification.txt")
            else:
                record["accuracy"] = {"status": "not_checked", "reason": "independent fixed-pulse comparison not requested"}
            if mmeta.get("geometry_sha256") != geom["sha256"]:
                raise RuntimeError("mps_meta geometry hash mismatch")
            if mmeta.get("pulse_sha256") != record["pulse_sha256"]:
                raise RuntimeError("mps_meta pulse hash mismatch")

            samples = read_samples(out_dir / "samples.csv", kernel.n)
            if not samples:
                raise RuntimeError("MPS produced no samples")
            best = None
            for s in samples:
                vec, method, val = repair(s, kernel.weights, kernel.adj)
                if best is None or val > best[2]:
                    best = (vec, method, val, s)
            assert best is not None
            vec, method, val, original_sample = best
            _write_solution(bridge_dir, vec)
            record["solver"] = {
                "kind": "verified_fixed_pulse_mps_sampling_repair" if verify_pulse else "mps_grape_state_sampling_repair" if reuse_state else "grape_mps_sampling_repair",
                "samples": len(samples),
                "repair_method": method,
                "kernel_selected": sum(vec),
                "kernel_weight": val,
                "sample_kernel_weight": sum(kernel.weights[i] for i, b in enumerate(original_sample) if b),
                "weights_in_objective": True,
                "weights_in_evolution": False,
                "control_channels": pmeta.get("control_channels"),
                "optimality_proven": False,
            }
            if (out_dir / "mps_probs_meta.txt").is_file():
                pm = read_kv(out_dir / "mps_probs_meta.txt")
                record["pulse_consistency"] = {
                    "comparison_kind": "same_optimized_state" if reuse_state else "independent_replay",
                    "optimization_representation": pmeta.get("representation", "dense"),
                    "grape_expected_task_cost": float(pmeta.get("mps_expected_task_cost", pmeta.get("dense_expected_task_cost"))),
                    "mps_full_expected_task_cost": float(pm["mps_expected_task_cost"]),
                    "abs_diff": abs(float(pmeta.get("mps_expected_task_cost", pmeta.get("dense_expected_task_cost"))) -
                                    float(pm["mps_expected_task_cost"])),
                    "grape_best_bitstring": pmeta.get("dense_best_bitstring"),
                    "mps_best_bitstring": pm.get("mps_best_bitstring"),
                }

        stage("5/5 等待原图 lift")
        lift_timeout = runner.remaining(a.lift_timeout)
        try:
            code = proc.wait(timeout=lift_timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError("bridge lift timed out")
        record["bridge_exit_code"] = code
        if not (bridge_dir / "result.json").is_file():
            raise RuntimeError(f"bridge exited {code} without result.json; see bridge.log")
        res = json.loads((bridge_dir / "result.json").read_text(encoding="utf-8"))
        record["bridge_result"] = res
        if code != 0 or res.get("status") != "ok":
            raise RuntimeError(f"bridge lift failed: exit={code} status={res.get('status')} "
                               f"error={res.get('error')}")

        core_after = check_core_hashes(Path(a.core_baseline), log)
        record["core_hashes_after"] = core_after
        if (core_after.get("checked") and not core_after.get("verified")
                and not a.keep_going_on_hash):
            raise RuntimeError("external MPS core hashes changed during the run")

        record["lifted"] = res.get("lifted")
        record["checks"] = res.get("checks")
        return finish("ok", EXIT_OK)

    except KeyboardInterrupt:
        log("cancelled by user")
        stop_bridge(bridge_dir, locals().get("proc"), log)
        return finish("cancelled", EXIT_CANCELLED)
    except Exception as exc:  # noqa: BLE001 - top-level driver
        log(f"FAILED: {exc}")
        stop_bridge(bridge_dir, locals().get("proc"), log)
        return finish("failed", EXIT_SOLVE, error=str(exc))
    finally:
        runner.close()


def _write_solution(out_dir: Path, vec: list[int]):
    target = out_dir / "kernel_solution.txt"
    tmp = out_dir / "kernel_solution.txt.tmp"
    tmp.write_text("\n".join(str(int(v)) for v in vec) + "\n", encoding="utf-8")
    os.replace(tmp, target)


if __name__ == "__main__":
    sys.exit(main())
