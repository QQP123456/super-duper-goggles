#!/usr/bin/env python3
"""Merge existing + newly filled Table III 16-instance zero-shot transfer data and append to summary.md."""
from __future__ import annotations

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GR = REPO / "gadget-reduction"
OUT = REPO / "results" / "reviewer_checks"

closed_orig = json.loads((GR / "planA_v2_multiweight_transfer.json").read_text(encoding="utf-8"))
open_orig = json.loads((GR / "open_system_mcwf_transfer_summary.json").read_text(encoding="utf-8"))["summary_by_method"]
filled = json.loads((OUT / "task3_table3_transfer_fill.json").read_text(encoding="utf-8"))


def mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    m = sum(vals) / n
    s = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
    return m, s


def get_closed_stats(rname: str) -> tuple[tuple[float, float], tuple[float, float], bool]:
    if rname in filled["closed_filled"]:
        d = filled["closed_filled"][rname]
        return (d["same_partB"]["mean"], d["same_partB"]["std"]), (d["flip_partA"]["mean"], d["flip_partA"]["std"]), True
    same_v = [inst["results"][rname]["P_emb_opt"] for inst in closed_orig["instances"] if inst["side"] == "same_opt_00111"]
    flip_v = [inst["results"][rname]["P_emb_opt"] for inst in closed_orig["instances"] if inst["side"] == "flipped_opt_11000"]
    return mean_std(same_v), mean_std(flip_v), False


def get_open_stats(rname: str) -> tuple[tuple[float, float], tuple[float, float], bool]:
    if rname in filled["open_filled"]:
        d = filled["open_filled"][rname]
        return (d["same_partB_P_joint"]["mean"], d["same_partB_P_joint"]["std"]), (d["flip_partA_P_joint"]["mean"], d["flip_partA_P_joint"]["std"]), True
    d = open_orig[rname]
    same = (d["same_partB"]["mean_P_joint"], d["same_partB"]["std_P_joint"])
    flip = (d["flip_partA"]["mean_P_joint"], d["flip_partA"].get("std_P_joint", 0.0))
    return same, flip, False


def fmt_ms(m: float, s: float, is_new: bool) -> str:
    txt = f"{m*100:.2f}% ± {s*100:.2f}%"
    return f"**{txt}** ★" if is_new else txt


def fmt_flip(m: float, s: float, is_new: bool) -> str:
    txt = f"{m*100:.2f}% (±{s*100:.2f}%)" if s > 0 else f"{m*100:.2f}%"
    return f"**{txt}** ★" if is_new else txt


methods = [
    ("线性基线 (2ch)", "baseline"),
    ("全局 Ω+Δ (2ch)", "global"),
    ("2通道分组 (2ch)", "grouped"),
    ("6通道宇称 (6ch)", "parity_role"),
    ("9通道原语 (9ch)", "gadget_role"),
    ("逐辅助原子 (26ch)", "per_ancilla"),
    ("全原子 (31ch)", "all31"),
]

lines = [
    "---",
    "",
    "## 任务 3：补齐表 III（$K_{2,3}$ 16 实例零样本跨权重迁移完整总表）",
    "",
    r"- **口径说明**：16 个随机权重实例分为同解分支 `same_opt_00111`（8 个）与翻转负对照 `flipped_opt_11000`（8 个）；封闭系统采用 $dt=0.0125\,\mu\text{s}$ 精确演化，开放系统采用统一三通道 Full MCWF（$N_{\text{cond}}=64, \tau=150\,\mu\text{s}, f=0.25, \gamma_{\text{deph}}=0.04\,\mu\text{s}^{-1}, dt=0.025\,\mu\text{s}$）。",
    "- **标注 `★`** 为本次在本地 RX 9070 XT 上新补齐的 4 组空白单元格（共 64 次封闭 + 64 次开放，耗时 `26.5 min`）。",
    "",
    "### $T = 2.0\\,\\mu\\text{s}$ 完整表 III",
    "",
    "| 控制方案 | 封闭系统 同解 (`00111`, $n=8$) | 封闭系统 翻转 (`11000`, $n=8$) | 开放系统 MCWF $P_{\\text{joint}}$ 同解 ($n=8$) | 开放系统 MCWF $P_{\\text{joint}}$ 翻转 ($n=8$) |",
    "| :--- | :---: | :---: | :---: | :---: |",
]

for label, key in methods:
    r = f"{key}_T2"
    cs, cf, cnew = get_closed_stats(r)
    os_, of_, onew = get_open_stats(r)
    lines.append(f"| {label} | {fmt_ms(*cs, cnew)} | {fmt_flip(*cf, cnew)} | {fmt_ms(*os_, onew)} | {fmt_flip(*of_, onew)} |")

lines += [
    "",
    "### $T = 4.0\\,\\mu\\text{s}$ 完整表 III",
    "",
    "| 控制方案 | 封闭系统 同解 (`00111`, $n=8$) | 封闭系统 翻转 (`11000`, $n=8$) | 开放系统 MCWF $P_{\\text{joint}}$ 同解 ($n=8$) | 开放系统 MCWF $P_{\\text{joint}}$ 翻转 ($n=8$) |",
    "| :--- | :---: | :---: | :---: | :---: |",
]

for label, key in methods:
    r = f"{key}_T4"
    cs, cf, cnew = get_closed_stats(r)
    os_, of_, onew = get_open_stats(r)
    lines.append(f"| {label} | {fmt_ms(*cs, cnew)} | {fmt_flip(*cf, cnew)} | {fmt_ms(*os_, onew)} | {fmt_flip(*of_, onew)} |")

lines += [
    "",
    "### 任务 3 核心结论",
    "1. **封闭系统迁移（新补齐 6ch / 9ch）**：在 $T=2.0\\,\\mu\\text{s}$ 下，6 通道宇称与 9 通道原语分别达到 **`80.77% ± 4.59%`** 和 **`84.18% ± 6.04%`**（远高于 2ch 分组的 `52.14%` 与全局的 `58.72%`，并逼近 26ch 的 `92.38%`）；在 $T=4.0\\,\\mu\\text{s}$ 下进一步升至 **`85.20% ± 7.58%`** 和 **`85.52% ± 7.98%`**；翻转负对照全部 $\\le 0.05\\%$。",
    "2. **开放系统 MCWF 迁移（新补齐全局 2ch / 分组 2ch）**：在 $T=2.0\\,\\mu\\text{s}$ 下，全局 2ch 与 2ch 分组仅为 **`33.82% ± 6.05%`** 和 **`37.89% ± 2.88%`**，而 6ch 宇称（`63.33%`）与 9ch 原语（`63.88%`）将其大幅推高 **+26 至 +30 pp**，与 26ch（`68.08%`）差距缩至 ~4 pp；翻转负对照均 $\\le 0.22\\%$，完整呈现全谱系单调扩展规律。",
    "",
]

summary_path = OUT / "summary.md"
with summary_path.open("a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Appended complete Table III to:", summary_path)
