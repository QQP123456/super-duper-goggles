#!/usr/bin/env python3
"""
scripts/revision_v2_exact/build_word_progress_report.py

Generates two fresh 300-dpi summary charts from verified `v2_exact` JSONs:
  - results/revision_v2_exact/figures_summary/fig09_v2_exact_main_comparison.png
  - results/revision_v2_exact/figures_summary/fig10_m5c_budget_matched_comparison.png

And builds a concise, image-rich Word progress report (brief captions only):
  - reports/Rydberg_Gadget_Progress_Report_20261223.docx
  - D:\\Desktop\\学习课件\\论文撰写\\Rydberg_Gadget_Progress_Report_20261223.docx
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "revision_v2_exact"
DENSITY_DIR = RES_DIR / "figures_rydberg_density"
SUMMARY_FIG_DIR = RES_DIR / "figures_summary"
SUMMARY_FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DOCX = REPO_ROOT / "reports" / "Rydberg_Gadget_Progress_Report_20261223.docx"
PAPER_DIR = Path(r"D:\Desktop\学习课件\论文撰写")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def make_fig09_main_comparison(m1: dict, m2: dict, m4: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Open-system P_joint (T=2.0 us, N_cond=256 CRN) across K23 / C5 / topo3
    ax = axes[0]
    labels = ["baseline", "global_d", "grouped", "parity_role", "gadget_role", "per_ancilla"]
    x_labels = ["基线\n(0ch)", "全局\n(1ch)", "双组\n(2ch)", "奇偶角色\n(6ch)", "原语角色\n(9/10ch)", "逐辅助\n(25-27ch)"]
    x = np.arange(len(labels))
    w = 0.25

    m1_map = {(r["topology"], r["run_name"]): r for r in m1["rows"]}
    k23_vals = [100 * m1_map[("k23", f"{k}_T2")]["P_emb_opt_joint"] for k in labels]
    k23_err = [100 * m1_map[("k23", f"{k}_T2")]["se_P_emb_opt_joint"] for k in labels]
    c5_vals = [100 * m1_map[("c5", f"{k}_T2")]["P_emb_opt_joint"] for k in labels]
    c5_err = [100 * m1_map[("c5", f"{k}_T2")]["se_P_emb_opt_joint"] for k in labels]

    t3_map = {r["mode"]: r for r in m4["rows"]}
    t3_mode_lookup = ["baseline", None, "grouped", "parity_role", "gadget_role", "per_ancilla"]
    t3_vals = [100 * t3_map[m]["mcwf"]["P_emb_opt_joint"] if m and m in t3_map else np.nan for m in t3_mode_lookup]
    t3_err = [100 * t3_map[m]["mcwf"]["se_P_emb_opt_joint"] if m and m in t3_map else 0.0 for m in t3_mode_lookup]

    ax.bar(x - w, k23_vals, w, yerr=k23_err, capsize=2.5, color="#1f6feb", label="K23 (31原子, 9ch)")
    ax.bar(x, c5_vals, w, yerr=c5_err, capsize=2.5, color="#e06c3a", label="C5 (30原子, 10ch)")
    for i, (v, e) in enumerate(zip(t3_vals, t3_err)):
        if not np.isnan(v):
            ax.bar(x[i] + w, v, w, yerr=e, capsize=2.5, color="#2ea043",
                   label="topo3 (32原子, 3.45M)" if i == 0 else None)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("开放联合成功率 $P_{\\mathrm{joint}}$ (%)", fontsize=10)
    ax.set_ylim(0, 92)
    ax.set_title("(a) 离线态矢 GRAPE 开放结果 (T=2 μs, N_cond=256)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8, frameon=True, loc="upper left")

    # Right: King blockade truncation vs Zero-diagonal-truncation full-array verification (m2)
    ax2 = axes[1]
    rows_m2 = [
        ("K23\nbaseline", "k23", "baseline_T2"),
        ("K23\nparity(6ch)", "k23", "parity_role_T2"),
        ("K23\ngadget(9ch)", "k23", "gadget_role_T2"),
        ("K23\nper_anc(26ch)", "k23", "per_ancilla_T2"),
        ("C5\ngadget(10ch)", "c5", "gadget_role_T2"),
        ("C5\nper_anc(25ch)", "c5", "per_ancilla_T2"),
    ]
    m2_map = {(r["topology"], r["run_name"]): r for r in m2["rows"]}
    x2 = np.arange(len(rows_m2))
    w2 = 0.35
    king = [100 * m2_map[(t, rn)]["P_opt_king_blockade"] for _, t, rn in rows_m2]
    nodiag = [100 * m2_map[(t, rn)]["P_opt_full_no_diag_trunc"] for _, t, rn in rows_m2]
    b1 = ax2.bar(x2 - w2 / 2, king, w2, color="#3b82f6", label="King 硬阻塞截断")
    b2 = ax2.bar(x2 + w2 / 2, nodiag, w2, color="#dc2626", alpha=0.88, label="全阵列零对角截断 (24.18M/9.07M)")
    for rect in b1:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.2,
                 f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=6.5, color="#1d4ed8")
    for rect in b2:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.2,
                 f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=6.5, color="#b91c1c")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _, _ in rows_m2], fontsize=8)
    ax2.set_ylabel("封闭保真度 $P_{\\mathrm{opt}}$ (%)", fontsize=10)
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) King 截断 vs 零对角截断复算 (m2)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(fontsize=8, frameon=True, loc="upper left")

    fig.tight_layout(pad=1.6)
    out = SUMMARY_FIG_DIR / "fig09_v2_exact_main_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig10_m5c_budget_matched(m5c: dict) -> Path:
    bms = m5c["budget_matched_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: K23 (n=3 seeds) & C5 (n=1 seed) open P_joint at 1,068 vs 2,580 evals
    ax = axes[0]
    cats = ["K23 WinKnot\n(36p, n=3)", "K23 CRAB\n(36p, n=3)", "C5 WinKnot\n(40p, n=1)", "C5 CRAB\n(40p, n=1)"]
    keys = ["k23_winknot", "k23_crab_matched", "c5_winknot", "c5_crab_matched"]
    x = np.arange(len(cats))
    w = 0.34

    o_1k = [100 * bms[k]["milestone_1068_open_P_joint"]["mean"] for k in keys]
    o_1k_sd = [100 * bms[k]["milestone_1068_open_P_joint"]["std"] for k in keys]
    o_25 = [100 * bms[k]["stage2_2580_open_P_joint"]["mean"] for k in keys]
    o_25_sd = [100 * bms[k]["stage2_2580_open_P_joint"]["std"] for k in keys]

    b1 = ax.bar(x - w / 2, o_1k, w, yerr=o_1k_sd, capsize=3, color="#93c5fd", edgecolor="#2563eb", label="1,068 evals 中间里程碑")
    b2 = ax.bar(x + w / 2, o_25, w, yerr=o_25_sd, capsize=3, color="#1d4ed8", label="2,580 evals 终值 (Mean ± SD)")

    # Overlay individual seeds for 2,580 evals
    for i, k in enumerate(keys):
        vals = [100 * v for v in bms[k]["stage2_2580_open_P_joint"]["values"]]
        if len(vals) > 1:
            offsets = np.linspace(-0.07, 0.07, len(vals))
            ax.scatter(x[i] + w / 2 + offsets, vals, color="#fbbf24", edgecolor="#111827", s=26, zorder=5,
                       label="单随机种子实测" if i == 0 else None)

    for rect, sd in zip(b2, o_25_sd):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + sd + 1.5,
                f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("开放联合成功率 $P_{\\mathrm{joint}}$ (%)", fontsize=10)
    ax.set_ylim(0, 78)
    ax.set_title("(a) 开放成功率：同预算 WinKnot vs CRAB", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")

    # Right: Closed P_opt at 2,580 evals (all seeds + mean)
    ax2 = axes[1]
    c_25 = [100 * bms[k]["stage2_2580_closed_P_opt"]["mean"] for k in keys]
    c_25_sd = [100 * bms[k]["stage2_2580_closed_P_opt"]["std"] for k in keys]
    colors = ["#0f766e", "#64748b", "#0f766e", "#64748b"]
    bars = ax2.bar(x, c_25, 0.56, yerr=c_25_sd, capsize=3.5, color=colors, alpha=0.9)
    for i, k in enumerate(keys):
        vals = [100 * v for v in bms[k]["stage2_2580_closed_P_opt"]["values"]]
        if len(vals) > 1:
            offsets = np.linspace(-0.10, 0.10, len(vals))
            ax2.scatter(x[i] + offsets, vals, color="#fbbf24", edgecolor="#111827", s=30, zorder=5)
    for rect, sd in zip(bars, c_25_sd):
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + sd + 1.8,
                 f"{rect.get_height():.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("封闭保真度 $P_{\\mathrm{opt}}$ (%)", fontsize=10)
    ax2.set_ylim(0, 96)
    ax2.set_title("(b) 封闭保真度 (2,580 evals × 1,024 shots, 衰减隔离)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout(pad=1.6)
    out = SUMMARY_FIG_DIR / "fig10_m5c_budget_matched_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_run_font(run, font_name: str = "Microsoft YaHei", size_pt: float = 9.5, bold: bool = False, color=None) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, size_pt=14 if level == 1 else 11.5, bold=True, color=(15, 52, 96) if level == 1 else (30, 64, 124))


def add_para(doc: Document, text: str, size_pt: float = 9.5, bold: bool = False, space_after: float = 4, color=(31, 41, 55)) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    set_run_font(r, size_pt=size_pt, bold=bold, color=color)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        set_cell_shading(cell, "1E3A5F")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        set_run_font(r, size_pt=8.5, bold=True, color=(255, 255, 255))
    for i, row in enumerate(rows):
        bg = "F1F5F9" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            set_run_font(r, size_pt=8.2, bold=(j == 0))


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.5) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(7)
    r = p_cap.add_run(caption)
    set_run_font(r, size_pt=8.5, color=(75, 85, 99))


def main() -> None:
    m1 = load_json("m1_table12_decoded_and_paired_stats.json")
    m2 = load_json("m2_full_array_nodiag_verify.json")
    m4 = load_json("m4_out_of_sample_topo3_3p45M.json")
    m5c = load_json("m5c_winknot_closedloop.json")

    fig09 = make_fig09_main_comparison(m1, m2, m4)
    fig10 = make_fig10_m5c_budget_matched(m5c)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.6)
        sec.bottom_margin = Inches(0.6)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)

    # Title block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(2)
    rt = tp.add_run("非单位圆盘里德堡优化：v2_exact 核心成果简报")
    set_run_font(rt, size_pt=18, bold=True, color=(15, 52, 96))

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.paragraph_format.space_after = Pt(10)
    rs = sp.add_run("物理口径：87Rb 80S1/2 · a = 5.60 μm · c_tail = 1/2 静态尾校准 · 2026-12-23")
    set_run_font(rs, size_pt=9.5, color=(100, 116, 139))

    # 1. Core metrics summary
    add_heading(doc, "1. 核心定量结果总览")
    add_para(doc, "全部 26 组主表产物已通过 SHA-256 指纹与 GPU 数值复核（误差 ≤ 1.8×10⁻⁹）；下方并列给出 King 截断与零对角截断复算口径。")

    m1_map = {(r["topology"], r["run_name"]): r for r in m1["rows"]}
    m2_map = {(r["topology"], r["run_name"]): r for r in m2["rows"]}
    k9 = m1_map[("k23", "gadget_role_T2")]
    k26 = m1_map[("k23", "per_ancilla_T2")]
    c10 = m1_map[("c5", "gadget_role_T2")]
    c25 = m1_map[("c5", "per_ancilla_T2")]
    k9_nd = m2_map[("k23", "gadget_role_T2")]["P_opt_full_no_diag_trunc"]
    c10_nd = m2_map[("c5", "gadget_role_T2")]["P_opt_full_no_diag_trunc"]

    add_styled_table(
        doc,
        ["拓扑 / 方案", "通道", "King 封闭 P_opt", "开放 P_joint (N=256)", "原图 P_W*", "零对角截断复算"],
        [
            ["K23 baseline", "0", f"{100*m1_map[('k23','baseline_T2')]['fine_grid_P_emb_opt']:.2f}%",
             f"{100*m1_map[('k23','baseline_T2')]['P_emb_opt_joint']:.2f}%", f"{100*m1_map[('k23','baseline_T2')]['P_Wstar_joint']:.2f}%",
             f"{100*m2_map[('k23','baseline_T2')]['P_opt_full_no_diag_trunc']:.2f}%"],
            ["K23 gadget_role (T=2μs)", "9", f"{100*k9['fine_grid_P_emb_opt']:.2f}%",
             f"{100*k9['P_emb_opt_joint']:.2f}% ± {100*k9['se_P_emb_opt_joint']:.2f}%", f"{100*k9['P_Wstar_joint']:.2f}%",
             f"{100*k9_nd:.2f}% (泄漏12.77%)"],
            ["K23 per_ancilla (上限)", "26", f"{100*k26['fine_grid_P_emb_opt']:.2f}%",
             f"{100*k26['P_emb_opt_joint']:.2f}% ± {100*k26['se_P_emb_opt_joint']:.2f}%", f"{100*k26['P_Wstar_joint']:.2f}%",
             f"{100*m2_map[('k23','per_ancilla_T2')]['P_opt_full_no_diag_trunc']:.2f}%"],
            ["C5 baseline", "0", f"{100*m1_map[('c5','baseline_T2')]['fine_grid_P_emb_opt']:.2f}%",
             f"{100*m1_map[('c5','baseline_T2')]['P_emb_opt_joint']:.2f}%", f"{100*m1_map[('c5','baseline_T2')]['P_Wstar_joint']:.2f}%",
             f"{100*m2_map[('c5','baseline_T2')]['P_opt_full_no_diag_trunc']:.2f}%"],
            ["C5 gadget_role (T=2μs)", "10", f"{100*c10['fine_grid_P_emb_opt']:.2f}%",
             f"{100*c10['P_emb_opt_joint']:.2f}% ± {100*c10['se_P_emb_opt_joint']:.2f}%", f"{100*c10['P_Wstar_joint']:.2f}%",
             f"{100*c10_nd:.2f}% (泄漏0.17%)"],
            ["C5 per_ancilla (上限)", "25", f"{100*c25['fine_grid_P_emb_opt']:.2f}%",
             f"{100*c25['P_emb_opt_joint']:.2f}% ± {100*c25['se_P_emb_opt_joint']:.2f}%", f"{100*c25['P_Wstar_joint']:.2f}%",
             f"{100*m2_map[('c5','per_ancilla_T2')]['P_opt_full_no_diag_trunc']:.2f}%"],
        ],
    )
    add_figure(doc, fig09, "图 1  离线态矢 GRAPE 开放结果（左）及 King 硬阻塞截断 vs 全阵列零对角截断复算对比（右）。")

    # 2. Budget-matched simulated shot-based closed-loop (m5c)
    add_heading(doc, "2. 衰减隔离、严格同预算模拟纯采样闭环（m5c）")
    add_para(doc, "每次评估从 GPU 态矢分布 Born 抽样 1,024 shots（零态矢、零梯度传入优化器，属模拟纯采样闭环，非真实硬件实机）。")
    bms = m5c["budget_matched_summary"]
    add_styled_table(
        doc,
        ["分组（2,580 evals × 1,024 shots）", "种子数", "1,068 evals 闭 / 开", "2,580 evals 封闭", "2,580 evals 开放"],
        [
            ["K23 WinKnot (18p→36p)", str(bms["k23_winknot"]["n_seeds"]),
             f"{100*bms['k23_winknot']['milestone_1068_closed_P_opt']['mean']:.2f}% / {100*bms['k23_winknot']['milestone_1068_open_P_joint']['mean']:.2f}%",
             f"{100*bms['k23_winknot']['stage2_2580_closed_P_opt']['mean']:.2f}% ± {100*bms['k23_winknot']['stage2_2580_closed_P_opt']['std']:.2f}%",
             f"{100*bms['k23_winknot']['stage2_2580_open_P_joint']['mean']:.2f}% ± {100*bms['k23_winknot']['stage2_2580_open_P_joint']['std']:.2f}%"],
            ["K23 CRAB 同预算 (18p→36p)", str(bms["k23_crab_matched"]["n_seeds"]),
             f"{100*bms['k23_crab_matched']['milestone_1068_closed_P_opt']['mean']:.2f}% / {100*bms['k23_crab_matched']['milestone_1068_open_P_joint']['mean']:.2f}%",
             f"{100*bms['k23_crab_matched']['stage2_2580_closed_P_opt']['mean']:.2f}% ± {100*bms['k23_crab_matched']['stage2_2580_closed_P_opt']['std']:.2f}%",
             f"{100*bms['k23_crab_matched']['stage2_2580_open_P_joint']['mean']:.2f}% ± {100*bms['k23_crab_matched']['stage2_2580_open_P_joint']['std']:.2f}%"],
            ["C5 WinKnot (20p→40p)", str(bms["c5_winknot"]["n_seeds"]),
             f"{100*bms['c5_winknot']['milestone_1068_closed_P_opt']['mean']:.2f}% / {100*bms['c5_winknot']['milestone_1068_open_P_joint']['mean']:.2f}%",
             f"{100*bms['c5_winknot']['stage2_2580_closed_P_opt']['mean']:.2f}%",
             f"{100*bms['c5_winknot']['stage2_2580_open_P_joint']['mean']:.2f}%"],
            ["C5 CRAB 同预算 (20p→40p)", str(bms["c5_crab_matched"]["n_seeds"]),
             f"{100*bms['c5_crab_matched']['milestone_1068_closed_P_opt']['mean']:.2f}% / {100*bms['c5_crab_matched']['milestone_1068_open_P_joint']['mean']:.2f}%",
             f"{100*bms['c5_crab_matched']['stage2_2580_closed_P_opt']['mean']:.2f}%",
             f"{100*bms['c5_crab_matched']['stage2_2580_open_P_joint']['mean']:.2f}%"],
        ],
    )
    add_figure(doc, fig10, "图 2  严格同预算 WinKnot vs CRAB 模拟纯采样闭环对照（K23 上 WinKnot 均值领先 +13.08 pp；C5 上 CRAB 领先 +6.19 pp）。")

    # 3. Rydberg spatial density gallery (brief captions)
    doc.add_page_break()
    add_heading(doc, "3. 里德堡空间激发密度图（m10 精选）")
    density_items = [
        ("fig01_k23_c5_baseline_vs_gadget_vs_target.png", "图 3  K23 与 C5 基线、原语分组脉冲终态密度 ⟨n_i⟩ 与精确 MWIS 目标对比。"),
        ("fig02_k23_channel_ladder_density.png", "图 4  K23 通道数阶梯（0ch→31ch）终态空间密度演变。"),
        ("fig03_c5_channel_ladder_density.png", "图 5  C5 通道数阶梯（0ch→25ch）终态空间密度演变。"),
        ("fig04_k23_early_freezing_snapshots.png", "图 6  K23 基线 vs 原语分组在 t = 0–2.0 μs 的早冻结演化快照。"),
        ("fig05_c5_early_freezing_snapshots.png", "图 7  C5 基线 vs 原语分组在 t = 0–2.0 μs 的早冻结演化快照。"),
        ("fig06_k23_counterfactual_and_shot_closedloop.png", "图 8  K23 时间窗反事实挖除与模拟纯采样闭环终态密度对比。"),
        ("fig07_c5_counterfactual_and_shot_closedloop.png", "图 9  C5 时间窗反事实挖除与模拟纯采样闭环终态密度对比。"),
        ("fig08_k23_c5_spatial_error_maps.png", "图 10  K23 与 C5 逐原子空间密度误差分布 |⟨n_i⟩ − n_i*|。"),
    ]
    for fn, cap in density_items:
        p = DENSITY_DIR / fn
        if p.exists():
            add_figure(doc, p, cap, width_in=6.6)

    # 4. Short verification & boundary notes
    add_heading(doc, "4. 关键验证与归档说明")
    bullets = [
        "强基线与随机分组（m3）：16 参全局 CMA-ES 开放 ≤ 8.58%，T=6/8 μs 长扫描 ≤ 5.23%；C5 同通道随机划分 22/30 归零，原语分组 90.39% 规避灾难性失锁。",
        "因果消融与容错（m6/m7/m8）：挖除 [0.75, 1.35] μs 令开放结果骤降（K23: 76.00%→0.96%，C5: 71.61%→7.22%）；5% AC Stark 串扰与 1% SPAM 保持率均 ≥ 95%。",
        "工程与可复现加固：已完成 C++ METIS 解析器越界修复与预编译 EXE 更新、Colab 归档安全解包与 26 组主表 SHA-256 指纹核验。",
        "历史与无效数据归档：早期 70S、首版 80S (a=6.50 μm) 及未收敛的 N=55 MPS 探测均已移出主线并归档至 archive/。",
    ]
    for b in bullets:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(b)
        set_run_font(r, size_pt=9.0, color=(31, 41, 55))

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Wrote {OUT_DOCX} ({OUT_DOCX.stat().st_size / (1024*1024):.2f} MB)")
    if PAPER_DIR.exists():
        dst = PAPER_DIR / OUT_DOCX.name
        shutil.copy2(OUT_DOCX, dst)
        print(f"Synced copy to {dst}")


if __name__ == "__main__":
    main()
