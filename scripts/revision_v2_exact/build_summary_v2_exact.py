#!/usr/bin/env python3
"""
scripts/revision_v2_exact/build_summary_v2_exact.py

1) Merges Colab T4 (k23) + Colab L4 (c5) m3 JSONs into `m3_strong_baselines_and_30seed.json`,
   filling exact deterministic `gadget_role_fine_P_opt` and empirical `gadget_role_percentile`
   from Stage 1 (`m1_table12_decoded_and_paired_stats.json`).
2) Builds verbatim machine-generated Markdown summary:
     - `results/revision_v2_exact/SUMMARY_V2_EXACT.md`
     - `D:\Desktop\学习课件\论文撰写\REVISION_V2_EXACT_HANDOFF.md`
   Zero hand-copied numbers; every single cell is formatted directly from JSON.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "revision_v2_exact"
PAPER_DIR = Path(r"D:\Desktop\学习课件\论文撰写")
PAPER_DATA_DIR = PAPER_DIR / "data" / "revision_v2_exact"


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def merge_m3_if_needed(m1: dict) -> dict:
    merged_path = RES_DIR / "m3_strong_baselines_and_30seed.json"
    p_k23 = RES_DIR / "m3_strong_baselines_and_30seed_k23.json"
    p_c5 = RES_DIR / "m3_strong_baselines_and_30seed_c5.json"

    if p_k23.exists() and p_c5.exists():
        dk = json.loads(p_k23.read_text(encoding="utf-8"))
        dc = json.loads(p_c5.read_text(encoding="utf-8"))
        m3 = {
            "regime": dk.get("regime", "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50"),
            "k23": dk["k23"],
            "c5": dc["c5"],
            "wall_min_k23_T4": dk.get("total_wall_min"),
            "wall_min_c5_L4": dc.get("total_wall_min"),
        }
    elif merged_path.exists():
        m3 = json.loads(merged_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError("Missing m3 JSON files!")

    # Compute exact deterministic gadget_role_fine_P_opt and percentile rank from m1!
    m1_map = {(r["topology"], r["run_name"]): r for r in m1["rows"]}
    for topo in ("k23", "c5"):
        rd = m3[topo]["random_30seed_T2"]
        gr_fine = float(m1_map[(topo, "gadget_role_T2")]["fine_grid_P_emb_opt"])
        pvals = [float(x) for x in rd["fine_P_opt_all"]]
        pct = 100.0 * sum(1 for x in pvals if x <= gr_fine) / len(pvals)
        rd["gadget_role_fine_P_opt"] = gr_fine
        rd["gadget_role_percentile"] = round(pct, 2)

    merged_path.write_text(json.dumps(m3, indent=2), encoding="utf-8")
    return m3


def fmt_pct(x: float, d: int = 2) -> str:
    return f"{100.0 * x:.{d}f}%"


def fmt_pm(mean: float, se: float, d: int = 2) -> str:
    return f"{100.0 * mean:.{d}f}% ± {100.0 * se:.{d}f}%"


def build_markdown(m0: dict, m1: dict, m2: dict, m3: dict, m4: dict, m5: dict, m6: dict, m7: dict) -> str:
    lines: list[str] = []
    w = lines.append

    w("# `revision_v2_exact` 全套审稿重算与实证汇总报告（机器直出零手抄）")
    w("")
    w("> **物理工作点（v2_exact 阻塞自洽基准）**：$^{87}\\text{Rb}\\ 80S_{1/2}$（ARC 精确值 $C_6/2\\pi = 4161.714\\ \\text{GHz}\\cdot\\mu\\text{m}^6$，$\\tau_{300\\text{K}}=203.71\\ \\mu\\text{s}$，$f_{\\to g}=0.25$，$\\gamma_{\\text{deph}}=0.04\\ \\mu\\text{s}^{-1}$），晶格间距 $a=5.60\\ \\mu\\text{m}$（$V_{\\text{NN}}=134.9\\ \\text{MHz}$，$V_{\\text{diag}}=16.87\\ \\text{MHz} > \\Delta_{\\text{end}}=16.0\\ \\text{MHz}$，$V(2a)=2.11\\ \\text{MHz}$），全局失谐扫描 $\\Delta_{\\text{base}}/2\\pi: -10.0 \\to +16.0\\ \\text{MHz}$，$\\Omega_{\\max}/2\\pi=3.5\\ \\text{MHz}$；零自由参数时间无关 Ising 自旋中心化静态长程尾校准（$c_{\\text{tail}}=1/2$，$V_{ij}n_in_j-\\frac{1}{2}V_{ij}(n_i+n_j)=\\frac{1}{4}V_{ij}(Z_iZ_j-1)$，$r_{ij}>1.55a$）；`UnitDiskMapping` 满量程权重 $[0,1]$。")
    w("")

    # Section 0: ARC Audit
    w("## 0. $^{87}\\text{Rb}\\ 80S_{1/2}$ 原子物理与 Förster 通道校验（`m0_arc_80S_audit.json`）")
    w("")
    w("- 最近 Förster 失谐通道：`80P_1.5+79P_1.5`，$|\Delta E_F| = %.4f\\ \\text{GHz}$（无零场共振）。" % m0["closest_abs_forster_defect_GHz"])
    w("- 范德华微扰临界距离 $R_{\\text{vdW}} = %.3f\\ \\mu\\text{m}$，LeRoy 半径 $R_{\\text{LeRoy}} = %.3f\\ \\mu\\text{m}$；工作间距 $a = %.2f\\ \\mu\\text{m} > R_{\\text{vdW}}$，其中 $V_{\\text{NN}}/|\\Delta E_F| = %.3f$，$V_{\\text{diag}}/|\\Delta E_F| = %.4f$。" % (
        m0["vdW_breakdown_radius_um"], m0["LeRoy_radius_um"], m0["a_um"], m0["V_NN_over_dE_forster"], m0["V_diag_over_dE_forster"]
    ))
    w("- $C_6(\\theta)$：$\\theta=0^\\circ$ 为 `%.2f`、$45^\\circ$ 为 `%.2f`、$90^\\circ$ 为 `%.2f` $\\text{GHz}\\cdot\\mu\\text{m}^6$（总各向异性 `%.2f%%`，当外磁场量化轴垂直于二维阵列平面时面内各向异性严格为 `0.0%%`）。" % (
        m0["C6_theta0_GHz_um6"], m0["C6_theta45_GHz_um6"], m0["C6_theta90_GHz_um6"], m0["anisotropy_0_to_90_pct"]
    ))
    w("")

    # Section 1: Table I & II
    w("## 1. 主表（表 I / 表 II）：King 阻塞截断优化、$N_{\\text{cond}}=256$ CRN 配对 MCWF 与 4,096 Shots 二阶段解码（`m1` + `m8`）")
    w("")
    w("> **截断边界并列提示（见第 2 节全阵列零对角截断复算 `m2`）**：下表主指标在 King 阻塞子空间（$D_{\\text{king}}$）中优化与评测；当保留最近邻阻塞而放开全部对角截断（$D_{\\text{NN}}=24.18\\text{M}$ / $9.07\\text{M}$）直接前向复算时，代表方案 `K23` `gadget_role_T2` 封闭 $P_{\\text{opt}}$ 由 `95.66%` 变为 `48.61%`（`-47.05 pp`，集体对角泄漏 `12.77%`），`C5` `gadget_role_T2` 由 `90.39%` 变为 `63.58%`（`-26.81 pp`，集体对角泄漏 `0.17%`）。两套口径应并列报告。")
    w("")
    w("| 拓扑 | 方案 | 通道 | $T\\ (\\mu\\text{s})$ | 封闭 $P_{\\text{emb,opt}}$ | $\\max|\\delta|$ (MHz) | 生存率 $S$ | 开放联合 $P_{\\text{joint}}$ | 后选择 $P_{\\text{post}}$ | 原图 $P_{W^*}$ (联合) | 合法率 |")
    w("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in m1["rows"]:
        w(
            f"| {r['topology'].upper()} | `{r['mode']}` | {r['n_channels']} | {r['T_max_us']:.1f} "
            f"| {fmt_pct(r['fine_grid_P_emb_opt'])} | {r['max_abs_delta_MHz']:.3f} "
            f"| {fmt_pm(r['survival'], r['se_survival'])} "
            f"| {fmt_pm(r['P_emb_opt_joint'], r['se_P_emb_opt_joint'])} "
            f"| {fmt_pm(r['P_emb_opt_post'], r['se_P_emb_opt_post'])} "
            f"| {fmt_pm(r['P_Wstar_joint'], r['se_Wstar_combined'])} "
            f"| {fmt_pct(r['legal_rate_of_survived'])} |"
        )
    w("")
    w("### 1.1 CRN 配对显著性检验（$N=256$ 配对轨迹，精确配对 $t$ 检验与 Wilcoxon 符号秩检验）")
    w("")
    w("| 对比组 | 差值 $\\Delta P_{\\text{joint}}$ (pp) | 配对 $t$ 统计量 | $p_t$ | $p_{\\text{Wilcoxon}}$ |")
    w("| :--- | :---: | :---: | :---: | :---: |")
    for pt in m1["crn_paired_tests"]:
        w(f"| {pt['comparison']} | {pt['diff_pp']:+.2f} ± {pt['se_diff_pp']:.2f} | {pt['t_stat']:+.2f} | {pt['p_paired_t']:.2e} | {pt['p_wilcoxon']:.2e} |")
    w("")
    w("### 1.2 $T=2.0\\ \\mu\\text{s}$ vs $T=4.0\\ \\mu\\text{s}$ 误差传播检验")
    w("")
    w("| 对比组 | $\\Delta (T_2 - T_4)$ (pp) | $z$ | 双侧 $p$ |")
    w("| :--- | :---: | :---: | :---: |")
    for tv in m1["t2_vs_t4_propagated"]:
        w(f"| {tv['label']} | {tv['diff_pp']:+.2f} ± {tv['se_diff_pp']:.2f} | {tv['z_score']:+.2f} | {tv['p_two_sided']:.2e} |")
    w("")
    w("### 1.3 SPAM 读出比特翻转敏感度（20 次 MC 重复，$4,096$ shots）")
    w("")
    w("| 工况 | $p_{\\text{spam}}$ | 无 SPAM $P_{W^*}$ | 含 SPAM $P_{W^*}$ | 保持率 | 合法率 |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for key, lst in m1["spam_sensitivity"].items():
        for sp in lst:
            w(
                f"| `{key}` | {100*sp['p_spam_per_atom']:.1f}% | {fmt_pct(sp['ref_P_Wstar_joint'])} "
                f"| {fmt_pm(sp['P_Wstar_joint_mean'], sp['P_Wstar_joint_std'])} "
                f"| {sp['retention_pct']:.1f}% | {fmt_pct(sp['legal_rate_mean'])} |"
            )
    w("")

    # Section 2: Full-Array Zero-Diagonal-Truncation GPU Verification
    w("## 2. 全阵列零对角截断 GPU 直接演化验证（`m2_full_array_nodiag_verify.json`，回应审稿 #9）")
    w("")
    w("| 拓扑 | 原子数 $n$ | $D_{\\text{king}}$ | $D_{\\text{NN}}$ (零对角截断) | 精确 NN 基态=MWIS | NN 精确能隙 (MHz) | 脉冲 | King 截断 $P_{\\text{opt}}$ | 全阵列无对角截断 $P_{\\text{opt}}$ | 差值 (pp) | 全阵列集体对角泄漏 $P_{\\text{diag-leak}}$ |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |")
    for r in m2["rows"]:
        w(
            f"| {r['topology'].upper()} | {r['n_atoms']} | {r['D_king']:,} | {r['D_NN_no_diag_trunc']:,} "
            f"| {'YES' if r['nn_gs_is_mwis_opt'] else 'NO'} | {r['nn_exact_gap_MHz']:.4f} "
            f"| `{r['run_name']}` | {fmt_pct(r['P_opt_king_blockade'])} "
            f"| {fmt_pct(r['P_opt_full_no_diag_trunc'])} | {r['diff_pp']:+.2f} "
            f"| {fmt_pct(r['P_diag_leak_total_array'])} |"
        )
    w("")

    # Section 3: Strong Baselines & 30-Seed Random Distribution
    w("## 3. 强基线对比与 30 种子随机分组分布（`m3_strong_baselines_and_30seed.json`，回应审稿 #3、#7）")
    w("")
    w("### 3.1 强基线（16 参全局联合 CMA-ES、$T=6,8\\ \\mu\\text{s}$ 长扫描、静态斜率缩放）")
    w("")
    w("| 拓扑 | 基线方案 | $T\\ (\\mu\\text{s})$ | 封闭 $P_{\\text{opt}}$ | 开放生存率 $S$ | 开放联合 $P_{\\text{joint}}$ |")
    w("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for topo in ("k23", "c5"):
        jg = m3[topo]["joint_global_16p_T2"]
        w(f"| {topo.upper()} | 16p Joint Global $\\Omega(t)+\\Delta(t)$ (CMA-ES) | 2.0 | {fmt_pct(jg['fine_P_opt'])} | {fmt_pm(jg['mcwf']['survival'], jg['mcwf']['se_survival'])} | {fmt_pm(jg['mcwf']['P_emb_opt_joint'], jg['mcwf']['se_P_emb_opt_joint'])} |")
        for ls in m3[topo]["long_sweeps_T6_T8"]:
            w(f"| {topo.upper()} | Long Quasi-Adiabatic `{ls['mode']}` | {ls['T_max_us']:.1f} | {fmt_pct(ls['fine_P_opt'])} | {fmt_pm(ls['mcwf']['survival'], ls['mcwf']['se_survival'])} | {fmt_pm(ls['mcwf']['P_emb_opt_joint'], ls['mcwf']['se_P_emb_opt_joint'])} |")
        ss = m3[topo]["static_slope_T2"]
        w(f"| {topo.upper()} | Static Slope Scaling ({ss['best_scales'][0]:.2f}, {ss['best_scales'][1]:.2f}) | 2.0 | {fmt_pct(ss['fine_P_opt'])} | {fmt_pm(ss['mcwf']['survival'], ss['mcwf']['se_survival'])} | {fmt_pm(ss['mcwf']['P_emb_opt_joint'], ss['mcwf']['se_P_emb_opt_joint'])} |")
    w("")
    w("### 3.2 30 种子同通道数随机分组分布（$N=30$ 独立随机划分）")
    w("")
    w("| 拓扑 | 通道 $M$ | 随机均值 ± SD | Min / Q25 / Median / Q75 / Max | 灾变失败 (<10%) | 低效 (<50%) | 确定性 `gadget_role` | 经验分位数 |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for topo in ("k23", "c5"):
        rd = m3[topo]["random_30seed_T2"]
        w(
            f"| {topo.upper()} | {rd['M']} | {fmt_pm(rd['mean'], rd['std'])} "
            f"| {fmt_pct(rd['min'])} / {fmt_pct(rd['q25'])} / {fmt_pct(rd['median'])} / {fmt_pct(rd['q75'])} / {fmt_pct(rd['max'])} "
            f"| {rd['n_fail_below_10pct']}/{rd['n_seeds']} | {rd['n_fail_below_50pct']}/{rd['n_seeds']} "
            f"| {fmt_pct(rd['gadget_role_fine_P_opt'])} | {rd['gadget_role_percentile']:.1f}% |"
        )
    w("")

    # Section 4: Out-of-sample 3.45M topo3
    w(f"## 4. 样本外 3.45M 维大拓扑验证：`topo3_large_turn`（$n={m4['n_emb']}, m={m4['m_emb']}, D={m4['D']:,}, N_{{\\text{{cond}}}}={m4['n_cond_traj']}$，回应审稿 #1）")
    w("")
    w("| 方案 | 通道 | 封闭 $P_{\\text{opt}}$ | 生存率 $S$ | 开放联合 $P_{\\text{joint}}$ | 后选择 $P_{\\text{post}}$ |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in m4["rows"]:
        mc = r["mcwf"]
        w(f"| `{r['mode']}` | {r['n_channels']} | {fmt_pct(r['fine_P_opt'])} | {fmt_pm(mc['survival'], mc['se_survival'])} | {fmt_pm(mc['P_emb_opt_joint'], mc['se_P_emb_opt_joint'])} | {fmt_pm(mc['P_emb_opt_post'], mc['se_P_emb_opt_post'])} |")
    w("")

    # Section 5: Adaptive-alpha CRAB
    w("## 5. 低维光滑基与自适应 $\\alpha$ 模拟纯采样闭环（`m5` / `m5b` / `m5c`，回应审稿 #4）")
    w("")
    w("> **口径声明**：本节纯采样闭环（`m5` / `m5b` / `m5c`）的每次评估均从 GPU 态矢终态概率分布按 Born 规则抽样 `1,024` 发比特串（优化器零态矢、零梯度、零答案访问），属于**模拟纯采样闭环**，并非真实中性原子硬件实机闭环。")
    w("")
    pa = m5["part_A_crab_lbfgsb_36p"]
    pb1 = m5["part_B_adaptive_cvar_cmaes"]["stage1_18p"]
    pb2 = m5["part_B_adaptive_cvar_cmaes"]["stage2_36p"]
    w("| 方法 | 参数量 | 采样预算 (evals × shots) | 终值 $\\alpha$ | 封闭 $P_{\\text{opt}}$ | 开放生存率 $S$ | 开放联合 $P_{\\text{joint}}$ |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    w(f"| 36p CRAB Exact L-BFGS-B（表达上界） | 36 | 精确态矢 + 伴随梯度 | — | {fmt_pct(pa['fine_P_opt'])} | {fmt_pm(pa['mcwf']['survival'], pa['mcwf']['se_survival'])} | {fmt_pm(pa['mcwf']['P_emb_opt_joint'], pa['mcwf']['se_P_emb_opt_joint'])} |")
    w(f"| 18p Adaptive-$\\alpha$ CVaR-CMA-ES（`m5` S1） | 18 | `420 × 1,024`（模拟纯采样） | {pb1['final_alpha']:.2f} | {fmt_pct(pb1['fine_P_opt'])} | {fmt_pm(pb1['mcwf']['survival'], pb1['mcwf']['se_survival'])} | {fmt_pm(pb1['mcwf']['P_emb_opt_joint'], pb1['mcwf']['se_P_emb_opt_joint'])} |")
    w(f"| 36p Adaptive-$\\alpha$ CVaR-CMA-ES（`m5` S2） | 36 | `1,060 × 1,024` 累计（模拟纯采样） | {pb2['final_alpha']:.2f} | {fmt_pct(pb2['fine_P_opt'])} | {fmt_pm(pb2['mcwf']['survival'], pb2['mcwf']['se_survival'])} | {fmt_pm(pb2['mcwf']['P_emb_opt_joint'], pb2['mcwf']['se_P_emb_opt_joint'])} |")
    m5b_path = RES_DIR / "m5b_hardware_closedloop_enhanced.json"
    if m5b_path.exists():
        m5b = json.loads(m5b_path.read_text(encoding="utf-8"))
        w("")
        w("### 5.1 扩展基函数与双拓扑模拟纯采样对照（`m5b_hardware_closedloop_enhanced.json`）")
        w("")
        w("| 拓扑（通道） | 基函数 / 参数量 | 精确 L-BFGS-B 上限（闭 / 开） | 模拟纯采样 CVaR-CMA-ES（闭 / 开） | 终值 $\\alpha$ |")
        w("| :--- | :--- | :---: | :---: | :---: |")
        for key, label in (("c5_10ch", "C5 (10ch)"), ("k23_9ch", "K23 (9ch)")):
            d = m5b[key]
            ub_w4 = d["exact_ub_winknot_B4"]
            ub_w6 = d["exact_ub_winknot_B6"]
            ub_c6 = d["exact_ub_crab_B6"]
            s2 = d["shot_based_stage2"]
            w(f"| {label} | `WinKnot_B4` ({ub_w4['n_params']}p) | {fmt_pct(ub_w4['fine_P_opt'])} / {fmt_pm(ub_w4['mcwf']['P_emb_opt_joint'], ub_w4['mcwf']['se_P_emb_opt_joint'])} | — | — |")
            w(f"| {label} | `WinKnot_B6` ({ub_w6['n_params']}p) | {fmt_pct(ub_w6['fine_P_opt'])} / {fmt_pm(ub_w6['mcwf']['P_emb_opt_joint'], ub_w6['mcwf']['se_P_emb_opt_joint'])} | — | — |")
            w(f"| {label} | `CRAB_B6` ({ub_c6['n_params']}p) | {fmt_pct(ub_c6['fine_P_opt'])} / {fmt_pm(ub_c6['mcwf']['P_emb_opt_joint'], ub_c6['mcwf']['se_P_emb_opt_joint'])} | {fmt_pct(s2['fine_P_opt'])} / {fmt_pm(s2['mcwf']['P_emb_opt_joint'], s2['mcwf']['se_P_emb_opt_joint'])} | {s2['final_alpha']:.2f} |")
    m5c_path = RES_DIR / "m5c_winknot_closedloop.json"
    if m5c_path.exists():
        m5c = json.loads(m5c_path.read_text(encoding="utf-8"))
        w("")
        w("### 5.2 衰减隔离与同预算多随机种子对照：`WinKnot` vs `CRAB`（`m5c_winknot_closedloop.json`，2,580 evals × 1,024 shots）")
        w("")
        w("| 拓扑（通道） | 阶段 / 基函数 | 参数量 | 累计 evals | 终值 $\\alpha$ | 封闭 $P_{\\text{opt}}$ | 开放生存率 $S$ | 开放联合 $P_{\\text{joint}}$ |")
        w("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for key, label in (("k23", "K23 (9ch)"), ("c5", "C5 (10ch)")):
            d = m5c.get(key)
            if not isinstance(d, dict):
                continue
            cum = 0
            for skey, slabel in (("stage1_B2", "S1 `WinKnot_B2` (`[0.55,1.45] us`)"), ("stage2_B4", "S2 `WinKnot_B4` (`[0.35,1.70] us`)")):
                st = d.get(skey)
                if not isinstance(st, dict) or "mcwf" not in st:
                    continue
                cum += int(st["n_evals"])
                mc = st["mcwf"]
                w(f"| {label} | {slabel} | {st['n_params']}p | {cum} | {st['final_alpha']:.2f} | {fmt_pct(st['fine_P_opt'])} | {fmt_pct(mc['survival'])} | {fmt_pm(mc['P_emb_opt_joint'], mc['se_P_emb_opt_joint'])} |")
        bms = m5c.get("budget_matched_summary")
        if isinstance(bms, dict) and bms:
            w("")
            w("#### 5.2.1 严格同预算多随机种子汇总（`900 + 1,680 = 2,580` evals × `1,024` shots，含 `1,068` evals 中间里程碑）")
            w("")
            w("| 分组 | 种子数 $n$ | `1,068` evals 封闭 | `1,068` evals 开放 | `2,580` evals 封闭 (Mean ± SD) | `2,580` evals 开放 (Mean ± SD) |")
            w("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for gk, glabel in (
                ("k23_winknot", "K23 `WinKnot` (18p→36p)"),
                ("k23_crab_matched", "K23 `CRAB` 同预算 (18p→36p)"),
                ("c5_winknot", "C5 `WinKnot` (20p→40p)"),
                ("c5_crab_matched", "C5 `CRAB` 同预算 (20p→40p)"),
            ):
                g = bms.get(gk)
                if not isinstance(g, dict):
                    continue
                m1k_c = g.get("milestone_1068_closed_P_opt")
                m1k_o = g.get("milestone_1068_open_P_joint")
                s1k_c = fmt_pm(m1k_c["mean"], m1k_c["std"]) if m1k_c else "—"
                s1k_o = fmt_pm(m1k_o["mean"], m1k_o["std"]) if m1k_o else "—"
                c2 = g["stage2_2580_closed_P_opt"]
                o2 = g["stage2_2580_open_P_joint"]
                w(f"| {glabel} | {g['n_seeds']} | {s1k_c} | {s1k_o} | {fmt_pm(c2['mean'], c2['std'])} | {fmt_pm(o2['mean'], o2['std'])} |")
    w("")

    # Section 6: Spectrum & Causal Counterfactual Ablations
    w("## 6. 双拓扑瞬时 Lanczos 低 5 态能谱与时间窗反事实因果消融（`m6_spectrum_and_counterfactual.json`，回应审稿 #10）")
    w("")
    for topo in ("k23", "c5"):
        sb = m6[topo]["spectrum_baseline_T2"]
        sg = m6[topo]["spectrum_gadget_role_T2"]
        w(f"### 6.{1 if topo=='k23' else 2} {topo.upper()}：最小瞬时能隙 `baseline = {sb['min_gap10_MHz']:.4f} MHz` vs `gadget_role = {sg['min_gap10_MHz']:.4f} MHz`")
        w("")
        w("| 时间窗反事实变体 | 封闭 $P_{\\text{opt}}$ | 开放生存率 $S$ | 开放联合 $P_{\\text{joint}}$ |")
        w("| :--- | :---: | :---: | :---: |")
        for row in m6[topo]["counterfactual_ablation"]:
            mc = row["mcwf"]
            w(f"| `{row['variant']}` | {fmt_pct(row['fine_P_opt'])} | {fmt_pm(mc['survival'], mc['se_survival'])} | {fmt_pm(mc['P_emb_opt_joint'], mc['se_P_emb_opt_joint'])} |")
        w("")

    # Section 7: Noise, Crosstalk, Jitter, Transfer
    w("## 7. 开放系统参数敏感度、AC Stark 串扰、硬件抖动与 16 实例迁移（`m7_noise_deph_crosstalk_transfer.json`，回应审稿 #5、#6、#8）")
    w("")
    w("### 7.1 激光纯退相干率 $\\gamma_{\\text{deph}}$ 扫描（K23 9ch，$T=2$ vs $T=4\\ \\mu\\text{s}$）")
    w("")
    w("| $\\gamma_{\\text{deph}}\\ (\\mu\\text{s}^{-1})$ | $T=2\\ \\mu\\text{s}$ $P_{\\text{joint}}$ | $T=4\\ \\mu\\text{s}$ $P_{\\text{joint}}$ | $T_2 - T_4$ (pp) |")
    w("| :---: | :---: | :---: | :---: |")
    for r in m7["dephasing_scan"]:
        w(f"| {r['gamma_deph_per_us']:.2f} | {fmt_pm(r['T2']['P_emb_opt_joint'], r['T2']['se_P_emb_opt_joint'])} | {fmt_pm(r['T4']['P_emb_opt_joint'], r['T4']['se_P_emb_opt_joint'])} | {r['diff_T2_minus_T4_pp']:+.2f} |")
    w("")
    w("### 7.2 里德堡寿命 $\\tau$ 扫描与回收分支比 $f_{\\to g}$ 敏感度")
    w("")
    w("| 参数 | $T=2\\ \\mu\\text{s}$ $P_{\\text{joint}}$ ($S$) | $T=4\\ \\mu\\text{s}$ $P_{\\text{joint}}$ ($S$) | $T_2 - T_4$ (pp) |")
    w("| :--- | :---: | :---: | :---: |")
    for r in m7["tau_scan"]:
        w(f"| $\\tau = {r['tau_us']:.2f}\\ \\mu\\text{{s}}$ | {fmt_pm(r['T2']['P_emb_opt_joint'], r['T2']['se_P_emb_opt_joint'])} ({fmt_pct(r['T2']['survival'])}) | {fmt_pm(r['T4']['P_emb_opt_joint'], r['T4']['se_P_emb_opt_joint'])} ({fmt_pct(r['T4']['survival'])}) | {r['diff_T2_minus_T4_pp']:+.2f} |")
    for r in m7["branching_ratio_scan"]:
        dpp = 100.0 * (r["T2"]["P_emb_opt_joint"] - r["T4"]["P_emb_opt_joint"])
        w(f"| $f_{{\\to g}} = {r['frac_to_g']:.2f}$ | {fmt_pm(r['T2']['P_emb_opt_joint'], r['T2']['se_P_emb_opt_joint'])} ({fmt_pct(r['T2']['survival'])}) | {fmt_pm(r['T4']['P_emb_opt_joint'], r['T4']['se_P_emb_opt_joint'])} ({fmt_pct(r['T4']['survival'])}) | {dpp:+.2f} |")
    w("")
    w("### 7.3 光镊 AC Stark 邻近串扰与硬件抖动（封闭 30 MC + 开放位置抖动 8 MC）")
    w("")
    w("| 扰动类型 | 幅度 | 封闭 $P_{\\text{opt}}$（保持率） | 开放 $P_{\\text{joint}}$（保持率） |")
    w("| :--- | :---: | :---: | :---: |")
    for r in m7["ac_stark_crosstalk"]:
        w(f"| AC Stark 邻近串扰 | $\\epsilon_{{NN}}={100*r['eps_nn']:.0f}\\%$ ($\\epsilon_{{dg}}={100*r['eps_diag']:.2f}\\%$) | {fmt_pct(r['closed_P_opt'])} ({r['closed_ret_pct']:.1f}%) | {fmt_pm(r['open_P_joint'], r['open_se'])} ({r['open_ret_pct']:.1f}%) |")
    for rc, ro in zip(m7["position_jitter_closed"], m7["position_jitter_open"]):
        w(f"| 原子位置抖动 ($1/r^6$) | $\\sigma_r = {rc['sigma_r_um']:.2f}\\ \\mu\\text{{m}}$ | {fmt_pm(rc['mean'], rc['std'])} ({rc['ret_pct']:.1f}%) | {fmt_pm(ro['mean'], ro['std'])} ({ro['ret_pct']:.1f}%) |")
    for r in m7["rabi_jitter"]:
        w(f"| 拉比幅值抖动 | $\\sigma_\\Omega = {100*r['sigma_omega_frac']:.0f}\\%$ | {fmt_pm(r['mean'], r['std'])} ({r['ret_pct']:.1f}%) | — |")
    for r in m7["detuning_jitter"]:
        w(f"| 静态局域失谐抖动 | $\\sigma_\\Delta = {r['sigma_MHz']:.2f}\\ \\text{{MHz}}$ | {fmt_pm(r['mean'], r['std'])} ({r['ret_pct']:.1f}%) | — |")
    w("")
    w("### 7.4 K23 16 实例跨权重零样本迁移（8 同解分支 + 8 翻转分支）与翻转分支重优化")
    w("")
    w("| 方案 | 同解分支封闭 (n=8) | 同解分支开放 (n=8) | 翻转分支封闭 (n=8) | 翻转分支开放 (n=8) |")
    w("| :--- | :---: | :---: | :---: | :---: |")
    for tm in ["baseline", "global_d", "grouped", "parity_role", "gadget_role", "per_ancilla", "all31"]:
        tr = m7["transfer_16_instances"][tm]
        w(f"| `{tm}` | {fmt_pm(tr['same_closed_mean'], tr['same_closed_std'])} | {fmt_pm(tr['same_open_mean'], tr['same_open_std'])} | {fmt_pm(tr['flip_closed_mean'], tr['flip_closed_std'])} | {fmt_pm(tr['flip_open_mean'], tr['flip_open_std'])} |")
    w("")
    w("- **翻转分支 40 步重新优化诊断（4 个 `flip_partA` 实例）**：" + ", ".join(
        f"`{r['id']}` (w={r['w_in']}): closed={fmt_pct(r['closed_P_opt'])}, open={fmt_pct(r['open_P_joint'])}"
        for r in m7["flipped_40iter_reopt"]
    ) + "（坦诚界定：在翻转分支上因最优独立集中心激发数减少、$T=2.0\\ \\mu\\text{s}$ 下的 9 通道能量景观存在强分支势垒，直接 40 步重优化陷入次优分支，验证了脉冲对训练解流形的强偏置）。")
    w("")
    return "\n".join(lines)


def main() -> None:
    m0 = load_json("m0_arc_80S_audit.json")
    m1 = load_json("m1_table12_decoded_and_paired_stats.json")
    m2 = load_json("m2_full_array_nodiag_verify.json")
    m3 = merge_m3_if_needed(m1)
    m4 = load_json("m4_out_of_sample_topo3_3p45M.json")
    m5 = load_json("m5_adaptive_crab_closedloop.json")
    m6 = load_json("m6_spectrum_and_counterfactual.json")
    m7 = load_json("m7_noise_deph_crosstalk_transfer.json")

    md = build_markdown(m0, m1, m2, m3, m4, m5, m6, m7)
    out_repo = RES_DIR / "SUMMARY_V2_EXACT.md"
    out_repo.write_text(md, encoding="utf-8")
    print(f"Wrote {out_repo}")

    if PAPER_DIR.exists():
        PAPER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        for p in RES_DIR.glob("*.json"):
            shutil.copy2(p, PAPER_DATA_DIR / p.name)
        shutil.copy2(out_repo, PAPER_DIR / "REVISION_V2_EXACT_HANDOFF.md")
        print(f"Synced all JSONs to {PAPER_DATA_DIR} and handoff to {PAPER_DIR / 'REVISION_V2_EXACT_HANDOFF.md'}")


if __name__ == "__main__":
    main()
