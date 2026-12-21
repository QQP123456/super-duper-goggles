# 论文大修与审稿加固总待办清单（$^{87}\text{Rb}$ $80S_{1/2}$ 安全阻塞区方案 β）

> **数据管理原则**：
> - 旧版 $70S_{1/2}$ ($a=5.20\,\mu\text{m}, \Delta_{\text{end}}=16\,\text{MHz}$) 全部运行结果已安全归档至 `D:\Desktop\DATA\gadget-runs\archive_70S_a520\`（不删不丢，仅供历史追溯）。
> - 新版 $80S_{1/2}$ 安全区全部运行产出统一存入 `D:\Desktop\DATA\gadget-runs\runs_80S_safe\`；仓库侧代码与汇总统一存入 `scripts/revision_80S/` 与 `results/revision_80S/`，彻底物理隔离。

---

## 按优先级排列的任务清单

### Step 0：旧数据归档 & $80S_{1/2}$ 安全参数边界前置校验（已完成）
- [x] 归档旧版 $70S_{1/2}$ 全部运行结果至 `D:\Desktop\DATA\gadget-runs\archive_70S_a520\`（保持拓扑文件原位不动）。
- [x] 用 ARC 精确计算 $^{87}\text{Rb}$ $80S_{1/2}$ 的 $C_6/2\pi = 4{,}161.714\ \text{GHz}\cdot\mu\text{m}^6$ 与 300 K 黑体辐射寿命 $\tau_{300\text{K}} = 203.71\,\mu\text{s}$。
- [x] 审计 `UnitDiskMapping` 全 13 种原语并证实真实嵌入 `K4_cliques = 0`，确立 $80S_{1/2}$ ($a=6.50\,\mu\text{m}, \Delta_{\text{end}}=20\,\text{MHz}$) 全图 $1/r^6$ 物理基态严格自洽区。

### P0-1（最高优先级）：在 $80S_{1/2}$ 安全区重做表 I & 表 II 核心数据（已完成）
- [x] **$K_{2,3}$ ($n=31$)** 全部 7 种模式 × $T=2.0, 4.0\,\mu\text{s}$：40-iter HIP GRAPE + 精细封闭验证 ($dt=0.0125$)。
- [x] **$C_5$ ($n=30$)** 全部 6 种模式（含 `global_d` 与 5-start 刷新）× $T=2.0, 4.0\,\mu\text{s}$：40-iter HIP GRAPE + 精细封闭验证。
- [x] 全部 26 组主波形跑统一三通道 Full MCWF（$N_{\text{cond}}=256$ CRN 配对 + 4,096 shots + 两阶段精确回溯解码），输出 `p0_1_table2_80S_decoded.json`。

### P0-2：强基线 & 同通道数随机分组对照（已完成）
- [x] **强基线 A**：联合非线性 $\Omega(t)+\Delta(t)$ 全局控制优化（$K_{2,3}$ & $C_5$）。
- [x] **强基线 B（静态辅助斜率缩放 / 方案 1）**：验证静态空间图样方案失效（`5.04%` / `1.62%`）。
- [x] **强基线 C（同通道数随机分组对照）**：$K_{2,3}$ 6ch/9ch、$C_5$ 6ch/10ch 各 5 随机种子（共 20 条 GRAPE + MCWF），输出 `p0_2_baselines_and_random.json`。

### P0-3：前瞻性预测并验证第 3 个新拓扑（已完成）
- [x] 事前固定 `export_gadget_roles.jl` 零修改自动分组规则。
- [x] 在全新第 3 拓扑 `topo3_large_turn`（$n=32, m=37, D=3{,}452{,}389$ [3.45M 维，15.8× 扩展]）上跑通 5 组 GRAPE + $N_{\text{cond}}=128$ 全 MCWF 盲测，输出 `p0_3_large_topo3_3p45M.json`。

### P1-4：低维光滑基（CRAB）+ Shot-Based 无梯度闭环（已完成）
- [x] 36 参数光滑 CRAB 基（4 正弦模态/通道，10× 压缩）表达力上限测试（L-BFGS-B：`65.80%` 封闭 / `49.73%` 开放）。
- [x] 纯 shot-based 无梯度闭环测试：均值 SPSA（`15.54%` / `11.36%`）与升级版渐进式 CVaR($\alpha=0.15$)-CMA-ES（`22.01%` / `17.72%`，为 baseline 的 4.8×），输出 `p1_4_crab_spsa_closedloop.json` 与 `p1_4b_crab_cvar_cmaes.json`。

### P1-5：瞬时低能谱与最小能隙（Landau–Zener 物理机理）（已完成）
- [x] 稀疏 Lanczos (`KrylovKit.jl`) 沿 $t\in[0,T]$ 计算最低 5 瞬时本征能级与交叠，证实 9ch 原语脉冲将关键窗口能隙拓宽 2.0–3.5× 并经低 5 态捷径精准回流基态（`88.15%` vs baseline `4.50%`），输出 `p1_5_instantaneous_spectrum.json`。

### P1-6 & P1-7：误差模型扩充、$\tau$ 扫描与翻转分支微调（已完成）
- [x] 扩充前向鲁棒性测试：位置抖动（$\sigma_r = 0.05/0.10\,\mu\text{m}$，保持率 `99.68%/99.42%`）、拉比不均匀（$\pm 2\%/5\%$，保持率 `98.35%/93.35%`）、静态失谐抖动（`0.05/0.10/0.20 MHz`）。
- [x] 扫描 $\tau \in \{75, 150, 203.71, 300, 500\}\,\mu\text{s}$，证实 $T=2.0\,\mu\text{s}$ 全程以 `+12.74` 至 `+18.53 pp` 稳压 $T=4.0\,\mu\text{s}$。
- [x] 翻转分支 10 步微调证实脉冲对训练解流形有明确偏置，输出 `p1_6_noise_tau_flip.json`。

### 收官：统一交接与 GitHub 推送（已完成）
- [x] 汇总全部新数据至 `results/revision_80S/SUMMARY_80S.md`，同步至论文写作区（`REVISION_80S_HANDOFF.md` + `data/revision_80S/`）并推送 GitHub。
