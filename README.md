# Rydberg UDG-MWIS Reduction, MPS–GRAPE & Gadget Embedding

中性原子（里德堡阵列）求解最大权重独立集（MWIS）的**保几何图缩减、MPS–GRAPE 脉冲优化与王棋格点 Gadget 嵌入**一体化研究仓库。

> 旧版（2026-10-29 及以前）代码与历史提交完整保留在远端分支 `archive/legacy-20261029`。当前 `master` 分支为整理后的清晰模块化结构，所有大体积运行产物、检查点（`.jls`）与本地依赖缓存统一分离至外部数据目录（默认 `D:\Desktop\DATA`）。
>
> **快速导航（2026-12-21）**：
> - **数据分类与文件标签总索引**：[**`results/DATA_INDEX.md`**](results/DATA_INDEX.md)（按论文模块一目了然查找所有数据文件）
> - **项目事实与数据总账（2026-06 至 2026-12）**：[**`docs/RESEARCH_PROGRESS.md`**](docs/RESEARCH_PROGRESS.md)
> - **机器直出全套实验总表**：[**`results/revision_v2_exact/SUMMARY_V2_EXACT.md`**](results/revision_v2_exact/SUMMARY_V2_EXACT.md)

---

## 目录结构

```text
super-duper-goggles/
├── scripts/revision_v2_exact/ # 【唯一主线脚本】v2_exact 全套实验脚本 (m0–m8, m1b, m5b/m5c, m9 MPS, CRAB CSV 导出)
├── results/
│   ├── DATA_INDEX.md          # 【数据分类总索引】中文标注每个 JSON/CSV 的用途与核心数字
│   └── revision_v2_exact/     # 【唯一主线汇总】JSON、SUMMARY_V2_EXACT.md 与 5 份平滑 CRAB 逐通道波形 CSV
├── archive/                   # 【历史归档】早期 70S (legacy_70S_checks/)、首版 80S (revision_80S_v1/) 与未收敛 N=55 探测 (n55_mps_unconverged/)
├── gadget-reduction/          # 王棋格点 Gadget × 缩减、三后端精确态矢与大尺寸 MPS 引擎
│   ├── hip_gpu/               # 本地 AMD RX 9070 XT 原生 ROCm 6.4 HIP 精确态矢引擎 (支持 24.18M 维零对角截断)
│   ├── cuda_gpu/              # 云端 Google Colab NVIDIA T4/L4 同构 CUDA.jl 引擎
│   ├── mps_gpu/               # 大尺寸 40–60+ 原子多通道原语 MPS-GRAPE 引擎 (CPU / HIP / CUDA 统一接口)
│   ├── *.jl / *.py            # 嵌入、纯局域缩减、角色映射、CPU 基准 GRAPE / MCWF 与双重还原源码
│   └── figures/               # 基础结构与路线对照矢量图
├── full-pipeline/             # 原生 UDG 一键全流程：保 UDG 缩减 -> MPS-GRAPE -> 细网格复算采样 -> Lift
├── cpp/                       # 修改版 LearnAndReduce (--preserve_udg) 与 Python 桥接
├── engines/mps43/             # 早期 43 原子平滑谱截断后端与断电可恢复检查点引擎
├── pipeline/                  # 独立 Python 保 UDG 缩减/还原工具包与自测
├── experiments/               # N12/N20 对照、Bloqade 复现、截断消融等脚本
├── docs/                      # 项目事实总账 (RESEARCH_PROGRESS.md)、研究简报与项目笔记
├── refs/                      # 核心文献 BibTeX (mwis-refs.bib) 与代码审阅记录
└── reports/                   # 阶段性结果报告与关键结论图（不含 .jls 检查点与大文件）
```

---

## 核心研究路线与主要结论

### 1. 最新主线（`v2_exact`）：严格对角阻塞非 UDG 原语分组辅助脉冲塑形（`scripts/revision_v2_exact/`、`results/revision_v2_exact/`）
- **严格对角阻塞工作点 + 零参数 Ising 自旋中心化**：采用 $^{87}\text{Rb}\ 80S_{1/2}$（ARC 校验 $C_6/2\pi = 4{,}161.72\ \text{GHz}\cdot\mu\text{m}^6$，$\tau_{300\text{K}}=203.71\,\mu\text{s}$）、晶格间距 $a=5.60\,\mu\text{m}$（$V_{\text{diag}}=16.87\,\text{MHz} > \Delta_{\text{end}}=16.0\,\text{MHz}$），配合纯几何静态尾校准 $c_{\text{tail}}=1/2$ 与满量程权重 $[0,1]$，在 30 原子 `C5`（$D_{\text{NN}}=9.07\text{M}$）与 31 原子 `K23`（$D_{\text{NN}}=24.18\text{M}$）零对角截断空间中直接验证基态一致与集体泄漏压制。
- **双轨核心指标（$T=2.0\,\mu\text{s}$，$N_{\text{cond}}=256$ CRN 配对 MCWF）**：
  - **离线态矢 GRAPE（King 阻塞截断口径，零对角截断复算并列）**：`K23` 9ch `gadget_role` 封闭 `95.66%` / 开放联合 `76.00% ± 1.28%`（原图 $P_{W^*}=82.69\%$，仅比 26ch 逐辅助上限低 `2.95 ± 0.54 pp`；**放开对角截断的 $D_{\text{NN}}=24.18\text{M}$ 前向复算为 `48.61%`，差值 `-47.05 pp`，集体对角泄漏 `12.77%`**）；`C5` 10ch 封闭 `90.39%` / 开放 `71.61% ± 1.18%`（原图 $P_{W^*}=79.93\%$；**$D_{\text{NN}}=9.07\text{M}$ 零对角截断复算为 `63.58%`，差值 `-26.81 pp`，对角泄漏 `0.17%`**）；3.45M 维样本外 `topo3_large_turn` 开放 `55.83%–57.45%`（vs 基线 `15.70%`）。
  - **模拟纯采样闭环（GPU 态矢 Born 抽样 `1,024 shots/eval`，零态矢/零梯度，非硬件实机）**：
    - 严格同预算多随机种子（`m5c`，衰减隔离，`2,580 evals × 1,024 shots`）：`K23` 9ch 36p（$n=3$ 种子）`WinKnot` 闭 **`75.34% ± 5.43%`** / 开 **`59.24% ± 5.30%`**（`1,068` evals `51.30% / 40.09%`），同预算 `CRAB` 闭 `59.29% ± 10.61%` / 开 `46.16% ± 7.69%`（`1,068` evals `29.23% / 22.82%`）；`C5` 10ch 40p（$n=1$）`CRAB` 闭 `40.19%` / 开 `30.91%` vs `WinKnot` `31.82% / 24.72%`。
    - 其他预算参考：`m5`（`1,060 evals`）`K23` 36p `CRAB_B4` `40.35% / 32.91% ± 0.72%`；`m5b` `C5` 60p `CRAB_B6` `41.22% / 34.14% ± 0.65%`。
  - **强基线、30 种子分布、因果消融与容错**：16 参全局 CMA-ES（`7.73% / 8.58%`）与 $T=6,8\,\mu\text{s}$ 长扫描（$\le 5.23\%$）均失效；`C5` 30 种子随机划分 22/30 灾变归零而 `gadget_role` 达 `90.39%`；临界窗 `[0.75, 1.35] us` 反事实挖除使开放成功率暴跌 `-64.39` 至 `-75.04 pp`；AC Stark 5% 串扰与 SPAM 1% 保持率均 $\ge 95\%$。详情见 [`docs/RESEARCH_PROGRESS.md`](docs/RESEARCH_PROGRESS.md)。
- **大尺寸扩展引擎（`gadget-reduction/mps_gpu/`）**：已完成支持多通道局域失谐、RCM 局部相位星与精确伴随梯度的 CPU/HIP/CUDA 三后端 MPS-GRAPE 引擎验证（10 原子精确对齐 `1.000000000000`、50 原子 CPU-HIP 交叠 `1.00000000`）。

### 2. 原生 UDG：保几何纯删除缩减 + MPS–GRAPE（`full-pipeline/`、`cpp/`）
- **核心思想**：在 `LearnAndReduce` 中新增 `--preserve_udg` / `--udg_full_sweeps`，只保留不新增顶点、不改诱导拓扑的删除/改权规则，使残余核保持原二维坐标与阻塞半径 $R_b$，实现**零重新嵌入代价**。
- **典型实测**：
  - 随机排布 UDG 缩减率显著高于整齐方格（`400` 顶点随机撒点缩减 ~57% vs 整齐方格 ~5%）；
  - `50 → 12` 核完整走通全局三通道 MPS–GRAPE + 独立 Pulser/SciPy 复算 + 真实 `lift` 还原（`64 = 33 + 31`）；
  - `4×4` 网格 UDG（`12 → 8` 核）通过 `full-pipeline/run.jl` 完成端到端 MPS–GRAPE 与精确还原（权重 `4/4`）。

### 3. 真非 UDG 早期对照（路线 1 / 路线 2 / $70S_{1/2}$ 方案 A，`gadget-reduction/`）
- **路线 1（先嵌入再 `--preserve_udg` 缩减）不可行**：`UnitDiskMapping.jl` 王棋格点主体为度-2 复制链与对称交叉构件，纯删除规则对含环图缩减率仅 **0%–13%**（见 [fig1](gadget-reduction/figures/fig1_grid_udg_vs_gadget.png)、[fig2](gadget-reduction/figures/fig2_nonudg_grid_gadgets.png)、[fig3](gadget-reduction/figures/fig3_benchmark_overview.png)）。
- **路线 2（先缩减再加权王棋嵌入 $\to$ 双重还原）全面胜出**：在 15 组真非 UDG 上，BA 无标度图 100% 消空（省 734–4,171 原子），核+外围图省 **10.6%–27.9%** 原子且网格物理宽度缩减超 50%（`265 → 125`，见 [fig4](gadget-reduction/figures/fig4_route2_reduce_then_gadget.png)），14/15 精确命中原图最优解。
- **方案 A（无 `tiny_solver`/无 `struction` 纯局域缩减 + 真实里德堡量子演化闭环）**：
  - 构造含 $K_{2,3}$ 与 $K_{1,6}$ 见证的 16 顶点真非 UDG（直接嵌入需 **131 原子**不可态矢模拟）；
  - 纯局域缩减（200/200 随机图穷举自检通过）精准缩至 5 点不可约加权 $K_{2,3}$ 核（$\xi = 68.75\%$）$\to$ 仅 **31 原子**王棋网格（省 **76.34%** 原子，精确阻塞子空间维数 $D = 1{,}096{,}580$）；
  - $^{87}\text{Rb}\,70S_{1/2}$ 真实全对 $C_6/r^6$ 绝热演化（$T_{\max} = 4\,\mu\text{s}$）精确基态概率达 **39.07%**；4,096 次投影测量经 `map_config_back` + `lift` 双重还原后，**90.94%** 合法、**43.90%** 直接命中 16 点原图唯一精确最优 MWIS（权重 `32/32`，见 [fig5](gadget-reduction/figures/fig5_planA_quantum_e2e_showcase.png)）。

---

## 快速开始

### 运行原生 UDG 全流程（VS Code / 命令行）
在 VS Code 打开 [`full-pipeline/run.jl`](full-pipeline/run.jl)，配置顶部 `GRAPH`（METIS 文件路径）与 `OUTPUT_ROOT`（默认 `D:\Desktop\DATA\GRAPE\full-pipeline-runs`）后点击运行。详细参数见 [`full-pipeline/代码结构说明.md`](full-pipeline/代码结构说明.md)。

### 运行纯局域缩减自检（方案 A）
```powershell
python -B gadget-reduction/planA_local_reducer.py
```

---

## 代码与数据分离规范

本仓库**只跟踪轻量源码、测试、文档与精选图表**，所有大体积运行输出统一存放到仓库外部（如本机 `D:\Desktop\DATA\`）：

| 目录 | 存放内容（不提交至 Git） |
|---|---|
| `D:\Desktop\DATA\GRAPE\full-pipeline-runs\` | `full-pipeline/run.jl` 的脉冲优化、采样与复算输出 |
| `D:\Desktop\DATA\GRAPE\43atoms\` | 43 原子长任务检查点、日志与恢复记录 |
| `D:\Desktop\DATA\gadget-runs\` | `gadget-reduction/` 批量运行目录（`bridge_runs/`、`route2_runs/`、`planA_showcase/`、`instances/`） |
| `D:\Desktop\DATA\project-cache-archive\` | Julia `depot/`、C++ `build-*` 与第三方构建缓存 |
