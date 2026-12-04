# Rydberg UDG-MWIS Reduction, MPS–GRAPE & Gadget Embedding

中性原子（里德堡阵列）求解最大权重独立集（MWIS）的**保几何图缩减、MPS–GRAPE 脉冲优化与王棋格点 Gadget 嵌入**一体化研究仓库。

> 旧版（2026-10-29 及以前）代码与历史提交完整保留在远端分支 `archive/legacy-20261029`。当前 `master` 分支为整理后的 6 模块清晰结构，所有大体积运行产物、检查点（`.jls`）与本地依赖缓存统一分离至外部数据目录（默认 `D:\Desktop\DATA`）。

---

## 目录结构

```text
super-duper-goggles/
├── full-pipeline/             # 一键全流程：保 UDG 缩减 -> MPS-GRAPE -> 细网格复算采样 -> Lift
│   ├── run.jl                 # VS Code 一键入口
│   ├── 代码结构说明.md
│   ├── src/                   # classical/ (bridge.py, geometry.py, reduce_and_lift.exe) & quantum/
│   └── framework-extras/      # 完整 SVD-AD 引擎、MatrixAlgebraKit、K1,6 预检、单元测试与流程图
├── cpp/
│   ├── learnandreduce-udg/    # 修改版 LearnAndReduce C++ 源码（--preserve_udg / --udg_full_sweeps）
│   └── udg-bridge/            # Python 桥接、Windows/WSL 构建脚本与测试套件
├── engines/
│   └── mps43/                 # 43 原子平滑谱截断后端与断电可恢复 L-BFGS-B 检查点引擎
├── gadget-reduction/          # 王棋格点 Gadget × 缩减对照（路线 1 / 路线 2 / 方案 A 量子闭环）
│   ├── *.jl / *.py            # 嵌入、纯局域缩减、31 原子 110 万维里德堡演化、双重还原与绘图源码
│   ├── *_summary.{csv,json}   # 基准与消融汇总数据
│   ├── planA_showcase/        # 方案 A 轻量元数据与采样汇总
│   ├── figures/               # fig1–fig5（PNG + PDF 矢量图）
│   └── TODO_NEXT.md           # 后续计划（方案 B：宏规模噪声存活率与解码容错对照）
├── pipeline/                  # 独立 Python 保 UDG 缩减/还原工具包与自测
├── experiments/               # N12/N20 对照、Bloqade 复现、截断消融、Liu 摘要复核脚本
├── docs/                      # 研究简报、成果索引、项目笔记与架构文档
├── refs/                      # 21 篇核心文献 BibTeX (mwis-refs.bib) 与代码审阅记录
└── reports/                   # 精选阶段性结果报告与关键结论图（不含 .jls 检查点与大文件）
```

---

## 核心研究路线与主要结论

### 1. 原生 UDG：保几何纯删除缩减 + MPS–GRAPE（`full-pipeline/`、`cpp/`）
- **核心思想**：在 `LearnAndReduce` 中新增 `--preserve_udg` / `--udg_full_sweeps`，只保留不新增顶点、不改诱导拓扑的删除/改权规则，使残余核保持原二维坐标与阻塞半径 $R_b$，实现**零重新嵌入代价**。
- **典型实测**：
  - 随机排布 UDG 缩减率显著高于整齐方格（`400` 顶点随机撒点缩减 ~57% vs 整齐方格 ~5%）；
  - `50 → 12` 核完整走通全局三通道 MPS–GRAPE + 独立 Pulser/SciPy 复算 + 真实 `lift` 还原（`64 = 33 + 31`）；
  - `4×4` 网格 UDG（`12 → 8` 核）通过 `full-pipeline/run.jl` 完成端到端 MPS–GRAPE 与精确还原（权重 `4/4`）。

### 2. 真非 UDG：王棋格点 Gadget × 缩减分流策略（`gadget-reduction/`）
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
