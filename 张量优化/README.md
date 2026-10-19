# 张量优化 —— 里德堡相图：稠密解 vs 张量网络解

算的是**同一个物理问题**：7 个里德堡原子，从 `|ggggggg⟩` 出发，把失谐 Δ 从 −12π
斜坡扫到 Δf、拉比频率 Ω 在 `t ∈ [0.3, 2.25]` 打开，演化到 τ = 3 µs，
在每个 (R, Δf) 点上记录 301 个时刻，最后拼成相图。

> **2026-10-19 变更**：MPS 的 GRAPE 已改成 target-free（任务哈密顿量），
> 顶部配置从 `TARGET_STATES` 变成 `TASK`。详细改动、验证命令和已知坑见
> [`MPS/CHANGES-target-free.md`](MPS/CHANGES-target-free.md)。

区别只在**中间那一步「怎么表示态、怎么积分」**：

| | 稠密版（手搓的原件） | MPS 版（张量网络） |
|---|---|---|
| 态 | 2⁷ = 128 维复向量 | N 个小张量，键维 χ = 8 |
| 哈密顿量 | 128×128 稠密矩阵 | MPO |
| 时间演化 | `Tsit5` 自适应积分 | TDVP 固定步长 |
| N=7 单点 | **21 s** | ~200 s |
| 能扩到多大 N | **N ≤ 13**（N=14 要 67 GB） | 内存上到 N ≈ 150 |

**N=7 时稠密版快 9 倍是正常的**——张量网络的价值在"能算大 N"，不在小 N 更快。

---

## 目录结构

```
张量优化/
├── MPS/                      张量网络版（入口是 Getphase_MPS_run.jl）
│   ├── Geometry.jl           ★ 全库唯一的几何入口
│   ├── graphs/               图文件（进版本库）
│   │   ├── 7atoms.csv            边表 source;target（0 起索引）
│   │   └── 7atoms_coords.csv     坐标 id;x;y
│   ├── Getphase_MPS.jl           核心：脉冲、MPO、TDVP、输出、聚合、扫描
│   ├── Getphase_MPS_run.jl       ★ 唯一入口 + 唯一配置面
│   ├── Getphase_MPS_verify.jl    7 项验证
│   ├── Getphase_MPS_compare.jl   与 373 个精确解逐点对账
│   ├── Getphase_MPS_plot.jl      相图
│   ├── Getphase_MPS_plot_opt.jl  GRAPE 脉冲单点的结果图
│   └── grape_full_export.jl      重跑 GRAPE 并完整导出（Ω 实部+虚部）
├── 稠密与GRAPE/               手搓的原件（**没动过**，对账基准）
│   ├── Getphase.jl
│   └── GRAPEoptmizition.jl
├── 文档/                      对照讲义、重构计划
└── 文献/
```

**数据**（不在仓库里）：

```
D:\Desktop\DATA\
├── GRAPE_opt\7atoms,R=6,Δ=[-6.0, 6.0]\   373 个精确解（对账基准，只读）
└── MPSresult\
    ├── grape_pulse_full.csv               GRAPE 脉冲（含虚部）
    └── <图名>\
        ├── data\                          演化产出 + 相图聚合
        └── plots\                         图片
```

文件名主干是 `{R}_{f}Ω0.csv`（`f = Δf/Ω0`），与精确解基准一致，对账靠它匹配。
**dt 不进路径**（全库只有一个默认值 `DEFAULT_DT = 2e-3`）；但非默认 dt 会自动加
`_dt1e-3` 之类的后缀——否则"换个 dt 跑一遍"会静默覆盖正式数据。

---

## 怎么用

### VS Code 点运行键（推荐）

打开 `MPS/Getphase_MPS_run.jl`，改文件顶部的配置区，然后点 ▶：

```julia
const MODE   = "smoke"   # full | fine | smoke | agg | opt | grape | help
const NPROCS = 20        # 多进程 worker 数；上限由内存定（约 1 GB/worker）
const DT_FINE = nothing  # nothing = 用 DEFAULT_DT（2e-3）
const GRAPH   = "7atoms" # graphs/ 下的图名
const TASK = "maxcut"    # 任务哈密顿量：maxcut | mwis | custom
const TASK_LAMBDA = 2.0  # 仅 mwis
const TASK_DIAG = Float64[]  # 仅 custom；长度必须是 2^N
const GRAPE_ITERS = 20
```

| MODE | 干什么 | 耗时 |
|---|---|---|
| `"smoke"` | 只跑 3 个点，**第一次先跑这个** | ~4 分钟 |
| `"full"` | 全量 380 点相图 | ~4 小时 |
| `"fine"` | 同上，dt=1e-3（更准，收益递减，见下） | ~7 小时 |
| `"agg"` | 不计算，只聚合已有 CSV | 秒 |
| `"opt"` | 用 GRAPE 脉冲演化 R=6 单点 | ~4 分钟 |
| `"grape"` | 按 `TASK` 任务哈密顿量跑 target-free GRAPE，导出脉冲 | ~3 分钟 |
| `"help"` | 打印用法 | 秒 |

### 终端

```bash
cd "D:/Desktop/code/张量优化/MPS"
julia --project=@v1.12 Getphase_MPS_run.jl help
julia --project=@v1.12 Getphase_MPS_run.jl smoke
julia --project=@v1.12 Getphase_MPS_plot.jl          # 相图
julia --project=@v1.12 Getphase_MPS_plot_opt.jl      # GRAPE 脉冲结果图
```

---

## 几何：图是数据，不是代码

`MPS/Geometry.jl` 是唯一入口。求解器只认 `SiteLayout`，不认识 `R`、
不读全局 `Num_atoms`、也不知道 `Spring` 的存在。

**边表格式照搬 LearnAndReduce**（`source;target`，0 起索引，分号分隔），
坐标单独放 `_coords.csv`——坐标是我们的物理依赖（1/r⁶ 全靠它），
藏在 METIS 的 `%` 注释里太脆。0 起 → 1 起的转换只在 loader 里做一次。

### R 是**边长**，弹簧参数只是"出形状"

`Create_graph` 里的 `Spring(C = R)` 把**弹簧劲度系数**当成了 R，而 R 物理上
应该是边长。现在分开：

```julia
layout_legacy(C)          # 复现旧行为（Spring(C) + 硬编码边表/初始坐标）
layout_for_R(base, R)     # 缩放使 d_mean = R 严格成立
```

于是相图横轴 `X = c6/(R⁶Ω0)` 就等于真实的近邻阻塞强度。
**改之前 `Spring(C=R)` 会饱和，V_nn/X 从 0.97 漂到 16.57，最多脱钩 16.6 倍。**

归一化量取 **`d_mean`**（各边长的平均）而不是 `d_min`：多个量的平均比单个极值稳。
C=6 时两者只差 8%，但 C 大时边长发散（C=13.5 时 max/min = 1.72）。

当前处在**两步走的第 1 步**：`Getphase_MPS.jl` 顶部的

```julia
const GEOM_MODE = :legacy    # :legacy（行为不变） / :scaled（R 是真实边长）
```

`:legacy` 用 `layout_legacy(R)`，逐字复现旧行为；切到 `:scaled` 就是第 2 步。

### `check_layout` 近简并守卫

用**全部原子对**断言 `d_min/d_max > 0.05`。用全部原子对而不是只查边，是因为
2026-10-14 那次事故里 `points0[3] = [-6.4, 15.3]` 把 3 号原子压到 1 号旁边，
而 **(1,3) 根本不在边表里**——只查边的话这道守卫形同虚设。后果是单根键独占
99% 的相互作用权重，系统退化成"强束缚二聚体 + 5 个旁观原子"。

---

## GRAPE 脉冲：有两个控制，旧的 `Pause_opt.csv` 是残的

GRAPE 的哈密顿量是

```
H = H_int + Ω_re·Σ(σx/2) + Ω_im·Σ(−σy/2) + Δ·Σn
```

**两个独立的拉比控制**。但 `GRAPEoptmizition.jl` 导出时写的是 `real.(Ω_opt)`，
虚部丢了；而它自己验证时用的是完整的复数。

实测虚部占幅度的 **13.2%**，丢掉它保真度从 **0.962 掉到 0.494**。再加上失谐符号
在 GRAPE 侧是 `+Δ·Σn`、在 Getphase 侧是 `−δ·Σn`，两边合起来让旧 CSV 只给 **0.198**。

**修法**：跑 `MODE = "grape"`（即 `MPS/grape_full_export.jl`）。新版是
**target-free**：`J_T = <psi(T)|H_task|psi(T)>`，任务由顶部的 `TASK`
（`maxcut` / `mwis` / `custom`）决定，**不再填 `TARGET_STATES`**。
它写出 `DATA\MPSresult\grape_pulse_full.csv`（含 `omega_im`）
和 `grape_task.txt`；MPS 侧会自动优先读它。修好后：

| | P(43)+P(86) |
|---|---|
| MPS dt=2e-3 | 0.952566 |
| 稠密 Tsit5 | 0.952917 |

> 上表是**旧版 oracle 目标态** [43,86] 的结果。新版 target-free（`TASK="maxcut"`，
> `:scaled` 几何）不需要目标态，MPS `opt` 给出
> **P(43)+P(86)=0.9983**（最大态 `rgrgrgr` P=0.951），
> GRAPE 自己的期望任务代价为 **-6.996/7**。
> `grape` 和 `opt` 现在使用同一套 `geometry_for(R)` 坐标。
| GRAPE 自己的传播 | 0.962080 |

（GRAPE 自己也没到 100%——它 20 次迭代就停了，`J_T ≈ 0.52`，没跑到收敛。想更准
就加大迭代次数：`julia MPS/grape_full_export.jl 200`。）

---

## dt 只有一个默认值：`DEFAULT_DT = 2e-3`

| | 保真度 P(43)+P(86) | 单点耗时 |
|---|---|---|
| dt=1e-3 | 0.952830 | 354 s |
| dt=2e-3 | 0.952566 | 205 s |

**差 0.03%，物理上没区别，代价差 1.7 倍。** 误差随 dt 只按 ~dt^1.3 下降
（不是 dt²），所以 dt 减半只换 ~2.4 倍精度。**生产跑 2e-3 就够。**

---

## 并行：20 个**进程**，不是线程

`NPROCS` 是 `addprocs` 出来的独立 Julia 进程。**上限由内存定**：每个 worker 常驻
约 1 GB（ITensors 套件的加载成本），本机 31.8 GB → 20 个约 20 GB，留 5 GB 余量；
28 个会换页。

**单点的含时演化在时间上是串行的，多核帮不上忙**——只有 380 点扫描那种批量任务
才吃得满多核。

---

## 快速自检

```bash
cd "D:/Desktop/code/张量优化/MPS"
julia --project=@v1.12 Getphase_MPS_verify.jl     # 检查 1-3（静态对账，~1 分钟）
julia --project=@v1.12 Getphase_MPS_compare.jl    # 全部点对账
```

应看到：

- `H_int` MPO vs 稠密矩阵：差 ~1.4e-14
- MPS→向量索引约定：差 0.0
- 与精确解对账：中位 ~1.2e-4（dt=2e-3）

---

## 已知的取舍

- **对账只在当前这张 7 原子图上成立。** `稠密与GRAPE/Getphase.jl` 保持不动，
  它是独立的对账基准；但它也硬编码着那张图。换图之后没有独立基准，
  对账降级为「同一几何、两种表示」（检查 3 那种：MPO 矩阵 vs 现场搭的稠密矩阵）。
- **`GEOM_MODE` 已切到 `:scaled`**（2026-10-14），数值按预期变了。所有旧产物
  随之作废：`DATA/GRAPE_opt` 下 373 个精确解是旧几何算的，`MPSresult/7atoms/data`
  下的 opt 结果也是。**要用新几何就得重跑一遍**（稠密参考 ~40 分钟，
  380 点扫描 ~4 小时），否则对账基准对不上。
  开关本身是两步走的临时脚手架，验证完成后 `GEOM_MODE` 与 `layout_legacy`
  都可以删掉（后者唯一用途就是复现旧行为做对照）。
