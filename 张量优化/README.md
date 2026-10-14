# 张量优化 —— 7 原子里德堡相图：稠密解 vs 张量网络解

这套东西算的是**同一个物理问题**：7 个里德堡原子，从 `|ggggggg⟩` 出发，
把失谐 Δ 从 −12π 斜坡扫到 Δf、拉比频率 Ω 在 `t ∈ [0.3, 2.25]` 打开，
演化到 τ = 3 µs，在每个 (R, Δf) 点上记录 301 个时刻，最后拼成相图。

区别只在**中间那一步「怎么表示态、怎么积分」**：

| | 稠密版（手搓的原件） | MPS 版（张量网络） |
|---|---|---|
| 态 | 2⁷ = 128 维复向量 | N 个小张量，键维 χ = 8 |
| 哈密顿量 | 128×128 稠密矩阵 | MPO |
| 时间演化 | `Tsit5` 自适应积分 | TDVP 固定步长 |
| N=7 单点耗时 | **21 s** | ~200 s |
| 能扩到多大 N | **N ≤ 13**（N=14 要 67 GB） | 内存上到 N ≈ 150 |

**N=7 时稠密版快 9 倍，这是正常的**——张量网络的价值在"能算大 N"，
不在"小 N 时更快"。

---

## 目录结构

```
张量优化/
├── MPS/                    张量网络版（6 个文件，入口是 Getphase_MPS_run.jl）
├── 稠密与GRAPE/             手搓的稠密参考实现 + GRAPE 脉冲优化
├── 文档/                    对照讲义、重构计划
├── 文献/                    DMRG / 张量网络文献 PDF
└── README.md                本文件
```

数据不在这个仓库里，都在 `D:\Desktop\DATA\`：

```
DATA\
├── GRAPE_opt\7atoms,R=6,Δ=[-6.0, 6.0]\    375 个精确解 CSV（对账基准，只读）
├── GRAPE_opt_MPS\grape_pulse_full.csv      GRAPE 脉冲（含虚部，详见下文）
├── GRAPE_opt_MPS\<几何>\<dt>\7atoms,...\   MPS 的产出
└── result\<几何>\                          相图聚合 + 图片
```

路径里**几何和 dt 都编进了目录名**（如 `spring/dt=2e-3/`），因为两者都会
改变数值。历史上正是因为它们没编进去，`full` 和 `fine` 互相覆盖过一次。

---

## 怎么用

### VS Code 点运行键（推荐）

打开 `MPS/Getphase_MPS_run.jl`，改文件顶部的配置区，然后点 ▶：

```julia
const MODE   = "smoke"   # full | fine | smoke | agg | opt | help
const NPROCS = 20        # 多进程 worker 数；上限由内存定
const DT_FINE = nothing  # nothing = 用 DEFAULT_DT（2e-3）
```

| MODE | 干什么 | 耗时 |
|---|---|---|
| `"smoke"` | 只跑 3 个点，**第一次先跑这个**验证管线 | ~4 分钟 |
| `"full"` | 全量 380 点相图 | ~4 小时 |
| `"fine"` | 同上，dt=1e-3（更准，收益递减，见下） | ~7 小时 |
| `"agg"` | 不计算，只把已有 CSV 聚合成相图 | 秒 |
| `"opt"` | GRAPE 优化脉冲，R=6 单点 | ~4 分钟 |
| `"help"` | 打印用法 | 秒 |

### 终端

```bash
cd "D:/Desktop/code/张量优化/MPS"
julia --project=@v1.12 Getphase_MPS_run.jl help
julia --project=@v1.12 Getphase_MPS_run.jl smoke
julia --project=@v1.12 Getphase_MPS_run.jl opt        # GRAPE 脉冲单点
```

### 出图

```bash
julia --project=@v1.12 Getphase_MPS_plot.jl                 # 相图（4 张）
julia --project=@v1.12 Getphase_MPS_plot_opt.jl             # GRAPE 脉冲单点的结果
```

### 重新生成 GRAPE 脉冲

```bash
julia --project=@v1.12 ../稠密与GRAPE/grape_full_export.jl 20   # 参数是迭代次数
```

---

## 文件清单

### `MPS/`

| 文件 | 作用 |
|---|---|
| `Getphase_MPS.jl` | **核心**。几何、脉冲、MPO 构造、TDVP 演化、观测量、输出、聚合、扫描 |
| `Getphase_MPS_run.jl` | **入口**。配置区 + 模式分发 + 多进程调度 |
| `Getphase_MPS_verify.jl` | 7 项验证：静态对账、dt 收敛、与精确解对账、GRAPE 脉冲路径 |
| `Getphase_MPS_compare.jl` | 把全部 MPS 结果与 375 个精确解逐点对账 |
| `Getphase_MPS_plot.jl` | 相图（总激发数、纠缠熵、各格点占据） |
| `Getphase_MPS_plot_opt.jl` | GRAPE 脉冲单点的结果图 |

### `稠密与GRAPE/`

| 文件 | 作用 |
|---|---|
| `Getphase.jl` | 手搓的稠密参考实现（相图扫描 + 单点演示），**改动需谨慎** |
| `GRAPEoptmizition.jl` | GRAPE 脉冲优化（原件）。⚠ 导出时只写了 Ω 的实部，见下文 |
| `grape_full_export.jl` | `GRAPEoptmizition.jl` 的**完整导出**版本，写出 Ω_re / Ω_im / Δ |

### `文档/`

| 文件 | 内容 |
|---|---|
| `Getphase_稠密vsMPS_对照讲义.html` | 两套代码逐层对照（状态/哈密顿量/时间演化/测量），含代价模型与踩坑清单。浏览器打开 |
| `几何与求解拆分_重构计划.md` | 把「产生图」与「拿图求解」拆成两个可替换模块的计划（未开工） |

---

## 几个必须知道的约定

### 1. dt 只有一个默认值：`DEFAULT_DT = 2e-3`

实测 dt=1e-3 与 2e-3 的差别：

| | 保真度 P(43)+P(86) | 单点耗时 |
|---|---|---|
| dt=1e-3 | 0.952830 | 354 s |
| dt=2e-3 | 0.952566 | 205 s |

**差 0.03%，物理上没区别，代价差 1.7 倍。** 而且误差随 dt 只按 ~dt^1.3 下降
（不是 dt²），所以 dt 减半只换 ~2.4 倍精度。**生产跑 2e-3 就够。**

### 2. 几何：这是弹簧布局图，参数 R 不是半径

`Create_graph` 先写死 7 条边 `[(1,2),(2,3),(2,5),(4,5),(5,6),(3,6),(6,7)]`，
再用 `Spring(C=R)` 力导向算出坐标。**R 是弹簧劲度系数，不是阻塞半径。**

后果：`C=R` 只控制布局扩张多少，扩到 `initialpos` 圈定的范围附近就停了，
所以 R≳9 那半段横轴 `X = c6/(R⁶Ω0)` 与真实近邻相互作用脱钩最多 **16.6 倍**
（详见 `文档/几何与求解拆分_重构计划.md` §2.3）。

（顺带：这张图的边集在扫描范围内**恰好**能被某个半径复现，即它恰好是个 UDG，
余量 1.09~1.26。但这是涌现性质、不是构造规则，换 N 或换 `initialpos` 后要重验。）

### 3. GRAPE 脉冲有两个控制，旧的 `Pause_opt.csv` 是残的

GRAPE 的哈密顿量是

```
H = H_int + Ω_re·Σ(σx/2) + Ω_im·Σ(−σy/2) + Δ·Σn
```

**两个独立的拉比控制**。但 `GRAPEoptmizition.jl` 导出时写的是
`real.(Ω_opt)`，虚部丢了；而它自己验证时用的是完整的复数。

实测虚部占幅度的 **13.2%**，丢掉它保真度从 **0.962 掉到 0.494**。
再加上失谐符号在 GRAPE 侧是 `+Δ·Σn`、在 Getphase 侧是 `−δ·Σn`，
两边合起来让旧 CSV 只能给出 **0.198**。

**修法**：用 `稠密与GRAPE/grape_full_export.jl` 重跑，它把三个分量都写出来
（`DATA\GRAPE_opt_MPS\grape_pulse_full.csv`）。MPS 侧会自动优先读它。
修好之后：

| | P(43)+P(86) |
|---|---|
| MPS dt=2e-3 | 0.952566 |
| 稠密 Tsit5 | 0.952917 |
| GRAPE 自己的传播 | 0.962080 |

（GRAPE 自己也没到 100%——它 20 次迭代就停了，`J_T ≈ 0.52`，没跑到收敛。
想更准就加大迭代次数。）

### 4. 并行：20 个**进程**，不是线程

`NPROCS` 是 `addprocs` 出来的独立 Julia 进程。**上限由内存定**：每个 worker
常驻约 1 GB（ITensors 套件的加载成本），本机 31.8 GB 总量 → 20 个约 20 GB，
留 5 GB 余量；28 个会开始换页。

**单点的含时演化在时间上是串行的，多核帮不上忙**——只有 380 点扫描那种
批量任务才吃得满多核。

---

## 快速自检

```bash
cd "D:/Desktop/code/张量优化/MPS"
julia --project=@v1.12 Getphase_MPS_verify.jl        # 检查 1-3（静态对账，秒级）
julia --project=@v1.12 Getphase_MPS_verify.jl 4      # 加短程演化对账
julia --project=@v1.12 Getphase_MPS_verify.jl 7      # GRAPE 脉冲路径对账
julia --project=@v1.12 Getphase_MPS_compare.jl       # 全部点对账
```

检查 1-3 应当全部通过，其中：

- `H_int` MPO vs 稠密矩阵：差 ~6e-14
- MPS→向量索引约定：差 0.0
- 与精确解对账：中位误差 ~1e-4（dt=2e-3）
