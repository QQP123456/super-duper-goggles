# MPS 求解器 —— 代码说明

面向在本目录下工作的人与 agent。描述模块职责、数据结构、接口、约定与扩展点。

> **2026-10-19 变更**：GRAPE 已从「目标态」改成「任务哈密顿量」
> （target-free）。详细改动、验证方法和已知坑见
> [`CHANGES-target-free.md`](CHANGES-target-free.md)。

---

## 1. 定位

求解一个 7 原子里德堡阵列的含时薛定谔方程，扫描参数网格生成相图。

```
iħ d|ψ⟩/dt = H(t)|ψ⟩ ，  ħ = 1
```

本目录是**张量网络实现**（态用 MPS、哈密顿量用 MPO、时间演化用 TDVP）。
同一物理问题另有一个稠密矩阵实现，在 `../稠密与GRAPE/Getphase.jl`，
作为独立对账基准。两者共享同一套脉冲、量纲与基矢约定。

量纲：时间 µs，能量 rad/µs，长度 µm。

---

## 2. 模块与依赖

```
Geometry.jl ──────────────┐        图 → SiteLayout、位串、距离表
TaskHamiltonian.jl ───────┤        任务哈密顿量 → 计算基对角元
                          ▼
Getphase_MPS.jl  ◄── 核心：脉冲、MPO、TDVP、观测量、I/O、聚合、扫描
   │                   （include Geometry + TaskHamiltonian）
   ├── Getphase_MPS_run.jl        入口。配置区 + 模式分发 + 多进程调度
   ├── Getphase_MPS_verify.jl     7 项验证（静态对账 / 收敛 / 与精确解对账）
   ├── Getphase_MPS_compare.jl    全量对账
   ├── Getphase_MPS_plot.jl       相图
   ├── Getphase_MPS_plot_opt.jl   GRAPE 脉冲单点的结果图（任务类型读 sidecar）
   └── grape_full_export.jl       target-free GRAPE，收 SiteLayout，写脉冲 + sidecar

../稠密与GRAPE/Getphase.jl        稠密参考实现（只被 verify 读，不修改）
```

依赖方向单向：消费者 `include` 核心，核心 `include` 几何与任务哈密顿量。
核心不反向依赖任何消费者。**所有文件都是顶层 `include`**，没有 submodule——
`grape_full_export.jl` 独立运行时自己加载核心，被 `run.jl` include 时靠
`@isdefined(SiteLayout)` 跳过重复加载。

`Getphase_MPS_run.jl` 是唯一配置面；其余文件都是它或用户的直接调用目标。

---

## 3. 核心抽象

### 3.1 `SiteLayout`（Geometry.jl）

一张图的几何。**求解器唯一需要的输入**——它不知道 R、不读全局原子数、
不知道布局算法是什么。

```julia
struct SiteLayout
    N         :: Int                          # 原子数
    positions :: Vector{Vector{Float64}}      # 坐标，按原子序号排列
    edges     :: Vector{Tuple{Int,Int}}       # 边表（决定哪些对算"键"）
    label     :: String                       # 写进日志与目录名
    R0        :: Float64                      # 各条边的平均长度（d_mean）
    R         :: Float64                      # 该布局对应的扫描变量取值（用于文件名）
end
```

`R0` 是归一化基准，`R` 是标称值。二者在 `layout_for_R` 后数值上相等，
但 `R` 显式保存以避免浮点尾差污染文件名（文件名需与精确解基准逐字匹配）。

### 3.2 `EvolutionResult`（Getphase_MPS.jl）

一次演化的**结果值**。不含任何路径或文件名——落盘是另一件事。

```julia
struct EvolutionResult
    N     :: Int
    R     :: Float64
    Δf    :: Float64
    dt    :: Float64
    times :: Vector{Float64}
    vecs  :: Union{Nothing,Vector{Vector{ComplexF64}}}   # save_full=false 时为 nothing
    obs   :: Vector{Vector{Float64}}
    ψ     :: MPS
end
```

---

## 4. 数据流

```
graphs/<名>.csv + <名>_coords.csv
        │  load_graph
        ▼
   SiteLayout ──scale_layout/layout_for_R──► SiteLayout(R)
        │  pair_distances
        ▼
   Dict{(i,j), d_ij}
        │  build_Ht_full / build_Ht_opt
        ▼
      MPO(t)
        │  tdvp  （固定步长 dt_fine，输出网格 TimePoint = 0.01）
        ▼
  EvolutionResult  ──save_evolution──►  <R>_<f>Ω0.csv
                                        <R>_<f>Ω0_obs.csv
        │  total_csv_mps / total_obs_csv
        ▼
  total2.csv / total_obs.csv  ──plot──►  PNG
```

---

## 5. 接口参考

### 5.1 `Geometry.jl`

| 签名 | 语义 |
|---|---|
| `load_graph(name) -> SiteLayout` | 读 `graphs/<name>.csv` 与 `<name>_coords.csv` |
| `layout_legacy(C = C0) -> SiteLayout` | 弹簧布局复现旧几何。仅供对照，新图用 `load_graph` |
| `scale_layout(l, s) -> SiteLayout` | 坐标整体乘以 s |
| `layout_for_R(base, R) -> SiteLayout` | 缩放使 **d_mean = R 严格成立** |
| `pair_distances(l) -> Dict{Tuple{Int,Int},Float64}` | 两两距离（全部原子对） |
| `bond_lengths(l) -> (dmin, dmean, dmax)` | 各条**边**的长度统计 |
| `all_pair_extremes(l) -> (dmin, dmax)` | **全部原子对**的距离极值 |
| `check_layout(l; min_ratio = 0.05)` | 近简并守卫，不满足则抛错 |
| `bitstring_to_index("grgrgrg") -> 43` | 位串 → 1 起索引 |

### 5.2 `Getphase_MPS.jl`

**几何**

| 签名 | 语义 |
|---|---|
| `base_layout() -> SiteLayout` | 基准形状（`load_graph(GRAPH)`，带缓存） |
| `geometry_for(R) -> SiteLayout` | 按 `GEOM_MODE` 返回该扫描点的几何 |

**哈密顿量**

| 签名 | 语义 |
|---|---|
| `build_Hint(d, s) -> MPO` | `−i·H_int` |
| `build_H1t(s, ω, δ) -> MPO` | `−i·(ω·Σσx/2 − δ·Σn)` |
| `build_Ht_full(d, s, ω, δ) -> MPO` | `−i·H(t)`，解析脉冲路径 |
| `build_Ht_opt(d, s, Ω_re, Ω_im, Δ) -> MPO` | `−i·H(t)`，GRAPE 复数脉冲路径 |

**演化**

```julia
evolve_mps(l::SiteLayout, Δf;
           dt_fine   = DEFAULT_DT,     # 细步长
           maxdim    = 2^l.N,          # 键维上限
           cutoff    = 0.0,            # 奇异值阈值；0 表示不截断
           save_full = true,           # 是否收集完整态向量
           split_terms = false,        # 实现选择，两条分支数值等价
           t_end     = τ,
           pulse_ω   = t -> Ωt(t),     # 实数脉冲，解析路径
           pulse_δ   = t -> Δt(t, Δf),
           pulse_ω_im = nothing,       # 给了则走 GRAPE 约定（含 σy 项、失谐反号）
           quiet     = false) -> EvolutionResult
```

```julia
Solve_equation_mps(l::SiteLayout, Δf;
                   dt_fine = DEFAULT_DT,
                   outdir  = nothing,   # 默认 data_dir(GRAPH)
                   tag     = nothing,   # 默认 result_stem(l.R, Δf; dt)
                   kwargs...) -> MPS         # evolve_mps + save_evolution

Solve_equation_opt_mps(R = 6.0;
                       pulse_file = nothing, # 默认 grape_pulse_full.csv
                       kwargs...) -> MPS
```

**批量**

```julia
scan_tasks(Nstep = 20) -> Vector{Tuple{Float64,Float64}}   # (R, Δf) 网格
getphase_mps(; Nstep = 20, dt_fine = DEFAULT_DT, save_full = true,
               maxdim = nothing, tasks = nothing, skip_existing = true)
total_csv_mps(; Nstep = 20, dt = DEFAULT_DT, geom = GRAPH, outfile = nothing)
total_obs_csv(; Nstep = 20, dt = DEFAULT_DT, geom = GRAPH, outfile = nothing)
```

**I/O**

| 签名 | 语义 |
|---|---|
| `save_evolution(res; outdir, tag = nothing) -> (full, obs)` | 落盘 |
| `write_full_csv(path, times, vecs, n)` | 全分布，列 `timestamp, value1..value2^n` |
| `write_obs_csv(path, times, obs, n)` | 观测量，列 `timestamp, n_1..n_n, S_1..S_{n-1}, N_total` |
| `result_stem(R, Δf; dt) -> String` | 文件名主干 |
| `data_dir(label = GRAPH) / plots_dir(label = GRAPH)` | 输出目录（不存在则建） |

**脉冲产物（自描述）**

| 签名 | 语义 |
|---|---|
| `OPT_PULSE_FULL` | `DATA/MPSresult/grape_pulse_full.csv` |
| `pulse_meta_path() -> String` | `DATA/MPSresult/grape_task.txt` |
| `read_pulse_meta(path) -> NamedTuple or nothing` | 读 task / graph / R / N / delta_convention / best_* |
| `write_pulse_meta(path, k => v, ...)` | 写同一种格式 |
| `check_pulse_meta(meta, l)` | 图名或 R 不一致时告警 |

**几何**

| 签名 | 语义 |
|---|---|
| `geometry_for(R; graph = GRAPH)` | **全库唯一** R → 几何映射。`grape` 与 `opt` 共用 |
| `base_layout(name = GRAPH)` | 基准形状，按图名缓存 |
| `index_to_bitstring(k, N; alphabet = :binary / :gr)` | 索引 → 位串（两种字母表唯一实现） |
| `bitstring_to_index(s)` | 位串 → 索引，g/r 与 0/1 都接受，不可混用 |

**观测量**

| 签名 | 语义 |
|---|---|
| `observables(ψ, s) -> Vector{Float64}` | `[⟨n_1⟩..⟨n_N⟩, S_1..S_{N-1}, Σn]` |
| `entropy_at_bond(ψ, b) -> Float64` | 单个键的 von Neumann 熵（手写 SVD） |
| `mps_to_vector(ψ, s) -> Vector{ComplexF64}` | MPS → 完整态向量 |

---

## 6. 物理与数值约定

### 6.1 哈密顿量

解析脉冲路径：

```
H(t) = H_int + Ω(t)·Σ_i (σx_i/2) − Δ(t)·Σ_i n_i
H_int = Σ_{i<j} (c6 / r_ij^6) · n_i n_j ，  n = |r⟩⟨r|
```

GRAPE 脉冲路径（`pulse_ω_im` 非 `nothing` 时启用）：

```
H(t) = H_int + Ω_re(t)·Σ_i (σx_i/2) + Ω_im(t)·Σ_i (−σy_i/2) + Δ(t)·Σ_i n_i
```

两条路径有**两处符号/项差异**：GRAPE 侧多一个 σy 项（因为 GRAPE 优化有
两个独立的拉比控制），且失谐项符号相反。`build_Ht_opt` 内部处理这两个差异，
调用方只需提供对应的三个脉冲分量。

### 6.2 脉冲（解析路径）

```julia
τ = 3，  tf1 = 0.75，  tf2 = 2.25
Ω(t) = Ω0            当 0.3 ≤ t ≤ tf2，否则 0
Δ(t) = −12π          当 t < tf1
     = a(t−tf1)³ + b(t−tf1) + Δi   当 tf1 ≤ t < tf2
     = Δf            当 tf2 ≤ t ≤ τ
```

`Ω0 = 27π/7 ≈ 12.119`，`c6 = 5517711.009961534`。

### 6.3 基矢

`Qubit` 格点，**|g⟩ = `"Up"`（态 1）、|r⟩ = `"Dn"`（态 2）**。
索引为大端：最左字符 = 原子 1，全 g 是索引 1。此约定使 MPS 展开后的
稠密向量索引与 `Create_x(n)` 直接对应，无需比特翻转。

### 6.4 数值

- 时间演化：`tdvp`，固定步长 `dt_fine`（默认 `DEFAULT_DT = 2e-3`），
  脉冲取区间中点（二阶精度）。
- 输出网格：`TimePoint = 0.01`，即 `dt_fine` 的整数倍细分。
- `cutoff = 0.0` 表示不截断。N=7 时 MPS 本可精确表示（实际键维上限 8），
  大 N 时需显式给出正的 `cutoff` 与 `maxdim`。
- 时间离散误差随 dt 约按 `dt^1.3` 下降。

---

## 7. 配置面

`Getphase_MPS_run.jl` 顶部。**改参数只改这里。**

| 常量 | 说明 |
|---|---|
| `MODE` | `"smoke"` / `"full"` / `"fine"` / `"agg"` / `"opt"` / `"grape"` / `"help"` |
| `NPROCS` | 多进程 worker 数。0 表示不使用多进程 |
| `DT_FINE` | `nothing` 表示用 `DEFAULT_DT` |
| `OPT_R` / `OPT_DT` | `opt` 模式的 R 与 dt |
| `TASK` | GRAPE 的任务哈密顿量：`"maxcut"` / `"mwis"` / `"custom"` |
| `TASK_LAMBDA` | `mwis` 的边惩罚系数（>1） |
| `TASK_DIAG` | `custom` 的 2^N 个对角元 |
| `GRAPE_ITERS` | GRAPE 迭代次数 |

`Getphase_MPS.jl` 顶部另有三个全局常量：

| 常量 | 说明 |
|---|---|
| `GRAPH` | 当前使用的图（`graphs/` 下的名字）。**全库唯一定义处** |
| `GEOM_MODE` | `:legacy`（复现旧行为）或 `:scaled`（R 为真实边长） |
| `DEFAULT_DT` | 时间步长默认值，`2e-3` |

命令行参数优先于配置区。

---

## 8. 数据布局

```
DATA/
├── GRAPE_opt/7atoms,R=6,Δ=[-6.0, 6.0]/    精确解基准（只读）
└── MPSresult/
    ├── grape_pulse_full.csv               GRAPE 脉冲，列 t, omega_re, omega_im, delta
    └── <图名>/
        ├── data/                          <R>_<f>Ω0.csv、_obs.csv、total*.csv
        └── plots/                         PNG
```

**文件名约定**

```
主干 = "{R}_{f}Ω0"     其中 f = Δf/Ω0
全分布 = 主干.csv        列 timestamp, value1..value2^N
观测量 = 主干_obs.csv    列 timestamp, n_1..n_n, S_1..S_{n-1}, N_total
```

`dt` 不进路径（全库只有一个默认值）。当 `dt ≠ DEFAULT_DT` 时文件名自动追加
`_dt1e-3` 形式的后缀。GRAPE 单点的文件名主干固定为 `My_result_grape_full`。

**图文件**

```
graphs/<名>.csv          source;target      边表，分号分隔，**0 起索引**
graphs/<名>_coords.csv   id;x;y             坐标，分号分隔，0 起
```

0 起 → 1 起的转换只在 `load_graph` 内发生一次。

---

## 9. 扩展点

**换一张图**

1. 写 `graphs/<新名>.csv` 与 `graphs/<新名>_coords.csv`
2. 改 `Getphase_MPS.jl` 的 `const GRAPH = "<新名>"`
3. 确认 `load_graph` 内的 `check_layout` 通过（近简并检查）

**换 GRAPE 任务哈密顿量**

改 `run.jl` 的 `TASK`（`maxcut` / `mwis` / `custom`；`custom` 还要填
`TASK_DIAG`），跑 `MODE = "grape"` 重新导出脉冲，再跑 `MODE = "opt"`。
`grape` 和 `opt` 现在都用 `geometry_for(R)` 的 `:scaled` 几何，坐标一致；
任务代价对角元在 `TaskHamiltonian.jl` 里定义。

**加一个观测量**

三处需同步：`observables` 的返回值布局、`write_obs_csv` 的列名、
`Getphase_MPS_plot.jl` 里按列名前缀挑列的代码。返回值是位置式的，
**在中间插入会静默错位**，建议追加到末尾。

**换归一化基准**

`Geometry._mean_edge` 决定 `R0` 的含义。当前取各条边的平均长度。

---

## 10. 不变式与验证

**不变式**

- `layout_for_R(base, R)` 满足 `d_mean = R`（偏差 < 1e-15）。
- `check_layout` 用**全部原子对**而非只查边——退化几何的判别需要覆盖非边原子对。
- 解析路径与 GRAPE 路径的哈密顿量约定不同，混用会得到静默错误的结果。
- `observables` 的返回值是位置式接口。

**验证脚本**

```bash
julia --project=@v1.12 Getphase_MPS_verify.jl        # 检查 1-3，静态对账
julia --project=@v1.12 Getphase_MPS_verify.jl 4      # 加短程演化对账
julia --project=@v1.12 Getphase_MPS_verify.jl 5 2e-3 3.0   # 完整 τ 对账
julia --project=@v1.12 Getphase_MPS_verify.jl 6 0.6  # dt 收敛性
julia --project=@v1.12 Getphase_MPS_verify.jl 7      # GRAPE 脉冲路径对账
julia --project=@v1.12 Getphase_MPS_compare.jl       # 全量逐点对账
```

检查内容：

| 项 | 判据 |
|---|---|
| 1 | 初态 |ψ⟩ = \|g…g⟩，归一 |
| 2 | MPS → 向量索引约定：128 个基矢分量逐一核对，差 0 |
| 3 | MPO 展开成稠密矩阵 vs 稠密参考实现，差 ~1e-14 |
| 4/5 | 与精确解逐时刻逐分量比对 |
| 6 | dt 收敛率 |
| 7 | GRAPE 脉冲路径与稠密实现比对 |

**关于对账基准**

`verify` 的稠密侧读 `../稠密与GRAPE/Getphase.jl`，它是**独立的几何实现**——
对账的有效性依赖这一点。若两侧共用同一几何代码，对账将退化为自证。

该基准目前只覆盖当前这张 7 原子图。换图之后没有独立的稠密基准，
对账降级为「同一几何、两种表示」（即检查 3 的形式）。

**回归验证约定**

改动几何或数值路径时，先以「行为逐位不变」的方式落地并用对账卡住，
再单独提交数值变更。这样"数值变了"这件事可归因。
