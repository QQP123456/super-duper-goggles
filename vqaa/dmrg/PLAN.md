# 可行性研究：把 Rydberg 相图扫描从稠密 2^N 迁到 MPS/TDVP

> **状态：未启动。** 本目录（`vqaa/dmrg/`）是新建的独立工作区，`vqaa/` 下原有文件**不做任何修改**。
> 仓库位置：`D:\Desktop\code\super-duper-goggles`（桌面已从 C 盘迁到 D 盘，C 盘那份已删除）。
>
> **待定的一个实施细节**：环境放哪里。
> - 方案 A（推荐）：在 `vqaa/dmrg/` 下建**独立** Project.toml，只在里面装 ITensors/ITensorMPS。
> - 方案 B：加到现有的 `vqaa/Project.toml`。
> 推荐 A 的原因：ITensorMPS 需要 KrylovKit，而现有 SciML 栈的 LinearSolve 也牵涉 KrylovKit —— 往现有环境里加包有可能改变已解析的依赖版本，把现在能正常跑的 `Getphase.jl` / `GRAPEoptmizition.jl` 环境弄坏。独立环境还能让整个 `dmrg/` 目录随时删掉而不留痕迹。

## Context

`vqaa/Getphase.jl` 的相图扫描用**稠密** `2^N × 2^N` 矩阵积分薛定谔方程。N=7 时（2^7=128，单张算符矩阵 131 KB）毫无压力，但这条路的墙在 N≈12–13：

| N | 维度 | 单张复矩阵 | 15 张一起 |
|---|---|---|---|
| 7（现在） | 128 | 131 KB | ~2 MB |
| 14 | 16 384 | 2.1 GB | **32 GB** |
| 20 | 1 048 576 | 549 GB | 不可能 |

用户想扩到**几十个原子**，因此考虑 MPS/DMRG（Catarina & Murta 2023 那篇 pedagogical introduction）。但**现在只需判断可行性**：用户还在找新图、并打算用 learn-and-reduce 之类的方法简化图，尚未确定最终拓扑与目标 N。所以本轮的目标不是迁移，而是**用最小代价测出三个数、给出 go/no-go**。

已经确定的三件事（用户决定）：
1. 观测量：保留两个 Néel 态布居（43=`grgrgrg`、86=`rgrgrgr`，都是**乘积态**，MPS 内积任意 N 都便宜），另加 `⟨n_i⟩` / `⟨n_i n_j⟩` 作为序参量。
2. **GRAPE 留在 N=7**，用现有稠密代码；大 N 只需要时间演化（关键：相图扫描走的是**解析脉冲**，根本不经过 GRAPE）。
3. 几何继续交给 `NetworkLayout.Spring`，但图本身待定（见「待用户提供」）。

**`Getphase.jl` 的两条路要分清**（决定了本轮该复刻什么）：

| 路径 | 入口 | 脉冲来源 | 本轮是否迁移 |
|---|---|---|---|
| 相图扫描 | `Solve_equation(R, Δf)` → `Hamiltonian_fast` | `Ωt`/`Δt`（**几何与时间窗各自独立**，见下） | **是** |
| 单点演示 | `Solve_equation_opt(R)` → `Hamiltonian_fast_opt` | `get_opt_pulse()` 读 GRAPE 产出的 `Pause_opt.csv` | 否（GRAPE 留在 N=7） |

两者只是**共用同一套求解器** —— 所以它们的**时间窗互相独立**：扫描路线的 Ω 窗口不必和 GRAPE 那条路的 `flattop(t, T=τ, t_rise=0.15)`（= 整个 [0,3]）一致。`Getphase.jl:8` 那个未使用的 `flattop` 导入就当它不存在，不动原文件。

预期产出：一张 `{N, 图} × {χ, D, dt, 墙钟, 内存}` 的表 + 明确的 go/no-go 判据。**不做**输出格式重设计、不做 380 点生产扫描、不碰 GRAPE。

## 可行性归结为三个数

| 编号 | 要测的数 | 为什么它决定生死 | 成本 |
|---|---|---|---|
| **K1** | 全对耦合 MPO 的键维 `D_int(N)` | 每步 TDVP 成本随 D **线性**增长；D≳80 就要换构造方式 | ~5 分钟 |
| **K2** | 所需 `χ(N)` 及墙钟/内存 | 估算：χ=128、D=30 时 380 点全扫描 ≈ 50 小时（6 线程）；χ=256 则 2500 小时 → 不可行 | ~1 小时 |
| **K3** | 匹配稠密结果所需的 `dt` | 最近邻相互作用估计 `V_nn ≈ 40–60 Ω0`（周期 ~0.01），而输出网格就是 0.01 —— **不能想当然用 dt=0.01** | ~2 小时 |

先决条件：**N=7 必须能复现稠密结果**。没有这一步，上面三个数都没有意义。

## Phase 0 — 环境与 API 冒烟（半天）

1. **先确认能装上**（这是第一个可能否决整个路线的点）：装 `ITensors`(0.9.30) + `ITensorMPS`(0.4.1)。ITensorMPS 要求 `KrylovKit 0.8.1-0.10`，而现有 SciML 栈的 `LinearSolve` 也可能约束 KrylovKit —— 装不上就得先解决这个或改用 TensorKit+MPSKit。**不要**加 `ITensorTDVP`（0.4.10 锁 ITensors 0.6.x，与 ITensorMPS 0.4 冲突）。
2. 跑通 `using ITensors, ITensorMPS`；确认 `siteinds("Qubit", N)`、`MPO(OpSum, sites)`、`expect`、`correlation_matrix`、`inner` 在 N=3 玩具系统上行为正确。
3. **settle `tdvp` 的两个未确认点**（离线文档当时取不到，只搜到二手信息）：
   - 第二个位置参数是「终点时间」还是 `(t0,t1)` 元组；
   - 实时间演化的符号约定（`time_step = -im*dt` vs `+im*dt`）。
   用一个解析可验的 Rabi 振荡测试定下来：`H = Ω Σσx/2`，初态 `|g…g⟩`，`P_r(t)` 应为 `sin²(Ωt/2)`。**符号搞反会得到一张"看起来合理但方向反了"的相图**，这一步不能省。
4. 计时一步 TDVP，标定成本常数（后续所有估算按它重算）。

## Phase 1 — `vqaa/dmrg/` 下两个薄文件（1 天）

**全部新代码放在新建的 `vqaa/dmrg/` 目录里。`vqaa/` 下原有的文件（`Getphase.jl`、`GRAPEoptmizition.jl`、`Project.toml` 的现有条目）一行不动** —— 稠密代码继续当 N=7 参考。需要的函数**复制**过去，不 `include`、不 `import`、不改原文件。

- `vqaa/dmrg/Geometry.jl` —— **可替换的几何层**，就是给用户以后塞新图的那个缝：
  ```julia
  struct SiteLayout
      positions :: Vector{NTuple{2,Float64}}   # 原子序号顺序，与稠密代码一致
      perm      :: Vector{Int}                 # MPS 站点 k ↔ 原子 perm[k]
      inv_perm  :: Vector{Int}
      spec_name :: String
  end
  Geometry.build(edge_list, seedpos, R; pin, relax=true) -> SiteLayout
  ```
  要点：原子之间按 `V[a,b] = c6/norm(pos[a]-pos[b])^6` **全对**耦合（不是只沿边）；`perm` 由位置导出（按主轴投影排序，`eigen` 取 2×2 协方差矩阵主向量）；同时提供 `Identity` 排序用于 N=7 验证。**图的输入是数据（边表+种子），不是硬编码** —— 用户以后把 learn-and-reduce 简化后的图直接传进来即可。
- `vqaa/dmrg/Pulse.jl` —— `τ, tf1, tf2, Ω0, c6` 与 `Ωt`/`Δt`（从 `Getphase.jl` 复制），外加形状/窗口参数：`RectΩ`（验证用）/ `FlattopΩ`（生产），窗口显式传入。**Ω 窗口与 Δ 窗口互相独立。**
- `vqaa/dmrg/DenseRef.jl` —— 自带的最小稠密参考求解器（N=7，128 维，同一套 `Pulse` 参数），用来给 flattop 路径生成基准（Phase 2 的 V1b）。
- `vqaa/dmrg/Feasibility.jl` —— 自包含的实验脚本：建 MPO、TDVP 步进、观测量、N 阶梯驱动、计时/内存记录。文件是**一次性的**，结论出来就可以删或重写进生产代码。整个目录必须能独立删除而不影响原项目。

从 `Getphase.jl` **复制**（不要 `include`——那是顶层脚本，会执行 `precompute_single_body_bases()` 建 14 张 128×128 矩阵、定义全局 `Num_atoms`、还会 `mkpath` 数据目录）：`Ωt`(L97)、`Δt`(L81)、`Create_graph`(L31)、以及 `X = c6/(R^6*Ω0)` / `Y = Δf/Ω0` 的约定。

**脉冲形状（已确认）**：生产用 **flattop** —— 物理上不存在瞬时开关，原来的方波只是为了省事。**但方波要保留成一个模式**，因为它是唯一能和现有稠密数据对齐的基准（见 Phase 2 的验证顺序）。

`Pulse.jl` 里形状与窗口都做成参数，**Ω 窗口与 Δ 窗口互相独立**（这是用户明确要求的）：

| 量 | 现状（方波） | 生产（flattop） |
|---|---|---|
| Ω 窗口 | `[0.3, tf2] = [0.3, 2.25]`，硬边 | 同一窗口，两端各 0.15 的 blackman 斜坡 → 平顶 `[0.45, 2.10]` |
| Ω 上升/下降 | 0 | `t_rise = t_fall = 0.15`（参数） |
| Δ | `t<0.75` 恒 `−6·2π`；`[0.75,2.25]` 三次扫到 `Δf`；`[2.25,3]` 恒 `Δf` | **不变** |

注意默认窗口**不是** GRAPE 那条路的 `flattop(t, T=τ, t_rise=0.15)`（那个是整个 [0,3]、0.15~2.85 平顶）：两者差很多，不能混用，窗口必须是显式参数。

`flattop` 的确切定义（默认 `func=:blackman`）已从 `QuantumPropagators/src/shapes.jl` 抄录备查：

```julia
blackman(t, t₀, T; a=0.16) = 0.5*(1 - a - cos(2π*(t-t₀)/(T-t₀)) + a*cos(4π*(t-t₀)/(T-t₀)))
flattop_blackman(t, t₀, T, t_rise, t_fall): t∉[t₀,T] → 0；t<t₀+t_rise → blackman(t, t₀, t₀+2t_rise)；
                                            t>T-t_fall → blackman(t, T-2t_fall, T)；否则 1
```

## Phase 2 — N=7 复现验证（1 天，**这是闸门**）

脉冲一换成 flattop，现有稠密数据就不再是末值基准了（它算的是方波）。所以验证**分两步**，顺序不能反：

- **V1a — 先验机制（用方波模式）**：把 `Pulse` 设成 `RectΩ`，用**现有未改动的** `Solve_equation(R, Δf)` 重算几个点的稠密参考，比对末态 `P_43`/`P_86`，目标 `< 1e-4`。这一步把 MPO 构造、站点排序、TDVP、观测量整条链一次性验掉，而且基准是**你自己的代码**，最可信。注意 `total_csv`(L338) 存的是 `abs`（振幅）不是概率，要比就得自己平方。
- **V1b — 再验 flattop**：把 `Pulse` 切成 flattop，与 `vqaa/dmrg/DenseRef.jl`（自带的 N=7 稠密参考，同一套 `Pulse` 参数）比对。`DenseRef.jl` 的可靠性由 V1a 背书 —— 它在方波模式下必须复现 `Getphase.jl` 的输出。
  > 备选：你也可以直接把自己 `Getphase.jl` 的 `Ωt` 改成 flattop（一行），用你的管线生成基准；但那要动你的文件，且会作废 `D:\Desktop\DATA` 下已有的方波结果，所以默认不这么做。

- **V0（不演化，最便宜）**：在解析已知的乘积态上比较 MPO 与稠密 `Hamiltonian_fast` 的作用 —— `|g…g⟩`、`|grgrgrg⟩` 检查所有 `n_i`、`n_i n_j` 项**和站点排序**；`(|g…g⟩+|grgrgrg⟩)/√2` 检查 `σx` 耦合。在 3 个时刻 × 3 个 (R,Δf) 点上做，相对误差 `< 1e-12`。用 `expect` 而不是 `Array(::MPO)`（后者的系数序约定是坑）。
- **V3/V4**：χ 与 dt 的收敛曲线（χ = 16…256；dt = 0.02…0.001）—— **V4 直接产出生产用的 dt**。**在 flattop 模式下做**（生产就按它跑）。
- **V5 解析不变量**（免费的正确性检验，强烈建议）：`Ω=0` 时 H 对角，两种脉冲下都成立 —— (a) `t=0.3` 时态严格等于 `|g…g⟩`（flattop 在窗口左端点取 0，方波在 0.3 之前取 0），**可以跳过前 0.3 的演化**；(b) `t ∈ [tf2, τ]` 上 `Ω=0`、`Δ=Δf` 恒定 → **所有对角观测量严格冻结**，`P(2.25)` 必须等于 `P(3.0)`（机器精度）；flattop 的下降段正好在 `tf2=2.25` 处收到 0（blackman 端点值恰为 0），所以窗口默认取 `[0.3, 2.25]` 时这条严格成立。这同时省掉 35% 的演化时间。
- **V2（可选但推荐）**：`杂项代码/Bloqade.jl` 用 Bloqade 的态矢量跑过同一套 7 原子几何，可作第三方交叉验证。注意它**反转了比特序**（L20-22）来对齐 Bloqade 的约定 —— 那正是最容易搞错的地方。

## Phase 3 — K1/K2/K3 三个可行性实验（核心产出）

**K1（~5 分钟）**：对 N = 7/14/20/30 建全对耦合 `Hint`，打印 `maxlinkdim` 和耦合矩阵上三角的奇异值谱。判据：D ≲ 40 → 直接走 `OpSum` 路线；D ≳ 80 → 改用**通道分解** `V = U S Uᵀ`，把 `Σ_{i<j} V_ij n_i n_j = ½Σ_k (Σ_i a^k_i n_i)(Σ_j b^k_j n_j)` 建成 K 个单体和 → 键维 `≈2K+O(1)`，**且与站点排序无关**。K1 只花几分钟，却能把整个成本模型改变 2–6 倍。

**K2（~1 小时，决定性实验）**：在 N = 20 和 30 各取一个相图中心点，用 V4 定下的 dt，跑 `maxdim = 32/64/128/256`，记录 `maxlinkdim(psi)`、截断误差、`P_neelA`、`nbar`。**判据：若到 χ=256 仍在增长，或 `P_neelA` 到 χ=128 仍未稳定到 `1e-3` 以内，则该图在 N=30 不可行** —— 此时要么换图/换排序，要么把目标 N 降到 16–20。这个实验真正决定项目走向，必须在全扫描**之前**跑。

**K3（~2 小时）**：即 V4，但要在 N 较大时也测一次（相互作用强度随 N 变）。

几何对照：对同一个 N，各跑一个「准 1D 链」图和一个 2D 团块图，量化**纠缠惩罚**。这是回答"图能简化到什么程度"的直接依据 —— 也正是你 learn-and-reduce 要做的事：**把图简化到 MPS 友好的拓扑**，K2 的这个对照给出简化到什么程度才够。每行结果记录 `geom` / `ordering`，两套永不混淆。

## Phase 4 — 结论（半天）

产出一张表 + 一页结论：`χ(N)`、`D_int(N)`、墙钟、峰值内存、以及 **N 上限估计**。验收标准（"可行"的定义）：目标 N 下 380 点网格能在 **< ~1 天 / 6 线程** 内跑完，收敛 χ ≤ ~150，单点峰值内存 ≤ ~4 GB。

**注意内存比 CPU 先撞墙**：`ProjMPO` 环境占 `2N·χ²·D·16 B` —— (χ=128, D=30) 约 0.5 GB/worker（6 worker 共 3 GB，可以）；(χ=256, D=30) 约 1.9 GB/worker（12 GB，会先开始换页）。驱动脚本里要有 RSS 守卫。

## 明确不在本轮范围

- 输出格式 / 模型重设计（现有 `total_csv()` 写 `prob_1..prob_2^N`；仓库里没有任何脚本读 `total2.csv`，`D:\Desktop\DATA\result\` 目前也不存在，所以暂时不用管）
- 380 点生产扫描、线程化调度
- GRAPE 上大 N（那是另一个量级的问题：MPS 上的伴随/梯度，两个库都没有现成的 GRAPE）
- 现有 `Getphase.jl` / `GRAPEoptmizition.jl` 的任何改动

## 已知风险 / 必须在实现时确认

1. **`tdvp` 签名与实时间符号约定未确认**（当时 ITensor 文档站点取不到，只有二手信息）。Phase 0 用 Rabi 测试定死。搞反会得到方向相反的相图。
2. **ITensorMPS 0.4.0 删掉了 `TimeDependentSum` 和 `to_vec`** → 不能照抄旧教程。本方案用「每步重建 `H(t) = Hint + ω·HΩ + δ·HΔ`」并在循环里自己驱动 `tdvp`，因此也不依赖 `Observers.jl`。**不要**每步用 `MPO(OpSum(t), sites)` 重建（`svdMPO` 对 ~435 项要 10–100 ms，比标量乘加贵三个量级）。
3. `nsite = 2` **必须显式传**：初态是 χ=1 的乘积态，1-site TDVP 无法离开固定 χ 流形，会永远冻在 χ=1。
4. **不要开 `conserve_qns`**：`σx` 会翻转态，没有守恒的 `Sz`/宇称扇区，开了会静默截断动力学。
5. ITensors 与 QuantumControl 栈有导出名冲突（`apply`、`inner`、`product`…）→ MPS 代码单独放文件，**绝不** `using QuantumControl`。
6. **`C = R` 时密度随 N 变**（已从源码核实 `Spring` 用 `K = C·sqrt(4/N)`）：`V_nn ∝ N³`，N=7→30 放大 ~79 倍。所以现有 `X = c6/(R⁶Ω0)` 轴**不是跨 N 可比的物理量**（实际强度是 `X·(N/4)³`）。跨 N 比较时要么用密度锁定 `C = R·sqrt(N/7)`（使 `K` 与 N 无关），要么每行记录实测 `d_min` 并改用 `X_min = c6/(d_min⁶Ω0)` 当横轴。**这个决定影响你相图横轴的物理含义，建议早定。**

## 待用户提供

- 新图（边表 / 邻接矩阵），以及 learn-and-reduce 简化后的版本 —— 直接喂给 `Geometry.build` 即可，不需要改别的代码。

## 关键文件

- `vqaa/Getphase.jl` —— 参考实现（`Ωt` L97、`Δt` L81、`Create_graph` L31、`Solve_equation` L182、`total_csv` L327、`getphase` L348、比特约定 `Create_x` L232）
- `vqaa/dmrg/Geometry.jl`（新）—— 可替换几何层，最高风险
- `vqaa/dmrg/Pulse.jl`（新）—— 脉冲（flattop 生产 / 方波验证，窗口独立可配）
- `vqaa/dmrg/DenseRef.jl`（新）—— N=7 稠密参考，给 flattop 路径做基准
- `vqaa/dmrg/Feasibility.jl`（新）—— 三个实验，一次性的
