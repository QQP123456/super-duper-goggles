# 改动说明：target-free GRAPE（任务哈密顿量替代目标态）

> 日期：2026-10-19
> 适用目录：`D:\Desktop\code\张量优化\MPS`
> **给另一个会话：先读本文件，再读 `Getphase_MPS_run.jl` 顶部配置区和
> `TaskHamiltonian.jl`。**

---

## 1. 一句话

`MODE="grape"` 不再要求填写 `TARGET_STATES`（目标态），而是填写
**任务哈密顿量** `TASK`；GRAPE 的目标函数是

```
J_T = <psi(T)| H_task |psi(T)> = Σ_s |psi_s(T)|² E_s
```

不需要预先知道解。`MODE="opt"` 仍然用 MPS/TDVP 演化 `grape` 导出的脉冲。

---

## 2. 文件级改动

### 新增：`MPS/TaskHamiltonian.jl`

提供任务哈密顿量的计算基对角元：

| 函数 | 作用 |
|---|---|
| `task_cost_diag(l, task; lambda=2.0, custom_diag=Float64[])` | 返回长度 2^N 的 `E_s` |
| `task_solution_indices(diag; atol=1e-10)` | 任务基态索引（仅画图/验证） |
| `task_bitstring(k, N)` | 1 起索引 -> 0/1 位串，最左字符 = 原子 1 |
| `task_label(task)` | 打印用标签 |

支持的 `task`：

- `"maxcut"`：`E_s = -Σ_{(u,v)∈E} [s_u ≠ s_v]`
- `"mwis"`：`E_s = -Σ_i s_i + λ Σ_{(u,v)∈E} s_u s_v`，`λ > 1`
- `"custom"`：直接用 `TASK_DIAG`，长度必须是 `2^N`

依赖 `Geometry.jl` 的 `SiteLayout`；本文件必须在 `Geometry.jl` 之后 include。

### 重写：`MPS/grape_full_export.jl`

现在是 **`module GrapeFullExport`**，避免与 `Getphase_MPS.jl` 的常量冲突。

主要变化：

1. **target-free**：`Trajectory` 不再有 `target_state`，只挂 `cost_diag`；
   `J_T = J_T_energy`（Zygote 自动求 χ）。
2. **失谐符号**：`HΔ = +Σn`，与 MPS `build_Ht_opt` 的 `-iΔ·n` 一致，
   **不需要 flip Δ**。
3. **几何对齐**：`grape_layout(name, R) = layout_for_R(load_graph(name), R)`，
   和 `Getphase_MPS.jl` 的 `geometry_for(R)`（`:scaled`）完全一致。
   旧的 `Create_graph` Spring 函数保留作对照，但 **当前不使用**。
4. **控制约束**：改用 callback 夹紧（`make_clamp_callback`），
   不再用有已知 bug 的 `pulse_options`。
5. **输出**：
   - `D:\Desktop\DATA\MPSresult\grape_pulse_full.csv`
     （`t, omega_re, omega_im, delta`）
   - `D:\Desktop\DATA\MPSresult\grape_task.txt`
     （task / lambda / N / opt_step / min_task_cost / expected_task_cost /
     best_bitstring / best_probability）
6. **参数化**：`grape_full_export(; opt_step, task, task_lambda, task_diag,
   graph, R)`；`N = l.N` 从布局取，不再写死 7。
   `single_body_bases(n)` 也改成显式传入 n。
7. **收敛检查**：`res.J_T <= minimum(cost_diag) + 1e-6` 时停。
8. **自检**：用完整的 Ω_re + Ω_im 传播，打印期望任务代价和最大态。

旧行为（供对照，**已不是当前默认**）：oracle `J_T_sm` + `target_state`、
`pulse_options`、`Create_graph` Spring 几何、输出 `GRAPE_opt_MPS`。

### 修改：`MPS/Getphase_MPS_run.jl`

顶部配置区：

```julia
# 旧
const TARGET_STATES = ["grgrgrg", "rgrgrgr"]
const GRAPE_ITERS   = 20

# 新
const TASK        = "maxcut"   # maxcut | mwis | custom
const TASK_LAMBDA = 2.0        # 仅 mwis
const TASK_DIAG   = Float64[]  # 仅 custom；长度必须是 2^N
const GRAPE_ITERS = 20
```

`MODE="grape"` 以前**没有真正接到** `grape_full_export`（会落到扫描分支）。
现在加了独立分支：

```julia
elseif mode_str == "grape"
    iters = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : GRAPE_ITERS
    include(joinpath(@__DIR__, "grape_full_export.jl"))
    GrapeFullExport.grape_full_export(
        opt_step = iters, task = TASK,
        task_lambda = TASK_LAMBDA, task_diag = TASK_DIAG,
        graph = GRAPH, R = OPT_R)
```

`GRAPE_ITERS` 现在真的生效；`grape [迭代数]` 可以覆盖。
帮助文本也更新了。

### 修改：`MPS/Getphase_MPS.jl`

- 在 `Geometry.jl` 之后增加 `include("TaskHamiltonian.jl")`。
- `Solve_equation_opt_mps` 的注释更新：`pulse_δ = p.Δ(t)` 直接匹配
  `grape_full` 的 `+ΔΣn` 约定，不需要 flip。

### 修改：`MPS/Getphase_MPS_plot_opt.jl`

- 不再硬编码 `TARGET_STATES = (43, 86)`；改成按 `TASK` 计算
  `HIGHLIGHT_STATES = task_solution_indices(task_cost_diag(...))`。
- 脉冲面板优先读 `OPT_PULSE_FULL`（`DATA/MPSresult/grape_pulse_full.csv`），
  没有时才退回旧 `Pause_opt.csv`。
- 标题改为 “red = task ground states”。

### 修改：文档

- `MPS/ARCHITECTURE.md`：`TARGET_STATES` 表项改成 `TASK`/`TASK_LAMBDA`/
  `TASK_DIAG`；“换 GRAPE 目标态”改成“换 GRAPE 任务哈密顿量”。
- `张量优化/README.md`：配置区、`grape` 模式说明、target-free 结果说明。

---

## 3. 当前数据流（与旧结构的区别）

### 旧结构

```
LearnAndReduce 风格边表
  -> Create_graph: Spring(C=R) 生成坐标
  -> GRAPE (target_state = [43,86], J_T_sm)
  -> MPS opt
```

### 当前结构

```
LearnAndReduce 风格边表 (graphs/<name>.csv, 0 起)
  + 坐标文件 (graphs/<name>_coords.csv, id;x;y, 0 起)
  -> load_graph + layout_for_R(..., R)   # 缩放使平均边长 = R；不调用 Spring
  -> GRAPE (TASK=maxcut/mwis/custom, J_T=<H_task>)   # target-free
  -> DATA/MPSresult/grape_pulse_full.csv
  -> MPS opt/TDVP
  -> DATA/MPSresult/7atoms/data/opt_result.png
```

**关键区别**：

1. 输入多了一个 `_coords.csv`；当前 `:scaled` 路径直接用文件坐标，
   **不再用 Spring 生成坐标**。
2. `grape` 和 `opt` 现在使用同一套几何（`layout_for_R`），
   不再出现“脉冲在一套几何下优化、在另一套下演化”。
3. GRAPE 目标从目标态 overlap 改成任务哈密顿量期望。

---

## 4. 验证方法

```bash
cd "D:/Desktop/code/张量优化/MPS"

# 1. target-free GRAPE（20 次）
julia --project=@v1.12 Getphase_MPS_run.jl grape 20

# 2. MPS 演化
julia --project=@v1.12 Getphase_MPS_run.jl opt 2e-3 6.0

# 3. 画图
julia --project=@v1.12 Getphase_MPS_plot_opt.jl 2e-3 6.0
```

7 原子、`TASK="maxcut"` 的预期输出：

```
TASK = MaxCut   graph = 7atoms   N = 7   min task cost = -7.0
expected_task_cost = -6.996199（最小 -7.0）
best_bitstring = 1010101 (rgrgrgr)
best_probability = 0.951129
```

`opt` 后：

```
P(grgrgrg) = 0.047255
P(rgrgrgr) = 0.951045
两者之和   = 0.998300
```

图：`D:\Desktop\DATA\MPSresult\7atoms\data\opt_result.png`
（也复制到 `D:\Desktop\code\ARIS-lab\grape-target-free\exp\7atoms_targetfree\mps_code_scaled_geometry\`）

---

## 5. 已知限制 / 坑

1. **`GEOM_MODE`**：当前默认 `:scaled`。`grape_layout` 固定用
   `layout_for_R`；如果以后把 `GEOM_MODE` 切回 `:legacy`，
   `grape` 会和 `opt` 的 `layout_legacy` 不一致。切 legacy 时要同步改
   `grape_layout` 为 `layout_legacy(R)`。
2. **稠密 GRAPE**：`grape_full_export.jl` 仍构建 2^N 的稠密矩阵，
   N=7 没问题；N ≳ 10 需要 MPS/CRAB 或低维参数化。
3. **`TASK_DIAG`**：`custom` 时必须长度 `2^N`，否则报错。
4. **位串约定**：`task_bitstring` 用 0/1；`Geometry.bitstring_to_index`
   用 g/r。两者不要混用。旧 `TARGET_STATES` 是 g/r 位串。
5. **输出路径共享**：`DATA/MPSresult/grape_pulse_full.csv` 是全局路径；
   换图会覆盖。`grape_task.txt` 会记录当前 task/N。
6. **`grape` 模式 include 模块**：在同一 Julia 会话反复运行
   `MODE="grape"` 会重复 `include` 模块（可能有重定义警告），
   一般不影响；最稳妥是每次新开 Julia 进程。
7. **旧 `Create_graph`**：还在 `grape_full_export.jl` 里，但当前
   `grape_layout` 不调用它，别误以为 Spring 还在用。
8. **旧 `GRAPEoptmizition.jl`**：用 `HΔ = -Σn`，和当前 `grape_full` 的
   `+Σn` 相反。两套脉冲不要混用；旧脚本只作历史对照。

---

## 6. 回滚方式

- 恢复 oracle 目标态：把 `Getphase_MPS_run.jl` 的 `TASK` 分支换回
  `TARGET_STATES`，并把 `grape_full_export.jl` 的 `J_T_energy` 换成
  `J_T_sm` + `target_state`。旧版 `grape_full_export.jl` 可在 git/
  备份里找回（如果有）；否则按 `GRAPEoptmizition.jl` 的 oracle 写法恢复。
- 恢复 Spring 几何：把 `grape_layout` 改回 `Create_graph` + `SiteLayout`；
  但注意 `opt` 仍用 `geometry_for(R)`，需要同时决定是否切 `:legacy`。
