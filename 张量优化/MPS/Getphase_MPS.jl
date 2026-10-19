# =============================================================================
#  Getphase_MPS.jl
#  ---------------------------------------------------------------------------
#  把 Getphase.jl 的里德堡相图扫描改用 MPS + TDVP 做含时演化。
#
#  物理完全不变：
#      初态 |ggggggg>，Δ 从 -12π 斜坡到 Δf，Ω 在 0.3 <= t <= tf2 期间打开，
#      演化到 τ = 3 µs，在每个 (R, Δf) 点上记录 301 个时刻。
#
#  唯一改变的是"怎么积分"：Getphase.jl 把哈密顿量铺成 2^7 = 128 维稠密矩阵
#  用 Tsit5 精确积分；这里把态表示成 MPS，用 TDVP 推进。N=7 时 maxdim = 128
#  的 MPS 是精确表示（截断误差 ~1e-16），所以两条路应当在 TDVP 时间离散化
#  误差范围内一致——这正是 Getphase_MPS_verify.jl 要对账的东西。
#
#  依赖：ITensors, ITensorMPS, CSV, DataFrames, NetworkLayout, Graphs
#  运行环境：全局环境 @v1.12（已装 ITensors 0.9.32 / ITensorMPS 0.4.2）
#
#  !! 输出目录是 D:\Desktop\DATA\GRAPE_opt_MPS\...，**不是** GRAPE_opt\...
#     —— 后者放着 375 个精确解 CSV，是对账基准，绝不能覆盖。
# =============================================================================

using ITensors, ITensorMPS
using CSV, DataFrames, LinearAlgebra, Printf, Interpolations
using NetworkLayout, Graphs

# 几何的唯一入口。siteinds / 距离表 / 坐标都从这里来。
include(joinpath(@__DIR__, "Geometry.jl"))
include(joinpath(@__DIR__, "TaskHamiltonian.jl"))

# ITensors 内部张量收缩与 BLAS 会自己开线程；外层还要用 Threads.@threads
# 跑 380 个点，不限制就会过度订阅。
BLAS.set_num_threads(1)

# 把 7 个格点的 MPS/MPO 整体缩并成 14 阶张量时会反复触发 order 警告，
# 每次警告都带 backtrace，在 301 个保存点 × 380 个点的规模上是实打实的浪费。
ITensors.disable_warn_order()

# =============================================================================
#  A. 常量与几何 —— 逐字复制自 Getphase.jl
#     （不 include("Getphase.jl")：那会连带加载 Plots/DifferentialEquations、
#      建 14 个 128×128 稠密矩阵、mkpath，还会定义我们要改写的同名函数。
#      这里复制是为了让本文件自洽、零副作用。**改动需与 Getphase.jl 同步**，
#      而验证脚本会兜住任何漂移。）
# =============================================================================

const τ  = 3
const tf1 = 0.25 * τ
const tf2 = 0.75 * τ
const tf3 = τ
const Ω0 = 27pi / 7
const c6 = 5517711.009961534
const TimePoint = 0.01

const data_path = "D:\\Desktop\\DATA\\result"
const grape_opt_data_path = "D:\\Desktop\\DATA\\GRAPE_opt\\7atoms,R=6,Δ=[-6.0, 6.0]"
# ★ MPS 版输出到新目录，绝不覆盖精确解


"""输出根目录。每个图一个文件夹，里面 `data/` 放数据、`plots/` 放图。"""
const RESULT_ROOT = "D:\\Desktop\\DATA\\MPSresult"

function _ensure(p::String, what::String)
    isdir(p) || mkpath(p)
    return p
end

"某个图的数据目录（不存在就建）。"
data_dir(label::String = GRAPH)  = _ensure(joinpath(RESULT_ROOT, label, "data"),  "data")

"某个图的图片目录（不存在就建）。"
plots_dir(label::String = GRAPH) = _ensure(joinpath(RESULT_ROOT, label, "plots"), "plots")

# 2e-3 是 full 模式的默认 dt，也是现有那批数据所属的 dt
const DEFAULT_DT = 2e-3

isdir(data_path) || mkpath(data_path)

# ---- 以下三个函数与 Getphase.jl 逐字相同 ----

# 几何（Create_graph / points）已移入 Geometry.jl 的 layout_legacy。

function Δt(t, Δf)
    Δi = 2pi * -6
    a = (Δf + Δi) / (6tf1^3)
    b = (-7Δi - Δf) / (6tf1)
    c = Δi
    if t < tf1
        return Δi
    elseif tf1 <= t < tf2
        return a * (t - tf1)^3 + b * (t - tf1) + c
    elseif tf2 <= t <= tf3
        return Δf
    else
        return 0
    end
end

function Ωt(t)
    if 0.3 <= t <= tf2
        return Ω0
    else
        return 0.0
    end
end

# 态标签：索引 i(0 起) -> 长度 N 的二进制串，最左字符 = 原子 1，'0'->g '1'->r
# （与 Getphase.jl 的 Create_x 逐字相同）
function Create_x(n)
    string1 = String[]
    for i in 0:2^n-1
        add = lpad(string(i, base = 2), n, '0')
        push!(string1, replace(add, '0' => 'g', '1' => 'r'))
    end
    return string1
end

# 距离表由 Geometry.pair_distances(l) 提供。

# =============================================================================
#  A2. 几何切换（两步走）
#
#  :legacy —— 结构拆分阶段。用 layout_legacy(R)，逐字复现改动前的行为，
#             数值必须与旧版**逐位相同**（smoke 对账卡这一条）。
#  :scaled —— 切到"R 就是物理边长"。基准形状取 graphs/7atoms，
#             缩放使 d_mean = R 严格成立，于是 X = c6/(R⁶Ω0) 等于真实
#             近邻阻塞强度（旧的 Spring(C=R) 会饱和，最多脱钩 16.6 倍）。
# =============================================================================
const GEOM_MODE = :scaled
"""
当前使用的图（`graphs/` 下的名字）。**全库唯一一处定义**——
`data_dir()` / `plots_dir()` 的默认值都取自它。换图只改这一行。
"""
const GRAPH = "7atoms"

const _BASE_CACHE = Dict{String,SiteLayout}()
"基准形状（只在 :scaled 模式下用到）。按图名缓存，换图不会读到旧缓存。"
function base_layout(name::AbstractString = GRAPH)
    return get!(_BASE_CACHE, String(name)) do
        load_graph(String(name))
    end
end

"""
    geometry_for(R; graph = GRAPH) -> SiteLayout

**全库唯一一处**把扫描变量 R 映射成几何的地方。

`MODE="grape"`（优化脉冲）和 `MODE="opt"`（回放脉冲）都从这里取布局，
所以两者在结构上不可能各用一套坐标。此前 `grape_full_export.jl` 自带一个
`grape_layout(name, R)` 又拼了一遍 `layout_for_R`，等于第二个入口。
"""
function geometry_for(R::Real; graph::AbstractString = GRAPH)
    return GEOM_MODE === :legacy ? layout_legacy(R) :
                                   layout_for_R(base_layout(graph), R)
end

# =============================================================================
#  B. 格点 / MPO / MPS -> 向量
# =============================================================================

# 基矢约定（决定对账成败）：
#   Qubit 格点的态 1 = |0> = "Up" = 我们的 |g>，态 2 = |1> = "Dn" = 我们的 |r>
#   于是  n = |r><r| = "ProjDn"，σx/2 = "Sx"
#   这样 MPS 稠密展开的 index 1 恰好是全 g，与 Create_x 的大端约定一致，
#   **不需要任何比特翻转**。
siteinds_mps(n::Int) = siteinds("Qubit", n)

# 固定的 -i·H_int = -i·Σ_{i<j} (c6/d^6) n_i n_j
function build_Hint(d, s)
    os = OpSum()
    for i in 1:length(s)
        for j in i+1:length(s)
            os += (-1im * c6 / d[(i, j)]^6), "ProjDn", i, "ProjDn", j
        end
    end
    return MPO(os, s)          # ★ 顺序是 MPO(OpSum, sites)
end

# 每步重造的 -i·[Σ_i (Ω(t)·Sx_i - Δ(t)·n_i)]（键维 1，构造廉价）
# 注意：这里走 OpSum 而不是 MPO(ElT, sites, fops) —— 后者在 ITensorMPS 0.4.2 里
# 对 Qubit 格点会去调 has_fermion_string(::ITensor, ::Index) 而报 MethodError。
function build_H1t(s, ω, δ)
    os = OpSum()
    for i in 1:length(s)
        os += (-1im * ω), "Sx", i
        os += (1im * δ),  "ProjDn", i      # -i·(-δ·n) = +i·δ·n
    end
    return MPO(os, s)
end

"""
    build_Ht_opt(d, s, Ω_re, Ω_im, Δ) -> MPO

**GRAPE 约定**下的 −i·H(t)，供复数优化脉冲用：

    H = H_int + Ω_re·Σ(σx/2) + Ω_im·Σ(−σy/2) + Δ·Σn

与 `build_Ht_full`（解析方波那条路）有两处**必须分清**的差别：

1. 多了 `Ω_im·Σ(−σy/2)` 这一项。GRAPE 的优化里有 **两个独立的拉比控制**
   （Ω_re 和 Ω_im），只应用实部会把保真度砍掉一半——实测 0.962 → 0.494。
2. 失谐是 **+Δ·Σn**，而解析路径用的是 −δ·Σn。两边符号相反。

2026-10-14 才发现这两处：原来的 `Pause_opt.csv` 只存了 `real.(Ω_opt)`，
且 Getphase 按自己的符号约定应用，导致同一条脉冲在 GRAPE 那边是 96%、
在这边只有 20%。用本函数 + 含虚部的新脉冲文件后，稠密演化给出 0.9529，
GRAPE 自己的 Cheby 传播是 0.9621，差 1%（脉冲插值与传播子差异）。
"""
function build_Ht_opt(d, s, Ω_re, Ω_im, Δ)
    os = OpSum()
    for i in 1:length(s)
        os += (-1im * Ω_re), "Sx", i        # −i·Ω_re·σx/2
        os += (1im * Ω_im),  "Sy", i        # −i·Ω_im·(−σy/2) = +i·Ω_im·σy/2
        os += (-1im * Δ),    "ProjDn", i    # −i·Δ·n（注意与解析路径反号）
    end
    for i in 1:length(s)
        for j in i+1:length(s)
            os += (-1im * c6 / d[(i, j)]^6), "ProjDn", i, "ProjDn", j
        end
    end
    return MPO(os, s)
end

# 备选：整体重造 -i·H(t)（慢但绝不踩接口坑），split_terms=false 时用
function build_Ht_full(d, s, ω, δ)
    os = OpSum()
    for i in 1:length(s)
        os += (-1im * ω), "Sx", i
        os += (1im * δ),  "ProjDn", i
    end
    for i in 1:length(s)
        for j in i+1:length(s)
            os += (-1im * c6 / d[(i, j)]^6), "ProjDn", i, "ProjDn", j
        end
    end
    return MPO(os, s)
end

# MPS -> 长度 2^N 的复向量，索引约定与 Create_x 一致（原子 1 是最高位）。
# Julia 数组列优先、第一个轴变化最快；取轴序 reverse(s) = (s[N],…,s[1])
# 后 s[N] 最快、s[1] 最慢，即原子 1 最高位。
function mps_to_vector(ψ::MPS, s)
    T = ITensors.contract(ψ)          # 限定模块：Graphs 也导出 contract，会歧义
    A = ITensors.array(T, reverse(s)...)
    return vec(ComplexF64.(A))
end

# 单个键的 von Neumann 纠缠熵（官方现在的写法：手写 SVD 公式）
function entropy_at_bond(ψ::MPS, b::Int)
    ψb = orthogonalize(ψ, b)
    _, Sv, _ = svd(ψb[b], (linkinds(ψb, b - 1)..., siteinds(ψb, b)...))
    SvN = 0.0
    for n in 1:dim(Sv, 1)
        p = Sv[n, n]^2
        if p > 1e-14
            SvN -= p * log(p)
        end
    end
    return SvN
end

# 观测量：[n_1..n_N, S_1..S_{N-1}, N_total]
function observables(ψ::MPS, s)
    n = real.(expect(ψ, "ProjDn"))
    S = [entropy_at_bond(ψ, b) for b in 1:length(s)-1]
    return vcat(n, S, sum(n))
end

# =============================================================================
#  C. 含时演化 + 两条输出通道
# =============================================================================

const print_lock = ReentrantLock()

"""
    EvolutionResult

一次含时演化的**结果值**。刻意不含任何路径或文件名——落盘是另一件事。
"""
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

"""
    evolve_mps(l::SiteLayout, Δf; kwargs...) -> EvolutionResult
    evolve_mps(R::Real, Δf; kwargs...) -> EvolutionResult

**只做演化**：不写盘、不建目录、不打印（除非 `quiet=false`）。
返回的 `vecs` / `obs` 可以直接拿来断言、拟合或画图——
验证脚本因此不必再 `mktempdir` 写盘再读回来。

- `dt_fine`：细步长（输出网格 `TimePoint = 0.01` 内部再细分），默认 `DEFAULT_DT`
- `split_terms`：**纯实现选择**，两条分支数值逐位相同（实测），不要当物理参数用
- `save_full`：是否收集完整态向量。大 N 时关掉，只留观测量
- `pulse_ω` / `pulse_δ`：脉冲函数 `t -> 值`，默认是解析方波
"""
function evolve_mps(l::SiteLayout, Δf;
                    dt_fine::Float64 = DEFAULT_DT,
                    maxdim::Int = 2^l.N,
                    # cutoff 默认 0.0 = 不截断。这不是随意取的：
                    # 实测（R=10.13, f=-0.789, dt=1e-3, t=0.6）
                    #   cutoff=0.0   -> max|Δψ| = 5.71e-9   (30 s)
                    #   cutoff=1e-14 -> max|Δψ| = 3.19e-6   (27 s)
                    # 差 560 倍且不多花时间——N=7 时 MPS 本来就能精确表示
                    # （maxdim=128 >> 实际需要的 8），任何截断都只是白丢精度。
                    # ★ 要放到大 N 必须自己给正的 cutoff 和一个 maxdim 上限，
                    #   否则键维会一路涨到 2^(N/2) 把内存吃光。
                    cutoff::Float64 = 0.0,
                    save_full::Bool = true,
                    split_terms::Bool = false,
                    t_end::Float64 = Float64(τ),
                    pulse_ω = t -> Ωt(t),
                    pulse_δ = t -> Δt(t, Δf),
                    # 给了它就走 GRAPE 约定（含 σy 项 + 失谐反号），见 build_Ht_opt。
                    # 为 nothing 时走解析方波那条路，行为与以前完全一致。
                    pulse_ω_im = nothing,
                    quiet::Bool = false)
    t0 = time()
    s = siteinds_mps(l.N)
    d = pair_distances(l)
    H_int_c = split_terms ? build_Hint(d, s) : nothing   # split 路径才需要预建

    ψ = MPS(s, "0")                       # 全 |g>，对应原代码 psi0[1] = 1
    nsaves = round(Int, t_end / TimePoint) + 1
    times = collect(range(0.0, t_end, step = TimePoint))
    dt_out = Float64(TimePoint)
    K = max(1, round(Int, dt_out / dt_fine))

    vecs = save_full ? Vector{Vector{ComplexF64}}() : nothing
    obs = Vector{Vector{Float64}}()
    save_full && push!(vecs, mps_to_vector(ψ, s))
    push!(obs, observables(ψ, s))

    t = 0.0
    for isave in 1:nsaves-1
        for k in 1:K
            tm = t + 0.5 * dt_fine            # 中点法取脉冲，二阶精度
            ω = pulse_ω(tm)
            δ = pulse_δ(tm)
            # 三条路径：
            #   GRAPE 复数脉冲 -> build_Ht_opt（含 σy 项，失谐反号）
            #   split          -> Vector{MPO}（走 ProjMPOSum）
            #   整体           -> 单个 MPO（走 ProjMPO，更快）
            Hstep = pulse_ω_im === nothing ?
                    (split_terms ? MPO[H_int_c, build_H1t(s, ω, δ)] :
                                   build_Ht_full(d, s, ω, δ)) :
                    build_Ht_opt(d, s, ω, pulse_ω_im(tm), δ)
            ψ = tdvp(Hstep, dt_fine, ψ;
                     time_step = dt_fine, maxdim = maxdim, cutoff = cutoff,
                     normalize = false, outputlevel = 0)
            t += dt_fine
        end
        t = isave * dt_out
        save_full && push!(vecs, mps_to_vector(ψ, s))
        push!(obs, observables(ψ, s))
    end

    if !quiet
        lock(print_lock) do
            println(@sprintf("[Thread %d] Done: R=%.6f Δf=%.4fΩ0  |‖ψ‖-1|=%.2e  maxdim=%d  (%.1fs)",
                             Threads.threadid(), l.R, Δf / Ω0, abs(norm(ψ) - 1),
                             maxlinkdim(ψ), time() - t0))
        end
    end
    return EvolutionResult(l.N, l.R, Float64(Δf), dt_fine, times, vecs, obs, ψ)
end

"""
    evolve_mps(R::Real, Δf; kwargs...) -> EvolutionResult

便捷重载：`R` → `geometry_for(R)` → `evolve_mps(::SiteLayout, …)`。
存在的唯一理由是让验证脚本用 `R` 就能调，不必自己拼布局——
**callers 与 tests 因此穿过同一个 seam**。
"""
evolve_mps(R::Real, Δf; kwargs...) = evolve_mps(geometry_for(R), Δf; kwargs...)

"""
    dt_tag(dt) -> String

把时间步长变成目录名/后缀的一部分：`2e-3 -> "dt=2e-3"`、`1e-2 -> "dt=1e-2"`。
"""
function dt_tag(dt::Real)
    s = replace(@sprintf("%.1e", float(dt)), r"\.0e" => "e")
    return "dt=" * replace(s, "e-0" => "e-", "e+0" => "e+")
end

"dt 的文件名后缀。默认 dt 时为空 —— 文件名叫起来干净，临时换 dt 也不会静默覆盖。"
dt_suffix(dt::Real) = dt == DEFAULT_DT ? "" : "_" * replace(dt_tag(dt), "dt=" => "dt")

"""
    result_stem(R, Δf; dt = DEFAULT_DT)

输出文件名主干。dt **不进路径**（全库只有一个默认值 2e-3），但非默认 dt
会加后缀 —— 否则"换个 dt 跑一遍"就会静默吃掉正式数据。
"""
result_stem(R, Δf; dt::Real = DEFAULT_DT) = "$(R)_$(Δf / Ω0)Ω0" * dt_suffix(dt)

"""
    save_evolution(res; outdir, tag) -> (full_path, obs_path)

把 `evolve_mps` 的结果落盘（目录不存在会建）。
`tag` 给了就用它当文件名主干，否则用 `result_stem(res.R, res.Δf)`。
"""
function save_evolution(res::EvolutionResult; outdir::String,
                        tag::Union{Nothing,String} = nothing)
    isdir(outdir) || mkpath(outdir)
    stem = tag === nothing ? result_stem(res.R, res.Δf; dt = res.dt) : tag
    pfull = res.vecs === nothing ? nothing :
            write_full_csv(joinpath(outdir, "$(stem).csv"), res.times, res.vecs, res.N)
    pobs = write_obs_csv(joinpath(outdir, "$(stem)_obs.csv"), res.times, res.obs, res.N)
    return (pfull, pobs)
end

"""
    Solve_equation_mps(R, Δf; outdir, tag, kwargs...) -> MPS

`evolve_mps` + `save_evolution` 的组合，给「算了就存」的调用方式用。

**`outdir` 默认是 `data_dir()`**，即 `DATA/MPSresult/<图>/data/`。
这两者本来是同一个概念——「这批数据是什么 dt 算的」——所以不再让它们
各自默认、靠调用方记得手工对齐。改成推导之后，它们**在结构上无法不一致**。

真要把结果写到别处，显式传 `outdir` 即可。
"""
function Solve_equation_mps(l::SiteLayout, Δf;
                            dt_fine::Float64 = DEFAULT_DT,
                            outdir::Union{Nothing,String} = nothing,
                            tag::Union{Nothing,String} = nothing,
                            kwargs...)
    res = evolve_mps(l, Δf; dt_fine = dt_fine, kwargs...)
    od = outdir === nothing ? data_dir() : outdir
    save_evolution(res; outdir = od, tag = tag)
    return res.ψ
end

# =============================================================================
#  C2. GRAPE 优化脉冲那条路（对应 Getphase.jl 的 Solve_equation_opt）
#
#  与相图扫描那条路是完全独立的：
#    · 扫描路用解析方波 Ωt/Δt，跑 380 个 (R, Δf) 点
#    · 这条路读 GRAPE 优化出来的 Pause_opt.csv，只在 R=6 跑单点
#  两者只共用同一个求解器，脉冲互不相干。
# =============================================================================

"""
    get_opt_pulse()

读 GRAPE 优化结果 `Pause_opt.csv`（列 `t, omega_opt, delta_opt`），
返回一对线性插值函数 `(; Ω, Δ)`。与 Getphase.jl:106 的同名函数等价，
区别是这里只读一次 CSV 并做插值——原版是在 ODE 的每一步里重新 read 一遍，
380 点扫描时会非常慢。
"""
function get_opt_pulse()
    readin = CSV.read(joinpath(grape_opt_data_path, "Pause_opt.csv"), DataFrame)
    return _interp_pulse(readin)
end

"""
    get_opt_pulse_full(path) -> (; Ω, Ω_im, Δ)

读**含虚部**的 GRAPE 脉冲文件（列名 `t, omega_re, omega_im, delta`）。
没有虚部列时 `Ω_im` 返回 `nothing`，调用方据此决定走不走 GRAPE 约定。
"""
function get_opt_pulse_full(path::String)
    readin = CSV.read(path, DataFrame)
    return _interp_pulse(readin)
end

"把脉冲 DataFrame 转成插值函数。兼容旧的两列格式（omega_opt / delta_opt）。"
function _interp_pulse(readin::DataFrame)
    t = Float64.(readin.t)
    nm = names(readin)
    ϵΩ_re = Float64.(readin[!, "omega_re" in nm ? "omega_re" : "omega_opt"])
    Ω = linear_interpolation(t, ϵΩ_re, extrapolation_bc = Line())
    Ω_im = "omega_im" in nm ?
           linear_interpolation(t, Float64.(readin.omega_im), extrapolation_bc = Line()) :
           nothing
    ϵΔ = Float64.(readin[!, "delta" in nm ? "delta" : "delta_opt"])
    Δ = linear_interpolation(t, ϵΔ, extrapolation_bc = Line())
    return (; Ω, Ω_im, Δ)
end

"""
    Solve_equation_opt_mps(R = 6.0; kwargs...)

用 GRAPE 优化脉冲做 MPS/TDVP 演化，对应 Getphase.jl 的 `Solve_equation_opt(R)`。

输出文件名固定为 `My_result_deltaabs_mps.csv`（全分布）与 `..._obs.csv`（观测量），
输出目录同扫描路线（`data_dir()`）；dt 不进路径，但换 dt 会在文件名加后缀，
不会互相覆盖。**不会**碰 `D:\\Desktop\\DATA\\GRAPE_opt\\` 下的任何东西。
"""
const OPT_PULSE_FULL = joinpath(RESULT_ROOT, "grape_pulse_full.csv")

"GRAPE 脉冲产物的 sidecar。与脉冲 CSV 一起构成自描述的产物。"
pulse_meta_path() = joinpath(RESULT_ROOT, "grape_task.txt")

"""
    read_pulse_meta(path = pulse_meta_path()) -> NamedTuple or nothing

读 `grape_task.txt`（`key = value` 每行一条）。**这是「这条脉冲是什么」的唯一事实来源**：
任务类型、图、R、N、Δ 的符号约定都记录在这里，而不是散落在各个脚本的常量里。

文件不存在时返回 `nothing`，调用方自己决定回退到哪个默认值。
"""
function read_pulse_meta(path::AbstractString = pulse_meta_path())
    isfile(path) || return nothing
    d = Dict{String,String}()
    for line in eachline(path)
        i = findfirst('=', line)
        i === nothing && continue
        d[strip(line[1:prevind(line, i)])] = strip(line[nextind(line, i):end])
    end
    g(k) = get(d, k, "")
    num(k, default) = haskey(d, k) && !isempty(d[k]) ?
                      something(tryparse(Float64, d[k]), default) : default
    int(k, default) = haskey(d, k) && !isempty(d[k]) ?
                      something(tryparse(Int, d[k]), default) : default
    return (; task        = g("task"),
              task_lambda = num("task_lambda", 2.0),
              graph       = g("graph"),
              R           = something(num("R", nothing), NaN),
              N           = int("N", -1),
              delta_convention = g("delta_convention"),
              opt_step    = int("opt_step", -1),
              best_index  = int("best_index", -1),
              best_bitstring = g("best_bitstring"),
              best_probability = num("best_probability", NaN),
              expected_task_cost = num("expected_task_cost", NaN),
              min_task_cost = num("min_task_cost", NaN))
end

"把 `NamedTuple`/关键字对写成 `grape_task.txt` 的同一种格式。"
function write_pulse_meta(path::AbstractString, pairs::Vararg{Pair})
    isdir(dirname(path)) || mkpath(dirname(path))
    open(path, "w") do io
        for (k, v) in pairs
            println(io, "$(k) = $(v)")
        end
    end
    return path
end

"""
    check_pulse_meta(meta, l) -> nothing

脉冲与将要回放它的几何是否一致。不一致时**告警**（不是静默算错）。
"""
function check_pulse_meta(meta, l::SiteLayout)
    meta === nothing && return nothing
    if !isempty(meta.graph) && meta.graph != l.label
        @warn "脉冲是在图 $(meta.graph) 上优化的，当前几何是 $(l.label)"
    end
    if isfinite(meta.R) && abs(meta.R - l.R) > 1e-9
        @warn "脉冲是在 R=$(meta.R) 上优化的，当前 R=$(l.R)"
    end
    return nothing
end

function Solve_equation_opt_mps(R::Float64 = 6.0;
                                pulse_file::Union{Nothing,String} = nothing,
                                meta_file::Union{Nothing,String} = nothing,
                                kwargs...)
    f = pulse_file === nothing ? OPT_PULSE_FULL : pulse_file
    l = geometry_for(R)
    meta = read_pulse_meta(meta_file === nothing ? pulse_meta_path() : meta_file)
    check_pulse_meta(meta, l)

    # 首选：含虚部的完整脉冲 -> 走 grape_full 约定（σy 项 + HΔ=+Σn；
    # 与 build_Ht_opt 的 -iΔ·n 一致，不需要再 flip Δ）
    if isfile(f)
        p = get_opt_pulse_full(f)
        if p.Ω_im !== nothing
            return Solve_equation_mps(l, 0.0;
                                      pulse_ω    = t -> p.Ω(t),
                                      pulse_δ    = t -> p.Δ(t),
                                      pulse_ω_im = t -> p.Ω_im(t),
                                      tag = "My_result_grape_full",
                                      kwargs...)
        end
    end

    # 退回旧的 Pause_opt.csv：只有实部，且沿用 Getphase 的符号约定。
    # ★ 这条路复现不了 GRAPE 的 96%（实测只有 20%），因为导出时丢了虚部。
    @warn "没有找到含虚部的脉冲文件 $(f)，退回旧的 Pause_opt.csv（只有实部）——这份脉冲复现不了 GRAPE 的结果"
    p = get_opt_pulse()
    return Solve_equation_mps(l, 0.0;
                              pulse_ω = t -> real(p.Ω(t)),
                              pulse_δ = t -> p.Δ(t),
                              tag = "My_result_deltaabs_mps",
                              kwargs...)
end

# ---- 通道 1：与精确解逐字节同格式 (timestamp, value1..value128) ----
function write_full_csv(path, times, vecs, n::Int)
    D = 2^n
    df = DataFrame()
    df[!, "timestamp"] = Float64.(times)
    for i in 1:D
        col = Vector{ComplexF64}(undef, length(vecs))
        for (k, v) in enumerate(vecs)
            col[k] = v[i]
        end
        df[!, "value$(i)"] = col
    end
    CSV.write(path, df)
    return path
end

# ---- 通道 2：可观测量 (timestamp, n_1..n_N, S_1..S_{N-1}, N_total) ----
function write_obs_csv(path, times, obs, n::Int)
    names = vcat(["n_$(i)" for i in 1:n],
                 ["S_$(b)" for b in 1:n-1],
                 ["N_total"])
    df = DataFrame("timestamp" => Float64.(times))
    for (c, nm) in enumerate(names)
        df[!, nm] = [row[c] for row in obs]
    end
    CSV.write(path, df)
    return path
end

# =============================================================================
#  D. 扫描 + 聚合
# =============================================================================

# (R, Δf) 网格 —— 与 Getphase.jl 的 getphase() 完全一致
function scan_tasks(Nstep::Int = 20)
    tasks = Tuple{Float64,Float64}[]
    for i in 2:Nstep
        R = (8 * (i - 1) / (Nstep - 1)) + 5.5
        for j in 1:Nstep
            Δf = ((20 * (j - 1)) / (Nstep - 1) - 5) * Ω0
            push!(tasks, (R, Δf))
        end
    end
    return tasks
end

function getphase_mps(; Nstep::Int = 20, dt_fine::Float64 = DEFAULT_DT,
                      save_full::Bool = true,
                      maxdim::Union{Nothing,Int} = nothing,
                      tasks::Union{Nothing,Vector{Tuple{Float64,Float64}}} = nothing,
                      skip_existing::Bool = true)
    ts = tasks === nothing ? scan_tasks(Nstep) : tasks
    outdir = data_dir()
    println("Total tasks: $(length(ts)), using $(Threads.nthreads()) threads")
    println("  输出目录: $(outdir)")
    t_start = time()
    Threads.@threads for k in eachindex(ts)
        R, Δf = ts[k]
        if skip_existing && isfile(joinpath(outdir, "$(result_stem(R, Δf)).csv"))
            continue
        end
        l = geometry_for(R)
        md = maxdim === nothing ? 2^l.N : maxdim
        Solve_equation_mps(l, Δf; dt_fine = dt_fine, save_full = save_full,
                           maxdim = md, outdir = outdir)
    end
    println("All done! 总耗时 $(round((time() - t_start) / 60, digits = 1)) 分钟")
end

# 聚合：把每个点的末态(t=3.0)概率拼成相图的一行。
# 相对 Getphase.jl 的 total_csv() 改了两处：
#  1. 源目录：原代码读 ".../phase2/..."，而 phase2 子目录并不存在 → SystemError
#  2. 输出文件名带上 dt（total2_dt2e-3.csv），免得不同 dt 的聚合结果互相覆盖
function total_csv_mps(; Nstep::Int = 20, dt::Real = DEFAULT_DT,
                       geom::String = GRAPH,
                       outfile::Union{Nothing,String} = nothing)
    outfile = outfile === nothing ?
              joinpath(data_dir(geom), "total2$(dt_suffix(dt)).csv") : outfile
    isdir(dirname(outfile)) || mkpath(dirname(outfile))
    src = data_dir(geom)
    df = DataFrame()
    nmiss = 0
    for (R, Δf) in scan_tasks(Nstep)
        f = Δf / Ω0
        path = joinpath(src, "$(result_stem(R, Δf)).csv")
        if !isfile(path)
            nmiss += 1
            continue
        end
        sol = CSV.read(path, DataFrame, header = 1)
        X = c6 / (R^6 * Ω0)
        probabilities = abs.(parse.(ComplexF64, Vector(sol[end, 2:end])))
        col_names = vcat(["X", "Y"], ["prob_$k" for k in 1:length(probabilities)])
        append!(df, DataFrame([(X, f, probabilities...)], col_names))
    end
    CSV.write(outfile, df)
    println("wrote $outfile  ($(nrow(df)) 行，缺 $(nmiss) 个点)")
    return df
end

# 可扩展的相图：只存末态观测量，列数与 N 成正比（而不是 2^N）
function total_obs_csv(; Nstep::Int = 20, dt::Real = DEFAULT_DT,
                       geom::String = GRAPH,
                       outfile::Union{Nothing,String} = nothing)
    outfile = outfile === nothing ?
              joinpath(data_dir(geom), "total_obs$(dt_suffix(dt)).csv") : outfile
    isdir(dirname(outfile)) || mkpath(dirname(outfile))
    src = data_dir(geom)
    df = DataFrame()
    nmiss = 0
    for (R, Δf) in scan_tasks(Nstep)
        f = Δf / Ω0
        path = joinpath(src, "$(result_stem(R, Δf))_obs.csv")
        if !isfile(path)
            nmiss += 1
            continue
        end
        sol = CSV.read(path, DataFrame, header = 1)
        X = c6 / (R^6 * Ω0)
        last_row = Vector(sol[end, 2:end])
        col_names = vcat(["X", "Y"], names(sol)[2:end])
        append!(df, DataFrame([(X, f, last_row...)], col_names))
    end
    CSV.write(outfile, df)
    println("wrote $outfile  ($(nrow(df)) 行，缺 $(nmiss) 个点)")
    return df
end
