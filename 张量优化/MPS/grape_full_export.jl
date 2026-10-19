# =============================================================================
#  grape_full_export.jl —— target-free GRAPE：J_T = <psi(T)|H_task|psi(T)>
#  ---------------------------------------------------------------------------
#  用法（独立运行）：
#      julia --project=@v1.12 grape_full_export.jl [迭代次数] [task] [lambda] [graph] [R]
#      task = maxcut | mwis | custom
#
#  由 Getphase_MPS_run.jl 的 "grape" 模式调用：
#      grape_full_export(geometry_for(OPT_R); opt_step = ..., task = TASK, ...)
#
#  ★ 几何：本文件**不再自己拼布局**。入口收一个 `SiteLayout`，
#    与 `MODE="opt"` 走同一个 `geometry_for(R)`。此前这里有个
#    `grape_layout(name, R)` 又写了一遍 `layout_for_R`，是第二个几何入口。
#
#  ★ 任务：J_T = Σ_s |psi_s(T)|² E_s，其中 E_s = task_cost_diag(l, task)[s]。
#    不需要预先知道解（target-free）。
#
#  ★ 失谐符号：HΔ = +Σn，与 Getphase_MPS.jl 的 build_Ht_opt 的 −iΔ·n 一致，
#    回放时不需要再 flip Δ。这个约定会写进 grape_task.txt 的
#    `delta_convention = +n`，由 read_pulse_meta 读取。
#
#  产出（都在 DATA/MPSresult/ 下）：
#    grape_pulse_full.csv   列: t, omega_re, omega_im, delta
#    grape_task.txt         任务/几何/收敛摘要（自描述 sidecar）
# =============================================================================

using GRAPE
using QuantumPropagators: propagate, hamiltonian, Cheby
using QuantumPropagators.Amplitudes: ShapedAmplitude
using QuantumPropagators.Shapes: flattop
using Interpolations, LinearAlgebra, Printf, CSV, DataFrames
import Zygote

# 独立运行时自己把核心加载进来；由 run.jl include 时已经加载过，不重复。
if !@isdefined(SiteLayout)
    include(joinpath(@__DIR__, "Getphase_MPS.jl"))
end

const Δ_value = [-6, 6] .* 2π
const tlist = collect(range(0.0, Float64(τ), step = 0.01))

# ---- 稠密算符 --------------------------------------------------------------
const I2 = ComplexF64[1 0; 0 1]
const Zm = ComplexF64[1 0; 0 -1] - I2          # (Z − I) = diag(0, −2)
const X_half = ComplexF64[0 0.5; 0.5 0]
const Y_half = ComplexF64[0 -0.5im; 0.5im 0]
const Z_half = ComplexF64[0.5 0; 0 -0.5]

function create_basis(n)
    d = 2^n
    b = [zeros(ComplexF64, d) for _ in 1:d]
    for i in 1:d
        b[i][i] = 1.0
    end
    return b
end

function single_body_bases(n::Int)
    Xb = Matrix{ComplexF64}[]; Yb = Matrix{ComplexF64}[]; Zb = Matrix{ComplexF64}[]
    for i in 1:n
        t = fill(I2, n); t[i] = X_half; push!(Xb, reduce(kron, t))
        t = fill(I2, n); t[i] = Y_half; push!(Yb, reduce(kron, t))
        t = fill(I2, n); t[i] = (I2 / 2) - Z_half; push!(Zb, reduce(kron, t))
    end
    return Xb, Yb, Zb
end

function H_G(; ϵ_re, ϵ_im, ϵ_Δ, H0, HΩ_re, HΩ_im, HΔ, Ω_shape, Δ_shape)
    if ϵ_re isa Number
        return hamiltonian(H0,
            (HΩ_re, ShapedAmplitude(t -> ϵ_re; shape = Ω_shape)),
            (HΩ_im, ShapedAmplitude(t -> ϵ_im; shape = Ω_shape)),
            (HΔ,     ShapedAmplitude(t -> ϵ_Δ;  shape = Δ_shape)))
    else
        return hamiltonian(H0, (HΩ_re, ϵ_re), (HΩ_im, ϵ_im), (HΔ, ϵ_Δ))
    end
end

# ---- target-free 目标函数 / 夹紧 callback ----------------------------------
function J_T_energy(Ψ, trajectories)
    E = 0.0
    for (ψ, traj) in zip(Ψ, trajectories)
        E += real(sum(abs2.(ψ) .* traj.cost_diag))
    end
    return E / length(trajectories)
end

function make_clamp_callback(; Ω_max, Ω_min, Δ_max, Δ_min)
    bounds = [(Ω_min, Ω_max), (-Ω_max, Ω_max), (Δ_min, Δ_max)]
    function clamp_callback(wrk, iter)
        N_T = length(wrk.tlist) - 1
        for (l, (lo, hi)) in enumerate(bounds)
            v = @view wrk.pulsevals[((l - 1) * N_T + 1):(l * N_T)]
            v .= clamp.(v, lo, hi)
        end
        return nothing
    end
    return clamp_callback
end

# ---- 主函数 ----------------------------------------------------------------

"""
    grape_full_export(l::SiteLayout; opt_step=20, task="maxcut",
                      task_lambda=2.0, task_diag=Float64[]) -> NamedTuple

在几何 `l` 上做 target-free GRAPE，写出脉冲与 sidecar。

所有物理输入（坐标、N、边长 R）都来自 `l`——本函数不认识 `GRAPH`、
不认识 `GEOM_MODE`、也不自己生成坐标。
"""
function grape_full_export(l::SiteLayout;
                           opt_step::Int = 20,
                           task::AbstractString = "maxcut",
                           task_lambda::Real = 2.0,
                           task_diag::AbstractVector = Float64[])
    N = l.N
    pts = l.positions
    basis = create_basis(N)
    Start_state = basis[1]

    cost_diag = task_cost_diag(l, task; lambda = task_lambda, custom_diag = task_diag)
    Emin = minimum(cost_diag)
    println("  TASK = $(task_label(task))   graph = $(l.label)   N = $(N)   " *
            "R = $(round(l.R, digits = 6))   min task cost = $(Emin)")

    w(i, j) = c6 / (4 * ((pts[i][1] - pts[j][1])^2 + (pts[i][2] - pts[j][2])^2)^3)
    H0 = zeros(ComplexF64, 2^N, 2^N)
    for i in 1:N, j in i+1:N
        t = fill(I2, N); t[i] = Zm; t[j] = Zm
        H0 .+= w(i, j) .* reduce(kron, t)
    end

    Xb, Yb, Zb = single_body_bases(N)
    HΩ_re = reduce(+, Xb)
    HΩ_im = reduce(+, -Yb)
    HΔ = reduce(+, Zb)          # +Σn：与 MPS build_Ht_opt 的 -iΔ·n 一致

    Ω_shape = t -> flattop(t, T = Float64(τ), t_rise = 0.15)
    ϵ_Δ = maximum(abs.(Δ_value))
    Δ_shape = let
        itp = linear_interpolation([0.0, 0.15, Float64(τ) - 0.15, Float64(τ)],
                                   [Δ_value[1]/ϵ_Δ, Δ_value[1]/ϵ_Δ,
                                    Δ_value[2]/ϵ_Δ, Δ_value[2]/ϵ_Δ],
                                   extrapolation_bc = Line())
        t -> itp(t)
    end

    H_guess = H_G(; ϵ_re = Ω0, ϵ_im = 0.0, ϵ_Δ = ϵ_Δ, H0 = H0,
                    HΩ_re = HΩ_re, HΩ_im = HΩ_im, HΔ = HΔ,
                    Ω_shape = Ω_shape, Δ_shape = Δ_shape)

    # 一条轨迹：不给 target_state，只挂任务代价对角元。
    traj = [GRAPE.Trajectory(initial_state = Start_state,
                             generator = H_guess,
                             cost_diag = cost_diag)]

    GRAPE.set_default_ad_framework(Zygote)
    print_cb = GRAPE.make_grape_print_iters()
    clamp_cb = make_clamp_callback(; Ω_max = 2π * 80, Ω_min = 0.0,
                                    Δ_min = Δ_value[1], Δ_max = Δ_value[2])
    callback = function (wrk, iter)
        clamp_cb(wrk, iter)
        print_cb(wrk, iter)
        return nothing
    end

    println("  GRAPE 优化（target-free），$opt_step 次迭代 ...")
    t0 = time()
    result = GRAPE.optimize(traj, tlist;
        prop_method = Cheby,
        J_T = J_T_energy,
        iter_stop = opt_step,
        check_convergence = (res -> (res.J_T <= Emin + 1e-6) && "task ground reached"),
        callback = callback,
        use_threads = true)
    println("  完成，用时 $(round(time() - t0, digits = 1)) s")

    ϵΩ_re, ϵΩ_im, ϵΔ = result.optimized_controls
    shp = Ω_shape.(tlist)
    Ωre = ϵΩ_re .* shp
    Ωim = ϵΩ_im .* shp
    Δopt = ϵΔ .* Δ_shape.(tlist)

    tot = sum(abs.(Ωre)) + sum(abs.(Ωim))
    @printf("\n  |Ω_re| 占 %.1f%%，|Ω_im| 占 %.1f%%（max|Ω_im| = %.3f）\n",
            100*sum(abs.(Ωre))/tot, 100*sum(abs.(Ωim))/tot, maximum(abs.(Ωim)))

    # 自检：GRAPE 自己的传播（实部+虚部都用）
    p1 = abs2.(propagate(Start_state,
        H_G(; ϵ_re = Ωre, ϵ_im = Ωim, ϵ_Δ = Δopt, H0 = H0,
              HΩ_re = HΩ_re, HΩ_im = HΩ_im, HΔ = HΔ,
              Ω_shape = Ω_shape, Δ_shape = Δ_shape),
        tlist; method = Cheby, storage = true)[:, end])
    E1 = sum(p1 .* cost_diag)
    best = argmax(p1)
    @printf("  GRAPE 自己传播          期望任务代价 = %.6f（最小 %.6f）  最大态 = %s（p = %.6f）\n",
            E1, Emin, task_bitstring(best, N), p1[best])

    isdir(dirname(OPT_PULSE_FULL)) || mkpath(dirname(OPT_PULSE_FULL))
    CSV.write(OPT_PULSE_FULL,
              DataFrame(t = tlist, omega_re = Ωre, omega_im = Ωim, delta = Δopt))

    write_pulse_meta(pulse_meta_path(),
        "task"              => task,
        "task_lambda"       => task_lambda,
        "graph"             => l.label,
        "R"                 => l.R,
        "N"                 => N,
        "delta_convention"  => "+n",
        "omega_components"  => "re+im",
        "opt_step"          => opt_step,
        "min_task_cost"     => Emin,
        "expected_task_cost" => E1,
        "best_index"        => best,
        "best_bitstring"    => task_bitstring(best, N),
        "best_probability"  => p1[best])

    println("\n  已写出: $(OPT_PULSE_FULL)")
    println("  任务摘要: $(pulse_meta_path())")

    return (; pulse = OPT_PULSE_FULL, cost_diag = cost_diag,
              probabilities = p1, expected = E1, best = best)
end

"""
    grape_full_export(; graph = GRAPH, R = 6.0, kwargs...)

便捷重载：`R` → `geometry_for(R; graph)` → 上面那个方法。
存在的唯一理由是命令行/配置区只需要给图名和 R。
"""
grape_full_export(; graph::AbstractString = GRAPH, R::Real = 6.0, kwargs...) =
    grape_full_export(geometry_for(R; graph = graph); kwargs...)

function main(; opt_step::Int = 20, task::AbstractString = "maxcut",
                task_lambda::Real = 2.0, task_diag::AbstractVector = Float64[],
                graph::AbstractString = GRAPH, R::Real = 6.0)
    grape_full_export(; opt_step, task, task_lambda, task_diag, graph, R)
end

# 直接跑本文件时：julia grape_full_export.jl [iters] [task] [lambda] [graph] [R]
if abspath(PROGRAM_FILE) == @__FILE__
    iters = isempty(ARGS) ? 20 : parse(Int, ARGS[1])
    task = length(ARGS) >= 2 ? ARGS[2] : "maxcut"
    lambda = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 2.0
    graph = length(ARGS) >= 4 ? ARGS[4] : GRAPH
    R = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 6.0
    main(opt_step = iters, task = task, task_lambda = lambda,
         graph = graph, R = R)
end
