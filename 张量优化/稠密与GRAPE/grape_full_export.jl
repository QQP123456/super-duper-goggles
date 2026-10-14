# =============================================================================
#  grape_full_export.jl —— 重跑 GRAPE 并把 Ω 的**实部与虚部都**导出
#  ---------------------------------------------------------------------------
#  用法：julia --project=@v1.12 grape_full_export.jl [迭代次数]
#
#  为什么需要它：
#    原 `GRAPEoptmizition.jl` 的导出是
#        CSV.write(..., DataFrame(t=tlist, omega_opt=real.(Ω_opt), delta_opt=Δ_opt))
#    只写了实部，而 GRAPE 的优化里有 **两个独立的拉比控制**（Ω_re 和 Ω_im），
#    它自己验证时用的是完整的复数：
#        H_opt = H_G(; ϵ_re=real.(Ω_opt), ϵ_im=imag.(Ω_opt), ...)
#    实测虚部占脉冲幅度的 13.2%（峰值 7.36），丢掉它保真度从 0.962 掉到 0.494。
#    另外失谐项在 GRAPE 侧是 +Δ·Σn，在 Getphase 侧是 −δ·Σn，符号相反。
#
#    所以旧的那份 `Pause_opt.csv` **复现不了 GRAPE 自己的结果**，本脚本用
#    同样的一套设置重跑一遍，把三个分量都写出来。
#
#  产出：
#    DATA\GRAPE_opt_MPS\grape_pulse_full.csv   列: t, omega_re, omega_im, delta
#    —— 正好是 Getphase_MPS.jl 里 get_opt_pulse_full 期待的格式。
#
#  本脚本不改动 `GRAPEoptmizition.jl`（那是手搓的原件），只是它的一个
#  「完整导出」版本，放在 张量优化/ 目录下独立存在。
# =============================================================================

using GRAPE
using QuantumControl.Functionals: J_T_sm
using QuantumPropagators: propagate, hamiltonian, Cheby
using QuantumPropagators.Amplitudes: ShapedAmplitude
using QuantumPropagators.Shapes: flattop
using Interpolations, LinearAlgebra, Printf, CSV, DataFrames
using NetworkLayout, Graphs
import Zygote

const τ = 3.0
const Num_atoms = 7
const R = 6.0
const c6 = 5517711.009961534
const Ω0 = 27pi / 7
const tlist = collect(range(0, τ, step = 0.01))
const Δ_value = [-6, 6] .* 2π
const target_state = [43, 86]              # 两个 Néel 态 grgrgrg / rgrgrgr
const OUT = "D:\\Desktop\\DATA\\GRAPE_opt_MPS\\grape_pulse_full.csv"

# ---- 几何：与 Create_graph 逐字相同 ----
function Create_graph(; Num_atoms, R)
    g = SimpleGraph(Num_atoms)
    for (u, v) in [(1,2),(2,3),(2,5),(4,5),(5,6),(3,6),(6,7)]
        add_edge!(g, u, v)
    end
    layout = Spring(C = R, initialtemp = 2.0,
        pin = Dict(5 => (0.0, 0.0)),
        initialpos = Dict(1 => (0.0,10.0), 2 => (0.0,5.0), 3 => (5.0,5.0),
                          4 => (-5.0,0.0), 5 => (0.0,0.0), 6 => (5.0,0.0),
                          7 => (10.0,0.0)))
    layout(g)
    return layout(g)
end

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

function single_body_bases()
    Xb = Matrix{ComplexF64}[]; Yb = Matrix{ComplexF64}[]; Zb = Matrix{ComplexF64}[]
    for i in 1:Num_atoms
        t = fill(I2, Num_atoms); t[i] = X_half; push!(Xb, reduce(kron, t))
        t = fill(I2, Num_atoms); t[i] = Y_half; push!(Yb, reduce(kron, t))
        t = fill(I2, Num_atoms); t[i] = (I2 / 2) - Z_half; push!(Zb, reduce(kron, t))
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

function main(; opt_step::Int = 20)
    pts = Create_graph(; Num_atoms = Num_atoms, R = R)
    basis = create_basis(Num_atoms)
    Start_state = basis[1]

    w(i, j) = c6 / (4 * ((pts[i][1] - pts[j][1])^2 + (pts[i][2] - pts[j][2])^2)^3)
    H0 = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
    for i in 1:Num_atoms, j in i+1:Num_atoms
        t = fill(I2, Num_atoms); t[i] = Zm; t[j] = Zm
        H0 .+= w(i, j) .* reduce(kron, t)
    end

    Xb, Yb, Zb = single_body_bases()
    HΩ_re = reduce(+, Xb); HΩ_im = reduce(+, -Yb); HΔ = reduce(+, Zb)

    Ω_shape = t -> flattop(t, T = τ, t_rise = 0.15)
    ϵ_Δ = maximum(abs.(Δ_value))
    Δ_shape = let
        itp = linear_interpolation([0.0, 0.15, τ - 0.15, τ],
                                   [Δ_value[1]/ϵ_Δ, Δ_value[1]/ϵ_Δ,
                                    Δ_value[2]/ϵ_Δ, Δ_value[2]/ϵ_Δ],
                                   extrapolation_bc = Line())
        t -> itp(t)
    end

    H_guess = H_G(; ϵ_re = Ω0, ϵ_im = 0.0, ϵ_Δ = ϵ_Δ, H0 = H0,
                    HΩ_re = HΩ_re, HΩ_im = HΩ_im, HΔ = HΔ,
                    Ω_shape = Ω_shape, Δ_shape = Δ_shape)
    traj = [GRAPE.Trajectory(initial_state = Start_state, generator = H_guess,
                             target_state = basis[k]) for k in target_state]

    n = length(tlist)
    po = Dict(:Ω_re  => Dict(:upper_bounds => fill(2π*80, n), :lower_bounds => fill(0.0, n)),
              :Ω_im  => Dict(:upper_bounds => fill(2π*80, n), :lower_bounds => fill(-2π*80, n)),
              :Δ_func => Dict(:upper_bounds => fill(Δ_value[2], n), :lower_bounds => fill(Δ_value[1], n)))

    GRAPE.set_default_ad_framework(Zygote)
    println("  GRAPE 优化，$opt_step 次迭代 ...")
    t0 = time()
    result = GRAPE.optimize(traj, tlist;
        prop_method = Cheby, J_T = J_T_sm, iter_stop = opt_step,
        check_convergence = (res -> ((res.J_T < 1e-3) && "J_T < 1e-3")),
        callback = GRAPE.make_grape_print_iters(), use_threads = true,
        pulse_options = po)
    println("  完成，用时 $(round(time() - t0, digits = 1)) s")

    ϵΩ_re, ϵΩ_im, ϵΔ = result.optimized_controls
    shp = Ω_shape.(tlist)
    Ωre = ϵΩ_re .* shp
    Ωim = ϵΩ_im .* shp
    Δopt = ϵΔ .* Δ_shape.(tlist)

    tot = sum(abs.(Ωre)) + sum(abs.(Ωim))
    @printf("\n  |Ω_re| 占 %.1f%%，|Ω_im| 占 %.1f%%（max|Ω_im| = %.3f）\n",
            100*sum(abs.(Ωre))/tot, 100*sum(abs.(Ωim))/tot, maximum(abs.(Ωim)))

    # 自检：GRAPE 自己的传播（两个分量都用）
    p1 = abs2.(propagate(Start_state,
        H_G(; ϵ_re = Ωre, ϵ_im = Ωim, ϵ_Δ = Δopt, H0 = H0,
              HΩ_re = HΩ_re, HΩ_im = HΩ_im, HΔ = HΔ,
              Ω_shape = Ω_shape, Δ_shape = Δ_shape),
        tlist; method = Cheby, storage = true)[:, end])
    @printf("  GRAPE 自己传播          P(43)+P(86) = %.6f\n", p1[43] + p1[86])

    # 对照：只用实部（= 旧 Pause_opt.csv 里的东西）
    p2 = abs2.(propagate(Start_state,
        H_G(; ϵ_re = Ωre, ϵ_im = zero(Ωim), ϵ_Δ = Δopt, H0 = H0,
              HΩ_re = HΩ_re, HΩ_im = HΩ_im, HΔ = HΔ,
              Ω_shape = Ω_shape, Δ_shape = Δ_shape),
        tlist; method = Cheby, storage = true)[:, end])
    @printf("  只用实部（旧导出格式）  P(43)+P(86) = %.6f\n", p2[43] + p2[86])

    isdir(dirname(OUT)) || mkpath(dirname(OUT))
    CSV.write(OUT, DataFrame(t = tlist, omega_re = Ωre, omega_im = Ωim, delta = Δopt))
    println("\n  已写出: $(OUT)")
end

main(opt_step = isempty(ARGS) ? 20 : parse(Int, ARGS[1]))
