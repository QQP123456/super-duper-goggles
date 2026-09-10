using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads
using NetworkLayout
using Graphs
using GRAPE
using QuantumControl.Functionals: J_T_sm
using Interpolations
using QuantumPropagators.Amplitudes: ShapedAmplitude
using QuantumPropagators.Controls: discretize
using QuantumPropagators: ExpProp, propagate, hamiltonian, Cheby
using QuantumPropagators.Shapes: flattop
import Zygote

# ======== Parameters ======== 
τ = 3.0
tlist = collect(range(0, τ, step=0.01))
# ΩB = 2π * 60
# ΩR = 2π * 36
# Δm = 2π * 560
# Ω0 = (ΩB * ΩR) / (2 * Δm)
Ω0 = 27pi/7
c6 = 5517711.009961534
Num_atoms = 7
R = 6
file_name = "7atoms"
# ========== Create basis vectors ==========
function create_basis(Num_atoms)
    dim = 2^Num_atoms
    basis = [zeros(ComplexF64, dim) for _ in 1:dim]
    for i in 1:dim
        basis[i][i] = 1.0
    end
    return basis
end
basis = create_basis(Num_atoms)

# ========== set opt parameters ==========
Start_state = basis[1]
target_state = [43,86]
opt_step = 20
Δ_value = [-6,6].*2π

# ======== Define graphics ======== 
Δ_name = round.(Δ_value/2pi)
data_path = "D:\\Desktop\\DATA\\GRAPE_opt\\$file_name,R=$R,Δ=$Δ_name"
if !isdir(data_path) mkpath(data_path) end
function Create_graph(; Num_atoms, R)
    g = SimpleGraph(Num_atoms)
    edge_list = [(1,2),(2,3),(2,5),(4,5),(5,6),(3,6),(6,7)]
    for (u, v) in edge_list
        add_edge!(g, u, v)
    end
    layout = Spring(
        C = R,
        initialtemp=2.0,
        pin=Dict(5=>(0.0,0.0)),
        initialpos=Dict(
            1=>(0.0,10.0),
            2=>(0.0,5.0),
            3=>(5.0,5.0),
            4=>(-5.0,0.0),
            5=>(0.0,0.0),
            6=>(5.0,0.0),
            7=>(10.0,0.0),
        ),
    )
    layout(g)
    return layout(g)
end

# ======== Pre-compute the basis matrix ========
function precompute_single_body_bases(Num_atoms)
    I2 = ComplexF64[1 0; 0 1]
    X_half = ComplexF64[0 0.5; 0.5 0]
    Y_half = ComplexF64[0 -0.5im; 0.5im 0]
    Z_half = ComplexF64[0.5 0; 0 -0.5]
    X_bases = Matrix{ComplexF64}[]
    Y_bases = Matrix{ComplexF64}[]
    Z_bases = Matrix{ComplexF64}[]
    for i in 1:Num_atoms
        term_X = fill(I2, Num_atoms)
        term_X[i] = X_half
        push!(X_bases, reduce(kron, term_X))
        term_Y = fill(I2, Num_atoms)
        term_Y[i] = Y_half
        push!(Y_bases, reduce(kron, term_Y))
        term_n = fill(I2, Num_atoms)
        term_n[i] = (I2/2)-Z_half
        push!(Z_bases, reduce(kron, term_n))
    end
    return X_bases, Y_bases, Z_bases
end

# ======== Pre-compute interaction terms ======== 
function precompute_H_int(Num_atoms, w_func)
    I2 = ComplexF64[1 0; 0 1]
    Z = ComplexF64[1 0; 0 -1]
    H_int = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
    for i in 1:Num_atoms
        term = fill(I2, Num_atoms)
        term[i] = Z - I2
        for j in i+1:Num_atoms
            term1 = term[:]
            term1[j] = Z - I2
            H_int += w_func(i, j) * reduce(kron, term1)
        end
    end
    return H_int
end

# ======== Shape function of Omega and Delta ========
Ω_shape(t) = flattop(t, T=τ, t_rise=0.15) 
function create_Δ_shapefunc(Δ_values, ϵ_Δ)
    times = [0.0, 0.15, τ-0.15, τ]
    values = [Δ_values[1]/ϵ_Δ, Δ_values[1]/ϵ_Δ, Δ_values[2]/ϵ_Δ, Δ_values[2]/ϵ_Δ]
    interp = linear_interpolation(times, values, extrapolation_bc=Line())
    return t -> interp(t)
end
# ========== Generate Hamiltonian ==========
function H_G(; ϵ_re, ϵ_im, ϵ_Δ, H0, HΩ_re, HΩ_im, HΔ, Ω_shape_func, Δ_shapefunc)
    if ϵ_re isa Number && ϵ_im isa Number && ϵ_Δ isa Number
        Ω_re = ShapedAmplitude(t -> ϵ_re; shape=Ω_shape_func)
        Ω_im = ShapedAmplitude(t -> ϵ_im; shape=Ω_shape_func)
        Δ_func = ShapedAmplitude(t -> ϵ_Δ; shape=Δ_shapefunc)
        return hamiltonian(
            H0,
            (HΩ_re, Ω_re),
            (HΩ_im, Ω_im),
            (HΔ, Δ_func)
        )
    elseif ϵ_re isa Vector && ϵ_im isa Vector && ϵ_Δ isa Vector
        return hamiltonian(
            H0,
            (HΩ_re, ϵ_re),
            (HΩ_im, ϵ_im),
            (HΔ, ϵ_Δ)
        )
    else
        error("Input type error")
    end
end


# ========== Create trajectories ==========
function Create_trajectories(; H, target_state::Vector{Int}, basis)
    trajectories = []
    for index in target_state
        push!(trajectories, GRAPE.Trajectory(
            initial_state = Start_state,
            generator = H,
            target_state = basis[index]
        ))
    end
    return trajectories
end

# ========== Set pulse constraints ==========
# 不要用 pulse_options：当前版本 GRAPE 里 pulsevals 是按"控制主序"排的
# （workspace.jl:193 用 pulsevals[(l-1)*N_T+1 : l*N_T] 取第 l 个控制），
# 但写上下界的地方用的是 @view upper_bounds[l:length(controls):end]
# （workspace.jl:207/211），步长是控制个数而不是区间数 —— 两个约定对不上，
# 每个控制的界会落到别的控制的槽位上。而且键必须是 get_controls 返回的控制
# 对象，用 :Ω_re 这类 Symbol 查不到，会静默回落到空 Dict（等于没有约束）。
# 所以改用 callback 按正确的切片夹紧。
# 顺序与上面的 hamiltonian(H0, (HΩ_re, …), (HΩ_im, …), (HΔ, …)) 一致：
# (Ω_re, Ω_im, Δ)。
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

# ========== Execution optimization ==========
function run_optimization(; trajectories, tlist)
    GRAPE.set_default_ad_framework(Zygote)
    print_callback = GRAPE.make_grape_print_iters()
    clamp_callback = make_clamp_callback(;
        Ω_max=2π*80, Ω_min=0.0, Δ_min=Δ_value[1], Δ_max=Δ_value[2]
    )
    # 只有 callback 一个槽位，先夹紧再打印，日志里就是实际生效的值
    callback = function (wrk, iter)
        clamp_callback(wrk, iter)
        print_callback(wrk, iter)
        return nothing
    end
    result = GRAPE.optimize(
        trajectories, tlist;
        prop_method = Cheby,
        J_T = J_T_sm,
        iter_stop = opt_step,
        check_convergence=(res -> ((res.J_T < 1e-3) && "J_T < 10⁻³")),
        callback = callback,
        use_threads = true,
    )
    return result.optimized_controls
end

# ========== Processing optimization results ==========
# To make the results more intuitive
function func_opt(result, tlist, Ω_shape_func, Δ_shapefunc)
    ϵΩ_re, ϵΩ_im, ϵΔ = result
    ϵΩ_opt = ϵΩ_re + im * ϵΩ_im
    shape_values = Ω_shape_func.(tlist)
    Ω_opt = ϵΩ_opt .* shape_values
    Δ_shape_values = Δ_shapefunc.(tlist)
    Δ_opt = ϵΔ .* Δ_shape_values
    return Ω_opt, Δ_opt
end

# ========== Drawing results ==========
function Create_x(;n = Num_atoms)
    string1 = String[]
    for i in 0:2^n-1
        add = lpad(string(i, base=2), n, '0')
        string2 = replace(add, '0' => 'g', '1' => 'r')
        push!(string1, string2)
    end
    return string1
end
function plot_result(tlist,R,dv; Ω, Δ, prop)
    ax1 = Plots.plot(
        tlist ./ 0.001,real.(Ω);
        ylabel="Ω/2π",
    )
    ax2 = Plots.plot(
        tlist ./ 0.001,angle.(Ω) ./ π;
        ylabel="phase (π)",
    )
    ax3 = Plots.plot(
        tlist, Δ;
        xlabel="time (ns)",
        ylabel="Δ",
      )

    # # 筛选概率大于 min_prob 的态
    # probs = prop[:, end]
    # keep_indices = findall(probs .> 0.01)
    # # 获取筛选后的概率和态
    # filtered_probs = probs[keep_indices]
    # filtered_states = Create_x()[keep_indices]
    ax4 = Plots.bar(
        prop[:, end];
        # ylims=(0,1),
        # xrotation=60,
        # xticks=(1:length(prop[:, end]), prop[:, end]),
        xticks=false, 
        xlabel="State",
        ylabel="Probability",
        )
    ax5 = Plots.plot(
        tlist ./ 0.001, prop';
        xlabel="time (ns)",
        legend=false
        )
    left_plot = Plots.plot(ax1, ax2, ax3, layout=(3, 1), size=(800, 600))
    right_plot = Plots.plot(ax4, ax5, layout=(2, 1), size=(800, 600))
    return Plots.plot(left_plot, right_plot, layout=(1, 2), size=(1800, 1200),plot_title="R = $R  ; Δ = $(Δ_name)*2π")
end

# ========== Main ==========
# Create graph
points = Create_graph(; Num_atoms=Num_atoms, R=R)
w(i, j) = c6 / (4 * ((points[i][1] - points[j][1])^2 + (points[i][2] - points[j][2])^2)^3)

# Calculate the matrix for use in the Hamilton function.
X_bases, Y_bases, Z_bases = precompute_single_body_bases(Num_atoms)
H0 = precompute_H_int(Num_atoms, w)
HΩ_re = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
HΩ_im = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
HΔ = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
for i in 1:Num_atoms
    HΩ_re .+= X_bases[i]
    HΩ_im .+= -Y_bases[i]
    # Δ 项必须是 -Σn：旋转坐标系下 H = (Ω/2)Σσx - ΔΣn（Δ ≡ ω_laser - ω_atom）。
    # 写成 +Σn 等于把 Δ 反号，Δ 从负扫到正就变成了一次反向扫描，和 Getphase.jl 的
    # kernel（Δ_bases 用的是 -n）以及 |ggg…g⟩ → 交替激发相 这个协议都对不上。
    HΔ .+= -Z_bases[i]
end

# guess value
ϵ_re = Ω0
ϵ_im = 0.0
ϵ_Δ = max(abs(Δ_value[1]), abs(Δ_value[2]))
Δ_shapefunc = create_Δ_shapefunc(Δ_value, ϵ_Δ)

# Create the initial Hamiltonian
H_guess = H_G(;
    ϵ_re=ϵ_re, ϵ_im=ϵ_im, ϵ_Δ=ϵ_Δ,
    H0=H0, HΩ_re=HΩ_re, HΩ_im=HΩ_im, HΔ=HΔ,
    Ω_shape_func=Ω_shape, Δ_shapefunc=Δ_shapefunc
)

# Specify optimization objective
traj = Create_trajectories(; H=H_guess, target_state=target_state, basis=basis)

# Execution optimization
result = run_optimization(; trajectories=traj, tlist=tlist)
Ω_opt, Δ_opt = func_opt(result, tlist, Ω_shape, Δ_shapefunc)

# 保存为 CSV，包含 t, Ω_opt, Δ_opt 三列
CSV.write("$data_path/Pause_opt.csv", DataFrame(t=tlist, omega_opt=real.(Ω_opt), delta_opt=Δ_opt))

# View results
H_opt = H_G(;
    ϵ_re=real.(Ω_opt), ϵ_im=imag.(Ω_opt), ϵ_Δ=Δ_opt,
    H0=H0, HΩ_re=HΩ_re, HΩ_im=HΩ_im, HΔ=HΔ,
    Ω_shape_func=Ω_shape, Δ_shapefunc=Δ_shapefunc
)
prop = propagate(Start_state, H_opt, tlist;
    method=Cheby, storage=true,
    observables=(Ψ -> Array(abs2.(Ψ)),)
)

CSV.write("$data_path\\GRAPE_result.csv", DataFrame(prop', :auto))

pic = plot_result(tlist,R,Δ_name; Ω=Ω_opt, Δ=Δ_opt, prop=prop)
savefig(pic, "$data_path/GRAPE_result.png")