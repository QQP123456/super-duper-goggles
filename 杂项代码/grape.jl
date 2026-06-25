using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads
using NetworkLayout
using CairoMakie
using GraphMakie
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
ΩB = 2π * 60
ΩR = 2π * 36
Δm = 2π * 560
Ω0 = (ΩB * ΩR) / (2 * Δm)
c6 = 5517711.009961534
data_path = "H:\\DATA\\qaoa\\delta\\9999"
Num_atoms = 4
basis = create_basis(Num_atoms)

Start_state = basis[1]
opt_step = 2

# ======== Define graphics ======== 
function Create_graph(; Num_atoms, R)
    g = SimpleGraph(Num_atoms)
    edge_list = [(1,2),(1,3),(1,4)]
    for (u, v) in edge_list
        add_edge!(g, u, v)
    end
    layout = Spring(
        C = R,
        initialtemp=2.0,
        pin=Dict(1=>(0.0,0.0)),
        initialpos=Dict(
            1=>(0.0,0.0),
            2=>(0.0,5.0),
            3=>(5.0,0.0),
            4=>(-5.0,0.0),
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
        term_n[i] = Z_half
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
            H_int += w_func(i, j) * reduce(kron, term1)/2
        end
    end
    return H_int
end
"""
============================================================================
============================================================================
==========================    轨迹优化GRAPE    =============================
============================================================================
============================================================================
"""

# ======== Shape function of Omega and Delta ========
Ω_shape(t) = flattop(t, T=τ, t_rise=0.15) 
function create_Δ_shapefunc(Δ_values::Vector{Float64}, ϵ_Δ)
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
# ========== Create basis vectors ==========
function create_basis(Num_atoms)
    dim = 2^Num_atoms
    basis = [zeros(ComplexF64, dim) for _ in 1:dim]
    for i in 1:dim
        basis[i][i] = 1.0
    end
    return basis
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
function pulse_options(; Ω_max, Ω_min, Δ_max, Δ_min, tlist)
    n_times = length(tlist)
    Ω_upper = fill(Ω_max, n_times)
    Ω_lower = fill(Ω_min, n_times)
    Δ_upper = fill(Δ_max, n_times)
    Δ_lower = fill(Δ_min, n_times)
    return Dict(
        :Ω_re => Dict(:upper_bounds => Ω_upper, :lower_bounds => Ω_lower),
        :Ω_im => Dict(:upper_bounds => Ω_upper, :lower_bounds => -Ω_upper), # Although I don't think he needs to be restricted.
        :Δ_func => Dict(:upper_bounds => Δ_upper, :lower_bounds => Δ_lower)
    )
end
# ========== Execution optimization ==========
function run_optimization(; trajectories, tlist)
    GRAPE.set_default_ad_framework(Zygote)
    result = GRAPE.optimize(
        trajectories, tlist;
        prop_method = Cheby,
        J_T = J_T_sm,
        iter_stop = opt_step,
        check_convergence=(res -> ((res.J_T < 1e-3) && "J_T < 10⁻³")),
        callback = GRAPE.make_grape_print_iters(),
        use_threads = true,
        pulse_options = pulse_options(;
            Ω_max=2π*80, Ω_min=0.0, Δ_max=43.98, Δ_min=-18.85, tlist=tlist
        ),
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
    ax4 = Plots.bar(
        prop[:, end];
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
    return Plots.plot(left_plot, right_plot, layout=(1, 2), size=(1800, 1200),plot_title="R = $R  ; Δ = $(dv)*2π")
end
# ========== Main loop ==========
Δ_values_list = [[-7.0, 3.0], [-3.0, 7.0]].*2π
if !isdir(data_path)
    mkpath(data_path)
end
for R in 6:1:6
    for (j, Δ_value_using) in enumerate(Δ_values_list)
        println("="^60)
        Δ_name = round.(Δ_value_using/2pi)
        println("Calculating: R=$R, Δ=$(Δ_name)")

        # Create graph
        points = Create_graph(; Num_atoms=Num_atoms, R=R)
        w(i, j) = c6 / (2 * ((points[i][1] - points[j][1])^2 + (points[i][2] - points[j][2])^2)^3)

        # Calculate the matrix for use in the Hamilton function.
        X_bases, Y_bases, Z_bases = precompute_single_body_bases(Num_atoms)
        H0 = precompute_H_int(Num_atoms, w)
        HΩ_re = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
        HΩ_im = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
        HΔ = zeros(ComplexF64, 2^Num_atoms, 2^Num_atoms)
        for i in 1:Num_atoms
            HΩ_re .+= X_bases[i]
            HΩ_im .+= -Y_bases[i]
            HΔ .+= Z_bases[i]
        end
        
        # guess value
        ϵ_re = Ω0
        ϵ_im = 0.0
        Δ_value = Float64.(Δ_value_using)
        ϵ_Δ = max(abs(Δ_value[1]), abs(Δ_value[2]))
        Δ_shapefunc = create_Δ_shapefunc(Δ_value, ϵ_Δ)
        
        # Create the initial Hamiltonian
        H_guess = H_G(;
            ϵ_re=ϵ_re, ϵ_im=ϵ_im, ϵ_Δ=ϵ_Δ,
            H0=H0, HΩ_re=HΩ_re, HΩ_im=HΩ_im, HΔ=HΔ,
            Ω_shape_func=Ω_shape, Δ_shapefunc=Δ_shapefunc
        )

        # Specify optimization objective
        traj = Create_trajectories(; H=H_guess, target_state=[9], basis=basis)
        
        # Execution optimization
        result = run_optimization(; trajectories=traj, tlist=tlist)
        Ω_opt, Δ_opt = func_opt(result, tlist, Ω_shape, Δ_shapefunc)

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
        
        pic = plot_result(tlist,R,Δ_name; Ω=Ω_opt, Δ=Δ_opt, prop=prop)
        filename = joinpath(data_path, "R=$(R)_Δ=$(Δ_name)X2π.png")
        savefig(pic, filename)
    end
end
println("="^60)
println("All calculations have been completed.")

# # ======== 构建哈密顿量 ======== 
# function Hamiltonian_fast(t, Δf, H_int, H_buf,ϕ)
#     ω = Ωt_optimized(t, ϕ)
#     δ = ComplexF64(Δt(t, Δf)) 
#     fill!(H_buf, 0.0)
#     for i=1:Num_atoms
#         H_buf .+= real(ω) .* X_bases[i] - imag(ω).* Y_bases[i] + δ.* Z_bases[i]
#         # X_bases included 1/2, also Y_bases,Z_bases
#     end
#     H_buf .+= H_int
#     return H_buf
# end

# ======== 求解薛定谔方程 ======== 
# function Solve_equation(R,Δf)
#     H_int = precompute_H_int()
#     H_buf = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
#     function Equation(dpsi, psi, p, t)
#         Hamiltonian_fast(t, Δf, H_int, H_buf,0)
#         dpsi .= -im .* (H_buf * psi)
#     end
#     psi0 = zeros(ComplexF64,2^Num_atoms)
#     psi0[1] = 1
#     tspan = (0,τ)
#     prob = ODEProblem(Equation,psi0,tspan)
#     alg = Tsit5()
#     return solve(prob,alg;saveat=tlist,reltol=1e-12, abstol=1e-12)
# end

# # ======================== 
# #         功能区
# # ========================  
# function TranstoState(sol)
#     A = Iterators.flatten(sol.u)
#     B = reshape(collect(A),:,length(sol.u))
#     return transpose(B)
# end
# function TranstoTime(sol,t)
#     a = round(Int,t/τ * length(sol.timestamp))
#     states = Create_x(Num_atoms)
#     probabilities = abs.(parse.(ComplexF64,Vector(sol[a,2:end])))
#     df = DataFrame(state=states, probability=probabilities)
#     return df
# end
function Create_x(n)
    string1 = String[]
    for i in 0:2^n-1
        add = lpad(string(i, base=2), n, '0')
        string2 = replace(add, '0' => 'g', '1' => 'r')
        push!(string1, string2)
    end
    return string1
end
#输出各态的号码
function showdict()
    string1 = Create_x(Num_atoms)
    string2 = Int[]
    for i in 0:2^Num_atoms-1 push!(string2, i+1) end
    d2 = Dict(zip(string1,string2))
    for k in sort(collect(keys(d2))) println(k, " => ", d2[k]) end
end
# if !@isdefined(print_lock)
#     const print_lock = ReentrantLock()
# end
# function Savecsv(R,Δf)
#     f = Δf/Ω0
#     lock(print_lock) do
#         println("[Thread $(Threads.threadid())] Solving: R=$(R), Δf=$(f)Ω0...")
#     end
#     t0 = time()
#     df = Solve_equation(R,Δf)
#     CSV.write("$data_path\\$(R)_$(f)Ω0.csv",df)
#     lock(print_lock) do
#         println("[Thread $(Threads.threadid())] Done: R=$(R), Δf=$(f)Ω0  ($(round(time()-t0,digits=1))s)")
#     end
# end
# #检查点的位置和权重
# function check_points()
#     fig = plot(aspect_ratio=1)
#     point_s = points(1)
#     x_coords = [p[1] for p in point_s]
#     y_coords = [p[2] for p in point_s]
#     number = [(x_coords[i], y_coords[i]-0.5, text(string(i), 15, :black, :center)) for i in 1:Num_atoms]
#     #weight = [(x_coords[i]+0.8, y_coords[i], text(Δf[i]/2pi, 10, :red, :center)) for i in 1:Num_atoms]
#     scatter!(fig, x_coords, y_coords)
#     annotate!(fig,number)
#     #annotate!(fig,weight)
#     display(fig)
# end
# #对数据处理并绘图
# function plottime()
#     sol = CSV.read("$data_path\\5.74_0.0Ω0.csv", DataFrame,header=1)
#     sol_time = TranstoTime(sol,τ)
#     # #删除量子线非AF的情况(在偶数量子线中有效)
#     num_g = num_r = 0
#     for i = length(sol_time.state):-1:1
#         for j in aux_atoms
#             if sol_time.state[i][j] == 'g' num_g+=1 else num_r+=1
#             end
#         end
#         if num_g != num_r
#             delete!(sol_time, i)
#         end
#         num_g = num_r = 0
#     end
#     #选择概率大于0.05的态绘图
#     df_selected = filter(row -> row.probability > 0.05, sol_time)
#     bar(df_selected.probability,ylims=[0,1],xrotation=60,xticks=(1:length(df_selected.state),df_selected.state))
# end 
# #提取所有数据的最终时间，记录到新csv
# function total_csv()
#     df = DataFrame()
#     Nstep = 20
#     for i = 2:Nstep
#         R = (8 *(i-1)/(Nstep-1))+5.5
#         for j = 1:Nstep
#             Δf = ((20*(j-1))/(Nstep-1)-5)Ω0
#             # Savecsv(R,Δf)
#             f = Δf/Ω0
#             sol = CSV.read("$data_path\\$(R)_$(f)Ω0.csv", DataFrame,header=1)
#             X = c6/(R^6*Ω0)
#             Y = f
#             probabilities = abs.(parse.(ComplexF64,Vector(sol[301,2:end])))
#             num_states = length(probabilities)
#             col_names = ["X", "Y", ["prob_$i" for i in 1:num_states]...]
#             df_single = DataFrame([(X, f, probabilities...)], col_names)
#             append!(df,df_single)
#         end
#     end
#     CSV.write("$data_path\\total2.csv",df)
# end
# #扫描区域
# function getphase()
#     Nstep = 20
#     # 展平双重循环为任务列表
#     tasks = Tuple{Float64,Float64}[]
#     for i = 2:Nstep
#         R = (8 *(i-1)/(Nstep-1))+5.5
#         for j = 1:Nstep
#             Δf = ((20*(j-1))/(Nstep-1)-5)Ω0
#             push!(tasks, (R, Δf))
#         end
#     end
#     println("Total tasks: $(length(tasks)), using $(Threads.nthreads()) threads")
#     Threads.@threads for k in eachindex(tasks)
#         R, Δf = tasks[k]
#         Savecsv(R, Δf)
#     end
#     println("All done!")
# end

"""
# ============================================================================
# ============================================================================
# =======================    量子近似优化算法QAOA    ==========================
# ============================================================================
# ============================================================================
"""

# # ======== 制备初态 ======== 
# function superposition()
#     t0 = pi/2Ω0
#     function Ωt_st(t)
#         if t<t0 
#             return Ω0
#         else
#             return 0
#         end
#     end
#     function Hamiltonian_fast_st(t, H_int, H_buf,ϕ)
#         ω = ComplexF64(Ωt_st(t))
#         fill!(H_buf, 0.0)
#         for i=1:Num_atoms
#             wij =0
#             for j = 1:Num_atoms
#                 if i != j 
#                     wij+=w(i,j)
#                 end
#             end
#             H_buf .+= ω .* (X_bases[i]*cos(ϕ) - Y_bases[i]*sin(ϕ))
#         end
#         H_buf .+= H_int
#         return H_buf
#     end
#     function H_int_st()
#         I2 = ComplexF64[1 0;0 1]
#         Z = ComplexF64[1 0;0 -1]
#         H_int = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
#         for i=1:Num_atoms
#             term = fill(I2, Num_atoms)
#             term[i] = Z
#             for j=i+1:Num_atoms
#                 term1 = term[:]
#                 term1[j] = Z
#                 H_int += w(i,j)*reduce(kron, term1)
#             end
#         end
#         return H_int
#     end
#     H_int = H_int_st()
#     H_buf = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
#     function Equation(dpsi, psi, p, t)
#         Hamiltonian_fast_st(t, H_int, H_buf,-pi/2)
#         dpsi .= -im .* (H_buf * psi)
#     end
#     psi0 = zeros(ComplexF64,2^Num_atoms)
#     psi0[1] = 1
#     tspan = (0,t0)
#     prob = ODEProblem(Equation,psi0,tspan)
#     alg = Tsit5()
#     sol = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
#     return sol.u[end]
# end

# # ======== 酉算子 ======== 
# function doHc(psi_0,γ)
#     H_int = precompute_H_int()
#     function Equation(dpsi, psi, p, t)
#         dpsi .= -im .* (H_int * psi)
#     end
#     psi0 = zeros(ComplexF64,2^Num_atoms)
#     tspan = (0,γ)
#     psi0 = psi_0
#     prob = ODEProblem(Equation,psi0,tspan)
#     alg = Tsit5()
#     sol = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
#     return sol.u[end]
# end
# function doHb(psi_0,β)
#     H_int = precompute_H_int()
#     H_buf = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
#     function Equation(dpsi, psi, p, t)
#         ω = ComplexF64(3.0 * flattop(t, T = β, t_rise = 0.01β);)
#         fill!(H_buf, 0.0)
#         for i=1:Num_atoms
#             wij =0
#             for j = 1:Num_atoms
#                 if i != j 
#                     wij+=w(i,j)
#                 end
#             end
#             H_buf .+= ω .* X_bases[i]
#         end
#         H_buf .+= H_int
#         dpsi .= -im .* (H_buf * psi)
#     end
#     psi0 = zeros(ComplexF64,2^Num_atoms)
#     psi0 = psi_0
#     tspan = (0,β)
#     prob = ODEProblem(Equation,psi0,tspan)
#     alg = Tsit5()
#     sol = solve(prob,alg;saveat=tlist,reltol=1e-12, abstol=1e-12)
#     return sol.u[end]
# end

# # ======== p层近似 ======== 
# function QAOA(p,γ,β)
#     st_psi = superposition()
#     for i=1:p
#         st_psi = doHc(st_psi,γ)
#         st_psi = doHb(st_psi,β)
#     end
#     bar(abs2.(st_psi))
# end

# # R = 5.74
# # Δf = 4Ω0
# # # Savecsv(R,Δf)
# # df = DataFrame(precompute_H_int(R),:auto)
# # CSV.write("$data_path\\Hc.csv",df)
# # plottime()

print("done")
