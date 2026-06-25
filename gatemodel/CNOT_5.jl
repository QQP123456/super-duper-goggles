using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads

τ = 35;

ΩB = 2pi * 60
ΩR = 2pi * 36
Δm = 2pi * 560;
Ω0 = (ΩB * ΩR) / (2 * Δm)
c6 = 5517711.009961534
data_path = "H:\\DATA\\QAOA-4"
if !isdir(data_path) mkpath(data_path) end
TimePoint = 0.01
a = 8.0
points = [[0.0,0.0],[a,0.0],[0.0,a],[-a,0.0]]


Num_atoms = length(points)
# ======== Pre-compute the basis matrix ========
function precompute_single_body_bases(Num_atoms)
    I3 = ComplexF64[1 0 0; 0 1 0; 0 0 1]
    X01 = ComplexF64[0 0.5 0; 0.5 0 0; 0 0 0]
    Y01 = ComplexF64[0 -0.5im 0; 0.5im 0 0; 0 0 0]
    Z01 = ComplexF64[0.5 0 0; 0 -0.5 0; 0 0 0]
    X0r = ComplexF64[0 0 0.5; 0 0 0; 0.5 0 0]
    X1r = ComplexF64[0 0 0; 0 0 0.5; 0 0.5 0]
    XΔ  = ComplexF64[0 0 0; 0 0 0; 0 0 1]

    X01_bases = Matrix{ComplexF64}[]
    Y01_bases = Matrix{ComplexF64}[]
    Z01_bases = Matrix{ComplexF64}[]
    X0r_bases = Matrix{ComplexF64}[]
    X1r_bases = Matrix{ComplexF64}[]
    Δ_bases  = Matrix{ComplexF64}[]

    for i in 1:Num_atoms
        ops_X01 = fill(I3, Num_atoms)
        ops_X01[i] = X01
        push!(X01_bases, reduce(kron, ops_X01))

        ops_Y01 = fill(I3, Num_atoms)
        ops_Y01[i] = Y01
        push!(Y01_bases, reduce(kron, ops_Y01))

        ops_Z01 = fill(I3, Num_atoms)
        ops_Z01[i] = Z01
        push!(Z01_bases, reduce(kron, ops_Z01))

        ops_X0r = fill(I3, Num_atoms)
        ops_X0r[i] = X0r
        push!(X0r_bases, reduce(kron, ops_X0r))

        ops_X1r = fill(I3, Num_atoms)
        ops_X1r[i] = X1r
        push!(X1r_bases, reduce(kron, ops_X1r))
        
        ops_Δ  = fill(I3, Num_atoms)
        ops_Δ[i]  = XΔ
        push!(Δ_bases, reduce(kron, ops_Δ))
    end

    return X01_bases,Y01_bases, Z01_bases, X0r_bases, X1r_bases, Δ_bases
end

function precompute_H_int(Δ_bases)
    H_int = zeros(ComplexF64, 3^Num_atoms, 3^Num_atoms)
    for i in 1:Num_atoms
        for j in i+1:Num_atoms
            Vij = c6 / (norm(points[i] .- points[j]))^6
            H_int += Vij .* (Δ_bases[i] * Δ_bases[j])
        end
    end
    return H_int
end

struct Pulse
    atom::Vector{Int64}
    transition::Symbol
    t_start::Float64
    t_end::Float64
    area::Float64
end

struct BasisSet
    X01::Vector{Matrix{ComplexF64}}
    Y01::Vector{Matrix{ComplexF64}}
    Z01::Vector{Matrix{ComplexF64}}
    X0r::Vector{Matrix{ComplexF64}}
    X1r::Vector{Matrix{ComplexF64}}
    Δ::Vector{Matrix{ComplexF64}}
    H_int::Matrix{ComplexF64}
end

function build_H!(t, pulses, basis::BasisSet, H_buf)
    H_buf .= basis.H_int
    for pulse in pulses
        if pulse.t_start <= t < pulse.t_end
            T = pulse.t_end - pulse.t_start
            Ω = pulse.area / T
            for i in pulse.atom
                op = if pulse.transition == :RX
                    basis.X01[i]
                elseif pulse.transition == :RY
                    basis.Y01[i]
                elseif pulse.transition == :RZ
                    basis.Z01[i]
                elseif pulse.transition == :X0r
                    basis.X0r[i]
                elseif pulse.transition == :X1r
                    basis.X1r[i]
                end
                H_buf .+= Ω .* op
            end
        end
    end
end

#2=r
function state_index(states::Vector{Int}, Num_atoms::Int)
    idx = 1
    for (k, s) in enumerate(states)
        idx += s * 3^(Num_atoms - k)
    end
    return idx
end

function index_to_state(idx::Int, Num_atoms::Int)
    idx -= 1
    chars = Char[]
    for k in 1:Num_atoms
        digit = idx % 3
        ch = digit == 0 ? '0' : digit == 1 ? '1' : 'r'
        pushfirst!(chars, ch)
        idx ÷= 3
    end
    return join(chars)
end
# ===============================================================
# ===============================================================
# ===============================================================
# ===============================================================
# ===============================================================

X01_tmp,Y01_tmp,Z01_tmp, X0r_tmp, X1r_tmp, Δ_tmp = precompute_single_body_bases(Num_atoms)
H_int_tmp = precompute_H_int(Δ_tmp)
basis = BasisSet(X01_tmp,Y01_tmp,Z01_tmp,X0r_tmp, X1r_tmp, Δ_tmp, H_int_tmp)



function QAOA(γ,β,psi0)
    pulses = [
        # ========== 第一层：初始 RY 在所有目标比特 ==========
        Pulse([1,2,3,4], :RY, 0.0, 1.0, π/2),
        
        # ========== 对原子2的 ZZ(γ) 门 ==========
        Pulse([1], :RX, 1.0, 2.0, π/2),      # RX on control
        Pulse([2], :X1r, 2.0, 3.0, π),       # π on target
        Pulse([1], :X1r, 3.0, 4.0, 2π),      # 2π on control
        Pulse([2], :X1r, 4.0, 5.0, π),       # π on target
        Pulse([1], :RX, 5.0, 6.0, π/2),      # RX on control
        
        Pulse([1], :RZ, 6.0, 7.0, γ),
        
        Pulse([1], :RX, 7.0, 8.0, π/2),
        Pulse([2], :X1r, 8.0, 9.0, π),
        Pulse([1], :X1r, 9.0, 10.0, 2π),
        Pulse([2], :X1r, 10.0, 11.0, π),
        Pulse([1], :RX, 11.0, 12.0, π/2),
        
        # ========== 对原子3的 ZZ(γ) 门 ==========
        Pulse([1], :RX, 12.0, 13.0, π/2),
        Pulse([3], :X1r, 13.0, 14.0, π),
        Pulse([1], :X1r, 14.0, 15.0, 2π),
        Pulse([3], :X1r, 15.0, 16.0, π),
        Pulse([1], :RX, 16.0, 17.0, π/2),
        
        Pulse([1], :RZ, 17.0, 18.0, γ),
        
        Pulse([1], :RX, 18.0, 19.0, π/2),
        Pulse([3], :X1r, 19.0, 20.0, π),
        Pulse([1], :X1r, 20.0, 21.0, 2π),
        Pulse([3], :X1r, 21.0, 22.0, π),
        Pulse([1], :RX, 22.0, 23.0, π/2),
        
        # ========== 对原子4的 ZZ(γ) 门 ==========
        Pulse([1], :RX, 23.0, 24.0, π/2),
        Pulse([4], :X1r, 24.0, 25.0, π),
        Pulse([1], :X1r, 25.0, 26.0, 2π),
        Pulse([4], :X1r, 26.0, 27.0, π),
        Pulse([1], :RX, 27.0, 28.0, π/2),
        
        Pulse([1], :RZ, 28.0, 29.0, γ),
        
        Pulse([1], :RX, 29.0, 30.0, π/2),
        Pulse([4], :X1r, 30.0, 31.0, π),
        Pulse([1], :X1r, 31.0, 32.0, 2π),
        Pulse([4], :X1r, 32.0, 33.0, π),
        Pulse([1], :RX, 33.0, 34.0, π/2),
        
        # ========== 最后一层 RX(β) 在所有比特 ==========
        Pulse([1,2,3,4], :RX, 34.0, 35.0, β),
    ]

    H_buf = zeros(ComplexF64,3^Num_atoms, 3^Num_atoms)
    function Equation(dpsi, psi, p, t)
        pulses, basis, H_buf = p 
        build_H!(t, pulses, basis, H_buf)
        mul!(dpsi, H_buf, psi)
        lmul!(-im, dpsi)
    end

    t0 = time()
    tspan = (0,τ)
    alg = Tsit5()
    p_params = (pulses, basis, H_buf)
    prob = ODEProblem(Equation, psi0, (0.0, τ), p_params)
    println("Solving Equation...")
    @time sol = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)


    final_psi = sol.u[end]
    probs = abs2.(final_psi)
    return final_psi, probs
end



function QAOA2(γ,β,psi0)
    pulses = [
      
        # ========== 对原子2的 ZZ(γ) 门 ==========
        Pulse([1], :RX, 1.0, 2.0, π/2),      # RX on control
        Pulse([2], :X1r, 2.0, 3.0, π),       # π on target
        Pulse([1], :X1r, 3.0, 4.0, 2π),      # 2π on control
        Pulse([2], :X1r, 4.0, 5.0, π),       # π on target
        Pulse([1], :RX, 5.0, 6.0, π/2),      # RX on control
        
        Pulse([1], :RZ, 6.0, 7.0, γ),
        
        Pulse([1], :RX, 7.0, 8.0, π/2),
        Pulse([2], :X1r, 8.0, 9.0, π),
        Pulse([1], :X1r, 9.0, 10.0, 2π),
        Pulse([2], :X1r, 10.0, 11.0, π),
        Pulse([1], :RX, 11.0, 12.0, π/2),
        
        # ========== 对原子3的 ZZ(γ) 门 ==========
        Pulse([1], :RX, 12.0, 13.0, π/2),
        Pulse([3], :X1r, 13.0, 14.0, π),
        Pulse([1], :X1r, 14.0, 15.0, 2π),
        Pulse([3], :X1r, 15.0, 16.0, π),
        Pulse([1], :RX, 16.0, 17.0, π/2),
        
        Pulse([1], :RZ, 17.0, 18.0, γ),
        
        Pulse([1], :RX, 18.0, 19.0, π/2),
        Pulse([3], :X1r, 19.0, 20.0, π),
        Pulse([1], :X1r, 20.0, 21.0, 2π),
        Pulse([3], :X1r, 21.0, 22.0, π),
        Pulse([1], :RX, 22.0, 23.0, π/2),
        
        # ========== 对原子4的 ZZ(γ) 门 ==========
        Pulse([1], :RX, 23.0, 24.0, π/2),
        Pulse([4], :X1r, 24.0, 25.0, π),
        Pulse([1], :X1r, 25.0, 26.0, 2π),
        Pulse([4], :X1r, 26.0, 27.0, π),
        Pulse([1], :RX, 27.0, 28.0, π/2),
        
        Pulse([1], :RZ, 28.0, 29.0, γ),
        
        Pulse([1], :RX, 29.0, 30.0, π/2),
        Pulse([4], :X1r, 30.0, 31.0, π),
        Pulse([1], :X1r, 31.0, 32.0, 2π),
        Pulse([4], :X1r, 32.0, 33.0, π),
        Pulse([1], :RX, 33.0, 34.0, π/2),
        
        # ========== 最后一层 RX(β) 在所有比特 ==========
        Pulse([1,2,3,4], :RX, 34.0, 35.0, β),
    ]

    H_buf = zeros(ComplexF64,3^Num_atoms, 3^Num_atoms)
    function Equation(dpsi, psi, p, t)
        pulses, basis, H_buf = p 
        build_H!(t, pulses, basis, H_buf)
        mul!(dpsi, H_buf, psi)
        lmul!(-im, dpsi)
    end

    t0 = time()
    tspan = (0,τ)
    alg = Tsit5()
    p_params = (pulses, basis, H_buf)
    prob = ODEProblem(Equation, psi0, (0.0, τ), p_params)
    println("Solving Equation...")
    @time sol = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)


    final_psi = sol.u[end]
    probs = abs2.(final_psi)
    return final_psi, probs
end


function scan_parameters(γ_range, β_range, Num_atoms,psi0)
    # 存储结果：γ, β, 以及每个最终态的概率
    results = []
    
    for γ in γ_range
        for β in β_range
            println("Testing γ=$γ, β=$β")
            im,re = QAOA2(γ, β,psi0)
            probs = re
            # 将概率向量转换为一行数据
            row = vcat([γ, β], probs)
            push!(results, row)
        end
    end
    
    # 构建列名
    col_names = vcat(["gamma", "beta"], ["state_$i" for i in 1:3^Num_atoms])
    
    # 转换为 DataFrame
    df = DataFrame(reshape(vcat(results...), length(col_names), length(results))', col_names)
    
    return df
end

# # ===============================
# # 1. 扫描 p=1 参数空间，寻找使 state_14 和 state_28 同时较高的 γ, β
# # ===============================
# γ_range_p1 = range(0, 2π, length=15)   # 扩大范围到 2π，增加分辨率
# β_range_p1 = range(0, 2π, length=15)

#初始态 |0000>
psi0_initial = zeros(ComplexF64, 3^Num_atoms)
psi0_initial[state_index([0,0,0,0], Num_atoms)] = 1

# println("开始扫描 p=1 参数空间...")
# results_p1 = scan_parameters(γ_range_p1, β_range_p1, Num_atoms, psi0_initial)
# CSV.write(joinpath(data_path, "QAOA_p1_scan.csv"), results_p1)

# # 找出使 state_14 + state_28 最大的参数
# best_idx = argmax(results_p1.state_14 .* results_p1.state_28)
# γ1_opt = results_p1.gamma[best_idx]
# β1_opt = results_p1.beta[best_idx]
# println("p=1 最优参数: γ = $γ1_opt, β = $β1_opt")
# println("此时 state_14 = $(results_p1.state_14[best_idx]), state_28 = $(results_p1.state_28[best_idx])")

# # 绘制 p=1 的热力图
# γ_vals_p1 = sort(unique(results_p1.gamma))
# β_vals_p1 = sort(unique(results_p1.beta))
# nγ_p1 = length(γ_vals_p1)
# nβ_p1 = length(β_vals_p1)

# for (state_name, state_col) in [("state_14", "state_14"), ("state_28", "state_28")]
#     prob_matrix = reshape(results_p1[!, state_col], nγ_p1, nβ_p1)
#     heatmap(γ_vals_p1, β_vals_p1, prob_matrix',
#         xlabel="γ", ylabel="β",
#         title="P=1: Probability of $state_name",
#         color=:viridis)
#     savefig(joinpath(data_path, "p1_$(state_name)_heatmap.png"))
# end

# # ===============================
# # 2. 用选出的最优参数运行第一次 QAOA，得到 psi_p1
# # ===============================
# psi_p1, prob_p1 = QAOA(γ1_opt, β1_opt, psi0_initial)
psi_p1, prob_p1 = QAOA(1.346, 4.487, psi0_initial)
# # 可选：保存 p=1 最优参数下的概率分布图
# labels = [index_to_state(i, Num_atoms) for i in 1:3^Num_atoms]
# mask = prob_p1 .> 0.01
# filtered_probs = prob_p1[mask]
# filtered_labels = labels[mask]
# n = length(filtered_labels)
# bar(1:n, filtered_probs, 
#     legend=false, 
#     xrotation=60, 
#     ylabel="Probability", 
#     title="p=1, γ=$γ1_opt, β=$β1_opt",
#     xticks=(1:n, filtered_labels),
#     size=(800, 600))
# savefig(joinpath(data_path, "p1_optimal_distribution.png"))

# ===============================
# 3. 扫描 p=2 参数空间（以 psi_p1 为初态）
# ===============================
# γ_range_p2 = range(0, 2π, length=15)   # 可以沿用原来的范围或扩大到 2π
# β_range_p2 = range(0, 2π, length=15)

# results_p2 = scan_parameters(γ_range_p2, β_range_p2, Num_atoms, psi_p1)
# CSV.write(joinpath(data_path, "QAOA_p2_scan.csv"), results_p2)

# # 绘制 p=2 的热力图
# γ_vals_p2 = sort(unique(results_p2.gamma))
# β_vals_p2 = sort(unique(results_p2.beta))
# nγ_p2 = length(γ_vals_p2)
# nβ_p2 = length(β_vals_p2)

# for (state_name, state_col) in [("state_14", "state_14"), ("state_28", "state_28")]
#     prob_matrix = reshape(results_p2[!, state_col], nγ_p2, nβ_p2)
#     heatmap(γ_vals_p2, β_vals_p2, prob_matrix',
#         xlabel="β", ylabel="γ",
#         title="P=2: Probability of $state_name",
#         color=:viridis)
#     savefig(joinpath(data_path, "p2_$(state_name)_heatmap.png"))
# end

# println("所有结果已保存至: $data_path")

function Plot(γ,β)
    _,probs = QAOA2(γ,β,psi_p1)
    labels = [index_to_state(i,Num_atoms) for i in 1:3^Num_atoms]
    mask = probs .> 0.01
    filtered_probs = probs[mask]
    filtered_labels = labels[mask]
    n = length(filtered_labels)
    bar(1:n, filtered_probs, 
        legend=false, 
        xrotation=60, 
        ylabel="Probability", 
        title="γ=$γ,β=$β",
        xticks=(1:n, filtered_labels),
        size=(1000, 400),
        xtickfontsize=12,
        ytickfontsize=12,
        xlabelfontsize=14,
        ylabelfontsize=14,
        bottom_margin=10Plots.mm,
        left_margin=5Plots.mm,
    )
end


function diagram(n)
    df = CSV.read(joinpath(data_path, "QAOA_p1_scan.csv"), DataFrame)
    γ_vals = sort(unique(df.gamma))
    β_vals = sort(unique(df.beta))
    nγ = length(γ_vals)
    nβ = length(β_vals)
    #14:0111  28:1000
    state_col = "state_$n"

    prob_matrix = reshape(df[!, state_col], nγ, nβ)
    
    # 将坐标值转换为 π 的倍数
    γ_vals_pi = γ_vals ./ π
    β_vals_pi = β_vals ./ π
    str = index_to_state(n, Num_atoms)
    
    # 定义刻度位置和标签
    tick_positions = [0, π/2, π, 3π/2, 2π] ./ π  # 除以π后得到: 0, 0.5, 1, 1.5, 2
    tick_labels = ["0", "π/2", "π", "3π/2", "2π"]
    
    heatmap(γ_vals_pi, β_vals_pi, prob_matrix',
        xlabel="γ", 
        ylabel="β",
        title="Probability of |$str>",
        color=:viridis,
        xticks=(tick_positions, tick_labels),
        yticks=(tick_positions, tick_labels),
        xtickfontsize=12,
        ytickfontsize=12,
        xlabelfontsize=14,
        ylabelfontsize=14,
        titlefontsize=16,
        right_margin=5Plots.mm,
    )
end