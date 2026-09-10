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
data_path = "D:\\Desktop\\DATA"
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
# =========================================================================
#  QAOA 电路统一构造 + 一次性连续演化 (p 层, 中间不测量/不断开)
#
#  时序约定(与原来手写的 QAOA 第一层完全一致):
#    第 1 层开头是 RY(π/2) 初始叠加层;  之后各层不再重复
#    每层 = 3 条 ZZ(γ) 门(每条占 11 个时间单位) + 全比特 RX(β)
#    层与层首尾相接, 不插入额外空档 → 真正的“两层连成一段演化”
#  只有需要“查看第一层结束时的状态”时, 才用 qaoa_run 保留完整 sol。
# =========================================================================

# 单条 ZZ(γ): 控制位=原子1, 目标位=target, 从 t0 开始, 占 11 个时间单位
# 分解 CNOT·RZ(γ)|1·CNOT, CNOT 用里德伯脉冲实现 (同原代码 5+1+5 结构)
function zz_pulses(t0, target, γ)
    [
        Pulse([1],       :RX,  t0,     t0+1,   π/2),
        Pulse([target],  :X1r, t0+1,   t0+2,   π),
        Pulse([1],       :X1r, t0+2,   t0+3,   2π),
        Pulse([target],  :X1r, t0+3,   t0+4,   π),
        Pulse([1],       :RX,  t0+4,   t0+5,   π/2),

        Pulse([1],       :RZ,  t0+5,   t0+6,   γ),

        Pulse([1],       :RX,  t0+6,   t0+7,   π/2),
        Pulse([target],  :X1r, t0+7,   t0+8,   π),
        Pulse([1],       :X1r, t0+8,   t0+9,   2π),
        Pulse([target],  :X1r, t0+9,   t0+10,  π),
        Pulse([1],       :RX,  t0+10,  t0+11,  π/2),
    ]
end

# 把 p 个 (γ,β) 层拼成一条连续脉冲序列, 返回 (pulses, 总时长 T)
function qaoa_circuit(rounds::Vector{Tuple{Float64,Float64}})
    pulses = Pulse[]
    t = 0.0
    for (k, (γ, β)) in enumerate(rounds)
        if k == 1                       # 只有第一层需要初始均匀叠加
            push!(pulses, Pulse([1,2,3,4], :RY, t, t+1, π/2)); t += 1.0
        end
        for j in 2:Num_atoms            # 叶子 2,3,4: 三条边 (1,j)
            append!(pulses, zz_pulses(t, j, γ)); t += 11.0
        end
        push!(pulses, Pulse([1,2,3,4], :RX, t, t+1, β));  t += 1.0
    end
    return pulses, t
end

# 对整条电路做一次含时薛定谔演化, 返回完整解 sol (可查任意中间时刻)
function qaoa_run(rounds::Vector{Tuple{Float64,Float64}}, psi0; saveat=TimePoint)
    pulses, T = qaoa_circuit(rounds)
    H_buf = zeros(ComplexF64, 3^Num_atoms, 3^Num_atoms)
    function Equation(dpsi, psi, p, t)
        pulses, basis, H_buf = p
        build_H!(t, pulses, basis, H_buf)
        mul!(dpsi, H_buf, psi)
        lmul!(-im, dpsi)
    end
    prob = ODEProblem(Equation, psi0, (0.0, T), (pulses, basis, H_buf))
    println("Solving ", length(rounds), "-layer QAOA (T=$T)...")
    @time return solve(prob, Tsit5(); saveat=saveat, reltol=1e-12, abstol=1e-12)
end

# 便捷入口: 返回 (末态向量, 末态概率)
qaoa_p1(γ, β, psi0; saveat=TimePoint) = begin
    sol = qaoa_run([(Float64(γ), Float64(β))], psi0; saveat=saveat)
    (sol.u[end], abs2.(sol.u[end]))
end
qaoa_p2(γ1, β1, γ2, β2, psi0; saveat=TimePoint) = begin
    sol = qaoa_run([(Float64(γ1), Float64(β1)), (Float64(γ2), Float64(β2))], psi0; saveat=saveat)
    (sol.u[end], abs2.(sol.u[end]))
end

# sol 在任意时刻 t 的概率 (例: 查看第一层结束时 probs_at(sol, 35))
probs_at(sol, t) = abs2.(sol.u[argmin(abs.(sol.t .- t))])

# =========================================================================
#  参数扫描 + 画图   (run 约定: run(γ, β) -> (末态向量, 末态概率))
# =========================================================================
function scan_parameters(run, γ_range, β_range)
    results = []
    for γ in γ_range, β in β_range
        _, probs = run(γ, β)
        push!(results, vcat(γ, β, probs))
    end
    col_names = vcat(["gamma", "beta"], ["state_$i" for i in 1:3^Num_atoms])
    DataFrame(reshape(vcat(results...), length(col_names), length(results))', col_names)
end

# 末态概率柱状图 (过滤掉低于 thr 的态)
function plot_probs(probs; title="", thr=0.01)
    keep = findall(>(thr), probs)
    bar(1:length(keep), probs[keep],
        legend=false, xrotation=60,
        ylabel="Probability", title=title,
        xticks=(1:length(keep), [index_to_state(i, Num_atoms) for i in keep]),
        size=(1000, 400),
        xtickfontsize=12, ytickfontsize=12,
        xlabelfontsize=14, ylabelfontsize=14,
        bottom_margin=10Plots.mm, left_margin=5Plots.mm)
end

# 某态在 (γ,β) 网格上的概率热图, 数据来自 scan_parameters (坐标以 π 为单位)
function plot_heatmap(df, state_idx)
    γs = sort(unique(df.gamma)); βs = sort(unique(df.beta))
    M = reshape(df[!, "state_$state_idx"], length(γs), length(βs))
    ticks = [0, 0.5, 1, 1.5, 2]
    heatmap(γs ./ π, βs ./ π, M',
        xlabel="γ", ylabel="β",
        title="P(|$(index_to_state(state_idx, Num_atoms))>)",
        color=:viridis,
        xticks=(ticks, ["0", "π/2", "π", "3π/2", "2π"]),
        yticks=(ticks, ["0", "π/2", "π", "3π/2", "2π"]),
        xtickfontsize=12, ytickfontsize=12,
        xlabelfontsize=14, ylabelfontsize=14, titlefontsize=16,
        right_margin=5Plots.mm)
end

# =========================================================================
#  使用示例 (重演化较慢, p=2 / 扫描按需取消注释)
# =========================================================================
# 初始态 |0000>
psi0_initial = zeros(ComplexF64, 3^Num_atoms)
psi0_initial[state_index([0,0,0,0], Num_atoms)] = 1

# p=1 单层(含初始叠加), 即原来的 QAOA
psi_p1, prob_p1 = qaoa_p1(1.346, 4.487, psi0_initial)
plot_probs(prob_p1; title="p1", thr=0.01)
# p=2: 两层连成一段演化, 参数 (γ1,β1,γ2,β2)
# psi_p2, prob_p2 = qaoa_p2(1.346, 4.487, 0.3, 0.3, psi0_initial)
# plot_probs(prob_p2; title="QAOA p=2")

# 查看第一层结束 (t=35) 时的状态:
# sol2 = qaoa_run([(1.346, 4.487), (0.3, 0.3)], psi0_initial)
# plot_probs(probs_at(sol2, 35); title="after layer 1 (t=35)")

# p=1 参数扫描 → 存 CSV + 画 state_14 (|0111>) 的热图:
# γr = range(0, 2π, length=15); βr = range(0, 2π, length=15)
# df = scan_parameters((γ, β) -> qaoa_p1(γ, β, psi0_initial), γr, βr)
# CSV.write(joinpath(data_path, "QAOA_p1_scan.csv"), df)
# plot_heatmap(df, state_index([0,1,1,1], Num_atoms))
