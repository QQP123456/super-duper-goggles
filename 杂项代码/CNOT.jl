using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads
using PyCall
arc = pyimport("arc")


function Calculate_C6()
    
    Atom1 = arc.Rubidium87();
    n1=70;  #principal quantum number of the first atom
    l1=0; #orbital angular momentum for the first atom
    j1=0.5;   #total angular momentum for the first atom
    m1=-0.5; #projection of the total angular momentum on z-axis for the first atom

    Atom2 = arc.Rubidium87();
    n2=70;  #principal quantum number of the second atom
    l2=0; #orbital angular momentum for the second atom
    j2=0.5;   #total angular momentum for the second atom
    m2=-0.5; #projection of the total angular momentum on z-axis for the second atom

    calc = arc.PairStateInteractions(
        Atom1,
        n1, l1, j1,
        n2, l2, j2,
        m1, m2,
        s=0.5,
        atom2=Atom2,
        s2=0.5
    );

    theta=pi/2;
    phi=0;
    dn = 2; 
    dl = 2;
    deltaMax = 25e9 

    return 2pi*10^3*abs(calc.getC6perturbatively(theta,phi, dn, deltaMax));
end


τ = 5;
ΩB = 2pi * 60
ΩR = 2pi * 36
Δm = 2pi * 560;
Ω0 = (ΩB * ΩR) / (2 * Δm)
data_path = "H:\\DATA\\CNOT"
if !isdir(data_path) mkpath(data_path) end
TimePoint = 0.01
c6 = Calculate_C6()
points = [[0.0,0.0],[5.0,0.0]]


Num_atoms = length(points)
# ======== Pre-compute the basis matrix ========
function precompute_single_body_bases(Num_atoms)
    I3 = ComplexF64[1 0 0; 0 1 0; 0 0 1]
    X01 = ComplexF64[0 0.5 0; 0.5 0 0; 0 0 0]
    X0r = ComplexF64[0 0 0.5; 0 0 0; 0.5 0 0]
    X1r = ComplexF64[0 0 0; 0 0 0.5; 0 0.5 0]
    XΔ  = ComplexF64[0 0 0; 0 0 0; 0 0 1]

    X01_bases = Matrix{ComplexF64}[]
    X0r_bases = Matrix{ComplexF64}[]
    X1r_bases = Matrix{ComplexF64}[]
    Δ_bases  = Matrix{ComplexF64}[]

    for i in 1:Num_atoms
        ops_X01 = fill(I3, Num_atoms)
        ops_X01[i] = X01
        push!(X01_bases, reduce(kron, ops_X01))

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

    return X01_bases, X0r_bases, X1r_bases, Δ_bases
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
                op = if pulse.transition == :X01
                    basis.X01[i]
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

function state_index(s1::Int, s2::Int)
    return 1 + s1 * 3 + s2
end
function index_to_state(idx::Int)
    idx -= 1
    s2 = idx % 3
    s1 = idx ÷ 3
    ch(d) = d == 0 ? '0' : d == 1 ? '1' : 'r'
    return ch(s1) * ch(s2)
end
# ===============================================================
# ===============================================================
# ===============================================================
# ===============================================================
# ===============================================================

X01_tmp, X0r_tmp, X1r_tmp, Δ_tmp = precompute_single_body_bases(Num_atoms)
H_int_tmp = precompute_H_int(Δ_tmp)
basis = BasisSet(X01_tmp, X0r_tmp, X1r_tmp, Δ_tmp, H_int_tmp)

pulses = [
    Pulse([2], :X01, 0.0,  1.0,  π/2,),
    Pulse([1], :X1r, 1.0,  2.0,  π,),
    Pulse([2], :X1r, 2.0,  3.0,  2π,),
    Pulse([1], :X1r, 3.0,  4.0,  π,),
    Pulse([2], :X01, 4.0,  5.0,  π/2,)
]

H_buf = zeros(3^Num_atoms, 3^Num_atoms)
function Equation(dpsi, psi, p, t)
    pulses, basis, H_buf = p 
    build_H!(t, pulses, basis, H_buf)
    mul!(dpsi, H_buf, psi)
    lmul!(-im, dpsi)
end

# psi0 = zeros(ComplexF64,3^Num_atoms)
# psi0[state_index(1,0)] = 1
# t0 = time()
# tspan = (0,τ)
# alg = Tsit5()
# p_params = (pulses, basis, H_buf)
# prob = ODEProblem(Equation, psi0, (0.0, τ), p_params)
# sol = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)

# final_psi = sol.u[end]
# probs = abs2.(final_psi)
# labels = [index_to_state(i) for i in 1:9]
# bar(labels, probs, legend=false, xrotation=60, ylabel="Probability")


computational_inputs = [
    (0,0, "|00⟩"),
    (0,1, "|01⟩"),
    (1,0, "|10⟩"),
    (1,1, "|11⟩")
]

num_states = length(computational_inputs)
output_matrix = zeros(num_states, num_states) 

for (i, (s1, s2, _)) in enumerate(computational_inputs)
    psi0 = zeros(ComplexF64, 3^Num_atoms)
    psi0[state_index(s1, s2)] = 1
    
    prob = ODEProblem(Equation, psi0, (0.0, τ), p_params)
    sol = solve(prob, alg; saveat=TimePoint, reltol=1e-12, abstol=1e-12)
    
    for (j, (out_s1, out_s2, _)) in enumerate(computational_inputs)
        output_matrix[i, j] = abs2(sol.u[end][state_index(out_s1, out_s2)])
    end
end

# ===============================================================
# 画热力图
# ===============================================================
labels = [label for (_, _, label) in computational_inputs]
custom_cmap = cgrad([:white, :lightblue, :navy], [0, 0.5, 1])
heatmap(
    1:num_states, 
    1:num_states,
    output_matrix,
    title = "H-Cz CNOT",
    xlabel = "Output",
    ylabel = "Input",
    xticks = (1:num_states, labels),
    yticks = (1:num_states, labels),
    color = custom_cmap,
    clims = (0, 1),
    aspect_ratio = :equal,
    size = (500, 500)
)

savefig(joinpath(data_path, "truth_table.png"))

# ===============================================================
# 脉冲时序图 
# ===============================================================

p1 = plot(
    title = "Control atom pulse",
    xlabel = "Time (μs)",
    xlims = (0, 5.0),
    ylims = (0, 2π + 0.5),
    grid = true,
    size = (800, 300),
    legend = :topright,
    yticks = ([0, π, 2π], ["0", "π", "2π"]),
    framestyle = :box    
)

p2 = plot(
    title = "Target atom pulse",
    xlabel = "Time (μs)",
    xlims = (0, 5.0),
    ylims = (0, 2π + 0.5),
    grid = true,
    size = (800, 300),
    legend = :topright,
    yticks = ([0, π, 2π], ["0",  "π", "2π"]),
    framestyle = :box    
)
# 扫描所有脉冲
for pulse in pulses
    t_start = pulse.t_start
    t_end = pulse.t_end
    area = pulse.area
    t_mid = (t_start + t_end) / 2

    if pulse.atom[1] == 1
        plot!(p1, [t_start, t_start, t_end, t_end], 
              [0, area, area, 0],
              fillrange = 0, fillalpha = 0.3,
              linewidth = 2, color = :blue,
              label = false
            )
    elseif pulse.atom[1] == 2
        plot!(p2, [t_start, t_start, t_end, t_end], 
              [0, area, area, 0],
              fillrange = 0, fillalpha = 0.3,
              linewidth = 2, color = :red,
              label = false
            )
    end
end

# 添加分隔线到两个图
for t in [1.0, 2.0, 3.0, 4.0]
    vline!(p1, [t], line=(:gray, 0.5, :dash), label=false)
    vline!(p2, [t], line=(:gray, 0.5, :dash), label=false)
end

combined_plot = plot(p1, p2, layout = (2, 1), size = (800, 600))
savefig(combined_plot, joinpath(data_path, "atoms_pulses.png"))
display(combined_plot)

