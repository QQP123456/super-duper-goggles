using CSV
using DataFrames
using Bloqade
using Graphs
using NetworkLayout
using Plots
using QuantumPropagators.Shapes: flattop
using Interpolations

# Read and process CSV data
delta_csv = CSV.read("H:\\DATA\\qaoa\\delta\\times2pi\\R8_Delta-6.0_6.0_delta.csv", DataFrame)
omega_csv = CSV.read("H:\\DATA\\qaoa\\delta\\times2pi\\R8_Delta-6.0_6.0_omega_re.csv", DataFrame)
timestep = delta_csv[:, "t"]
deltastep = delta_csv[:, "delta"]
freqstep = omega_csv[:, "omega_re"]

function Create_x(n)
    string1 = String[]
    for i in 0:2^n-1
        # Reverse the binary string to match Bloqade's left-to-right ordering
        add = reverse(lpad(string(i, base=2), n, '0'))
        string2 = replace(add, '0' => 'g', '1' => 'r')
        push!(string1, string2)
    end
    return string1
end
#输出各态的号码（按Bloqade从左到右顺序）
function showdict(n_atoms)
    states = Create_x(n_atoms)
    for i = 1:length(states)
        println("$(states[i]) => $i")
    end
end


τ = 3.0
# Define shape functions
Ω_shape(t) = flattop(t, T=τ, t_rise=0.15) 
function Δ_shape()
    times = [0.0, 0.15, τ-0.15, τ]
    values = [-1, -1,1, 1]
    interp = linear_interpolation(times, values, extrapolation_bc=Line())
    return t -> interp(t)
end

# Apply shape functions to pulse amplitudes
delta_func = Δ_shape().(timestep) .* deltastep
omega_func = Ω_shape.(timestep) .* freqstep

# Create piecewise linear waveforms
wf = piecewise_linear(;clocks=timestep, values=omega_func)
deltaf = piecewise_linear(;clocks=timestep, values=delta_func)
ax1 = Plots.plot(timestep,omega_func;title = "Ω↓", legend = false)
ax2 = Plots.plot(timestep,delta_func;title = "Δ↓", legend = false)
Num_atoms = 7
# Graph initialization
g = SimpleGraph(Num_atoms)
edge_list = [(1,2),(2,3),(2,5),(4,5),(5,6),(3,6),(6,7)]
for (u, v) in edge_list
    add_edge!(g, u, v)
end
layout = Spring(
    C = 8,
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

# f,ax,p = graphplot(g, layout=layout)
# ax.aspect = DataAspect();f 
points = layout(g)
display(wf)

R = norm(points[1]-points[2])  # Calculate nearest neighbor distance

atom_positions = [(p[1], p[2]) for p in points]
atoms = AtomList(atom_positions)

h1 = rydberg_h(atoms; Δ = deltaf, Ω=wf)

reg = zero_state(length(atoms));
prob = SchrodingerProblem(reg, τ, h1) 
emulate!(prob)


# 使用动态生成的状态标签
# 计算概率
probs = abs2.(statevec(reg))

# 保留大于等于0.02的索引和值
keep_indices = findall(probs .>= 0.02)
keep_probs = probs[keep_indices]
keep_labels = Create_x(Num_atoms)[keep_indices]

# 绘图
ax3 = Plots.bar(keep_probs,
    xticks=(1:length(keep_labels), keep_labels),
    xrotation=60,
)
leftplot = Plots.plot(ax1,ax2,layout = (2,1))

# dt = DataFrame(h_m,:auto)
# CSV.write("H:\\DATA\\Hamiltonian(1)Bloqade_int.csv",dt)



Plots.plot(leftplot,ax3, layout=(1,2), size=(1200,800),bottom_margin=20Plots.mm,)
