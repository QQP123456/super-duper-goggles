using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using NetworkLayout
using Graphs
using CairoMakie
using GraphMakie
τ = 3;
tf1 = 0.25 * τ ;
tf2 = 0.75 * τ;
tf3 = τ;

c6 = 5517711.009961534
λ = 8
Fig_name = "MWS_K4"

Num_atoms = 4
g = SimpleGraph(Num_atoms)
edge_list = [(1,2),(2,3),(3,4),(4,2)]
for (u, v) in edge_list
    add_edge!(g, u, v)
end
layout = Spring(
    C = 5,
    initialtemp=2.0,
    pin=Dict(2=>(0.0,0.0)),
    initialpos=Dict(
        1=>(0.0,6.0),
        2=>(0.0,0.0),
        3=>(-3.0,-5.0),
        4=>(3.0,-5.0),
    ),
)
points = layout(g)
f,ax,p = graphplot(g, layout=layout)
ax.aspect = DataAspect();f

ΩB = 2pi * 60
ΩR = 2pi * 36
Δm = 2pi * 560;
Ω0 = (ΩB * ΩR) / (2 * Δm)
aux_atoms = []
TimePoint = 0.01

Δf= [6Ω0,6Ω0,6Ω0,6Ω0]
function Δt(t,n) 
    Δi = 2pi * -6;
    a= (Δf[n]+Δi)/(6tf1^3)
    b=(-7Δi-Δf[n])/(6tf1)
    c=Δi
    if t < tf1
        return Δi
    elseif tf1 <= t < tf2
        return a*(t-tf1)^3+b*(t-tf1)+c
    elseif tf2 <= t <= tf3
        return Δf[n]
    else
        return 0
    end
end
function Ωt(t)


    if 0.3 <= t <= tf2
        return (Ω0)
    else
        return 0
    end
end
function Hamiltonian(t)
    dis(n,m) = norm(points[n] - points[m])
    H0 = Vector{Matrix{Float64}}(undef, Num_atoms)
    for i=1:Num_atoms
       H0[i] = [0 0.5Ωt(t); 0.5Ωt(t) -Δt(t,i)]
    end
    I = Float64[1 0;0 1]
    n = Float64[0 0;0 1]
    H1 = H_int = zeros(2^Num_atoms,2^Num_atoms)
    for i=1:Num_atoms
        term = fill(I,Num_atoms)
        term[i] = H0[i]
        H1 += reduce(kron,term)
    end
    for i=1:Num_atoms
        term = fill(I,Num_atoms)
        term[i] = n
        for j=i+1:Num_atoms
            term1 = term[:]
            term1[j] = n
            H_int += (c6/dis(i,j)^6)*reduce(kron,term1)
        end
    end
    return H1 + H_int
end
function Equation(dpsi,psi, p, t)
    dpsi .= -im * Hamiltonian(t) * psi
end
function Solve_equation(Equation)
    psi0 = zeros(ComplexF64,2^Num_atoms)
    psi0[1] = 1
    tspan = (0,τ)
    prob = ODEProblem(Equation,psi0,tspan)
    alg = Tsit5()
    return solve(prob,saveat=TimePoint,alg,reltol=1e-12, abstol=1e-12)
end
function TranstoState(sol)
    A = Iterators.flatten(sol.u)
    B = reshape(collect(A),:,length(sol.u))
    return transpose(B)
end
function TranstoTime(sol,t)
    a = round(Int,t/τ * length(sol.timestamp))
    states = Create_x(Num_atoms)
    probabilities = abs.(parse.(ComplexF64,Vector(sol[a,2:end])))
    df = DataFrame(state=states, probability=probabilities)
    return df
end
function Create_x(n)
    string1 = String[]
    for i in 0:2^n-1
        add = lpad(string(i, base=2), n, '0')
        string2 = replace(add, '0' => 'g', '1' => 'r')
        push!(string1, string2)
    end
    return string1
end
function fresh_csv()
    println("Solving the equation...")
    df = @time Solve_equation(Equation)
    CSV.write("H:\\DATA\\$(Fig_name)xxx.csv",df)
end
#检查点的位置和权重
function check_points()
    fig = plot()
    x_coords = [p[1] for p in points]
    y_coords = [p[2] for p in points]
    number = [(x_coords[i], y_coords[i]-0.5, text(string(i), 15, :black, :center)) for i in 1:length(points)]
    weight = [(x_coords[i]+0.8, y_coords[i], text(Δf[i]/2pi, 10, :red, :center)) for i in 1:length(points)]
    scatter!(fig, x_coords, y_coords)
    annotate!(fig,number)
    annotate!(fig,weight)
    display(fig)
end
#对数据处理并绘图
function plottime()
    sol = CSV.read("H:\\DATA\\$(Fig_name)xxx.csv", DataFrame,header=1)
    sol_time = TranstoTime(sol,τ)
    # #删除量子线非AF的情况(在偶数量子线中有效)
    # num_g = num_r = 0
    # for i = length(sol_time.state):-1:1
    #     for j in aux_atoms
    #         if sol_time.state[i][j] == 'g' num_g+=1 else num_r+=1
    #         end
    #     end
    #     if num_g != num_r
    #         delete!(sol_time, i)
    #     end
    #     num_g = num_r = 0
    # end 
    #选择概率大于0.05的态绘图
    # df_selected = filter(row -> row.probability > 0.05, sol_time)
    bar(abs2.(sol_time.probability),xrotation=60,xticks=(1:length(sol_time.state),sol_time.state))
end
println("loaded")
