using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads
using GRAPE
using QuantumControl.Functionals: J_T_sm  # square-modulus functional
using QuantumPropagators: ExpProp  # propagation method: matrix exponentiation

τ = 3;
tf1 = 0.25 * τ ;
tf2 = 0.75 * τ;
tf3 = τ;
ΩB = 2pi * 60
ΩR = 2pi * 36
Δm = 2pi * 560;
Ω0 = (ΩB * ΩR) / (2 * Δm)
tf0 = pi/(2*Ω0)
c6 = 5517711.009961534
data_path = "H:\\DATA\\qaoa"
aux_atoms = []
TimePoint = 0.01
points = [[0,0],[-6*sqrt(3),-6],[-6*sqrt(3),6],[12,0]]
w(i,j) = c6/(4*((points[i][1]-points[j][1])^2+(points[i][2]-points[j][2])^2)^3)
Num_atoms = length(points)
function Δt(t,Δf) 
    Δi = 2pi * -6;
    a= (Δf+Δi)/(6tf1^3)
    b=(-7Δi-Δf)/(6tf1)
    c=Δi
    if t < tf1
        return Δi
    elseif tf1 <= t < tf2
        return a*(t-tf1)^3+b*(t-tf1)+c
    elseif tf2 <= t <= tf3
        return Δf
    else
        return 0
    end
end
function Ωt(t)
    if t<tf0 
        return Ω0
    else
        return 0
    end
end
# 预计算单体 Kronecker 积基矩阵（不随 t, R, Δf 变化）
function precompute_single_body_bases()
    I2 = ComplexF64[1 0;0 1]
    # σx 基: H0 的非对角部分 [0 0.5; 0.5 0]
    X_half = ComplexF64[0 0.5; 0.5 0]
    Y_half = ComplexF64[0 -0.5im; 0.5im 0]
    # n 基: H0 的对角部分 [0.5 0; 0 -0.5]
    Z_half = ComplexF64[0.5 0; 0 -0.5]
    X_bases = Matrix{ComplexF64}[]  # Ωt(t) 的系数矩阵
    Y_bases = Matrix{ComplexF64}[]
    Δ_bases = Matrix{ComplexF64}[]  # Δt(t) 的系数矩阵
    for i=1:Num_atoms
        term_X = fill(I2, Num_atoms)
        term_X[i] = X_half
        push!(X_bases, reduce(kron, term_X))
        term_Y = fill(I2, Num_atoms)
        term_Y[i] = Y_half
        push!(Y_bases, reduce(kron, term_Y))
        term_n = fill(I2, Num_atoms)
        term_n[i] = Z_half
        push!(Δ_bases, reduce(kron, term_n))
    end
    return X_bases,Y_bases, Δ_bases
end
if !@isdefined(X_bases)
    const X_bases,Y_bases, Δ_bases = precompute_single_body_bases()
end
# 预计算相互作用项（只依赖 R，不依赖 t）
function precompute_H_int()
    I2 = ComplexF64[1 0;0 1]
    #用于判断哪个状态被记入：
    # n_1 = ComplexF64[0 1;0 0]
    # n_2 = ComplexF64[0 0;1 0]
    Z = ComplexF64[1 0;0 -1]
    H_int = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
    for i=1:Num_atoms
        term = fill(I2, Num_atoms)
        term[i] = Z-I2
        for j=i+1:Num_atoms
            term1 = term[:]
            term1[j] = Z-I2
            H_int += w(i,j)*reduce(kron, term1)
        end
    end
    return H_int
end
# 快速 Hamiltonian：只做标量乘法和矩阵加法
function Hamiltonian_fast(t, Δf, H_int, H_buf,ϕ)
    ω = ComplexF64(Ωt(t))
    δ = ComplexF64(Δt(t, Δf)) 
    fill!(H_buf, 0.0)
    for i=1:Num_atoms
        wij =0
        for j = 1:Num_atoms
            if i != j 
                wij+=w(i,j)
            end
        end
        H_buf .+= ω .* (X_bases[i]*cos(ϕ) - Y_bases[i]*sin(ϕ)) .+ δ .* Δ_bases[i]
        # X_bases included 1/2, also Y_bases,Δ_bases
    end
    H_buf .+= H_int
    return H_buf
end
function Solve_equation(R,Δf)
    H_int = precompute_H_int()
    H_buf = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
    function Equation(dpsi, psi, p, t)
        Hamiltonian_fast(t, Δf, H_int, H_buf,-pi/2)
        dpsi .= -im .* (H_buf * psi)
    end
    psi0 = zeros(ComplexF64,2^Num_atoms)
    psi0[1] = 1
    tspan = (0,τ)
    prob = ODEProblem(Equation,psi0,tspan)
    alg = Tsit5()
    return solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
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
#输出各态的号码
function showdict()
    string1 = Create_x(Num_atoms)
    string2 = Int[]
    for i in 0:2^Num_atoms-1 push!(string2, i+1) end
    d2 = Dict(zip(string1,string2))
    for k in sort(collect(keys(d2))) println(k, " => ", d2[k]) end
end
if !@isdefined(print_lock)
    const print_lock = ReentrantLock()
end
function Savecsv(R,Δf)
    f = Δf/Ω0
    lock(print_lock) do
        println("[Thread $(Threads.threadid())] Solving: R=$(R), Δf=$(f)Ω0...")
    end
    t0 = time()
    df = Solve_equation(R,Δf)
    CSV.write("$data_path\\$(R)_$(f)Ω0.csv",df)
    lock(print_lock) do
        println("[Thread $(Threads.threadid())] Done: R=$(R), Δf=$(f)Ω0  ($(round(time()-t0,digits=1))s)")
    end
end
#检查点的位置和权重
function check_points()
    fig = plot(aspect_ratio=1)
    point_s = points(1)
    x_coords = [p[1] for p in point_s]
    y_coords = [p[2] for p in point_s]
    number = [(x_coords[i], y_coords[i]-0.5, text(string(i), 15, :black, :center)) for i in 1:Num_atoms]
    #weight = [(x_coords[i]+0.8, y_coords[i], text(Δf[i]/2pi, 10, :red, :center)) for i in 1:Num_atoms]
    scatter!(fig, x_coords, y_coords)
    annotate!(fig,number)
    #annotate!(fig,weight)
    display(fig)
end
#对数据处理并绘图
function plottime()
    sol = CSV.read("$data_path\\5.74_0.0Ω0.csv", DataFrame,header=1)
    sol_time = TranstoTime(sol,τ)
    # #删除量子线非AF的情况(在偶数量子线中有效)
    num_g = num_r = 0
    for i = length(sol_time.state):-1:1
        for j in aux_atoms
            if sol_time.state[i][j] == 'g' num_g+=1 else num_r+=1
            end
        end
        if num_g != num_r
            delete!(sol_time, i)
        end
        num_g = num_r = 0
    end
    #选择概率大于0.05的态绘图
    df_selected = filter(row -> row.probability > 0.05, sol_time)
    bar(df_selected.probability,ylims=[0,1],xrotation=60,xticks=(1:length(df_selected.state),df_selected.state))
end 
#提取所有数据的最终时间，记录到新csv
function total_csv()
    df = DataFrame()
    Nstep = 20
    for i = 2:Nstep
        R = (8 *(i-1)/(Nstep-1))+5.5
        for j = 1:Nstep
            Δf = ((20*(j-1))/(Nstep-1)-5)Ω0
            # Savecsv(R,Δf)
            f = Δf/Ω0
            sol = CSV.read("$data_path\\$(R)_$(f)Ω0.csv", DataFrame,header=1)
            X = c6/(R^6*Ω0)
            Y = f
            probabilities = abs.(parse.(ComplexF64,Vector(sol[301,2:end])))
            num_states = length(probabilities)
            col_names = ["X", "Y", ["prob_$i" for i in 1:num_states]...]
            df_single = DataFrame([(X, f, probabilities...)], col_names)
            append!(df,df_single)
        end
    end
    CSV.write("$data_path\\total2.csv",df)
end
#扫描区域
function getphase()
    Nstep = 20
    # 展平双重循环为任务列表
    tasks = Tuple{Float64,Float64}[]
    for i = 2:Nstep
        R = (8 *(i-1)/(Nstep-1))+5.5
        for j = 1:Nstep
            Δf = ((20*(j-1))/(Nstep-1)-5)Ω0
            push!(tasks, (R, Δf))
        end
    end
    println("Total tasks: $(length(tasks)), using $(Threads.nthreads()) threads")
    Threads.@threads for k in eachindex(tasks)
        R, Δf = tasks[k]
        Savecsv(R, Δf)
    end
    println("All done!")
end

# R = 5.74
# Δf = 4Ω0
# # Savecsv(R,Δf)
# df = DataFrame(precompute_H_int(R),:auto)
# CSV.write("$data_path\\Hc.csv",df)
# plottime()
