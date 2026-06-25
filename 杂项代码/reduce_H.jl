using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads

τ = 3;
tf1 = 0.25 * τ ;
tf2 = 0.75 * τ;
tf3 = τ;
ΩB = 2pi * 60
ΩR = 2pi * 36
Δm = 2pi * 560;
Ω0 = (ΩB * ΩR) / (2 * Δm)
c6 = 5517711.009961534
Fig_name = "MWS_K4"
data_path = "H:/DATA/reduce/new"
aux_atoms = []
TimePoint = 0.01
function points(R)
    return [[0,-3R],[0,-2R],[0,-R],[0,0],[0,R],[0,2R],[0,3R]]
end
Num_atoms = length(points(1))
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

    if 0.3 <= t <= tf2
        return (Ω0)
    else
        return 0
    end
end
# 预计算单体 Kronecker 积基矩阵（不随 t, R, Δf 变化）
function precompute_single_body_bases()
    I2 = Float64[1 0;0 1]
    # σx 基: H0 的非对角部分 [0 0.5; 0.5 0]
    σx_half = Float64[0 0.5; 0.5 0]
    # n 基: H0 的对角部分 [0 0; 0 -1]
    n_neg = Float64[0 0; 0 -1]
    Ω_bases = Matrix{Float64}[]  # Ωt(t) 的系数矩阵
    Δ_bases = Matrix{Float64}[]  # Δt(t) 的系数矩阵
    for i=1:Num_atoms
        term_σ = fill(I2, Num_atoms)
        term_σ[i] = σx_half
        push!(Ω_bases, reduce(kron, term_σ))
        term_n = fill(I2, Num_atoms)
        term_n[i] = n_neg
        push!(Δ_bases, reduce(kron, term_n))
    end
    return Ω_bases, Δ_bases
end
if !@isdefined(Ω_bases)
    const Ω_bases, Δ_bases = precompute_single_body_bases()
end
# 预计算相互作用项（只依赖 R，不依赖 t）
function precompute_H_int(R)
    points0 = points(R)
    dis(n,m) = norm(points0[n] - points0[m])
    I2 = Float64[1 0;0 1]
    n_op = Float64[0 0;0 1]
    H_int = zeros(2^Num_atoms, 2^Num_atoms)
    for i=1:Num_atoms
        term = fill(I2, Num_atoms)
        term[i] = n_op
        for j=i+1:Num_atoms
            term1 = term[:]
            term1[j] = n_op
            H_int += (c6/dis(i,j)^6)*reduce(kron, term1)
        end
    end
    return H_int
end
# 快速 Hamiltonian：只做标量乘法和矩阵加法
function Hamiltonian_fast(t, Δf, H_int,H_reduced,H_buf,mark)
    ω = Ωt(t)
    δ = Δt(t, Δf)
    fill!(H_buf, 0.0)
    for i=1:Num_atoms
        H_buf .+= ω .* Ω_bases[i] .+ δ .* Δ_bases[i]
    end
    H_buf .+= H_int
    keep = [i for i in 1:2^Num_atoms if !(i in mark)]
    for j in 1:length(keep)
        @views H_reduced[:, j] .= H_buf[keep, keep[j]]
    end
    return H_reduced
end
if !@isdefined(print_lock)
    const print_lock = ReentrantLock()
end
#解方程并保存结果
function Solve_equation(R,Δf)
    #标记需要缩减的态，预分配2哈密顿量内存
    H_buf = zeros(2^Num_atoms, 2^Num_atoms)
    H_int = precompute_H_int(R)
    mark = Vector{Int}()
    max_v = H_int[4,4]
    for i =1:2^Num_atoms if H_int[i,i] > max_v push!(mark,i) end end
    N_keep = 2^Num_atoms - length(mark)
    H_reduced = zeros(N_keep,N_keep)
    #用缩减后的哈密顿量定义薛定谔方程
    #↓对于每一个哈密顿量运行好多次
    function Equation(dpsi, psi, p, t)
        Hamiltonian_fast(t, Δf, H_int,H_reduced,H_buf,mark)
        dpsi .= -im .* (H_reduced * psi)
    end
    #给初态
    psi0 = zeros(ComplexF64,N_keep)
    psi0[1] = 1
    tspan = (0,τ)
    prob = ODEProblem(Equation,psi0,tspan)
    alg = Tsit5()
    f = Δf/Ω0
    t0 = time()
    df = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
    CSV.write("$data_path\\$(R)_$(f)Ω0.csv",df)
    lock(print_lock) do
        println("[Thread $(Threads.threadid())] Done: R=$(R), Δf=$(f)Ω0  ($(round(time()-t0,digits=1))s)")
    end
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
    for k in sort(collect(keys(d2))) 
        println(k, " => ", d2[k]) 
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
    sol = CSV.read("$data_path\\5.7_2.0Ω0.csv", DataFrame,header=1)
    sol_time = TranstoTime(sol,τ)
    #删除量子线非AF的情况(在偶数量子线中有效)
    #需要标记辅助原子（目前只有一根量子线情况）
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
    
    # 第一步：扫描所有文件，找出最大态数
    println("正在扫描文件，找出最大态数...")
    max_states = 0
    
    for i = 2:Nstep
        R = (8 *(i-1)/(Nstep-1))+5.5
        for j = 1:Nstep
            Δf = ((20*(j-1))/(Nstep-1)-5)Ω0
            f = Δf/Ω0
            filename = "$data_path\\$(R)_$(f)Ω0.csv"
            
            if isfile(filename)
                sol = CSV.read(filename, DataFrame, header=1)
                num_states = size(sol, 2) - 1  # 减去time列
                if num_states > max_states
                    max_states = num_states
                    println("  发现新最大值: $max_states 在文件 $(R)_$(f)Ω0.csv")
                end
            else
                println("  警告: 文件 $filename 不存在")
            end
        end
    end
    
    println("\n最大态数: $max_states")
    println("开始合并数据...")
    
    # 第二步：读取所有文件，统一列数
    for i = 2:Nstep
        R = (8 *(i-1)/(Nstep-1))+5.5
        for j = 1:Nstep
            Δf = ((20*(j-1))/(Nstep-1)-5)Ω0
            f = Δf/Ω0
            filename = "$data_path\\$(R)_$(f)Ω0.csv"
            
            if isfile(filename)
                sol = CSV.read(filename, DataFrame, header=1)
                
                X = c6/(R^6*Ω0)
                Y = f
                
                # 获取概率数据（跳过time列）
                probabilities = abs.(parse.(ComplexF64, Vector(sol[301, 2:end])))
                current_num = length(probabilities)
                
                # 如果当前文件态数少于最大态数，补0
                if current_num < max_states
                    probabilities = vcat(probabilities, zeros(max_states - current_num))
                end
                
                # 创建列名
                col_names = ["X", "Y", ["prob_$k" for k in 1:max_states]...]
                df_single = DataFrame([(X, Y, probabilities...)], col_names)
                append!(df, df_single)
                
                if mod(j, 5) == 0
                    println("  已处理: R=$(round(R, digits=2)), f=$(round(f, digits=2))")
                end
            end
        end
    end
    
    println("保存到: $data_path\\total2.csv")
    CSV.write("$data_path\\total2.csv", df)
    println("完成！总行数: $(nrow(df))")
end
#生成量子相图数据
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
        Solve_equation(R,Δf)
    end
    println("All done!")
end


# R = 5.74
# H_int = precompute_H_int(R)
# mark = Vector{Int}()
# max_v = H_int[4,4]
# for i =3:2^Num_atoms if H_int[i,i] > max_v push!(mark,i) end end
# H_buf = zeros(2^Num_atoms, 2^Num_atoms)
# t = 1
# Δf = 2*Ω0

# df2 = DataFrame(H, :auto)
# CSV.write("$data_path\\H_new.csv",df2)
# # Solve_equation(5.74,2*Ω0)
# function Equation(dpsi, psi, p, t)
#     Hamiltonian_fast(t, Δf, H_int,mark)
#     dpsi .= -im .* (H_buf * psi)
# end
# psi0 = zeros(ComplexF64,2^Num_atoms-length(mark))
# psi0[1] = 1
# tspan = (0,τ)
# prob = ODEProblem(Equation,psi0,tspan)
# alg = Tsit5()
# solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)


# H_buf = zeros(2^Num_atoms, 2^Num_atoms)
# H_int = precompute_H_int(5.74)
# mark_state = Vector{Int}()
# max_v = H_int[4,4]
# for i =1:2^Num_atoms if H_int[i,i] > max_v push!(mark_state,i) end end
# show_kept_states(mark_state)