using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads
using Interpolations
using QuantumPropagators.Shapes: flattop
using NetworkLayout
using Graphs

τ = 3;
tf1 = 0.25 * τ ;
tf2 = 0.75 * τ;
tf3 = τ;
# ΩB = 2pi * 60
# ΩR = 2pi * 36
# Δm = 2pi * 560;
# Ω0 = (ΩB * ΩR) / (2 * Δm)
Ω0 = 27pi/7
c6 = 5517711.009961534
data_path = "D:\\Desktop\\DATA\\result"
if !isdir(data_path) mkpath(data_path) end
grape_opt_data_path = "D:\\Desktop\\DATA\\GRAPE_opt\\7atoms,R=6,Δ=[-6.0, 6.0]"
filename = "My_result_deltaabs"
aux_atoms = []
TimePoint = 0.01

Num_atoms = 7
# ======== Define graph ======== 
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
points(R) = Create_graph(; Num_atoms, R=R)

# Num_atoms = 4
# # ======== Define graph ======== 
# function Create_graph(; Num_atoms, R)
#     g = SimpleGraph(Num_atoms)
#     edge_list = [(1,2),(2,3),(3,4),(4,2)]
#     for (u, v) in edge_list
#         add_edge!(g, u, v)
#     end
#     layout = Spring(
#         C = R,
#         initialtemp=2.0,
#         pin=Dict(2=>(0.0,0.0)),
#         initialpos=Dict(
#             1=>(0.0,6.0),
#             2=>(0.0,0.0),
#             3=>(-3.0,-5.0),
#             4=>(3.0,-5.0),
#         ),
#     )
#     layout(g)
#     return layout(g)
# end
# points(R) = Create_graph(; Num_atoms, R=R) 
 

function Δt(t,Δf) 
    # W = [1,2,3,4]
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

# ========== 获取优化后的脉冲 Ω(t)、Δ(t) ==========
function get_opt_pulse()
    readin = CSV.read(joinpath(grape_opt_data_path, "Pause_opt.csv"), DataFrame)
    t = Float64.(readin.t)
    ϵΩ_re = Float64.(readin.omega_opt)
    ϵΔ = Float64.(readin.delta_opt)
    Ω = linear_interpolation(t, ϵΩ_re, extrapolation_bc=Line())
    Δ = linear_interpolation(t, ϵΔ, extrapolation_bc=Line())
    return (; Ω, Δ)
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
function Hamiltonian_fast(t, Δf, H_int, H_buf)
    ω = Ωt(t)
    δ = Δt(t, Δf)
    fill!(H_buf, 0.0)
    for i=1:Num_atoms
        H_buf .+= ω .* Ω_bases[i] .+ δ .* Δ_bases[i]
    end
    H_buf .+= H_int
    return H_buf
end

function Hamiltonian_fast_opt(t, pulse_opt, H_int, H_buf)
    ω = pulse_opt.Ω(t)   # linear_interpolation 对 Float64 输入返回 Float64，real 是恒等
    δ = pulse_opt.Δ(t)
    fill!(H_buf, 0.0)
    for i = 1:Num_atoms
        H_buf .+= ω .* Ω_bases[i] .+ δ .* Δ_bases[i]
    end
    H_buf .+= H_int
    return H_buf
end
if !@isdefined(print_lock)
    const print_lock = ReentrantLock()
end

# ========== 进度条（不依赖额外包）==========
# 终端里原地刷新；输出被重定向到文件时自动降级成周期性打印，免得日志里塞满 \r
function _fmt_dur(s)
    s = max(0, round(Int, s))
    s < 60 && return "$(s)s"
    s < 3600 && return "$(s ÷ 60)m$(lpad(s % 60, 2, '0'))s"
    return "$(s ÷ 3600)h$(lpad((s % 3600) ÷ 60, 2, '0'))m"
end

mutable struct TaskProgress
    total::Int
    done::Int
    t0::Float64
    tty::Bool
end
TaskProgress(total::Int) = TaskProgress(total, 0, time(), isa(stdout, Base.TTY))

function _draw_bar(p::TaskProgress)
    width = 30
    filled = round(Int, (p.done / p.total) * width)
    bar = filled >= width ? "="^width :
          string("="^filled, ">", " "^(width - filled - 1))
    elapsed = time() - p.t0
    eta = p.done > 0 ? elapsed * (p.total - p.done) / p.done : 0.0
    print(stdout, "\r[", bar, "] ",
          lpad(p.done, length(string(p.total))), "/", p.total,
          " (", lpad(round(Int, 100 * p.done / p.total), 3), "%)",
          "  elapsed ", _fmt_dur(elapsed),
          "  ETA ", _fmt_dur(eta), " ")
    flush(stdout)
end

# 每完成一个任务调一次；detail 会打在进度条上方滚动
function _tick!(p::TaskProgress, detail::Union{Nothing,AbstractString} = nothing)
    lock(print_lock) do
        p.done += 1
        if p.tty
            print(stdout, "\r\e[K")            # 清掉当前这一行进度条
            detail !== nothing && println(stdout, detail)
            _draw_bar(p)
            p.done == p.total && println(stdout)   # 收尾换行，别和后续输出粘连
        elseif detail !== nothing
            step = max(1, p.total ÷ 20)
            if p.done == p.total || p.done % step == 0
                println(stdout, detail, "   [", p.done, "/", p.total, "]")
            end
        end
    end
end

# 不优化
function Solve_equation(R, Δf, prog = nothing)
    H_int = precompute_H_int(R)
    H_buf = zeros(2^Num_atoms, 2^Num_atoms)
    function Equation(dpsi, psi, p, t)
        Hamiltonian_fast(t, Δf, H_int, H_buf)
        dpsi .= -im .* (H_buf * psi)
    end
    psi0 = zeros(ComplexF64,2^Num_atoms)
    psi0[1] = 1
    f = Δf/Ω0
    t0 = time()
    tspan = (0,τ)
    alg = Tsit5()
    prob = ODEProblem(Equation,psi0,tspan)
    df = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
    CSV.write("$grape_opt_data_path/$(R)_$(f)Ω0.csv",df)
    msg = "[Thread $(Threads.threadid())] Done: R=$(R), Δf=$(f)Ω0  ($(round(time()-t0,digits=1))s)"
    if prog === nothing
        lock(print_lock) do          # 单独调用 Solve_equation 时保持原样
            println(msg)
        end
    else
        _tick!(prog, msg)            # 交给进度条，避免和进度条那行打架
    end
end
# 优化版本
function Solve_equation_opt(R)
    H_int = precompute_H_int(R)
    H_buf = zeros(2^Num_atoms, 2^Num_atoms)
    pulse_opt = get_opt_pulse()   # 每个 ODE 步都读一次 CSV 太贵，这里只读一次
    function Equation(dpsi, psi, p, t)
        Hamiltonian_fast_opt(t, pulse_opt, H_int, H_buf)
        dpsi .= -im .* (H_buf * psi)
    end
    psi0 = zeros(ComplexF64,2^Num_atoms)
    psi0[1] = 1
    t0 = time()
    tspan = (0,τ)
    alg = Tsit5()
    prob = ODEProblem(Equation,psi0,tspan)
    println("Solving ODE...")
    @time df = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
    CSV.write("$grape_opt_data_path/$filename.csv",df)
    lock(print_lock) do
        println("[Thread $(Threads.threadid())] Done($(round(time()-t0,digits=1))s)")
    end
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
#对数据处理并绘图
function plottime(; min_prob=0.02)
    sol = CSV.read("$grape_opt_data_path\\$filename.csv", DataFrame, header=1)
    pulse_opt = get_opt_pulse()
    omega_opt = t -> real(pulse_opt.Ω(t))
    delta_opt = t -> pulse_opt.Δ(t)
    sol_time = TranstoTime(sol, τ)
    # 筛选量子线
    # to_delete = Int[]
    # for i in 1:size(sol_time, 1)
    #     num_g = num_r = 0
    #     for j in aux_atoms
    #         sol_time.state[i][j] == 'g' ? (num_g += 1) : (num_r += 1)
    #     end
    #     if num_g != num_r
    #         push!(to_delete, i)
    #     end
    # end
    # if !isempty(to_delete)
    #     delete!(sol_time, to_delete)
    # end
    # 筛选概率小的
    probs = abs2.(sol_time.probability)
    keep_indices = findall(probs .> min_prob)
    if isempty(keep_indices)
        @warn "No states with probability > $min_prob found. Showing all states."
        keep_indices = 1:length(probs)
    end
    
    # 获取筛选后的概率和态
    filtered_probs = probs[keep_indices]
    filtered_states = sol_time.state[keep_indices]
    
    timelist = collect(range(0, τ, step=TimePoint))
    ax1 = Plots.plot(timelist, real(omega_opt.(timelist)),
              title="freq ",
              xlabel="t (μs)",
              ylabel="Ω(t) (MHz)",
              legend=false,)
    ax2 = Plots.plot(timelist, delta_opt.(timelist),
              title="detuning ", 
              xlabel="time (μs)",
              ylabel="Δ(t) (MHz)",
              legend=false,)
    ax3 = bar(filtered_probs,
              title="prob (filtered > $min_prob)",
              ylabel="probability",
              ylims=(0,1),
              xrotation=60,
              xticks=(1:length(filtered_states), filtered_states),
              legend=false,)
    # 可选：添加阈值线
    hline!([min_prob], linestyle=:dash, color=:red, label="threshold", alpha=0.5)
    
    layout = @layout [a{0.3h}; b{0.3h}; c{0.4h}]
    fig = Plots.plot(ax1, ax2, ax3,
              layout=layout,
              size=(800, 900))
    savefig(fig, "$grape_opt_data_path/My_result.png")
    display(fig)
    return fig, keep_indices  # 返回筛选后的索引以便进一步分析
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
            sol = CSV.read("$grape_opt_data_path/$(R)_$(f)Ω0.csv", DataFrame,header=1)
            X = c6/(R^6*Ω0)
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
    prog = TaskProgress(length(tasks))
    @time Threads.@threads :greedy for k in eachindex(tasks)
        R, Δf = tasks[k]
        Solve_equation(R, Δf, prog)
    end
    println("All done!")
end
