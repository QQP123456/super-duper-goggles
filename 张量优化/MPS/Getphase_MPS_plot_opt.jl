# =============================================================================
#  Getphase_MPS_plot_opt.jl —— 画 GRAPE 优化脉冲那一路的结果
#  ---------------------------------------------------------------------------
#  用法：julia --project=@v1.12 Getphase_MPS_plot_opt.jl [dt] [R]
#
#  需要先跑过：
#      julia --project=@v1.12 Getphase_MPS_run.jl opt
#
#  产出（写到 DATA\MPSresult\<图名>\data\ 下）：
#      opt_result.png   Ω(t)/Δ(t)、末态布居柱状图、⟨Σn⟩ 与纠缠熵随时间
#  同时把关键数字打到终端：任务基态的布居、最大单态。
#
#  ★ 任务类型不再硬编码：从 grape_task.txt（read_pulse_meta）读。
#    这样改了 TASK 之后，图里的高亮自动跟着变。
# =============================================================================

using Plots
using CSV, DataFrames, Printf

include(joinpath(@__DIR__, "Getphase_MPS.jl"))

function main(; dt::Real = 1e-3, R::Union{Nothing,Float64} = nothing,
                tag::String = "My_result_grape_full")
    # ---- 从 sidecar 读「这条脉冲是什么」----
    meta = read_pulse_meta()
    task = meta === nothing || isempty(meta.task) ? "maxcut" : meta.task
    task_lambda = meta === nothing ? 2.0 : meta.task_lambda
    graph = meta === nothing || isempty(meta.graph) ? GRAPH : meta.graph
    R_use = R === nothing ?
            (meta === nothing || !isfinite(meta.R) ? 6.0 : meta.R) : R

    l = geometry_for(R_use; graph = graph)
    # 仅用于画图高亮；target-free 优化本身不使用这些索引。
    highlight = task_solution_indices(task_cost_diag(l, task; lambda = task_lambda))

    od = data_dir()
    f_full = joinpath(od, "$(tag).csv")
    f_obs  = joinpath(od, "$(tag)_obs.csv")
    if !isfile(f_full)
        println("还没有 $(f_full)")
        println("先跑：julia --project=@v1.12 Getphase_MPS_run.jl opt")
        return
    end

    # ---- 末态布居 ----
    d = CSV.read(f_full, DataFrame, header = 1)
    probs = abs2.(parse.(ComplexF64, Vector(d[end, 2:end])))
    nA = round(Int, log2(length(probs)))    # N 从数据推
    labels = Create_x(nA)

    # ---- 观测量时间序列 ----
    o = CSV.read(f_obs, DataFrame)
    t = o.timestamp

    # ---- 优化脉冲本身 ----
    # 优先读 grape_full 导出的完整脉冲（target-free 的实际脉冲）；
    # 没有时退回旧的 Pause_opt.csv。
    p = isfile(OPT_PULSE_FULL) ? get_opt_pulse_full(OPT_PULSE_FULL) : get_opt_pulse()
    ts = range(0.0, τ, length = 400)
    Ωs = [real(p.Ω(x)) for x in ts]
    Δs = [p.Δ(x) for x in ts]

    # ---- 关键数字 ----
    println("\n  GRAPE 优化脉冲，task=$(task)，graph=$(graph)，R=$(R_use)，dt=$(dt)")
    for k in highlight
        @printf("    P(%s) = %.6f   (基矢 %d)\n", labels[k], probs[k], k)
    end
    @printf("    基态之和        = %.6f\n", sum(probs[k] for k in highlight))
    @printf("    最大单态        = %.6f  @ %s\n",
            maximum(probs), labels[argmax(probs)])

    # ---- 画图 ----
    keep = findall(>(0.01), probs)
    cols = [k in highlight ? :crimson : :steelblue for k in keep]
    p3 = bar(1:length(keep), probs[keep], legend = false,
             color = cols, xrotation = 60,
             xticks = (1:length(keep), labels[keep]),
             ylabel = "probability",
             title = "Final populations (red = task ground states)",
             size = (1000, 420), bottom_margin = 9Plots.mm)

    p1 = plot(ts, Ωs, label = "Ω(t)", xlabel = "t (µs)", ylabel = "Ω (rad/µs)",
              title = "Optimised pulse", legend = :topright)
    plot!(p1, ts, Δs, label = "Δ(t)")

    p2 = plot(t, o.N_total, label = "⟨Σnᵢ⟩", ylabel = "⟨Σnᵢ⟩",
              xlabel = "t (µs)", title = "Excitation & entanglement")
    plot!(p2, t, o.S_3, label = "S₃")

    fig = plot(p1, p2, p3, layout = @layout([a; b{0.35h} c]), size = (1000, 900))
    out = joinpath(od, "opt_result.png")
    savefig(fig, out)
    println("\n  图已保存: $(out)")
end

main(dt = isempty(ARGS) ? 1e-3 : parse(Float64, ARGS[1]),
     R  = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : nothing)   # nothing → 读 grape_task.txt
