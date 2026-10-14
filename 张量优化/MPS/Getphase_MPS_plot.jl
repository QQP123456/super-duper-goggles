# =============================================================================
#  Getphase_MPS_plot.jl —— 把扫描结果画成相图
#  ---------------------------------------------------------------------------
#  用法：julia --project=@v1.12 Getphase_MPS_plot.jl [dt]
#
#  需要先跑过 Getphase_MPS_run.jl（result 目录下要有 total_obs_<dt标签>.csv
#  和 total2_<dt标签>.csv，例如 total_obs_dt2e-3.csv）。
#  dt 不传默认画 2e-3 的那份。
#
#  产出（都放在 result 目录）：
#     phase_Ntotal.png   总里德堡激发数 ⟨Σn⟩ 的相图
#     phase_entropy.png  中间键纠缠熵的相图
#     phase_ni.png       7 个格点各自的 ⟨n_i⟩ 相图
#     dist_selected.png  激发最充分那个点的末态分布柱状图
# =============================================================================

using Plots
using CSV, DataFrames, Statistics

# 直接复用 Getphase_MPS.jl 的 data_path / dt_tag / GEOM_LABEL，
# 免得两处各写一份、改了这边忘了那边。
include(joinpath(@__DIR__, "Getphase_MPS.jl"))

# ---- 把一个 CSV 列按 (X, Y) 网格铺成矩阵 ----
function grid(df, col)
    X = sort(unique(df.X))
    Y = sort(unique(df.Y))
    M = fill(NaN, length(X), length(Y))
    for row in eachrow(df)
        i = searchsortedfirst(X, row.X)
        j = searchsortedfirst(Y, row.Y)
        M[i, j] = row[col]
    end
    return X, Y, M
end

function heat(df, col; title, xlab = "X = C6/(R^6 Ω0)", ylab = "Y = Δf/Ω0")
    X, Y, M = grid(df, col)
    heatmap(X, Y, M',
            xlabel = xlab, ylabel = ylab, title = title,
            color = :viridis, right_margin = 6Plots.mm)
end

function main(; dt::Real = DEFAULT_DT)
    tg = dt_tag(dt)
    res_dir = joinpath(data_path, GEOM_LABEL)
    obs_file = joinpath(res_dir, "total_obs_$(tg).csv")
    if !isfile(obs_file)
        println("还没有 $(obs_file)")
        println("先跑 Getphase_MPS_run.jl（或 agg 模式）生成 $(tg) 的聚合结果")
        return
    end
    println("画 $(tg) 的相图")
    df = CSV.read(obs_file, DataFrame)

    # 1. 总的里德堡激发数
    p1 = heat(df, "N_total"; title = "Final total Rydberg excitation <sum n_i>")
    isdir(res_dir) || mkpath(res_dir)
    savefig(p1, joinpath(res_dir, "phase_Ntotal.png"))

    # 2. 纠缠熵（中间键 S_3，N=7 时 6 个键里最中间的那个）
    if "S_3" in names(df)
        p2 = heat(df, "S_3"; title = "Final mid-bond entanglement entropy S3")
        savefig(p2, joinpath(res_dir, "phase_entropy.png"))
    end

    # 3. 每个格点的 ⟨n_i⟩ 相图
    site_cols = filter(c -> startswith(c, "n_"), names(df))
    ps = [heat(df, c; title = "Occupation <n$(i)>") for (i, c) in enumerate(site_cols)]
    p3 = plot(ps..., layout = (length(ps), 1), size = (700, 420 * length(ps)),
              left_margin = 6Plots.mm)
    savefig(p3, joinpath(res_dir, "phase_ni.png"))

    # 4. 选一个点画末态分布
    full_file = joinpath(res_dir, "total2_$(tg).csv")
    if isfile(full_file)
        d2 = CSV.read(full_file, DataFrame)
        # 取激发最充分的点（⟨Σn⟩ 最大）—— 比"分布最尖锐"更有信息量，
        # 后者往往只是平凡的全-g 态。
        kobs = argmax(df.N_total)
        X0, Y0 = df.X[kobs], df.Y[kobs]
        k = argmin(abs.(d2.X .- X0) .+ abs.(d2.Y .- Y0))
        row = d2[k, :]
        # N 从数据本身推出来（total2.csv 里有 prob_1..prob_2^N 共 2^N 列）
        D = count(c -> startswith(c, "prob_"), names(d2))
        nA = round(Int, log2(D))
        probs = [row["prob_$j"] for j in 1:D]
        keep = findall(>(0.01), probs)
        labels = [replace(lpad(string(i - 1, base = 2), nA, '0'),
                          '0' => 'g', '1' => 'r') for i in keep]
        p4 = bar(1:length(keep), probs[keep], legend = false, xrotation = 60,
                 xticks = (1:length(keep), labels),
                 ylabel = "probability",
                 title = "Final distribution  X=$(round(row.X, digits=3))  Y=$(round(row.Y, digits=2))",
                 size = (1000, 400), bottom_margin = 8Plots.mm)
        savefig(p4, joinpath(res_dir, "dist_selected.png"))
    end

    println("画好了，都在 $(res_dir)")
end

main(dt = isempty(ARGS) ? DEFAULT_DT : parse(Float64, ARGS[1]))
