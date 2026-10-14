# =============================================================================
#  Getphase_MPS_compare.jl —— 把 MPS 扫描结果与精确解逐个点对账
#  ---------------------------------------------------------------------------
#  用法：julia --project=@v1.12 Getphase_MPS_compare.jl [topN] [dt]
#
#  遍历 D:\Desktop\DATA\GRAPE_opt_MPS\dt=<dt>\... 里所有已算出的点，
#  与 D:\Desktop\DATA\GRAPE_opt\... 里的精确解逐时刻逐分量比较，
#  打印误差最大的几个点，并给出总体统计。dt 不传则用 2e-3。
# =============================================================================

using CSV, DataFrames, Printf, LinearAlgebra, Statistics

include(joinpath(@__DIR__, "Getphase_MPS.jl"))

function compare_all(; topN::Int = 10, dt::Real = DEFAULT_DT,
                     geom::String = GEOM_LABEL)
    src = mps_dir(dt; geom = geom)
    files = filter(f -> endswith(f, "Ω0.csv"), readdir(src))
    println("MPS 结果目录（$(geom) / $(dt_tag(dt))）里找到 $(length(files)) 个点")

    rows = NamedTuple{(:R, :f, :maxerr, :t_at),Tuple{Float64,Float64,Float64,Float64}}[]
    skipped = 0
    for fn in files
        ref = joinpath(grape_opt_data_path, fn)
        if !isfile(ref)
            skipped += 1
            continue
        end
        a = CSV.read(joinpath(src, fn), DataFrame, header = 1)
        b = CSV.read(ref, DataFrame, header = 1)
        n = min(nrow(a), nrow(b))
        maxerr, tat = 0.0, 0.0
        for r in 1:n
            va = parse.(ComplexF64, Vector(a[r, 2:end]))
            vb = parse.(ComplexF64, Vector(b[r, 2:end]))
            e = maximum(abs, va - vb)
            if e > maxerr
                maxerr = e
                tat = a.timestamp[r]
            end
        end
        m = match(r"^([0-9.eE+-]+)_([0-9.eE+-]+)", fn)
        push!(rows, (R = parse(Float64, m.captures[1]),
                     f = parse(Float64, m.captures[2]),
                     maxerr = maxerr, t_at = tat))
    end

    isempty(rows) && (println("没有可对账的点"); return rows)
    errs = [r.maxerr for r in rows]
    println("\n对账 $(length(rows)) 个点（$(skipped) 个无精确解参照，跳过）：")
    @printf("  最大误差  : %.3e\n", maximum(errs))
    @printf("  中位误差  : %.3e\n", median(errs))
    @printf("  最小误差  : %.3e\n", minimum(errs))
    @printf("  误差 < 1e-5 的点: %d / %d\n", count(<(1e-5), errs), length(errs))
    @printf("  误差 < 1e-4 的点: %d / %d\n", count(<(1e-4), errs), length(errs))

    println("\n误差最大的 $(min(topN, length(rows))) 个点：")
    for r in sort(rows, by = x -> -x.maxerr)[1:min(topN, length(rows))]
        @printf("  R=%-20s f=%-20s max|Δψ|=%.3e  (t=%.2f)\n", r.R, r.f, r.maxerr, r.t_at)
    end
    return rows
end

compare_all(topN = isempty(ARGS) ? 10 : parse(Int, ARGS[1]),
            dt    = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : DEFAULT_DT)
