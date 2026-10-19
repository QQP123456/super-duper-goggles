# =============================================================================
#  TaskHamiltonian.jl —— target-free GRAPE 的任务哈密顿量
#  ---------------------------------------------------------------------------
#  不再给「目标态」，而是给问题哈密顿量 H_task；GRAPE 的 J_T 是
#      J_T = <psi(T)| H_task |psi(T)> = Σ_s |psi_s(T)|² E_s
#  其中 E_s = task_cost_diag(l, task)[s] 是计算基下的对角代价。
#
#  约定：索引 k = 1..2^N 对应整数 k-1；最左字符 = 原子 1，'0'=g，'1'=r。
#  依赖 Geometry.jl 的 SiteLayout（本文件在 Geometry.jl 之后 include）。
# =============================================================================

"""
    task_bitstring(k, N) -> String

1 起索引 → 长度 N 的 **0/1** 位串，最左字符 = 原子 1（与 `Create_x` 同一约定）。

薄封装：真正的实现在 `Geometry.index_to_bitstring`，两种字母表共用一份。
"""
task_bitstring(k::Integer, N::Integer) =
    index_to_bitstring(k, N; alphabet = :binary)

"""
    task_cost_diag(l, task; lambda=2.0, custom_diag=Float64[]) -> Vector{Float64}

任务哈密顿量在计算基下的对角元，长度 2^N。

- `"maxcut"`：`E_s = -cut(s)`，`cut(s) = Σ_{(u,v)∈E} [s_u ≠ s_v]`。
- `"mwis"`  ：`E_s = -Σ_i s_i + λ Σ_{(u,v)∈E} s_u s_v`，λ > 1 时基态是 MWIS。
- `"custom"`：直接用 `custom_diag`（必须长度 2^N）。
"""
function task_cost_diag(l::SiteLayout, task::AbstractString;
                        lambda::Real = 2.0,
                        custom_diag::AbstractVector = Float64[])
    N = l.N
    d = 2^N
    t = lowercase(strip(task))

    if t == "maxcut"
        diag = zeros(Float64, d)
        for k in 1:d
            s = task_bitstring(k, N)
            c = 0
            for (u, v) in l.edges
                c += (s[u] != s[v])
            end
            diag[k] = -Float64(c)
        end
        return diag

    elseif t == "mwis"
        diag = zeros(Float64, d)
        for k in 1:d
            s = task_bitstring(k, N)
            n = count(==('1'), s)
            e = 0
            for (u, v) in l.edges
                e += (s[u] == '1' && s[v] == '1')
            end
            diag[k] = -Float64(n) + Float64(lambda) * e
        end
        return diag

    elseif t == "custom"
        length(custom_diag) == d ||
            error("TASK_DIAG 长度必须是 2^N = $(d)，收到 $(length(custom_diag))")
        return Float64.(custom_diag)

    else
        error("未知 TASK = \"$(task)\"；可选 \"maxcut\" / \"mwis\" / \"custom\"。")
    end
end

"""
    task_solution_indices(diag; atol=1e-10) -> Vector{Int}

任务哈密顿量的基态索引（仅用于画图/验证，不参与优化）。
"""
function task_solution_indices(diag::AbstractVector; atol::Real = 1e-10)
    emin = minimum(diag)
    return findall(x -> abs(x - emin) <= atol, diag)
end

"任务标签（打印用）。"
task_label(task::AbstractString) =
    lowercase(strip(task)) == "maxcut" ? "MaxCut" :
    lowercase(strip(task)) == "mwis"   ? "MWIS"   : "custom"
