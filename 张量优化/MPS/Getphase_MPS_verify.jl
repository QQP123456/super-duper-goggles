# =============================================================================
#  Getphase_MPS_verify.jl
#  ---------------------------------------------------------------------------
#  对 Getphase_MPS.jl 的分级验证。每级都能独立判断
#  "是实现错了，还是 TDVP 时间离散化误差"。
#
#    检查 1  初态 / 归一
#    检查 2  MPS -> 向量的索引约定（最容易出错的一环）
#    检查 3  H_int / A / B 三个 MPO 展开成稠密矩阵后与 Getphase.jl 精确对照
#    检查 4  短程演化，与参考 CSV 前若干行比
#    检查 5  完整单点对账（逐时刻逐分量 max|Δψ|），并可扫 dt 看收敛阶
#
#  用法：
#      julia --project=@v1.12 Getphase_MPS_verify.jl            # 跑 1,2,3
#      julia --project=@v1.12 Getphase_MPS_verify.jl 4          # 加跑 4
#      julia --project=@v1.12 Getphase_MPS_verify.jl 5 1e-3     # 完整对账，dt=1e-3
# =============================================================================

using ITensors, ITensorMPS
using CSV, DataFrames, LinearAlgebra, Printf
using DifferentialEquations      # 只为检查 7 里现场算稠密参考

# 把 7 个格点的 MPO 整体缩并成 14 阶张量时会刷一堆 order 警告，静音
ITensors.disable_warn_order()

# 把 Getphase.jl 关进独立模块，只为拿它的稠密 precompute_H_int 当基准，
# 避免它的全局变量（Num_atoms、data_path 等）和我们冲突。
module DenseRef
include(joinpath(@__DIR__, "..", "稠密与GRAPE", "Getphase.jl"))
end

include(joinpath(@__DIR__, "Getphase_MPS.jl"))

const R_TEST = 10.131578947368421
# 测试点用的几何，N 从它来（不再有全局 L_TEST.N）
const L_TEST = geometry_for(R_TEST)
const F_TEST = -0.7894736842105265

pass(ok, msg) = println((ok ? "  ✓ " : "  ✗ ") * msg)
rule(t) = println("\n" * "="^72 * "\n" * t * "\n" * "="^72)

# -----------------------------------------------------------------------------
rule("检查 1：初态与归一")
let
    s = siteinds_mps(L_TEST.N)
    ψ = MPS(s, "0")
    v = mps_to_vector(ψ, s)
    pass(length(v) == 2^L_TEST.N, "长度 = 2^$(L_TEST.N) = $(length(v))")
    pass(abs(v[1] - 1) < 1e-14, "v[1] ≈ 1  （实际 $(v[1])）")
    pass(maximum(abs, v[2:end]) < 1e-14, "其余分量 ≈ 0 （max = $(maximum(abs, v[2:end]))）")
    pass(abs(norm(v) - 1) < 1e-14, "归一 （‖v‖ = $(norm(v))）")
end

# -----------------------------------------------------------------------------
rule("检查 2：MPS -> 向量的索引约定")
let
    s = siteinds_mps(L_TEST.N)
    ψ = random_mps(s; linkdims = 4)
    ψ = ψ / norm(ψ)
    v = mps_to_vector(ψ, s)

    # 对全部 128 个基矢，用 inner 独立算分量，和 mps_to_vector 比
    maxdiff = 0.0
    worst = ""
    for idx in 0:2^L_TEST.N-1
        bits = [parse(Int, c) for c in lpad(string(idx, base = 2), L_TEST.N, '0')]
        # 原子 1 是最高位 -> 索引 = Σ bits[k] * 2^(N-k)
        lin = 1 + sum(bits[k] * 2^(L_TEST.N - k) for k in 1:L_TEST.N)
        φ = MPS(s, [b == 0 ? "0" : "1" for b in bits])
        d = abs(inner(φ, ψ) - v[lin])
        if d > maxdiff
            maxdiff = d
            worst = Create_x(L_TEST.N)[idx + 1]
        end
    end
    pass(maxdiff < 1e-12, "128 个基矢分量全部吻合（max 差 = $(maxdiff)，最差态 = $(worst)）")
    pass(abs(norm(v) - 1) < 1e-12, "‖v‖ = $(norm(v))")
end

# -----------------------------------------------------------------------------
rule("检查 3：MPO vs Getphase.jl 的稠密哈密顿量")

# MPO -> 稠密矩阵，索引约定与 mps_to_vector / Create_x 一致
function mpo_to_matrix(H::MPO, s)
    sp = prime.(s)
    T = ITensors.contract(H)
    return reshape(ITensors.array(T, reverse(sp)..., reverse(s)...),
                   2^L_TEST.N, 2^L_TEST.N)
end

let
    s = siteinds_mps(L_TEST.N)
    d = pair_distances(L_TEST)
    Hd = DenseRef.precompute_H_int(R_TEST)          # 精确基准（含原子 3 的硬编码覆盖）

    # --- H_int ---
    Hm = mpo_to_matrix(build_Hint(d, s), s)
    err = maximum(abs, Hm - (-1im .* Hd))
    pass(err < 1e-9, "H_int MPO vs 稠密：max|Δ| = $err   (基准范数 $(maximum(abs, Hd)))")

    # --- 单体部分的稠密基准：Ad = Σ σx/2,  Bd = Σ n ---
    I2 = [1.0 0; 0 1]
    σx_half = [0.0 0.5; 0.5 0.0]
    n_op = [0.0 0; 0 1.0]
    Ad = zeros(ComplexF64, 2^L_TEST.N, 2^L_TEST.N)
    Bd = zeros(ComplexF64, 2^L_TEST.N, 2^L_TEST.N)
    for i in 1:L_TEST.N
        t1 = fill(I2, L_TEST.N); t1[i] = σx_half
        Ad .+= reduce(kron, t1)
        t2 = fill(I2, L_TEST.N); t2[i] = n_op
        Bd .+= reduce(kron, t2)
    end

    # --- 单点 MPO：-i·(ω·Σσx/2 − δ·Σn) ---
    for (ω, δ) in ((1.0, 0.0), (0.0, 1.0), (3.7, -11.2))
        H1 = mpo_to_matrix(build_H1t(s, ω, δ), s)
        H1d = ω .* Ad .- δ .* Bd
        e = maximum(abs, H1 - (-1im .* H1d))
        pass(e < 1e-12, "单点 -i(ωΣσx/2−δΣn) ω=$(ω) δ=$(δ)：max|Δ| = $(e)")
    end

    # --- 整体 H(t)（split_terms=false 路径）---
    ω, δ = 3.7, -11.2
    Hf = mpo_to_matrix(build_Ht_full(d, s, ω, δ), s)
    Hfd = ω .* Ad .- δ .* Bd .+ Hd
    errF = maximum(abs, Hf - (-1im .* Hfd))
    pass(errF < 1e-9, "整体 H(t) MPO vs 稠密：max|Δ| = $errF")

    # --- split 路径：固定 H_int + 单点，稠密相加后同样应等于 Hdm ---
    Hs = mpo_to_matrix(build_Hint(d, s), s) .+ mpo_to_matrix(build_H1t(s, ω, δ), s)
    errS = maximum(abs, Hs - (-1im .* Hfd))
    pass(errS < 1e-9, "split 路径稠密和 vs 稠密：max|Δ| = $errS")

    @printf("\n  参考：|H_int|max = %.4f   |Σσx/2|max = %.1f   |Σn|max = %.1f\n",
            maximum(abs, Hd), maximum(abs, Ad), maximum(abs, Bd))
end

# -----------------------------------------------------------------------------
"""
跑一个 (R, Δf) 点并与参考 CSV 逐时刻逐分量比对，返回 max|Δψ|。
"""
function compare_point(R, Δf; dt_fine = DEFAULT_DT, t_end = Float64(τ),
                       split_terms = false)      # 默认跟生产一致，别再验非默认分支
    @printf("  dt_fine = %.2e, 演化到 t = %.2f ...\n", dt_fine, t_end)
    t0 = time()
    # 直接拿返回值比对 —— 不写盘、不建临时目录
    res = evolve_mps(R, Δf; dt_fine = dt_fine, t_end = t_end,
                     split_terms = split_terms, quiet = true)
    elapsed = time() - t0

    ref = CSV.read(joinpath(grape_opt_data_path, "$(result_stem(R, Δf)).csv"),
                   DataFrame, header = 1)
    nrows = min(length(res.vecs), nrow(ref))

    maxerr = 0.0
    maxerr_at = 0.0
    for r in 1:nrows
        w = parse.(ComplexF64, Vector(ref[r, 2:end]))
        e = maximum(abs, res.vecs[r] - w)
        if e > maxerr
            maxerr = e
            maxerr_at = res.times[r]
        end
    end
    @printf("  比较 %d 个时刻：max|Δψ| = %.4e  （t = %.2f）  [%.1fs]\n",
            nrows, maxerr, maxerr_at, elapsed)
    return maxerr, elapsed
end

if length(ARGS) >= 1 && ARGS[1] == "6"
    # dt 收敛性：误差应随 dt 按 ~4 倍下降（TDVP2 的 O(dt²)）
    rule("检查 6：dt 收敛性")
    let t_end = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.6
        prev = nothing
        for dt in (4e-3, 2e-3, 1e-3, 5e-4)
            err, el = compare_point(R_TEST, F_TEST * Ω0; dt_fine = dt, t_end = t_end)
            if prev !== nothing
                @printf("      dt %.1e -> %.1e : 误差比 = %.2f  (期望 ~4)\n",
                        dt * 2, dt, prev / err)
            end
            prev = err
        end
    end
end

if length(ARGS) >= 1 && ARGS[1] == "7"
    # GRAPE 优化脉冲那条路：Solve_equation_opt_mps vs 稠密 Solve_equation_opt
    # 稠密参考在内存里现场算，**不写盘**，免得污染 D:\Desktop\DATA\GRAPE_opt\。
    rule("检查 7：GRAPE 优化脉冲路径（R=6）")
    let R = 6.0
        pd = DenseRef.get_opt_pulse()                 # 与 Getphase.jl 用同一份脉冲
        H_int = DenseRef.precompute_H_int(R)
        H_buf = zeros(ComplexF64, 2^DenseRef.Num_atoms, 2^DenseRef.Num_atoms)
        function Equation(dpsi, psi, p, t)
            ω = real(pd.Ω(t)); δ = pd.Δ(t)
            fill!(H_buf, 0.0)
            for i in 1:DenseRef.Num_atoms
                H_buf .+= ω .* DenseRef.Ω_bases[i] .+ δ .* DenseRef.Δ_bases[i]
            end
            H_buf .+= H_int
            dpsi .= -im .* (H_buf * psi)
        end
        psi0 = zeros(ComplexF64, 2^DenseRef.Num_atoms); psi0[1] = 1
        println("  跑稠密参考（Tsit5, 301 个时刻）...")
        t0 = time()
        sol = solve(ODEProblem(Equation, psi0, (0.0, Float64(DenseRef.τ))), Tsit5();
                    saveat = 0.01, reltol = 1e-12, abstol = 1e-12)
        @printf("  稠密参考完成 (%.1fs)\n", time() - t0)

        dt = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1e-3
        @printf("  跑 MPS 版 (dt_fine = %.1e) ...\n", dt)
        t0 = time()
        # 同一个 GRAPE 脉冲，但只演化、不落盘 —— 直接拿返回值比
        res = evolve_mps(R, 0.0; dt_fine = dt, quiet = true,
                         pulse_ω = t -> real(pd.Ω(t)),
                         pulse_δ = t -> pd.Δ(t))
        @printf("  MPS 版完成 (%.1fs)\n", time() - t0)

        nr = min(length(res.vecs), length(sol.u))
        maxerr = 0.0; tat = 0.0
        for r in 1:nr
            e = maximum(abs, res.vecs[r] - sol.u[r])
            if e > maxerr; maxerr = e; tat = res.times[r]; end
        end
        @printf("  比较 %d 个时刻：max|Δψ| = %.4e  (t = %.2f)\n", nr, maxerr, tat)
        # 门槛取 1e-3：这是"实现正确"的判据（出 bug 会是 O(1)），
        # 不是精度指标。dt=1e-3 时实测约 9e-5，与扫描路径同 dt 下的
        # 误差量级一致，属 TDVP 时间离散化；要更准把 dt_fine 调小。
        pass(maxerr < 1e-3, "误差 < 1e-3（实现正确；精度另由 dt_fine 控制）")
    end
end

if length(ARGS) >= 1 && ARGS[1] in ("4", "5")
    rule("检查 4/5：与精确解对账（R=$(R_TEST), f=$(F_TEST)）")
    dt_fine = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1e-3
    t_end = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) :
            (ARGS[1] == "4" ? 0.05 : Float64(τ))
    err, _ = compare_point(R_TEST, F_TEST * Ω0; dt_fine = dt_fine, t_end = t_end)
    if t_end > 0.5
        pass(err < 1e-6, "误差 < 1e-6")
    end
    println("\n  提示：若误差不随 dt_fine 减小而下降（比值应约 4），那是实现 bug；")
    println("        若随 dt 按 ~4 倍下降，剩下的就只是 TDVP 时间离散化误差。")
end
