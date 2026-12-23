#!/usr/bin/env julia
# =============================================================================
# cuda_gpu/planA_v2_mcwf_cuda.jl
#
# GPU-Accelerated (CUDA.jl) Open-System 3-Channel Lindblad / MCWF Evaluator &
# 16-Instance Zero-Shot Cross-Weight Transfer Engine.
#
# Kept strictly separate from CPU scripts in ../; 100% standalone (only CUDA + stdlib).
#
# Features:
#   - Exact FP64 (ComplexF64) Strang-Chebyshev propagator on GPU
#   - Exact deterministic no-jump evolution for pure loss (f=0, gamma_deph=0)
#   - Stratified conditional first-jump MCWF (no-jump history kept in GPU VRAM!)
#   - Optional open-system shot sampling (--save-shots 4096) for 2-stage decoding
#   - Built-in --validate-unitary (GPU vs CPU ref < 1e-10)
#   - Built-in --batch-run (drop-in compatible with planA_v2_mcwf_eval.jl)
#   - Built-in --transfer-run (16-instance K23 cross-weight transfer in Full MCWF)
# =============================================================================

using CUDA
using LinearAlgebra
using Printf
using Random
using Statistics

const _CUDA_RAW_ARGS = copy(ARGS)
const C6_RAD = 2π * 862690.0  # rad * um^6 / us (87Rb 70S_{1/2})

# ---------- Standalone Problem / JSON / Schedule Helpers (verbatim from CPU) ----------

function json_escape(s::AbstractString)
    s = replace(s, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
    return "\"" * s * "\""
end

function to_json(x)
    if x === nothing
        return "null"
    elseif x isa Bool
        return x ? "true" : "false"
    elseif x isa Integer
        return string(x)
    elseif x isa AbstractFloat
        return isfinite(x) ? string(x) : "null"
    elseif x isa AbstractString
        return json_escape(x)
    elseif x isa AbstractVector || x isa Tuple
        return "[" * join([to_json(v) for v in x], ", ") * "]"
    elseif x isa AbstractDict
        pairs_str = [json_escape(string(k)) * ": " * to_json(v) for (k, v) in sort(collect(x); by=p -> string(p[1]))]
        return "{" * join(pairs_str, ", ") * "}"
    else
        return json_escape(string(x))
    end
end

function load_coords_tsv(path::AbstractString)
    coords = Tuple{Float64,Float64}[]
    weights = Int[]
    lines = readlines(path)
    for ln in lines[2:end]
        s = strip(ln)
        isempty(s) && continue
        toks = split(s, '\t')
        push!(coords, (parse(Float64, toks[2]), parse(Float64, toks[3])))
        push!(weights, parse(Int, toks[4]))
    end
    return coords, weights
end

function load_metis_adj(path::AbstractString, n_expected::Int)
    lines = String[]
    for raw_ln in eachline(path)
        s = strip(raw_ln)
        (isempty(s) || startswith(s, "%") || startswith(s, "#")) && continue
        push!(lines, s)
    end
    head = split(lines[1])
    n = parse(Int, head[1])
    m_decl = parse(Int, head[2])
    @assert n == n_expected
    adj_mask = zeros(UInt32, n)
    m_count = 0
    for i in 1:n
        toks = split(lines[i + 1])
        for tok in toks[2:end]
            j = parse(Int, tok)
            adj_mask[i] |= (UInt32(1) << (j - 1))
            if j > i
                m_count += 1
            end
        end
    end
    @assert m_count == m_decl
    return adj_mask, m_count
end

function load_center_atoms(json_path::AbstractString)
    txt = read(json_path, String)
    m = match(r"\"center_atoms\"\s*:\s*\[([^\]]+)\]", txt)
    m === nothing && error("Could not find center_atoms in $json_path")
    return [parse(Int, strip(x)) for x in split(m.captures[1], ',')]
end

function mask_to_bitstring(mask::UInt32, n::Int)
    return join([((mask >> (i - 1)) & UInt32(1)) == 1 ? '1' : '0' for i in 1:n])
end

function enumerate_independent_sets(n::Int, adj_mask::Vector{UInt32})
    masks = UInt32[]
    sizehint!(masks, 1_200_000)
    function dfs(idx::Int, cur::UInt32)
        if idx > n
            push!(masks, cur)
            return
        end
        dfs(idx + 1, cur)
        if (cur & adj_mask[idx]) == 0
            dfs(idx + 1, cur | (UInt32(1) << (idx - 1)))
        end
    end
    dfs(1, UInt32(0))
    sort!(masks)
    return masks
end

function build_x_csr(n::Int, adj_mask::Vector{UInt32}, masks::Vector{UInt32})
    D = length(masks)
    deg = Vector{Int32}(undef, D)
    Threads.@threads for k in 1:D
        s = masks[k]
        c = Int32(0)
        @inbounds for i in 1:n
            bit = UInt32(1) << (i - 1)
            if (s & bit) != 0 || (s & adj_mask[i]) == 0
                c += Int32(1)
            end
        end
        @inbounds deg[k] = c
    end
    rowptr = Vector{Int}(undef, D + 1)
    rowptr[1] = 1
    @inbounds for k in 1:D
        rowptr[k + 1] = rowptr[k] + Int(deg[k])
    end
    nnz = rowptr[D + 1] - 1
    colval = Vector{Int32}(undef, nnz)
    Threads.@threads for k in 1:D
        s = masks[k]
        pos = rowptr[k]
        @inbounds for i in 1:n
            bit = UInt32(1) << (i - 1)
            if (s & bit) != 0 || (s & adj_mask[i]) == 0
                j = searchsortedfirst(masks, s ⊻ bit)
                colval[pos] = Int32(j)
                pos += 1
            end
        end
    end
    return rowptr, colval, Int(maximum(deg))
end

function compute_diagonals(n::Int, coords::Vector{Tuple{Float64,Float64}},
                           adj_mask::Vector{UInt32}, emb_weights::Vector{Int},
                           masks::Vector{UInt32}, a_um::Float64)
    D = length(masks)
    max_w = Float64(maximum(emb_weights))
    w_tilde = Float64.(emb_weights) ./ max_w
    V_pair = zeros(Float64, n, n)
    for i in 1:(n - 1)
        xi, yi = coords[i]
        for j in (i + 1):n
            if ((adj_mask[i] >> (j - 1)) & UInt32(1)) == 0
                dx = (xi - coords[j][1]) * a_um
                dy = (yi - coords[j][2]) * a_um
                r2 = dx * dx + dy * dy
                V_pair[i, j] = C6_RAD / (r2 * r2 * r2)
            end
        end
    end
    Vd = Vector{Float64}(undef, D)
    Wd = Vector{Float64}(undef, D)
    Wd_int = Vector{Int}(undef, D)
    Threads.@threads for k in 1:D
        s = masks[k]
        vd = 0.0; wd = 0.0; wint = 0
        tmp = s
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            @inbounds wd += w_tilde[i]
            @inbounds wint += emb_weights[i]
            tmp2 = tmp & ~(UInt32(1) << (i - 1))
            while tmp2 != 0
                j = trailing_zeros(tmp2) + 1
                @inbounds vd += V_pair[i, j]
                tmp2 &= tmp2 - UInt32(1)
            end
            tmp &= tmp - UInt32(1)
        end
        @inbounds Vd[k] = vd
        @inbounds Wd[k] = wd
        @inbounds Wd_int[k] = wint
    end
    return Vd, Wd, Wd_int, w_tilde
end

@inline function pulse_omega(t::Float64, T_max::Float64, t_ramp::Float64, omega_max::Float64)::Float64
    if t <= 0.0 || t >= T_max
        return 0.0
    elseif t < t_ramp
        return omega_max * (t / t_ramp)
    elseif t > T_max - t_ramp
        return omega_max * ((T_max - t) / t_ramp)
    else
        return omega_max
    end
end

@inline function pulse_delta(t::Float64, T_max::Float64, t_ramp::Float64,
                             delta_start::Float64, delta_end::Float64)::Float64
    if t <= t_ramp
        return delta_start
    elseif t >= T_max - t_ramp
        return delta_end
    else
        frac = (t - t_ramp) / (T_max - 2.0 * t_ramp)
        return delta_start + frac * (delta_end - delta_start)
    end
end

function besselj_coeffs(alpha::Float64, lambda_max::Float64; tol::Float64=1e-11)
    R = abs(alpha) * lambda_max
    if R < 1e-15
        return ComplexF64[1.0 + 0.0im]
    end
    M_start = max(48, ceil(Int, R) + 44)
    f = zeros(Float64, M_start + 2)
    f[M_start + 1] = 1e-30
    f[M_start + 2] = 0.0
    for k in M_start:-1:1
        val = (2.0 * k / R) * f[k + 1] - f[k + 2]
        f[k] = val
        if abs(val) > 1e100
            scale = 1e-100
            for m in k:(M_start + 1)
                f[m] *= scale
            end
        end
    end
    norm_sum = f[1]
    for k in 2:2:M_start
        norm_sum += 2.0 * f[k + 1]
    end
    inv_norm = 1.0 / norm_sum
    sgn = alpha >= 0.0 ? 1.0 : -1.0
    coeffs = ComplexF64[ComplexF64(f[1] * inv_norm, 0.0)]
    pow_neg_is = 1.0 + 0.0im
    for p in 1:M_start
        pow_neg_is *= ComplexF64(0.0, -sgn)
        cp = 2.0 * pow_neg_is * (f[p + 1] * inv_norm)
        push!(coeffs, cp)
        if p >= 4 && abs(cp) < tol && abs(f[p + 2] * inv_norm) < tol
            break
        end
    end
    return coeffs
end

struct LUTBuf
    lut0::Vector{Float64}
    lut1::Vector{Float64}
    lut2::Vector{Float64}
    lut3::Vector{Float64}
end
LUTBuf() = LUTBuf(zeros(256), zeros(256), zeros(256), zeros(256))

function fill_luts!(lb::LUTBuf, delta_ch::AbstractVector{Float64}, atom_to_ch::Vector{Int}, n::Int)
    luts = (lb.lut0, lb.lut1, lb.lut2, lb.lut3)
    for byte_idx in 0:3
        lut = luts[byte_idx + 1]
        base = byte_idx * 8
        for b in 0:255
            val = 0.0
            @inbounds for bit in 0:7
                atom = base + bit + 1
                if atom <= n && ((b >> bit) & 1) == 1
                    ch = atom_to_ch[atom]
                    if ch > 0
                        val += delta_ch[ch]
                    end
                end
            end
            @inbounds lut[b + 1] = val
        end
    end
end

struct ProblemData
    n::Int; m_emb::Int; D::Int
    coords::Vector{Tuple{Float64,Float64}}
    emb_weights::Vector{Int}; w_tilde::Vector{Float64}
    center_atoms::Vector{Int}; masks::Vector{UInt32}
    rowptr::Vector{Int}; colval::Vector{Int32}; lambda_max::Float64
    Vd::Vector{Float64}; Wd::Vector{Float64}; Wd_int::Vector{Int}
    mid_V::Float64; mid_W::Float64; opt_emb_w::Int; opt_indices::Vector{Int}
end

function spmv_real_into!(dst::Vector{Float64}, src::Vector{Float64},
                         rowptr::Vector{Int}, colval::Vector{Int32}, D::Int, nt::Int)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            acc = 0.0
            for ptr in rowptr[k]:(rowptr[k + 1] - 1)
                acc += src[colval[ptr]]
            end
            dst[k] = acc
        end
    end
end

function estimate_lambda_max(rowptr::Vector{Int}, colval::Vector{Int32}, D::Int, max_deg::Int)
    nt = Threads.nthreads()
    v = fill(1.0 / sqrt(Float64(D)), D)
    w = Vector{Float64}(undef, D)
    rayleigh = Float64(max_deg)
    for _ in 1:20
        spmv_real_into!(w, v, rowptr, colval, D, nt)
        rayleigh = dot(v, w)
        nw = norm(w)
        nw > 0.0 && (@. v = w / nw)
    end
    bound = min(Float64(max_deg), rayleigh + 0.5)
    @printf("Spectral bound for X: power_iter=%.4f -> lambda_max=%.4f (vs max_deg=%d)\n", rayleigh, bound, max_deg)
    return bound
end

function load_problem(in_dir::String; a_um::Float64=5.2)
    coords, emb_weights = load_coords_tsv(joinpath(in_dir, "kernel_emb.coords.tsv"))
    n = length(coords)
    adj_mask, m_emb = load_metis_adj(joinpath(in_dir, "kernel_emb.metis"), n)
    center_atoms = load_center_atoms(joinpath(in_dir, "kernel_emb.json"))
    masks = enumerate_independent_sets(n, adj_mask)
    D = length(masks)
    rowptr, colval, max_deg = build_x_csr(n, adj_mask, masks)
    lambda_max = estimate_lambda_max(rowptr, colval, D, max_deg)
    Vd, Wd, Wd_int, w_tilde = compute_diagonals(n, coords, adj_mask, emb_weights, masks, a_um)
    mid_V = 0.5 * (minimum(Vd) + maximum(Vd))
    mid_W = 0.5 * (minimum(Wd) + maximum(Wd))
    opt_emb_w = maximum(Wd_int)
    opt_indices = findall(==(opt_emb_w), Wd_int)
    return ProblemData(n, m_emb, D, coords, emb_weights, w_tilde, center_atoms,
                       masks, rowptr, colval, lambda_max,
                       Vd, Wd, Wd_int, mid_V, mid_W, opt_emb_w, opt_indices)
end

struct PulseSchedule
    T_max::Float64; K::Int; q::Int; dt::Float64
    t_mid::Vector{Float64}; win::Vector{Float64}
    omega_sub::Matrix{Float64}; delta_base_sub::Matrix{Float64}; e_shift_sub::Matrix{Float64}
    omega_slice::Vector{Float64}; delta_base_slice::Vector{Float64}
end

function build_schedule(prob::ProblemData, T_max::Float64, dt_target::Float64;
                        slice_dt::Float64=0.05, omega_max_MHz::Float64=3.5,
                        delta_start_MHz::Float64=-4.0, delta_end_MHz::Float64=16.0)
    K = round(Int, T_max / slice_dt)
    @assert abs(K * slice_dt - T_max) < 1e-10
    q = max(1, round(Int, slice_dt / dt_target))
    dt = slice_dt / q
    t_ramp = 0.1 * T_max
    omega_max = 2π * omega_max_MHz
    d_start = 2π * delta_start_MHz
    d_end = 2π * delta_end_MHz
    t_mid = [(s - 0.5) * slice_dt for s in 1:K]
    win = [sin(π * t / T_max)^2 for t in t_mid]
    omega_slice = [pulse_omega(t, T_max, t_ramp, omega_max) for t in t_mid]
    delta_base_slice = [pulse_delta(t, T_max, t_ramp, d_start, d_end) for t in t_mid]
    omega_sub = Matrix{Float64}(undef, q, K)
    delta_base_sub = Matrix{Float64}(undef, q, K)
    e_shift_sub = Matrix{Float64}(undef, q, K)
    for s in 1:K, r in 1:q
        t = (s - 1) * slice_dt + (r - 0.5) * dt
        om = pulse_omega(t, T_max, t_ramp, omega_max)
        db = pulse_delta(t, T_max, t_ramp, d_start, d_end)
        omega_sub[r, s] = om
        delta_base_sub[r, s] = db
        e_shift_sub[r, s] = prob.mid_V - db * prob.mid_W
    end
    return PulseSchedule(T_max, K, q, dt, t_mid, win, omega_sub, delta_base_sub, e_shift_sub,
                         omega_slice, delta_base_slice)
end

# ---------- CLI Helpers ----------

function _cuda_has_flag(flag::String)
    return flag in _CUDA_RAW_ARGS
end

function _cuda_arg_val(flag::String, default::String)
    for i in 1:length(_CUDA_RAW_ARGS)
        if _CUDA_RAW_ARGS[i] == flag && i < length(_CUDA_RAW_ARGS)
            return _CUDA_RAW_ARGS[i + 1]
        end
    end
    return default
end

# ---------- CSV & Reference Helpers ----------

function load_atom_detuning_csv_gpu(path::AbstractString, prob::ProblemData, dt_target::Float64)
    lines = readlines(path)
    @assert length(lines) >= 3 "Expected >= 3 lines in $path"
    header = split(strip(lines[1]), ',')
    @assert length(header) == 2 + prob.n "Header columns $(length(header)) != 2 + n ($(2 + prob.n)) in $path"
    K = length(lines) - 1
    t_mids = Vector{Float64}(undef, K)
    atom_det_MHz = Matrix{Float64}(undef, prob.n, K)
    for idx in 1:K
        toks = split(strip(lines[idx + 1]), ',')
        @assert length(toks) == 2 + prob.n "Row $idx col mismatch in $path"
        t_mids[idx] = parse(Float64, toks[2])
        for a in 1:prob.n
            atom_det_MHz[a, idx] = parse(Float64, toks[2 + a])
        end
    end
    slice_dt = t_mids[2] - t_mids[1]
    T_max = round(K * slice_dt; digits=6)
    sched = build_schedule(prob, T_max, dt_target; slice_dt=slice_dt)
    delta_atom_rad = Matrix{Float64}(undef, prob.n, K)
    for s in 1:K
        db_MHz = sched.delta_base_slice[s] / (2π)
        for a in 1:prob.n
            delta_atom_rad[a, s] = 2π * (atom_det_MHz[a, s] - prob.w_tilde[a] * db_MHz)
        end
    end
    return sched, delta_atom_rad, T_max, slice_dt
end

function read_run_summary_ref_gpu(run_dir::AbstractString)
    path = joinpath(run_dir, "run_summary.json")
    isfile(path) || return (mode="unknown", n_channels=0, p_opt_ref=NaN, mean_w_ref=NaN)
    txt = read(path, String)
    m_mode = match(r"\"mode\"\s*:\s*\"([^\"]+)\"", txt)
    m_ch = match(r"\"n_channels\"\s*:\s*(\d+)", txt)
    m_popt = match(r"\"fine_grid_P_emb_opt\"\s*:\s*([0-9eE.+\-]+)", txt)
    m_mw = match(r"\"fine_grid_mean_emb_w\"\s*:\s*([0-9eE.+\-]+)", txt)
    return (
        mode = m_mode === nothing ? "unknown" : String(m_mode.captures[1]),
        n_channels = m_ch === nothing ? 0 : parse(Int, m_ch.captures[1]),
        p_opt_ref = m_popt === nothing ? NaN : parse(Float64, m_popt.captures[1]),
        mean_w_ref = m_mw === nothing ? NaN : parse(Float64, m_mw.captures[1]),
    )
end

function make_damp_lut_cpu(gamma_eff::Float64, dt::Float64)
    return [exp(-0.25 * gamma_eff * dt * Float64(nr)) for nr in 0:31]
end

# ---------- GPU Problem & Workspace Structs ----------

struct GPUProblem
    n::Int
    D::Int
    lambda_max::Float64
    opt_emb_w::Int
    opt_indices::Vector{Int}
    d_masks::CuVector{UInt32}
    d_rowptr::CuVector{Int64}
    d_colval::CuVector{Int32}
    d_Vd::CuVector{Float64}
    d_Wd::CuVector{Float64}
    d_Wd_int::CuVector{Int32}
end

function to_gpu_problem(prob::ProblemData)
    return GPUProblem(
        prob.n, prob.D, prob.lambda_max, prob.opt_emb_w, copy(prob.opt_indices),
        CuArray(prob.masks),
        CuArray(Int64.(prob.rowptr)),
        CuArray(prob.colval),
        CuArray(prob.Vd),
        CuArray(prob.Wd),
        CuArray(Int32.(prob.Wd_int)),
    )
end

mutable struct GPUWorkspace
    D::Int
    n::Int
    nblocks_red::Int
    nblocks_occ::Int
    d_out::CuVector{ComplexF64}
    d_w0::CuVector{ComplexF64}
    d_w1::CuVector{ComplexF64}
    d_w2::CuVector{ComplexF64}
    d_buf::CuVector{ComplexF64}
    d_l0::CuVector{Float64}
    d_l1::CuVector{Float64}
    d_l2::CuVector{Float64}
    d_l3::CuVector{Float64}
    d_damp_lut::CuVector{Float64}
    d_red1::CuVector{Float64}
    d_red2::CuVector{Float64}
    d_occ_blocks::CuMatrix{Float64}
    h_red1::Vector{Float64}
    h_red2::Vector{Float64}
    h_occ_blocks::Matrix{Float64}
    cpu_ws::LUTBuf
end

function GPUWorkspace(D::Int, n::Int)
    nb_red = min(cld(D, 256), 1024)
    nb_occ = min(cld(D, 256), 256)
    return GPUWorkspace(
        D, n, nb_red, nb_occ,
        CuVector{ComplexF64}(undef, D),
        CuVector{ComplexF64}(undef, D),
        CuVector{ComplexF64}(undef, D),
        CuVector{ComplexF64}(undef, D),
        CuVector{ComplexF64}(undef, D),
        CUDA.zeros(Float64, 256),
        CUDA.zeros(Float64, 256),
        CUDA.zeros(Float64, 256),
        CUDA.zeros(Float64, 256),
        CUDA.ones(Float64, 32),
        CuVector{Float64}(undef, nb_red),
        CuVector{Float64}(undef, nb_red),
        CuMatrix{Float64}(undef, nb_occ, n),
        Vector{Float64}(undef, nb_red),
        Vector{Float64}(undef, nb_red),
        Matrix{Float64}(undef, nb_occ, n),
        LUTBuf(),
    )
end

function upload_luts!(gws::GPUWorkspace, delta_slice::AbstractVector{Float64}, atom_to_ch::Vector{Int}, n::Int)
    fill_luts!(gws.cpu_ws, delta_slice, atom_to_ch, n)
    copyto!(gws.d_l0, gws.cpu_ws.lut0)
    copyto!(gws.d_l1, gws.cpu_ws.lut1)
    copyto!(gws.d_l2, gws.cpu_ws.lut2)
    copyto!(gws.d_l3, gws.cpu_ws.lut3)
    return nothing
end

# ---------- CUDA Kernels ----------

function cheb_init_kernel!(dst, w0, w1, src, c0::ComplexF64, c1::ComplexF64,
                           inv_lam::Float64, rowptr, colval, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        s0 = src[k]
        w0[k] = s0
        acc = zero(ComplexF64)
        p1 = rowptr[k]
        p2 = rowptr[k + 1] - Int64(1)
        for ptr in p1:p2
            acc += src[colval[ptr]]
        end
        t1 = inv_lam * acc
        w1[k] = t1
        dst[k] = c0 * s0 + c1 * t1
        k += stride
    end
    return nothing
end

function cheb_step_kernel!(dst, w2, w1, w0, cp::ComplexF64, two_inv_lam::Float64,
                           rowptr, colval, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        acc = zero(ComplexF64)
        p1 = rowptr[k]
        p2 = rowptr[k + 1] - Int64(1)
        for ptr in p1:p2
            acc += w1[colval[ptr]]
        end
        t2 = two_inv_lam * acc - w0[k]
        w2[k] = t2
        dst[k] += cp * t2
        k += stride
    end
    return nothing
end

function scale_vec_kernel!(dst, src, c::ComplexF64, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        dst[k] = c * src[k]
        k += stride
    end
    return nothing
end

function apply_diag_half_damped_kernel!(psi, masks, Vd, Wd,
                                        delta_base::Float64, e_shift::Float64, half_dt::Float64,
                                        l0, l1, l2, l3, damp_lut, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        m = masks[k]
        anc = l0[Int(m & UInt32(0xff)) + 1] +
              l1[Int((m >> 8) & UInt32(0xff)) + 1] +
              l2[Int((m >> 16) & UInt32(0xff)) + 1] +
              l3[Int((m >> 24) & UInt32(0xff)) + 1]
        E = Vd[k] - delta_base * Wd[k] - anc - e_shift
        s, c = CUDA.sincos(-half_dt * E)
        d = damp_lut[count_ones(m) + 1]
        psi[k] *= ComplexF64(d * c, d * s)
        k += stride
    end
    return nothing
end

function apply_diag_half_damped_out_kernel!(dst, src, masks, Vd, Wd,
                                            delta_base::Float64, e_shift::Float64, half_dt::Float64,
                                            l0, l1, l2, l3, damp_lut, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        m = masks[k]
        anc = l0[Int(m & UInt32(0xff)) + 1] +
              l1[Int((m >> 8) & UInt32(0xff)) + 1] +
              l2[Int((m >> 16) & UInt32(0xff)) + 1] +
              l3[Int((m >> 24) & UInt32(0xff)) + 1]
        E = Vd[k] - delta_base * Wd[k] - anc - e_shift
        s, c = CUDA.sincos(-half_dt * E)
        d = damp_lut[count_ones(m) + 1]
        dst[k] = src[k] * ComplexF64(d * c, d * s)
        k += stride
    end
    return nothing
end

function reduce_norm2_and_nr_kernel!(out_n, out_r, psi, masks, D::Int32)
    sh_n = CuStaticSharedArray(Float64, 256)
    sh_r = CuStaticSharedArray(Float64, 256)
    tid = threadIdx().x
    k = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = gridDim().x * blockDim().x
    ln = 0.0
    lr = 0.0
    @inbounds while k <= D
        z = psi[k]
        pk = real(z) * real(z) + imag(z) * imag(z)
        ln += pk
        lr += Float64(count_ones(masks[k])) * pk
        k += stride
    end
    @inbounds sh_n[tid] = ln
    @inbounds sh_r[tid] = lr
    sync_threads()
    off = Int32(128)
    while off > Int32(0)
        if tid <= off
            @inbounds sh_n[tid] += sh_n[tid + off]
            @inbounds sh_r[tid] += sh_r[tid + off]
        end
        sync_threads()
        off >>= 1
    end
    if tid == Int32(1)
        @inbounds out_n[blockIdx().x] = sh_n[1]
        @inbounds out_r[blockIdx().x] = sh_r[1]
    end
    return nothing
end

function reduce_norm2_and_w_kernel!(out_n, out_w, psi, Wd_int, D::Int32)
    sh_n = CuStaticSharedArray(Float64, 256)
    sh_w = CuStaticSharedArray(Float64, 256)
    tid = threadIdx().x
    k = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = gridDim().x * blockDim().x
    ln = 0.0
    lw = 0.0
    @inbounds while k <= D
        z = psi[k]
        pk = real(z) * real(z) + imag(z) * imag(z)
        ln += pk
        lw += Float64(Wd_int[k]) * pk
        k += stride
    end
    @inbounds sh_n[tid] = ln
    @inbounds sh_w[tid] = lw
    sync_threads()
    off = Int32(128)
    while off > Int32(0)
        if tid <= off
            @inbounds sh_n[tid] += sh_n[tid + off]
            @inbounds sh_w[tid] += sh_w[tid + off]
        end
        sync_threads()
        off >>= 1
    end
    if tid == Int32(1)
        @inbounds out_n[blockIdx().x] = sh_n[1]
        @inbounds out_w[blockIdx().x] = sh_w[1]
    end
    return nothing
end

function reduce_norm2_kernel!(out_n, psi, D::Int32)
    sh_n = CuStaticSharedArray(Float64, 256)
    tid = threadIdx().x
    k = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = gridDim().x * blockDim().x
    ln = 0.0
    @inbounds while k <= D
        z = psi[k]
        ln += real(z) * real(z) + imag(z) * imag(z)
        k += stride
    end
    @inbounds sh_n[tid] = ln
    sync_threads()
    off = Int32(128)
    while off > Int32(0)
        if tid <= off
            @inbounds sh_n[tid] += sh_n[tid + off]
        end
        sync_threads()
        off >>= 1
    end
    if tid == Int32(1)
        @inbounds out_n[blockIdx().x] = sh_n[1]
    end
    return nothing
end

# 2D-grid zero-atomic occupation weights: grid = (nb_occ, n)
function reduce_occ_weights_kernel!(out_blocks, psi, masks, D::Int32)
    sh = CuStaticSharedArray(Float64, 256)
    tid = threadIdx().x
    atom_i = blockIdx().y
    bitmask = UInt32(1) << (atom_i - Int32(1))
    k = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = gridDim().x * blockDim().x
    acc = 0.0
    @inbounds while k <= D
        if (masks[k] & bitmask) != UInt32(0)
            z = psi[k]
            acc += real(z) * real(z) + imag(z) * imag(z)
        end
        k += stride
    end
    @inbounds sh[tid] = acc
    sync_threads()
    off = Int32(128)
    while off > Int32(0)
        if tid <= off
            @inbounds sh[tid] += sh[tid + off]
        end
        sync_threads()
        off >>= 1
    end
    if tid == Int32(1)
        @inbounds out_blocks[blockIdx().x, atom_i] = sh[1]
    end
    return nothing
end

function normalize_psi_kernel!(psi, inv_nrm::Float64, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        psi[k] *= inv_nrm
        k += stride
    end
    return nothing
end

function apply_dephasing_kernel!(psi, masks, bitmask::UInt32, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        if (masks[k] & bitmask) == UInt32(0)
            psi[k] = zero(ComplexF64)
        end
        k += stride
    end
    return nothing
end

# Exact race-free sigma_i^- via CSR neighbor search (removing a 1-bit from an IS is always an IS!)
function apply_recycle_kernel!(buf, psi, masks, rowptr, colval, bitmask::UInt32, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        c = masks[k]
        if (c & bitmask) != UInt32(0)
            target = c ⊻ bitmask
            p1 = rowptr[k]
            p2 = rowptr[k + 1] - Int64(1)
            for ptr in p1:p2
                j = colval[ptr]
                if masks[j] == target
                    buf[j] = psi[k]
                    break
                end
            end
        end
        k += stride
    end
    return nothing
end

# ---------- GPU High-Level Operations ----------

function apply_exp_X_gpu!(dst::CuVector{ComplexF64}, src::CuVector{ComplexF64},
                          alpha::Float64, gprob::GPUProblem, gws::GPUWorkspace)
    coeffs = besselj_coeffs(alpha, gprob.lambda_max)
    P = length(coeffs) - 1
    D32 = Int32(gprob.D)
    threads = 256
    blocks = min(cld(gprob.D, threads), 4096)
    if P == 0
        @cuda threads=threads blocks=blocks scale_vec_kernel!(dst, src, coeffs[1], D32)
        return dst
    end
    inv_lam = 1.0 / gprob.lambda_max
    two_inv_lam = 2.0 * inv_lam
    w0 = gws.d_w0
    w1 = gws.d_w1
    w2 = gws.d_w2
    @cuda threads=threads blocks=blocks cheb_init_kernel!(
        dst, w0, w1, src, coeffs[1], coeffs[2], inv_lam, gprob.d_rowptr, gprob.d_colval, D32
    )
    for p in 2:P
        @cuda threads=threads blocks=blocks cheb_step_kernel!(
            dst, w2, w1, w0, coeffs[p + 1], two_inv_lam, gprob.d_rowptr, gprob.d_colval, D32
        )
        w0, w1, w2 = w1, w2, w0
    end
    return dst
end

function step_substep_damped_gpu!(d_psi::CuVector{ComplexF64}, gprob::GPUProblem,
                                  sched::PulseSchedule, s::Int, r::Int, gws::GPUWorkspace)
    db = sched.delta_base_sub[r, s]
    es = sched.e_shift_sub[r, s]
    alpha = 0.5 * sched.omega_sub[r, s] * sched.dt
    half_dt = 0.5 * sched.dt
    D32 = Int32(gprob.D)
    threads = 256
    blocks = min(cld(gprob.D, threads), 4096)

    @cuda threads=threads blocks=blocks apply_diag_half_damped_kernel!(
        d_psi, gprob.d_masks, gprob.d_Vd, gprob.d_Wd, db, es, half_dt,
        gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, gws.d_damp_lut, D32
    )
    apply_exp_X_gpu!(gws.d_out, d_psi, alpha, gprob, gws)
    @cuda threads=threads blocks=blocks apply_diag_half_damped_out_kernel!(
        d_psi, gws.d_out, gprob.d_masks, gprob.d_Vd, gprob.d_Wd, db, es, half_dt,
        gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, gws.d_damp_lut, D32
    )
    return nothing
end

function calc_norm2_and_nr_gpu(d_psi::CuVector{ComplexF64}, gprob::GPUProblem, gws::GPUWorkspace)
    @cuda threads=256 blocks=gws.nblocks_red reduce_norm2_and_nr_kernel!(
        gws.d_red1, gws.d_red2, d_psi, gprob.d_masks, Int32(gprob.D)
    )
    copyto!(gws.h_red1, gws.d_red1)
    copyto!(gws.h_red2, gws.d_red2)
    nrm2 = sum(gws.h_red1)
    nr_avg = nrm2 > 0.0 ? sum(gws.h_red2) / nrm2 : 0.0
    return nrm2, nr_avg
end

function calc_norm2_gpu(d_psi::CuVector{ComplexF64}, gprob::GPUProblem, gws::GPUWorkspace)
    @cuda threads=256 blocks=gws.nblocks_red reduce_norm2_kernel!(
        gws.d_red1, d_psi, Int32(gprob.D)
    )
    copyto!(gws.h_red1, gws.d_red1)
    return sum(gws.h_red1)
end

function calc_final_obs_gpu(d_psi::CuVector{ComplexF64}, gprob::GPUProblem, gws::GPUWorkspace)
    @cuda threads=256 blocks=gws.nblocks_red reduce_norm2_and_w_kernel!(
        gws.d_red1, gws.d_red2, d_psi, gprob.d_Wd_int, Int32(gprob.D)
    )
    copyto!(gws.h_red1, gws.d_red1)
    copyto!(gws.h_red2, gws.d_red2)
    nrm2 = sum(gws.h_red1)
    if nrm2 <= 0.0
        return (norm2=0.0, p_opt=0.0, mean_w=0.0)
    end
    popt_sum = 0.0
    CUDA.@allowscalar for k in gprob.opt_indices
        popt_sum += abs2(d_psi[k])
    end
    return (norm2=nrm2, p_opt=popt_sum / nrm2, mean_w=sum(gws.h_red2) / nrm2)
end

function calc_occ_weights_gpu!(w::Vector{Float64}, d_psi::CuVector{ComplexF64},
                               gprob::GPUProblem, gws::GPUWorkspace)
    @cuda threads=256 blocks=(gws.nblocks_occ, gprob.n) reduce_occ_weights_kernel!(
        gws.d_occ_blocks, d_psi, gprob.d_masks, Int32(gprob.D)
    )
    copyto!(gws.h_occ_blocks, gws.d_occ_blocks)
    @inbounds for i in 1:gprob.n
        s = 0.0
        for b in 1:gws.nblocks_occ
            s += gws.h_occ_blocks[b, i]
        end
        w[i] = s
    end
    return w
end

function normalize_psi_gpu!(d_psi::CuVector{ComplexF64}, nrm2::Float64, D::Int)
    inv_nrm = 1.0 / sqrt(nrm2)
    threads = 256
    blocks = min(cld(D, threads), 4096)
    @cuda threads=threads blocks=blocks normalize_psi_kernel!(d_psi, inv_nrm, Int32(D))
    return nothing
end

function apply_jump_gpu!(d_psi::CuVector{ComplexF64}, gprob::GPUProblem, gws::GPUWorkspace,
                         gamma_tot::Float64, frac_to_g::Float64, gamma_deph::Float64,
                         w_scratch::Vector{Float64}, rng::AbstractRNG)
    calc_occ_weights_gpu!(w_scratch, d_psi, gprob, gws)
    W = sum(w_scratch)
    if W <= 0.0
        return (:none, 0)
    end
    x = rand(rng) * W
    i = 1
    acc = w_scratch[1]
    while acc < x && i < gprob.n
        i += 1
        acc += w_scratch[i]
    end
    bitmask = UInt32(1) << (i - 1)
    gamma_eff = gamma_tot + gamma_deph
    xi = rand(rng) * gamma_eff
    D32 = Int32(gprob.D)
    threads = 256
    blocks = min(cld(gprob.D, threads), 4096)

    if xi < frac_to_g * gamma_tot
        fill!(gws.d_buf, zero(ComplexF64))
        @cuda threads=threads blocks=blocks apply_recycle_kernel!(
            gws.d_buf, d_psi, gprob.d_masks, gprob.d_rowptr, gprob.d_colval, bitmask, D32
        )
        copyto!(d_psi, gws.d_buf)
        nrm2 = calc_norm2_gpu(d_psi, gprob, gws)
        nrm2 <= 0.0 && return (:loss, i)
        normalize_psi_gpu!(d_psi, nrm2, gprob.D)
        return (:recycle, i)
    elseif xi < gamma_tot
        return (:loss, i)
    else
        @cuda threads=threads blocks=blocks apply_dephasing_kernel!(d_psi, gprob.d_masks, bitmask, D32)
        nrm2 = calc_norm2_gpu(d_psi, gprob, gws)
        nrm2 <= 0.0 && return (:loss, i)
        normalize_psi_gpu!(d_psi, nrm2, gprob.D)
        return (:dephasing, i)
    end
end

# ---------- Open-System Shot Sampler (for 2-stage decoding) ----------

function sample_indices_from_probs(probs::Vector{Float64}, n_draw::Int, rng::AbstractRNG)
    n_draw <= 0 && return Int[]
    cdf = cumsum(probs)
    total = cdf[end]
    total <= 0.0 && return Int[]
    inv_tot = 1.0 / total
    out = Vector{Int}(undef, n_draw)
    @inbounds for j in 1:n_draw
        u = rand(rng) * total
        idx = searchsortedfirst(cdf, u)
        out[j] = min(idx, length(probs))
    end
    return out
end

# ---------- GPU Open-System Evaluator ----------

function evaluate_open_system_gpu(gprob::GPUProblem, prob_cpu::ProblemData, gws::GPUWorkspace,
                                  sched::PulseSchedule, delta_atom_rad::Matrix{Float64},
                                  atom_to_ch::Vector{Int}, tau_us::Float64,
                                  frac_to_g::Float64, gamma_deph::Float64,
                                  n_cond::Int, seed::Int;
                                  save_shots::Int=0, shots_out_path::String="")
    CUDA.synchronize()
    t_start = time()
    gamma_tot = tau_us > 0.0 ? 1.0 / tau_us : 0.0
    gamma_eff = gamma_tot + gamma_deph
    has_jumps = (frac_to_g > 0.0 && gamma_tot > 0.0) || (gamma_deph > 0.0)
    copyto!(gws.d_damp_lut, make_damp_lut_cpu(gamma_eff, sched.dt))

    K = sched.K
    q = sched.q
    n_steps = K * q

    S_hist = Vector{Float64}(undef, n_steps)
    Nr_hist = Vector{Float64}(undef, n_steps)
    # Keep entire no-jump history directly in GPU VRAM (19 MB * 160 = ~3.0 GB on A100!)
    psi_hist_gpu = has_jumps ? Vector{CuVector{ComplexF64}}(undef, n_steps) : CuVector{ComplexF64}[]

    d_psi = CUDA.zeros(ComplexF64, gprob.D)
    CUDA.@allowscalar d_psi[1] = 1.0 + 0.0im

    step_idx = 0
    for s in 1:K
        upload_luts!(gws, @view(delta_atom_rad[:, s]), atom_to_ch, gprob.n)
        for r in 1:q
            step_idx += 1
            step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
            nrm2, nr_avg = calc_norm2_and_nr_gpu(d_psi, gprob, gws)
            S_hist[step_idx] = nrm2
            Nr_hist[step_idx] = nr_avg
            if has_jumps
                psi_hist_gpu[step_idx] = copy(d_psi)
            end
        end
    end

    obs0 = calc_final_obs_gpu(d_psi, gprob, gws)
    P0 = obs0.norm2
    p_opt_0 = obs0.p_opt
    mean_w_0 = obs0.mean_w
    time_avg_Nr_nojump = mean(Nr_hist)
    CUDA.synchronize()
    nojump_wall = time() - t_start

    # Optional shot sampling from no-jump final state
    shots_rng = Random.Xoshiro(seed + 777777)
    sampled_bitstrings = String[]
    n_lost_shots = 0

    if !has_jumps || gamma_eff == 0.0
        if save_shots > 0 && !isempty(shots_out_path)
            h_psi0 = Array(d_psi)
            probs0 = abs2.(h_psi0)
            n_surv_draws = gamma_eff == 0.0 ? save_shots : count(_ -> rand(shots_rng) < P0, 1:save_shots)
            n_lost_shots = save_shots - n_surv_draws
            idxs = sample_indices_from_probs(probs0, n_surv_draws, shots_rng)
            for idx in idxs
                push!(sampled_bitstrings, mask_to_bitstring(prob_cpu.masks[idx], prob_cpu.n))
            end
            mkpath(dirname(shots_out_path))
            open(shots_out_path, "w") do io
                write(io, to_json(Dict(
                    "n_shots_total" => save_shots,
                    "n_shots_survived" => n_surv_draws,
                    "n_shots_lost" => n_lost_shots,
                    "bitstrings_survived" => sampled_bitstrings,
                )))
            end
        end
        CUDA.unsafe_free!(d_psi)
        copyto!(gws.d_damp_lut, ones(Float64, 32))
        return Dict{String,Any}(
            "device" => CUDA.name(CUDA.device()),
            "method" => gamma_eff == 0.0 ? "unitary_exact_gpu" : "exact_nojump_pure_loss_gpu",
            "tau_us" => tau_us,
            "gamma_tot_per_us" => gamma_tot,
            "frac_to_g" => frac_to_g,
            "gamma_deph_per_us" => gamma_deph,
            "dt_us" => sched.dt,
            "T_max_us" => sched.T_max,
            "n_cond_traj" => 0,
            "P0_nojump" => P0,
            "P_opt_nojump_post" => p_opt_0,
            "mean_w_nojump_post" => mean_w_0,
            "time_avg_Nr_nojump" => time_avg_Nr_nojump,
            "survival" => P0,
            "se_survival" => 0.0,
            "P_emb_opt_joint" => P0 * p_opt_0,
            "se_P_emb_opt_joint" => 0.0,
            "P_emb_opt_post" => p_opt_0,
            "se_P_emb_opt_post" => 0.0,
            "mean_emb_w_post" => mean_w_0,
            "mean_jumps_per_traj" => gamma_eff == 0.0 ? 0.0 : (1.0 - P0),
            "cond_surv_count" => 0,
            "jump_counts" => Dict("loss" => 0, "recycle" => 0, "dephasing" => 0),
            "nojump_wall_sec" => round(nojump_wall; digits=3),
            "total_wall_sec" => round(time() - t_start; digits=3),
        )
    end

    # Allocate shots across no-jump vs conditional trajectories before loop
    shot_alloc_cond = zeros(Int, n_cond)
    n0_shots = 0
    if save_shots > 0 && !isempty(shots_out_path)
        for _ in 1:save_shots
            if rand(shots_rng) < P0
                n0_shots += 1
            else
                shot_alloc_cond[rand(shots_rng, 1:n_cond)] += 1
            end
        end
        if n0_shots > 0
            h_psi0 = Array(d_psi)
            probs0 = abs2.(h_psi0)
            for idx in sample_indices_from_probs(probs0, n0_shots, shots_rng)
                push!(sampled_bitstrings, mask_to_bitstring(prob_cpu.masks[idx], prob_cpu.n))
            end
        end
    end

    # Conditional First-Jump Stratified MCWF on GPU
    surv_vec = zeros(Float64, n_cond)
    popt_vec = zeros(Float64, n_cond)
    w_vec = zeros(Float64, n_cond)
    njump_vec = zeros(Float64, n_cond)
    cnt_loss = 0
    cnt_rec = 0
    cnt_deph = 0
    w_scratch = zeros(Float64, gprob.n)

    for t_idx in 1:n_cond
        rng = Random.Xoshiro(seed + 10007 * t_idx)
        r1 = P0 + rand(rng) * (1.0 - P0)
        j1 = n_steps
        for j in 1:n_steps
            if S_hist[j] <= r1
                j1 = j
                break
            end
        end
        copyto!(d_psi, psi_hist_gpu[j1])
        jtype, _ = apply_jump_gpu!(d_psi, gprob, gws, gamma_tot, frac_to_g, gamma_deph, w_scratch, rng)
        nj = 1
        if jtype == :loss
            cnt_loss += 1
            surv_vec[t_idx] = 0.0
            popt_vec[t_idx] = 0.0
            w_vec[t_idx] = 0.0
            njump_vec[t_idx] = nj
            n_lost_shots += shot_alloc_cond[t_idx]
            continue
        elseif jtype == :recycle
            cnt_rec += 1
        elseif jtype == :dephasing
            cnt_deph += 1
        end

        r_next = rand(rng)
        lost = false
        cur_s = -1
        for j in (j1 + 1):n_steps
            s = fld(j - 1, q) + 1
            r = mod(j - 1, q) + 1
            if s != cur_s
                upload_luts!(gws, @view(delta_atom_rad[:, s]), atom_to_ch, gprob.n)
                cur_s = s
            end
            step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
            nrm2 = calc_norm2_gpu(d_psi, gprob, gws)
            if nrm2 <= r_next
                jtype, _ = apply_jump_gpu!(d_psi, gprob, gws, gamma_tot, frac_to_g, gamma_deph, w_scratch, rng)
                nj += 1
                if jtype == :loss
                    cnt_loss += 1
                    lost = true
                    break
                elseif jtype == :recycle
                    cnt_rec += 1
                elseif jtype == :dephasing
                    cnt_deph += 1
                end
                r_next = rand(rng)
            end
        end

        njump_vec[t_idx] = Float64(nj)
        if lost
            surv_vec[t_idx] = 0.0
            popt_vec[t_idx] = 0.0
            w_vec[t_idx] = 0.0
            n_lost_shots += shot_alloc_cond[t_idx]
        else
            obs = calc_final_obs_gpu(d_psi, gprob, gws)
            surv_vec[t_idx] = 1.0
            popt_vec[t_idx] = obs.p_opt
            w_vec[t_idx] = obs.mean_w
            if shot_alloc_cond[t_idx] > 0
                h_psif = Array(d_psi)
                probsf = abs2.(h_psif)
                for idx in sample_indices_from_probs(probsf, shot_alloc_cond[t_idx], shots_rng)
                    push!(sampled_bitstrings, mask_to_bitstring(prob_cpu.masks[idx], prob_cpu.n))
                end
            end
        end
    end

    # Free GPU history explicitly
    for v in psi_hist_gpu
        CUDA.unsafe_free!(v)
    end
    empty!(psi_hist_gpu)
    CUDA.unsafe_free!(d_psi)
    copyto!(gws.d_damp_lut, ones(Float64, 32))
    CUDA.reclaim()

    if save_shots > 0 && !isempty(shots_out_path)
        mkpath(dirname(shots_out_path))
        open(shots_out_path, "w") do io
            write(io, to_json(Dict(
                "n_shots_total" => save_shots,
                "n_shots_survived" => length(sampled_bitstrings),
                "n_shots_lost" => n_lost_shots,
                "bitstrings_survived" => sampled_bitstrings,
            )))
        end
    end

    S_c = mean(surv_vec)
    Pj_c = mean(popt_vec)
    Wj_c = mean(w_vec)
    J_c = mean(njump_vec)

    S = P0 + (1.0 - P0) * S_c
    se_S = (1.0 - P0) * (n_cond > 1 ? std(surv_vec) / sqrt(n_cond) : 0.0)
    Pj = P0 * p_opt_0 + (1.0 - P0) * Pj_c
    se_Pj = (1.0 - P0) * (n_cond > 1 ? std(popt_vec) / sqrt(n_cond) : 0.0)
    Ppost = S > 0.0 ? Pj / S : NaN
    se_Ppost = (S > 0.0 && n_cond > 1) ? ((1.0 - P0) / S) * std(popt_vec .- Ppost .* surv_vec) / sqrt(n_cond) : NaN
    Wpost = S > 0.0 ? (P0 * mean_w_0 + (1.0 - P0) * Wj_c) / S : NaN
    mean_jumps = (1.0 - P0) * J_c

    CUDA.synchronize()
    return Dict{String,Any}(
        "device" => CUDA.name(CUDA.device()),
        "method" => "stratified_conditional_first_jump_mcwf_gpu",
        "tau_us" => tau_us,
        "gamma_tot_per_us" => gamma_tot,
        "frac_to_g" => frac_to_g,
        "gamma_deph_per_us" => gamma_deph,
        "dt_us" => sched.dt,
        "T_max_us" => sched.T_max,
        "n_cond_traj" => n_cond,
        "seed" => seed,
        "P0_nojump" => P0,
        "P_opt_nojump_post" => p_opt_0,
        "mean_w_nojump_post" => mean_w_0,
        "time_avg_Nr_nojump" => time_avg_Nr_nojump,
        "survival" => S,
        "se_survival" => se_S,
        "P_emb_opt_joint" => Pj,
        "se_P_emb_opt_joint" => se_Pj,
        "P_emb_opt_post" => Ppost,
        "se_P_emb_opt_post" => se_Ppost,
        "mean_emb_w_post" => Wpost,
        "mean_jumps_per_traj" => mean_jumps,
        "cond_surv_count" => Int(round(sum(surv_vec))),
        "jump_counts" => Dict("loss" => cnt_loss, "recycle" => cnt_rec, "dephasing" => cnt_deph),
        "nojump_wall_sec" => round(nojump_wall; digits=3),
        "total_wall_sec" => round(time() - t_start; digits=3),
    )
end

# ---------- Reweighting for 16-Instance K23 Cross-Weight Transfer ----------

function reweight_k23_problem(base::ProblemData, w_in::Vector{Int})
    @assert length(w_in) == length(base.center_atoms) == 5
    base_max = maximum(base.emb_weights)
    w_scale = 2 * maximum(w_in)
    new_emb_w = copy(base.emb_weights)
    cset = Set(base.center_atoms)
    for i in 1:base.n
        if !((i - 1) in cset)
            new_emb_w[i] = (base.emb_weights[i] == base_max) ? (2 * w_scale) : w_scale
        end
    end
    for (k, c_idx0) in enumerate(base.center_atoms)
        new_emb_w[c_idx0 + 1] = w_scale + w_in[k]
    end
    max_w = Float64(maximum(new_emb_w))
    w_tilde = Float64.(new_emb_w) ./ max_w
    D = base.D
    Wd = Vector{Float64}(undef, D)
    Wd_int = Vector{Int}(undef, D)
    masks = base.masks
    Threads.@threads for k in 1:D
        s = masks[k]
        wd = 0.0
        wint = 0
        tmp = s
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            @inbounds wd += w_tilde[i]
            @inbounds wint += new_emb_w[i]
            tmp &= tmp - UInt32(1)
        end
        @inbounds Wd[k] = wd
        @inbounds Wd_int[k] = wint
    end
    mid_W = 0.5 * (minimum(Wd) + maximum(Wd))
    opt_emb_w = maximum(Wd_int)
    opt_indices = findall(==(opt_emb_w), Wd_int)
    return ProblemData(base.n, base.m_emb, D, base.coords, new_emb_w, w_tilde, base.center_atoms,
                       masks, base.rowptr, base.colval, base.lambda_max,
                       base.Vd, Wd, Wd_int, base.mid_V, mid_W, opt_emb_w, opt_indices)
end

function generate_16_k23_instances(base::ProblemData)
    rng = MersenneTwister(20261206)
    same_list = Vector{Vector{Int}}()
    flip_list = Vector{Vector{Int}}()
    seen = Set{Vector{Int}}()
    push!(seen, [5, 3, 4, 3, 4])
    while length(same_list) < 8 || length(flip_list) < 8
        w_in = [rand(rng, 1:7) for _ in 1:5]
        w_in in seen && continue
        wA = w_in[1] + w_in[2]
        wB = w_in[3] + w_in[4] + w_in[5]
        wA == wB && continue
        prob_new = reweight_k23_problem(base, w_in)
        length(prob_new.opt_indices) != 1 && continue
        # Check physical ground state at delta_end = 16 MHz
        delta_end = 2π * 16.0
        best_E = Inf; best_idx = 1
        @inbounds for k in 1:prob_new.D
            E = prob_new.Vd[k] - delta_end * prob_new.Wd[k]
            if E < best_E
                best_E = E; best_idx = k
            end
        end
        prob_new.Wd_int[best_idx] != prob_new.opt_emb_w && continue
        push!(seen, w_in)
        if wB > wA && length(same_list) < 8
            push!(same_list, w_in)
        elseif wA > wB && length(flip_list) < 8
            push!(flip_list, w_in)
        end
    end
    instances = NamedTuple[]
    for (idx, w_in) in enumerate(same_list)
        push!(instances, (id="same_$idx", group="same_partB", w_in=w_in))
    end
    for (idx, w_in) in enumerate(flip_list)
        push!(instances, (id="flip_$idx", group="flip_partA", w_in=w_in))
    end
    return instances
end

# ---------- CLI Modes ----------

function run_validate_unitary_gpu()
    in_dir = _cuda_arg_val("--in-dir", "planA_v2_cyclic")
    pulse_csv = _cuda_arg_val("--pulse-csv", "")
    ref_val = parse(Float64, _cuda_arg_val("--ref-popt", "0.5025726711478151"))
    @assert isfile(pulse_csv) "Missing --pulse-csv $pulse_csv"

    println("[GPU] Device: $(CUDA.name(CUDA.device())) (VRAM $(round(CUDA.total_memory()/1e9; digits=1)) GB)")
    prob = load_problem(in_dir; a_um=5.2)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    sched, delta_atom_rad, T_max, slice_dt = load_atom_detuning_csv_gpu(pulse_csv, prob, 0.0125)
    atom_to_ch = collect(1:prob.n)

    # Warmup + timed run
    res = evaluate_open_system_gpu(gprob, prob, gws, sched, delta_atom_rad, atom_to_ch, 0.0, 0.0, 0.0, 0, 1)
    diff = abs(res["P_emb_opt_joint"] - ref_val)
    @printf("GPU Unitary Check: P_opt=%.10f vs ref=%.10f (diff=%.3e, wall=%.3fs)\n",
            res["P_emb_opt_joint"], ref_val, diff, res["total_wall_sec"])
    @assert diff < 1e-7 "GPU unitary check FAILED: diff=$diff"
    println("PASS: GPU unitary validation matched CPU reference!")
end

function run_batch_gpu()
    in_dir = _cuda_arg_val("--in-dir", "planA_v2_cyclic")
    runs_root = _cuda_arg_val("--runs-root", "")
    runs_csv = _cuda_arg_val("--runs", "")
    topo_tag = _cuda_arg_val("--topology-tag", "k23")
    regime_tag = _cuda_arg_val("--regime-tag", "full_mcwf")
    tau_us = parse(Float64, _cuda_arg_val("--tau-us", "150.0"))
    frac_to_g = parse(Float64, _cuda_arg_val("--frac-to-g", "0.25"))
    gamma_deph = parse(Float64, _cuda_arg_val("--gamma-deph", "0.04"))
    dt_eval = parse(Float64, _cuda_arg_val("--dt", "0.025"))
    n_cond_t2 = parse(Int, _cuda_arg_val("--n-cond-t2", "100"))
    n_cond_t4 = parse(Int, _cuda_arg_val("--n-cond-t4", "100"))
    base_seed = parse(Int, _cuda_arg_val("--seed", "20261220"))
    save_shots = parse(Int, _cuda_arg_val("--save-shots", "0"))
    out_dir = _cuda_arg_val("--out-dir", "open_system_mcwf_gpu")
    resume = _cuda_has_flag("--resume")

    mkpath(out_dir)
    println("[GPU Batch] Device: $(CUDA.name(CUDA.device())) (VRAM $(round(CUDA.total_memory()/1e9; digits=1)) GB)")
    prob = load_problem(in_dir; a_um=5.2)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_to_ch = collect(1:prob.n)

    run_names = [strip(x) for x in split(runs_csv, ',') if !isempty(strip(x))]
    for (idx, rname) in enumerate(run_names)
        out_path = joinpath(out_dir, "$(topo_tag)_$(rname)_$(regime_tag).json")
        if resume && isfile(out_path)
            println("[SKIP resume] $out_path already exists.")
            continue
        end
        rdir = joinpath(runs_root, rname)
        csv_path = joinpath(rdir, "best_atom_detuning_MHz.csv")
        @assert isfile(csv_path) "Missing CSV: $csv_path"

        sched, delta_atom_rad, T_max, slice_dt = load_atom_detuning_csv_gpu(csv_path, prob, dt_eval)
        n_cond = T_max <= 2.5 ? n_cond_t2 : n_cond_t4
        ref = read_run_summary_ref_gpu(rdir)
        shots_path = save_shots > 0 ? joinpath(out_dir, "$(topo_tag)_$(rname)_$(regime_tag)_shots.json") : ""

        println("step $idx/$(length(run_names)) [GPU] $topo_tag/$rname ($regime_tag, T=$(T_max)us, N_cond=$n_cond)")
        flush(stdout)
        res = evaluate_open_system_gpu(
            gprob, prob, gws, sched, delta_atom_rad, atom_to_ch,
            tau_us, frac_to_g, gamma_deph, n_cond, base_seed + 100000 * idx;
            save_shots=save_shots, shots_out_path=shots_path,
        )
        res["topology"] = topo_tag
        res["in_dir"] = in_dir
        res["run_name"] = rname
        res["run_dir"] = rdir
        res["regime"] = regime_tag
        res["n_emb"] = prob.n
        res["D"] = prob.D
        res["opt_emb_w"] = prob.opt_emb_w
        res["unitary_mode"] = ref.mode
        res["n_channels"] = ref.n_channels
        res["unitary_P_emb_opt_ref"] = ref.p_opt_ref
        res["unitary_mean_emb_w_ref"] = ref.mean_w_ref

        open(out_path, "w") do io
            write(io, to_json(res))
        end
        @printf("  -> S=%.4f+-%.4f | P_joint=%.4f+-%.4f | P_post=%.4f+-%.4f | wall=%.2fs\n",
                res["survival"], res["se_survival"],
                res["P_emb_opt_joint"], res["se_P_emb_opt_joint"],
                res["P_emb_opt_post"], res["se_P_emb_opt_post"],
                res["total_wall_sec"])
        flush(stdout)
    end
end

function run_transfer_gpu()
    in_dir = _cuda_arg_val("--in-dir", "planA_v2_cyclic")
    runs_root = _cuda_arg_val("--runs-root", "")
    runs_csv = _cuda_arg_val("--runs", "")
    tau_us = parse(Float64, _cuda_arg_val("--tau-us", "150.0"))
    frac_to_g = parse(Float64, _cuda_arg_val("--frac-to-g", "0.25"))
    gamma_deph = parse(Float64, _cuda_arg_val("--gamma-deph", "0.04"))
    dt_eval = parse(Float64, _cuda_arg_val("--dt", "0.025"))
    n_cond_t2 = parse(Int, _cuda_arg_val("--n-cond-t2", "48"))
    n_cond_t4 = parse(Int, _cuda_arg_val("--n-cond-t4", "48"))
    base_seed = parse(Int, _cuda_arg_val("--seed", "20261230"))
    out_dir = _cuda_arg_val("--out-dir", "open_system_transfer_gpu")
    inst_filter_csv = _cuda_arg_val("--instance-ids", "")
    resume = _cuda_has_flag("--resume")

    mkpath(out_dir)
    println("[GPU Transfer] Device: $(CUDA.name(CUDA.device())) (VRAM $(round(CUDA.total_memory()/1e9; digits=1)) GB)")
    base_prob = load_problem(in_dir; a_um=5.2)
    instances = generate_16_k23_instances(base_prob)
    if !isempty(strip(inst_filter_csv))
        keep_ids = Set(strip(x) for x in split(inst_filter_csv, ',') if !isempty(strip(x)))
        instances = [inst for inst in instances if inst.id in keep_ids]
        println("[GPU Transfer] Filtered to $(length(instances)) instances: $(join([x.id for x in instances], ","))")
    end
    run_names = [strip(x) for x in split(runs_csv, ',') if !isempty(strip(x))]
    gws = GPUWorkspace(base_prob.D, base_prob.n)
    atom_to_ch = collect(1:base_prob.n)

    # Preload all pulse CSVs
    pulses = Dict{String,Any}()
    for rname in run_names
        csv_path = joinpath(runs_root, rname, "best_atom_detuning_MHz.csv")
        @assert isfile(csv_path) "Missing CSV: $csv_path"
        _, delta_atom_rad, T_max, slice_dt = load_atom_detuning_csv_gpu(csv_path, base_prob, dt_eval)
        pulses[rname] = (delta=delta_atom_rad, T_max=T_max, slice_dt=slice_dt)
    end

    total_jobs = length(instances) * length(run_names)
    done_jobs = 0

    for (inst_idx, inst) in enumerate(instances)
        prob_i = reweight_k23_problem(base_prob, inst.w_in)
        gprob_i = to_gpu_problem(prob_i)
        for (p_idx, rname) in enumerate(run_names)
            done_jobs += 1
            out_path = joinpath(out_dir, "transfer_$(inst.id)_$(rname).json")
            if resume && isfile(out_path)
                println("[SKIP resume] $out_path")
                continue
            end
            pinfo = pulses[rname]
            sched = build_schedule(prob_i, pinfo.T_max, dt_eval; slice_dt=pinfo.slice_dt)
            n_cond = pinfo.T_max <= 2.5 ? n_cond_t2 : n_cond_t4
            println("step $done_jobs/$total_jobs [GPU Transfer] $(inst.id) ($(inst.group)) | $rname (N_cond=$n_cond)")
            flush(stdout)
            res = evaluate_open_system_gpu(
                gprob_i, prob_i, gws, sched, pinfo.delta, atom_to_ch,
                tau_us, frac_to_g, gamma_deph, n_cond, base_seed + 10000 * inst_idx + 100 * p_idx
            )
            res["instance_id"] = inst.id
            res["group"] = inst.group
            res["w_in"] = inst.w_in
            res["run_name"] = rname
            res["opt_emb_w"] = prob_i.opt_emb_w
            open(out_path, "w") do io
                write(io, to_json(res))
            end
            @printf("  -> P_joint=%.4f+-%.4f | P_post=%.4f | wall=%.2fs\n",
                    res["P_emb_opt_joint"], res["se_P_emb_opt_joint"],
                    res["P_emb_opt_post"], res["total_wall_sec"])
            flush(stdout)
        end
        CUDA.unsafe_free!(gprob_i.d_masks); CUDA.unsafe_free!(gprob_i.d_rowptr)
        CUDA.unsafe_free!(gprob_i.d_colval); CUDA.unsafe_free!(gprob_i.d_Vd)
        CUDA.unsafe_free!(gprob_i.d_Wd); CUDA.unsafe_free!(gprob_i.d_Wd_int)
        CUDA.reclaim()
    end
end

function cuda_main()
    if _cuda_has_flag("--validate-unitary")
        run_validate_unitary_gpu()
    elseif _cuda_has_flag("--batch-run")
        run_batch_gpu()
    elseif _cuda_has_flag("--transfer-run")
        run_transfer_gpu()
    else
        println("Usage: julia planA_v2_mcwf_cuda.jl [--validate-unitary | --batch-run | --transfer-run] ...")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cuda_main()
end
