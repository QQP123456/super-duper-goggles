#!/usr/bin/env julia
# =============================================================================
# planA_v2_ancilla_grape.jl
#
# Ancilla-Only GRAPE Optimization on the 31-Atom Weighted K_{2,3} King's-Grid
# Gadget (D = 1,096,580 blockade subspace, real 87Rb 70S_{1/2} Hamiltonian):
#
#   Red Line 1 (Locked Centers & Boundary-Zero Ancilla Control):
#     - 5 center atoms remain strictly at Delta_c(t) = w_tilde_c * Delta_base(t).
#     - 26 ancilla atoms follow Delta_a(t) = w_tilde_a * Delta_base(t) + W_env(t) * u_{g(a), s}
#       with W_env(t) = sin^2(pi * t / T_max), so delta_a(0) = delta_a(T) = 0 and H(T) is untouched.
#
#   Red Line 2 (Strictly Answer-Blind Energy Objective):
#     - Minimize J = -<psi(T)|W_emb|psi(T)> + lambda_smooth * sum ((delta_{m,s+1}-delta_{m,s})/2pi)^2
#       with lambda_smooth = 0.01 / M and initial controls u_0 = 0 (baseline sweep).
#
# Usage:
#   julia --threads=6 --project=@v1.12 planA_v2_ancilla_grape.jl --benchmark-only
#   julia --threads=6 --project=@v1.12 planA_v2_ancilla_grape.jl --grad-check
#   julia --threads=6 --project=@v1.12 planA_v2_ancilla_grape.jl --mode grouped --t-max 2.0 --dt-opt 0.025 --iters 25 --out-dir ...
#   julia --threads=6 --project=@v1.12 planA_v2_ancilla_grape.jl --eval-pulse <best_pulse.csv> --in-dir <dir> --out-json <path>
# =============================================================================

using GRAPE
using LinearAlgebra
using Printf
using Random

const HERE = @__DIR__
const C6_RAD = 2π * 862690.0  # rad * um^6 / us (87Rb 70S_{1/2})

function _arg_val(flag::String, default::String)
    for i in 1:(length(ARGS) - 1)
        if ARGS[i] == flag
            return ARGS[i + 1]
        end
    end
    return default
end

# ---------- Minimal I/O & JSON Helpers ----------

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
        x = parse(Float64, toks[2])
        y = parse(Float64, toks[3])
        w = parse(Int, toks[4])
        push!(coords, (x, y))
        push!(weights, w)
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

# ---------- Blockade Subspace & Sparse Operator Construction ----------

function enumerate_independent_sets(n::Int, adj_mask::Vector{UInt32})
    masks = UInt32[]
    sizehint!(masks, 1_150_000)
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
    max_deg = Int(maximum(deg))
    return rowptr, colval, max_deg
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
        vd = 0.0
        wd = 0.0
        wint = 0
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

# ---------- Baseline Pulse Schedule ----------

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

# ---------- Bessel J_p(R) & Chebyshev exp(-i * alpha * X) * psi ----------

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

struct Workspace
    w0::Vector{ComplexF64}
    w1::Vector{ComplexF64}
    w2::Vector{ComplexF64}
    out::Vector{ComplexF64}
    h0::Matrix{Float64}
    h1::Matrix{Float64}
    h2::Matrix{Float64}
    h3::Matrix{Float64}
    lut0::Vector{Float64}
    lut1::Vector{Float64}
    lut2::Vector{Float64}
    lut3::Vector{Float64}
end

function Workspace(D::Int, nt::Int)
    return Workspace(
        Vector{ComplexF64}(undef, D),
        Vector{ComplexF64}(undef, D),
        Vector{ComplexF64}(undef, D),
        Vector{ComplexF64}(undef, D),
        zeros(Float64, 256, nt),
        zeros(Float64, 256, nt),
        zeros(Float64, 256, nt),
        zeros(Float64, 256, nt),
        zeros(Float64, 256),
        zeros(Float64, 256),
        zeros(Float64, 256),
        zeros(Float64, 256),
    )
end

function cheb_init!(dst::Vector{ComplexF64}, w0::Vector{ComplexF64}, w1::Vector{ComplexF64},
                    src::Vector{ComplexF64}, c0::ComplexF64, c1::ComplexF64, inv_lam::Float64,
                    rowptr::Vector{Int}, colval::Vector{Int32}, D::Int, nt::Int)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            s0 = src[k]
            w0[k] = s0
            acc = zero(ComplexF64)
            p1 = rowptr[k]
            p2 = rowptr[k + 1] - 1
            for ptr in p1:p2
                acc += src[colval[ptr]]
            end
            t1 = inv_lam * acc
            w1[k] = t1
            dst[k] = c0 * s0 + c1 * t1
        end
    end
end

function cheb_step!(dst::Vector{ComplexF64}, w2::Vector{ComplexF64},
                    w1::Vector{ComplexF64}, w0::Vector{ComplexF64},
                    cp::ComplexF64, two_inv_lam::Float64,
                    rowptr::Vector{Int}, colval::Vector{Int32}, D::Int, nt::Int)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            acc = zero(ComplexF64)
            p1 = rowptr[k]
            p2 = rowptr[k + 1] - 1
            for ptr in p1:p2
                acc += w1[colval[ptr]]
            end
            t2 = two_inv_lam * acc - w0[k]
            w2[k] = t2
            dst[k] += cp * t2
        end
    end
end

function apply_exp_X!(dst::Vector{ComplexF64}, src::Vector{ComplexF64},
                        alpha::Float64, lambda_max::Float64,
                        rowptr::Vector{Int}, colval::Vector{Int32},
                        ws::Workspace)
    coeffs = besselj_coeffs(alpha, lambda_max)
    P = length(coeffs) - 1
    D = length(src)
    if P == 0
        @inbounds @simd for k in 1:D
            dst[k] = coeffs[1] * src[k]
        end
        return dst
    end
    inv_lam = 1.0 / lambda_max
    two_inv_lam = 2.0 * inv_lam
    nt = Threads.nthreads()
    w0 = ws.w0
    w1 = ws.w1
    w2 = ws.w2
    cheb_init!(dst, w0, w1, src, coeffs[1], coeffs[2], inv_lam, rowptr, colval, D, nt)
    for p in 2:P
        cheb_step!(dst, w2, w1, w0, coeffs[p + 1], two_inv_lam, rowptr, colval, D, nt)
        w0, w1, w2 = w1, w2, w0
    end
    return dst
end

# ---------- Channel Mapping & 4-Byte LUTs ----------

function parse_json_string_array(json_path::AbstractString, key::AbstractString)
    txt = read(json_path, String)
    pat = Regex("\"" * key * "\"\\s*:\\s*\\[([^\\]]*)\\]")
    m = match(pat, txt)
    m === nothing && error("Could not find array key '$key' in $json_path")
    out = String[]
    for qm in eachmatch(r"\"([^\"]+)\"", m.captures[1])
        push!(out, qm.captures[1])
    end
    return out
end

function build_channel_map(n::Int, center_atoms::Vector{Int}, emb_weights::Vector{Int}, mode::String;
                           coords::Union{Nothing,Vector{Tuple{Float64,Float64}}}=nothing,
                           role_json::String="")
    cset = Set(center_atoms)  # 0-based indices
    atom_to_ch = zeros(Int, n)
    ch_names = String[]
    if mode == "grouped"
        # Channel 1: copy-line/bulk ancillas (maximum non-center ancilla weight, e.g. 20 or 28)
        # Channel 2: endpoint/corner ancillas (smaller non-center ancilla weights, e.g. 10 or 14)
        anc_ws = [emb_weights[i] for i in 1:n if !((i - 1) in cset)]
        max_w = maximum(anc_ws)
        min_w = minimum(anc_ws)
        push!(ch_names, "anc_chain_w$(max_w)")
        push!(ch_names, "anc_end_w$(min_w)")
        for i in 1:n
            (i - 1) in cset && continue
            atom_to_ch[i] = (emb_weights[i] == max_w) ? 1 : 2
        end
    elseif mode == "parity_role"
        @assert coords !== nothing && length(coords) == n "parity_role mode requires coords of length n=$n"
        adj = [Int[] for _ in 1:n]
        for i in 1:(n - 1), j in (i + 1):n
            d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
            if d2 <= 2.25
                push!(adj[i], j)
                push!(adj[j], i)
            end
        end
        d_cen = fill(-1, n)
        q = Int[]
        for c0 in center_atoms
            idx = c0 + 1
            d_cen[idx] = 0
            push!(q, idx)
        end
        head = 1
        while head <= length(q)
            u = q[head]; head += 1
            for v in adj[u]
                if d_cen[v] == -1
                    d_cen[v] = d_cen[u] + 1
                    push!(q, v)
                end
            end
        end
        @assert all(>=(0), d_cen) "Disconnected atom in parity_role BFS!"
        min_anc_w = minimum(emb_weights[i] for i in 1:n if !((i - 1) in cset))
        labels = Vector{String}(undef, n)
        for i in 1:n
            if (i - 1) in cset
                labels[i] = "CENTER"
            else
                deg_i = length(adj[i])
                role = (emb_weights[i] == min_anc_w) ? "end" : (deg_i >= 3 ? "junc" : "chain")
                labels[i] = "anc_$(role)_p$(d_cen[i] % 2)"
            end
        end
        canon = ["anc_chain_p0", "anc_chain_p1", "anc_junc_p0", "anc_junc_p1", "anc_end_p0", "anc_end_p1"]
        present = Set(labels[i] for i in 1:n if !((i - 1) in cset))
        ch_names = [lbl for lbl in canon if lbl in present]
        ch_idx = Dict(lbl => k for (k, lbl) in enumerate(ch_names))
        for i in 1:n
            (i - 1) in cset && continue
            atom_to_ch[i] = ch_idx[labels[i]]
        end
    elseif mode == "gadget_role"
        @assert !isempty(role_json) && isfile(role_json) "gadget_role mode requires existing role_json, got: '$role_json'"
        labels = parse_json_string_array(role_json, "gadget_role_channels")
        @assert length(labels) == n "Expected $n gadget_role_channels in $role_json, got $(length(labels))"
        for i in 1:n
            if (i - 1) in cset
                @assert labels[i] == "CENTER" "Center atom $(i - 1) labeled '$(labels[i])' in $role_json"
            else
                @assert labels[i] != "CENTER" "Ancilla atom $(i - 1) labeled 'CENTER' in $role_json"
            end
        end
        ch_names = sort(unique(labels[i] for i in 1:n if !((i - 1) in cset)))
        ch_idx = Dict(lbl => k for (k, lbl) in enumerate(ch_names))
        for i in 1:n
            (i - 1) in cset && continue
            atom_to_ch[i] = ch_idx[labels[i]]
        end
    elseif mode == "per_ancilla"
        ch = 0
        for i in 1:n
            (i - 1) in cset && continue
            ch += 1
            atom_to_ch[i] = ch
            push!(ch_names, @sprintf("anc_a%02d_w%d", i - 1, emb_weights[i]))
        end
    elseif mode == "all_atoms"
        for i in 1:n
            atom_to_ch[i] = i
            role = ((i - 1) in cset) ? "cen" : "anc"
            push!(ch_names, @sprintf("atom_a%02d_%s_w%d", i - 1, role, emb_weights[i]))
        end
    elseif mode == "global_od"
        push!(ch_names, "global_omega")
        push!(ch_names, "global_delta")
    else
        error("Unknown mode: $mode (expected 'grouped', 'parity_role', 'gadget_role', 'per_ancilla', 'all_atoms', or 'global_od')")
    end
    return atom_to_ch, ch_names
end

function apply_X_only!(dst::Vector{ComplexF64}, src::Vector{ComplexF64},
                       rowptr::Vector{Int}, colval::Vector{Int32}, D::Int, nt::Int)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            acc = zero(ComplexF64)
            p1 = rowptr[k]
            p2 = rowptr[k + 1] - 1
            for ptr in p1:p2
                acc += src[colval[ptr]]
            end
            dst[k] = acc
        end
    end
end

function apply_diag_half_global!(dst::Vector{ComplexF64}, src::Vector{ComplexF64},
                                 Vd::Vector{Float64}, Wd::Vector{Float64},
                                 delta_eff::Float64, e_shift::Float64, half_dt::Float64;
                                 conj_phase::Bool=false)
    D = length(src)
    nt = Threads.nthreads()
    sgn = conj_phase ? 1.0 : -1.0
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            E = Vd[k] - delta_eff * Wd[k] - e_shift
            s, c = sincos(sgn * half_dt * E)
            dst[k] = src[k] * ComplexF64(c, s)
        end
    end
end

function accum_global_db_and_step_chi!(chi::Vector{ComplexF64}, state::Vector{ComplexF64},
                                         Vd::Vector{Float64}, Wd::Vector{Float64}, mid_W::Float64,
                                         delta_eff::Float64, e_shift::Float64, dt::Float64,
                                         partial_gdb::Vector{Float64})
    D = length(chi)
    nt = Threads.nthreads()
    half_dt = 0.5 * dt
    fill!(partial_gdb, 0.0)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        g_loc = 0.0
        @inbounds for k in lo:hi
            ck = chi[k]
            sk = state[k]
            gk = dt * (real(ck) * imag(sk) - imag(ck) * real(sk))
            g_loc += (Wd[k] - mid_W) * gk
            E = Vd[k] - delta_eff * Wd[k] - e_shift
            s, c = sincos(half_dt * E)
            chi[k] = ck * ComplexF64(c, s)
        end
        partial_gdb[tid] = g_loc
    end
    return sum(partial_gdb)
end

function fill_luts!(ws::Workspace, delta_ch::AbstractVector{Float64}, atom_to_ch::Vector{Int}, n::Int)
    luts = (ws.lut0, ws.lut1, ws.lut2, ws.lut3)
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

function apply_diag_half!(psi::Vector{ComplexF64}, masks::Vector{UInt32},
                          Vd::Vector{Float64}, Wd::Vector{Float64},
                          delta_base::Float64, e_shift::Float64, half_dt::Float64,
                          ws::Workspace; conj_phase::Bool=false)
    D = length(psi)
    nt = Threads.nthreads()
    l0 = ws.lut0; l1 = ws.lut1; l2 = ws.lut2; l3 = ws.lut3
    sgn = conj_phase ? 1.0 : -1.0
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            m = masks[k]
            anc = l0[(m & 0xff) + 1] + l1[((m >> 8) & 0xff) + 1] +
                  l2[((m >> 16) & 0xff) + 1] + l3[((m >> 24) & 0xff) + 1]
            E = Vd[k] - delta_base * Wd[k] - anc - e_shift
            theta = sgn * half_dt * E
            s, c = sincos(theta)
            psi[k] *= ComplexF64(c, s)
        end
    end
end

function apply_diag_half_out!(dst::Vector{ComplexF64}, src::Vector{ComplexF64}, masks::Vector{UInt32},
                              Vd::Vector{Float64}, Wd::Vector{Float64},
                              delta_base::Float64, e_shift::Float64, half_dt::Float64,
                              ws::Workspace; conj_phase::Bool=false)
    D = length(src)
    nt = Threads.nthreads()
    l0 = ws.lut0; l1 = ws.lut1; l2 = ws.lut2; l3 = ws.lut3
    sgn = conj_phase ? 1.0 : -1.0
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            m = masks[k]
            anc = l0[(m & 0xff) + 1] + l1[((m >> 8) & 0xff) + 1] +
                  l2[((m >> 16) & 0xff) + 1] + l3[((m >> 24) & 0xff) + 1]
            E = Vd[k] - delta_base * Wd[k] - anc - e_shift
            theta = sgn * half_dt * E
            s, c = sincos(theta)
            dst[k] = src[k] * ComplexF64(c, s)
        end
    end
end

function accum_grad_and_step_chi!(chi::Vector{ComplexF64}, state::Vector{ComplexF64},
                                    masks::Vector{UInt32}, Vd::Vector{Float64}, Wd::Vector{Float64},
                                    delta_base::Float64, e_shift::Float64, dt::Float64,
                                    ws::Workspace)
    D = length(chi)
    nt = Threads.nthreads()
    half_dt = 0.5 * dt
    l0 = ws.lut0; l1 = ws.lut1; l2 = ws.lut2; l3 = ws.lut3
    h0 = ws.h0; h1 = ws.h1; h2 = ws.h2; h3 = ws.h3
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            m = masks[k]
            b0 = (m & 0xff) + 1
            b1 = ((m >> 8) & 0xff) + 1
            b2 = ((m >> 16) & 0xff) + 1
            b3 = ((m >> 24) & 0xff) + 1
            ck = chi[k]
            sk = state[k]
            gk = dt * (real(ck) * imag(sk) - imag(ck) * real(sk))
            h0[b0, tid] += gk
            h1[b1, tid] += gk
            h2[b2, tid] += gk
            h3[b3, tid] += gk
            anc = l0[b0] + l1[b1] + l2[b2] + l3[b3]
            E = Vd[k] - delta_base * Wd[k] - anc - e_shift
            s, c = sincos(half_dt * E)
            chi[k] = ck * ComplexF64(c, s)
        end
    end
end

# ---------- Forward & Adjoint Evaluation ----------

struct ProblemData
    n::Int
    m_emb::Int
    D::Int
    coords::Vector{Tuple{Float64,Float64}}
    emb_weights::Vector{Int}
    w_tilde::Vector{Float64}
    center_atoms::Vector{Int}
    masks::Vector{UInt32}
    rowptr::Vector{Int}
    colval::Vector{Int32}
    lambda_max::Float64
    Vd::Vector{Float64}
    Wd::Vector{Float64}
    Wd_int::Vector{Int}
    mid_V::Float64
    mid_W::Float64
    opt_emb_w::Int
    opt_indices::Vector{Int}
end

function spmv_real_into!(dst::Vector{Float64}, src::Vector{Float64},
                        rowptr::Vector{Int}, colval::Vector{Int32}, D::Int, nt::Int)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            acc = 0.0
            p1 = rowptr[k]
            p2 = rowptr[k + 1] - 1
            for ptr in p1:p2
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
        if nw > 0.0
            @. v = w / nw
        end
    end
    bound = min(Float64(max_deg), rayleigh + 0.5)
    @printf("Spectral bound for X: power_iter=%.4f -> lambda_max=%.4f (vs max_deg=%d)\n",
            rayleigh, bound, max_deg)
    return bound
end

function load_problem(in_dir::String; a_um::Float64=5.2)
    coords, emb_weights = load_coords_tsv(joinpath(in_dir, "kernel_emb.coords.tsv"))
    n = length(coords)
    adj_mask, m_emb = load_metis_adj(joinpath(in_dir, "kernel_emb.metis"), n)
    center_atoms = load_center_atoms(joinpath(in_dir, "kernel_emb.json"))
    for i in 1:(n - 1), j in (i + 1):n
        d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
        is_edge = ((adj_mask[i] >> (j - 1)) & UInt32(1)) == 1
        @assert (d2 <= 2.25) == is_edge
    end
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
    T_max::Float64
    K::Int
    q::Int
    dt::Float64
    t_mid::Vector{Float64}
    win::Vector{Float64}
    omega_sub::Matrix{Float64}       # (q, K)
    delta_base_sub::Matrix{Float64}  # (q, K)
    e_shift_sub::Matrix{Float64}     # (q, K)
    omega_slice::Vector{Float64}
    delta_base_slice::Vector{Float64}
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

function forward_only(prob::ProblemData, sched::PulseSchedule,
                      delta_mat::Matrix{Float64}, atom_to_ch::Vector{Int}, ws::Workspace)
    psi = zeros(ComplexF64, prob.D)
    psi[1] = 1.0 + 0.0im
    tmp = ws.out
    half_dt = 0.5 * sched.dt
    for s in 1:sched.K
        fill_luts!(ws, @view(delta_mat[:, s]), atom_to_ch, prob.n)
        for r in 1:sched.q
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * sched.dt
            apply_diag_half!(psi, prob.masks, prob.Vd, prob.Wd, db, es, half_dt, ws; conj_phase=false)
            apply_exp_X!(tmp, psi, alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            apply_diag_half_out!(psi, tmp, prob.masks, prob.Vd, prob.Wd, db, es, half_dt, ws; conj_phase=false)
        end
    end
    return psi
end

function evaluate_fg(prob::ProblemData, sched::PulseSchedule,
                     u::Matrix{Float64}, atom_to_ch::Vector{Int},
                     lambda_smooth::Float64, ws::Workspace,
                     all_psis::Vector{Vector{ComplexF64}},
                     phi_buf::Vector{ComplexF64})
    M, K = size(u)
    @assert K == sched.K
    delta = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        delta[m, s] = sched.win[s] * u[m, s]
    end

    D = prob.D
    q = sched.q
    dt = sched.dt
    half_dt = 0.5 * dt
    tmp = ws.out

    # Forward pass storing every substep state all_psis[1 .. K*q + 1]
    fill!(all_psis[1], zero(ComplexF64))
    all_psis[1][1] = 1.0 + 0.0im

    for s in 1:K
        fill_luts!(ws, @view(delta[:, s]), atom_to_ch, prob.n)
        for r in 1:q
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt
            apply_diag_half_out!(phi_buf, all_psis[idx], prob.masks, prob.Vd, prob.Wd, db, es, half_dt, ws; conj_phase=false)
            apply_exp_X!(tmp, phi_buf, alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            apply_diag_half_out!(all_psis[idx + 1], tmp, prob.masks, prob.Vd, prob.Wd, db, es, half_dt, ws; conj_phase=false)
        end
    end

    psi = all_psis[end]
    # Compute exact cost and P_emb_opt at t = T
    Wd_int = prob.Wd_int
    energy_cost = 0.0
    norm2 = 0.0
    chi = Vector{ComplexF64}(undef, D)
    nt = Threads.nthreads()
    partial_E = zeros(Float64, nt)
    partial_N = zeros(Float64, nt)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        e_loc = 0.0
        n_loc = 0.0
        @inbounds for k in lo:hi
            pk = abs2(psi[k])
            wk = Float64(Wd_int[k])
            n_loc += pk
            e_loc -= wk * pk
            chi[k] = wk * psi[k]
        end
        partial_E[tid] = e_loc
        partial_N[tid] = n_loc
    end
    energy_cost = sum(partial_E)
    norm2 = sum(partial_N)
    P_opt = sum(abs2(psi[k]) for k in prob.opt_indices) / norm2
    mean_w = -energy_cost / norm2

    # Smoothness penalty on delta / (2*pi)
    smooth_cost = 0.0
    grad_delta = zeros(Float64, M, K)
    if lambda_smooth > 0.0 && K >= 2
        inv_2pi = 1.0 / (2π)
        inv_2pi2 = inv_2pi * inv_2pi
        for s in 1:(K - 1), m in 1:M
            diff_rad = delta[m, s + 1] - delta[m, s]
            diff_MHz = diff_rad * inv_2pi
            smooth_cost += lambda_smooth * diff_MHz * diff_MHz
            g_s = 2.0 * lambda_smooth * diff_rad * inv_2pi2
            grad_delta[m, s] -= g_s
            grad_delta[m, s + 1] += g_s
        end
    end

    # Backward adjoint pass across slices K:-1:1 (zero X-SpMV recomputation)
    for s in K:-1:1
        fill_luts!(ws, @view(delta[:, s]), atom_to_ch, prob.n)
        fill!(ws.h0, 0.0); fill!(ws.h1, 0.0); fill!(ws.h2, 0.0); fill!(ws.h3, 0.0)
        for r in q:-1:1
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt
            apply_diag_half_out!(phi_buf, all_psis[idx], prob.masks, prob.Vd, prob.Wd, db, es, half_dt, ws; conj_phase=false)
            accum_grad_and_step_chi!(chi, all_psis[idx + 1], prob.masks, prob.Vd, prob.Wd, db, es, dt, ws)
            apply_exp_X!(tmp, chi, -alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            copyto!(chi, tmp)
            accum_grad_and_step_chi!(chi, phi_buf, prob.masks, prob.Vd, prob.Wd, db, es, dt, ws)
        end

        # Reduce thread histograms into atom gradients and then channel gradients
        hists = (ws.h0, ws.h1, ws.h2, ws.h3)
        for atom in 1:prob.n
            ch = atom_to_ch[atom]
            ch == 0 && continue
            byte_idx = (atom - 1) >> 3
            bit = (atom - 1) & 7
            h = hists[byte_idx + 1]
            g_atom = 0.0
            for b in 0:255
                if ((b >> bit) & 1) == 1
                    @inbounds for tid in 1:nt
                        g_atom += h[b + 1, tid]
                    end
                end
            end
            grad_delta[ch, s] += g_atom
        end
    end

    grad_u = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        grad_u[m, s] = sched.win[s] * grad_delta[m, s]
    end
    total_cost = energy_cost + smooth_cost
    return (total_cost=total_cost, energy_cost=energy_cost, smooth_cost=smooth_cost,
            mean_emb_w=mean_w, P_emb_opt=P_opt, norm_err=abs(sqrt(norm2) - 1.0),
            grad_u=grad_u, delta=delta, psi=psi)
end

function forward_only_global(prob::ProblemData, sched::PulseSchedule,
                             delta_mat::Matrix{Float64}, ws::Workspace)
    psi = zeros(ComplexF64, prob.D)
    psi[1] = 1.0 + 0.0im
    tmp = ws.out
    phi = similar(psi)
    half_dt = 0.5 * sched.dt
    for s in 1:sched.K
        d_om = delta_mat[1, s]
        d_db = delta_mat[2, s]
        for r in 1:sched.q
            db_eff = sched.delta_base_sub[r, s] + d_db
            es_eff = prob.mid_V - db_eff * prob.mid_W
            alpha = 0.5 * (sched.omega_sub[r, s] + d_om) * sched.dt
            apply_diag_half_global!(phi, psi, prob.Vd, prob.Wd, db_eff, es_eff, half_dt; conj_phase=false)
            apply_exp_X!(tmp, phi, alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            apply_diag_half_global!(psi, tmp, prob.Vd, prob.Wd, db_eff, es_eff, half_dt; conj_phase=false)
        end
    end
    return psi
end

function evaluate_fg_global(prob::ProblemData, sched::PulseSchedule,
                            u::Matrix{Float64}, lambda_smooth::Float64, ws::Workspace,
                            all_psis::Vector{Vector{ComplexF64}},
                            phi_buf::Vector{ComplexF64})
    M, K = size(u)
    @assert M == 2 && K == sched.K
    delta = Matrix{Float64}(undef, 2, K)
    @inbounds for s in 1:K, m in 1:2
        delta[m, s] = sched.win[s] * u[m, s]
    end

    D = prob.D
    q = sched.q
    dt = sched.dt
    half_dt = 0.5 * dt
    tmp = ws.out

    fill!(all_psis[1], zero(ComplexF64))
    all_psis[1][1] = 1.0 + 0.0im

    for s in 1:K
        d_om = delta[1, s]
        d_db = delta[2, s]
        for r in 1:q
            idx = (s - 1) * q + r
            db_eff = sched.delta_base_sub[r, s] + d_db
            es_eff = prob.mid_V - db_eff * prob.mid_W
            alpha = 0.5 * (sched.omega_sub[r, s] + d_om) * dt
            apply_diag_half_global!(phi_buf, all_psis[idx], prob.Vd, prob.Wd, db_eff, es_eff, half_dt; conj_phase=false)
            apply_exp_X!(tmp, phi_buf, alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            apply_diag_half_global!(all_psis[idx + 1], tmp, prob.Vd, prob.Wd, db_eff, es_eff, half_dt; conj_phase=false)
        end
    end

    psi = all_psis[end]
    Wd_int = prob.Wd_int
    chi = Vector{ComplexF64}(undef, D)
    nt = Threads.nthreads()
    partial_E = zeros(Float64, nt)
    partial_N = zeros(Float64, nt)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        e_loc = 0.0
        n_loc = 0.0
        @inbounds for k in lo:hi
            pk = abs2(psi[k])
            wk = Float64(Wd_int[k])
            n_loc += pk
            e_loc -= wk * pk
            chi[k] = wk * psi[k]
        end
        partial_E[tid] = e_loc
        partial_N[tid] = n_loc
    end
    energy_cost = sum(partial_E)
    norm2 = sum(partial_N)
    P_opt = sum(abs2(psi[k]) for k in prob.opt_indices) / norm2
    mean_w = -energy_cost / norm2

    smooth_cost = 0.0
    grad_delta = zeros(Float64, 2, K)
    if lambda_smooth > 0.0 && K >= 2
        inv_2pi = 1.0 / (2π)
        inv_2pi2 = inv_2pi * inv_2pi
        for s in 1:(K - 1), m in 1:2
            diff_rad = delta[m, s + 1] - delta[m, s]
            diff_MHz = diff_rad * inv_2pi
            smooth_cost += lambda_smooth * diff_MHz * diff_MHz
            g_s = 2.0 * lambda_smooth * diff_rad * inv_2pi2
            grad_delta[m, s] -= g_s
            grad_delta[m, s + 1] += g_s
        end
    end

    partial_gdb = zeros(Float64, nt)
    for s in K:-1:1
        d_om = delta[1, s]
        d_db = delta[2, s]
        g_om = 0.0
        g_db = 0.0
        for r in q:-1:1
            idx = (s - 1) * q + r
            db_eff = sched.delta_base_sub[r, s] + d_db
            es_eff = prob.mid_V - db_eff * prob.mid_W
            alpha = 0.5 * (sched.omega_sub[r, s] + d_om) * dt
            # 1. Right diagonal factor E_r
            g_db += accum_global_db_and_step_chi!(chi, all_psis[idx + 1], prob.Vd, prob.Wd, prob.mid_W, db_eff, es_eff, dt, partial_gdb)
            # 2. U_X(alpha) factor: tilde_phi = E_r' * psi_r, X_tphi = X * tilde_phi
            apply_diag_half_global!(phi_buf, all_psis[idx + 1], prob.Vd, prob.Wd, db_eff, es_eff, half_dt; conj_phase=true)
            apply_X_only!(tmp, phi_buf, prob.rowptr, prob.colval, D, nt)
            g_om += -dt * imag(dot(chi, tmp))
            apply_exp_X!(tmp, chi, -alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            copyto!(chi, tmp)
            # 3. Left diagonal factor E_r
            apply_diag_half_global!(phi_buf, all_psis[idx], prob.Vd, prob.Wd, db_eff, es_eff, half_dt; conj_phase=false)
            g_db += accum_global_db_and_step_chi!(chi, phi_buf, prob.Vd, prob.Wd, prob.mid_W, db_eff, es_eff, dt, partial_gdb)
        end
        grad_delta[1, s] += g_om
        grad_delta[2, s] += g_db
    end

    grad_u = Matrix{Float64}(undef, 2, K)
    @inbounds for s in 1:K, m in 1:2
        grad_u[m, s] = sched.win[s] * grad_delta[m, s]
    end
    total_cost = energy_cost + smooth_cost
    return (total_cost=total_cost, energy_cost=energy_cost, smooth_cost=smooth_cost,
            mean_emb_w=mean_w, P_emb_opt=P_opt, norm_err=abs(sqrt(norm2) - 1.0),
            grad_u=grad_u, delta=delta, psi=psi)
end

# ---------- Modes ----------

function run_benchmark(prob::ProblemData)
    println("\n=== Strang-Chebyshev Propagator Benchmark (D=$(prob.D), threads=$(Threads.nthreads())) ===")
    atom_to_ch, _ = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, "grouped")
    ws = Workspace(prob.D, Threads.nthreads())
    ref_Tsit5 = Dict(2.0 => 0.118816574, 4.0 => 0.474969362)
    # Fast 1-step JIT warmup
    sched_w = build_schedule(prob, 0.05, 0.025)
    _ = forward_only(prob, sched_w, zeros(Float64, 2, sched_w.K), atom_to_ch, ws)
    for T_max in [2.0, 4.0]
        println("\nT_max = $(T_max) us (Tsit5 reference P_emb_opt = $(ref_Tsit5[T_max])):")
        for dt_target in [0.025, 0.01667, 0.0125]
            sched = build_schedule(prob, T_max, dt_target)
            delta = zeros(Float64, 2, sched.K)
            t0 = time()
            psi = forward_only(prob, sched, delta, atom_to_ch, ws)
            wall = time() - t0
            probs = abs2.(psi)
            norm2 = sum(probs)
            P_opt = sum(probs[k] for k in prob.opt_indices) / norm2
            mean_w = dot(probs, Float64.(prob.Wd_int)) / norm2
            err = abs(P_opt - ref_Tsit5[T_max])
            @printf("  dt=%.5f (K=%2d, q=%d) | wall=%.2fs | norm_err=%.2e | P_opt=%.6f | |dP|=%.2e | <W>=%.4f\n",
                    sched.dt, sched.K, sched.q, wall, abs(sqrt(norm2) - 1.0), P_opt, err, mean_w)
            flush(stdout)
        end
    end
end

function run_grad_check(prob::ProblemData; out_dir::String=raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape")
    println("\n=== Stratified Discrete Finite-Difference Gradient Check (grouped & per_ancilla) ===")
    ws = Workspace(prob.D, Threads.nthreads())
    T_max = 2.0
    dt_target = 0.025
    sched = build_schedule(prob, T_max, dt_target)
    all_psis = [Vector{ComplexF64}(undef, prob.D) for _ in 1:(sched.K * sched.q + 1)]
    phi_buf = Vector{ComplexF64}(undef, prob.D)
    Random.seed!(42)
    modes_summary = Dict{String,Any}[]
    for mode in ["grouped", "per_ancilla"]
        atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, mode)
        M = length(ch_names)
        lambda_smooth = 0.01 / M
        u = 2π .* (0.6 .* randn(M, sched.K))
        res = evaluate_fg(prob, sched, u, atom_to_ch, lambda_smooth, ws, all_psis, phi_buf)
        # Select 6 stratified coordinates spanning all channel roles & boundary/interior slices
        ch_names_len = M
        idxs = if mode == "grouped"
            [M * (1 - 1) + 1, M * (10 - 1) + 1, M * (div(sched.K, 2) - 1) + 1,
             M * (12 - 1) + 2, M * (28 - 1) + 2, M * (sched.K - 1) + 2]
        else
            cset = Set(prob.center_atoms)
            chain_chs = Int[]
            end_chs = Int[]
            max_anc_w = maximum(prob.emb_weights[i] for i in 1:prob.n if !((i - 1) in cset))
            ch_i = 0
            for i in 1:prob.n
                (i - 1) in cset && continue
                ch_i += 1
                if prob.emb_weights[i] == max_anc_w
                    push!(chain_chs, ch_i)
                else
                    push!(end_chs, ch_i)
                end
            end
            slices = [1, 8, 16, 24, 33, sched.K]
            picks_m = [chain_chs[1], end_chs[1], chain_chs[cld(length(chain_chs), 2)],
                       end_chs[cld(length(end_chs), 2)], chain_chs[end], end_chs[end]]
            [M * (slices[k] - 1) + picks_m[k] for k in 1:6]
        end
        h_base = 1e-4
        max_rel = 0.0
        max_abs = 0.0
        coord_logs = Dict{String,Any}[]
        println("\nMode = $mode (M=$M, K=$(sched.K), q=$(sched.q), dt=$(sched.dt), total_cost=$(round(res.total_cost; digits=6))):")
        for flat_i in idxs
            m = ((flat_i - 1) % M) + 1
            s = ((flat_i - 1) ÷ M) + 1
            h = clamp(h_base / max(sched.win[s], 1e-3), h_base, 5e-2)
            up = copy(u); up[m, s] += h
            um = copy(u); um[m, s] -= h
            # Forward-only cost for finite difference
            dp = sched.win' .* up
            dm = sched.win' .* um
            psip = forward_only(prob, sched, dp, atom_to_ch, ws)
            psim = forward_only(prob, sched, dm, atom_to_ch, ws)
            Jp = -dot(abs2.(psip), Float64.(prob.Wd_int))
            Jm = -dot(abs2.(psim), Float64.(prob.Wd_int))
            inv_2pi = 1.0 / (2π)
            if sched.K >= 2
                for ss in 1:(sched.K - 1), mm in 1:M
                    Jp += lambda_smooth * ((dp[mm, ss + 1] - dp[mm, ss]) * inv_2pi)^2
                    Jm += lambda_smooth * ((dm[mm, ss + 1] - dm[mm, ss]) * inv_2pi)^2
                end
            end
            fd = (Jp - Jm) / (2.0 * h)
            ag = res.grad_u[m, s]
            abs_e = abs(ag - fd)
            rel = abs_e / max(1e-12, abs(fd), abs(ag))
            max_rel = max(max_rel, rel)
            max_abs = max(max_abs, abs_e)
            @printf("  param(m=%2d [%s], s=%2d, win=%.4f, h=%.1e): analytic=%+.8f | fd=%+.8f | rel_err=%.2e\n",
                    m, ch_names[m], s, sched.win[s], h, ag, fd, rel)
            push!(coord_logs, Dict(
                "m" => m, "channel" => ch_names[m], "slice" => s,
                "win" => round(sched.win[s]; digits=8), "fd_step" => h,
                "analytic" => ag, "fd" => fd, "abs_err" => abs_e, "rel_err" => rel,
            ))
        end
        @assert max_rel < 2e-5 "Gradient check failed for mode=$mode: max_rel=$max_rel"
        push!(modes_summary, Dict(
            "mode" => mode, "n_channels" => M, "K" => sched.K, "q" => sched.q, "dt_us" => sched.dt,
            "n_coords_checked" => length(coord_logs), "max_rel_err" => max_rel, "max_abs_err" => max_abs, "coords" => coord_logs,
        ))
    end
    println("\nGRAD_CHECK_PASSED (all $(length(modes_summary)) modes, 12 stratified coords, rel_err < 2e-5)")
    return modes_summary
end

function run_grad_check_roles(prob::ProblemData; role_json::String="")
    println("\n=== Stratified Role-Grouping Finite-Difference Gradient Check (parity_role & gadget_role) ===")
    ws = Workspace(prob.D, Threads.nthreads())
    T_max = 2.0
    dt_target = 0.025
    sched = build_schedule(prob, T_max, dt_target)
    all_psis = [Vector{ComplexF64}(undef, prob.D) for _ in 1:(sched.K * sched.q + 1)]
    phi_buf = Vector{ComplexF64}(undef, prob.D)
    Random.seed!(2027)
    modes_summary = Dict{String,Any}[]
    for mode in ["parity_role", "gadget_role"]
        atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                 coords=prob.coords, role_json=role_json)
        M = length(ch_names)
        lambda_smooth = 0.01 / M
        u = 2π .* (0.45 .* randn(M, sched.K))
        res = evaluate_fg(prob, sched, u, atom_to_ch, lambda_smooth, ws, all_psis, phi_buf)
        slices = [1, 8, 16, 24, 33, sched.K]
        picks_m = [clamp(round(Int, 1 + (k - 1) * (M - 1) / 5), 1, M) for k in 1:6]
        idxs = [M * (slices[k] - 1) + picks_m[k] for k in 1:6]
        h_base = 1e-4
        max_rel = 0.0
        max_abs = 0.0
        coord_logs = Dict{String,Any}[]
        println("\nMode = $mode (M=$M, K=$(sched.K), q=$(sched.q), dt=$(sched.dt), total_cost=$(round(res.total_cost; digits=6))):")
        println("  channels = $ch_names")
        for flat_i in idxs
            m = ((flat_i - 1) % M) + 1
            s = ((flat_i - 1) ÷ M) + 1
            h = clamp(h_base / max(sched.win[s], 1e-3), h_base, 5e-2)
            up = copy(u); up[m, s] += h
            um = copy(u); um[m, s] -= h
            dp = sched.win' .* up
            dm = sched.win' .* um
            psip = forward_only(prob, sched, dp, atom_to_ch, ws)
            psim = forward_only(prob, sched, dm, atom_to_ch, ws)
            Jp = -dot(abs2.(psip), Float64.(prob.Wd_int))
            Jm = -dot(abs2.(psim), Float64.(prob.Wd_int))
            inv_2pi = 1.0 / (2π)
            if sched.K >= 2
                for ss in 1:(sched.K - 1), mm in 1:M
                    Jp += lambda_smooth * ((dp[mm, ss + 1] - dp[mm, ss]) * inv_2pi)^2
                    Jm += lambda_smooth * ((dm[mm, ss + 1] - dm[mm, ss]) * inv_2pi)^2
                end
            end
            fd = (Jp - Jm) / (2.0 * h)
            ag = res.grad_u[m, s]
            abs_e = abs(ag - fd)
            rel = abs_e / max(1e-12, abs(fd), abs(ag))
            max_rel = max(max_rel, rel)
            max_abs = max(max_abs, abs_e)
            @printf("  param(m=%2d [%s], s=%2d, win=%.4f, h=%.1e): analytic=%+.8f | fd=%+.8f | rel_err=%.2e\n",
                    m, ch_names[m], s, sched.win[s], h, ag, fd, rel)
            push!(coord_logs, Dict(
                "m" => m, "channel" => ch_names[m], "slice" => s,
                "win" => round(sched.win[s]; digits=8), "fd_step" => h,
                "analytic" => ag, "fd" => fd, "abs_err" => abs_e, "rel_err" => rel,
            ))
        end
        @assert max_rel < 2e-5 "Role gradient check failed for mode=$mode: max_rel=$max_rel"
        push!(modes_summary, Dict(
            "mode" => mode, "n_channels" => M, "channels" => ch_names,
            "K" => sched.K, "q" => sched.q, "dt_us" => sched.dt,
            "n_coords_checked" => length(coord_logs), "max_rel_err" => max_rel, "max_abs_err" => max_abs, "coords" => coord_logs,
        ))
    end
    println("\nROLE_GRAD_CHECK_PASSED (all $(length(modes_summary)) modes, 12 stratified coords, rel_err < 2e-5)")
    return modes_summary
end

function run_grad_check_ablation(prob::ProblemData; out_dir::String=raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape")
    println("\n=== Stratified Ablation Modes Finite-Difference Gradient Check (all_atoms & global_od) ===")
    ws = Workspace(prob.D, Threads.nthreads())
    T_max = 2.0
    dt_target = 0.025
    sched = build_schedule(prob, T_max, dt_target)
    all_psis = [Vector{ComplexF64}(undef, prob.D) for _ in 1:(sched.K * sched.q + 1)]
    phi_buf = Vector{ComplexF64}(undef, prob.D)
    Random.seed!(2026)
    modes_summary = Dict{String,Any}[]
    for mode in ["all_atoms", "global_od"]
        atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, mode)
        M = length(ch_names)
        lambda_smooth = 0.01 / M
        u = 2π .* (0.35 .* randn(M, sched.K))
        res = mode == "global_od" ?
            evaluate_fg_global(prob, sched, u, lambda_smooth, ws, all_psis, phi_buf) :
            evaluate_fg(prob, sched, u, atom_to_ch, lambda_smooth, ws, all_psis, phi_buf)
        idxs = if mode == "global_od"
            [2 * (1 - 1) + 1, 2 * (16 - 1) + 1, 2 * (sched.K - 1) + 1,
             2 * (8 - 1) + 2, 2 * (24 - 1) + 2, 2 * (35 - 1) + 2]
        else
            m_cens = [prob.center_atoms[1] + 1, prob.center_atoms[3] + 1, prob.center_atoms[end] + 1]
            anc_list = [i for i in 1:M if !((i - 1) in Set(prob.center_atoms))]
            m_ancs = [anc_list[1], anc_list[cld(length(anc_list), 2)], anc_list[end]]
            slices = [1, 8, 16, 24, 33, sched.K]
            [M * (slices[1] - 1) + m_cens[1], M * (slices[2] - 1) + m_ancs[1],
             M * (slices[3] - 1) + m_cens[2], M * (slices[4] - 1) + m_ancs[2],
             M * (slices[5] - 1) + m_cens[3], M * (slices[6] - 1) + m_ancs[3]]
        end
        h_base = 1e-4
        max_rel = 0.0
        max_abs = 0.0
        coord_logs = Dict{String,Any}[]
        println("\nMode = $mode (M=$M, K=$(sched.K), q=$(sched.q), dt=$(sched.dt), total_cost=$(round(res.total_cost; digits=6))):")
        for flat_i in idxs
            m = ((flat_i - 1) % M) + 1
            s = ((flat_i - 1) ÷ M) + 1
            h = clamp(h_base / max(sched.win[s], 1e-3), h_base, 5e-2)
            up = copy(u); up[m, s] += h
            um = copy(u); um[m, s] -= h
            dp = sched.win' .* up
            dm = sched.win' .* um
            psip = mode == "global_od" ? forward_only_global(prob, sched, dp, ws) : forward_only(prob, sched, dp, atom_to_ch, ws)
            psim = mode == "global_od" ? forward_only_global(prob, sched, dm, ws) : forward_only(prob, sched, dm, atom_to_ch, ws)
            Jp = -dot(abs2.(psip), Float64.(prob.Wd_int))
            Jm = -dot(abs2.(psim), Float64.(prob.Wd_int))
            inv_2pi = 1.0 / (2π)
            if sched.K >= 2
                for ss in 1:(sched.K - 1), mm in 1:M
                    Jp += lambda_smooth * ((dp[mm, ss + 1] - dp[mm, ss]) * inv_2pi)^2
                    Jm += lambda_smooth * ((dm[mm, ss + 1] - dm[mm, ss]) * inv_2pi)^2
                end
            end
            fd = (Jp - Jm) / (2.0 * h)
            ag = res.grad_u[m, s]
            abs_e = abs(ag - fd)
            rel = abs_e / max(1e-12, abs(fd), abs(ag))
            max_rel = max(max_rel, rel)
            max_abs = max(max_abs, abs_e)
            @printf("  param(m=%2d [%s], s=%2d, win=%.4f, h=%.1e): analytic=%+.8f | fd=%+.8f | rel_err=%.2e\n",
                    m, ch_names[m], s, sched.win[s], h, ag, fd, rel)
            push!(coord_logs, Dict(
                "m" => m, "channel" => ch_names[m], "slice" => s,
                "win" => round(sched.win[s]; digits=8), "fd_step" => h,
                "analytic" => ag, "fd" => fd, "abs_err" => abs_e, "rel_err" => rel,
            ))
        end
        @assert max_rel < 2e-5 "Ablation gradient check failed for mode=$mode: max_rel=$max_rel"
        push!(modes_summary, Dict(
            "mode" => mode, "n_channels" => M, "K" => sched.K, "q" => sched.q, "dt_us" => sched.dt,
            "n_coords_checked" => length(coord_logs), "max_rel_err" => max_rel, "max_abs_err" => max_abs, "coords" => coord_logs,
        ))
    end
    println("\nGRAD_CHECK_ABLATION_PASSED (all $(length(modes_summary)) modes, 12 stratified coords, rel_err < 2e-5)")
    return modes_summary
end

function run_grad_check_roles(prob::ProblemData; role_json::String="")
    println("\n=== Stratified Role-Grouping Finite-Difference Gradient Check (parity_role & gadget_role) ===")
    ws = Workspace(prob.D, Threads.nthreads())
    T_max = 2.0
    dt_target = 0.025
    sched = build_schedule(prob, T_max, dt_target)
    all_psis = [Vector{ComplexF64}(undef, prob.D) for _ in 1:(sched.K * sched.q + 1)]
    phi_buf = Vector{ComplexF64}(undef, prob.D)
    Random.seed!(2027)
    modes_summary = Dict{String,Any}[]
    for mode in ["parity_role", "gadget_role"]
        atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                 coords=prob.coords, role_json=role_json)
        M = length(ch_names)
        lambda_smooth = 0.01 / M
        u = 2π .* (0.45 .* randn(M, sched.K))
        res = evaluate_fg(prob, sched, u, atom_to_ch, lambda_smooth, ws, all_psis, phi_buf)
        slices = [1, 8, 16, 24, 33, sched.K]
        picks_m = [clamp(round(Int, 1 + (k - 1) * (M - 1) / 5), 1, M) for k in 1:6]
        idxs = [M * (slices[k] - 1) + picks_m[k] for k in 1:6]
        h_base = 1e-4
        max_rel = 0.0
        max_abs = 0.0
        coord_logs = Dict{String,Any}[]
        println("\nMode = $mode (M=$M, K=$(sched.K), q=$(sched.q), dt=$(sched.dt), total_cost=$(round(res.total_cost; digits=6))):")
        println("  channels = $ch_names")
        for flat_i in idxs
            m = ((flat_i - 1) % M) + 1
            s = ((flat_i - 1) ÷ M) + 1
            h = clamp(h_base / max(sched.win[s], 1e-3), h_base, 5e-2)
            up = copy(u); up[m, s] += h
            um = copy(u); um[m, s] -= h
            dp = sched.win' .* up
            dm = sched.win' .* um
            psip = forward_only(prob, sched, dp, atom_to_ch, ws)
            psim = forward_only(prob, sched, dm, atom_to_ch, ws)
            Jp = -dot(abs2.(psip), Float64.(prob.Wd_int))
            Jm = -dot(abs2.(psim), Float64.(prob.Wd_int))
            inv_2pi = 1.0 / (2π)
            if sched.K >= 2
                for ss in 1:(sched.K - 1), mm in 1:M
                    Jp += lambda_smooth * ((dp[mm, ss + 1] - dp[mm, ss]) * inv_2pi)^2
                    Jm += lambda_smooth * ((dm[mm, ss + 1] - dm[mm, ss]) * inv_2pi)^2
                end
            end
            fd = (Jp - Jm) / (2.0 * h)
            ag = res.grad_u[m, s]
            abs_e = abs(ag - fd)
            rel = abs_e / max(1e-12, abs(fd), abs(ag))
            max_rel = max(max_rel, rel)
            max_abs = max(max_abs, abs_e)
            @printf("  param(m=%2d [%s], s=%2d, win=%.4f, h=%.1e): analytic=%+.8f | fd=%+.8f | rel_err=%.2e\n",
                    m, ch_names[m], s, sched.win[s], h, ag, fd, rel)
            push!(coord_logs, Dict(
                "m" => m, "channel" => ch_names[m], "slice" => s,
                "win" => round(sched.win[s]; digits=8), "fd_step" => h,
                "analytic" => ag, "fd" => fd, "abs_err" => abs_e, "rel_err" => rel,
            ))
        end
        @assert max_rel < 2e-5 "Role gradient check failed for mode=$mode: max_rel=$max_rel"
        push!(modes_summary, Dict(
            "mode" => mode, "n_channels" => M, "channels" => ch_names,
            "K" => sched.K, "q" => sched.q, "dt_us" => sched.dt,
            "n_coords_checked" => length(coord_logs), "max_rel_err" => max_rel, "max_abs_err" => max_abs, "coords" => coord_logs,
        ))
    end
    println("\nROLE_GRAD_CHECK_PASSED (all $(length(modes_summary)) modes, 12 stratified coords, rel_err < 2e-5)")
    return modes_summary
end

function write_pulse_and_eval(prob::ProblemData, sched::PulseSchedule,
                              u_opt::Matrix{Float64}, atom_to_ch::Vector{Int}, ch_names::Vector{String},
                              out_dir::String, mode::String,
                              history_rows::Vector{NamedTuple}, iters_done::Int, stop_reason::AbstractString,
                              opt_wall_sec::Float64, a_um::Float64, rb_um::Float64,
                              lambda_smooth::Float64, max_u_MHz::Float64)
    M, K = size(u_opt)
    delta_opt = sched.win' .* u_opt  # broadcast (1 x K) .* (M x K)

    # Save best_pulse.csv (piecewise-constant midpoint-sampled slices; continuous sin^2 envelope vanishes at t=0,T_max while boundary slices t_1,t_K retain finite O(dt^2/T^2) values)
    open(joinpath(out_dir, "best_pulse.csv"), "w") do io
        header = vcat(["slice", "t_mid_us", "omega_MHz", "delta_base_MHz", "win"], ch_names .* "_delta_MHz")
        println(io, join(header, ","))
        for s in 1:K
            vals = [@sprintf("%d", s),
                    @sprintf("%.6f", sched.t_mid[s]),
                    @sprintf("%.6f", sched.omega_slice[s] / (2π)),
                    @sprintf("%.6f", sched.delta_base_slice[s] / (2π)),
                    @sprintf("%.8f", sched.win[s])]
            for m in 1:M
                push!(vals, @sprintf("%.6f", delta_opt[m, s] / (2π)))
            end
            println(io, join(vals, ","))
        end
    end

    # Save best_atom_detuning_MHz.csv (explicitly flagging center vs ancilla)
    cset = Set(prob.center_atoms)
    open(joinpath(out_dir, "best_atom_detuning_MHz.csv"), "w") do io
        tag_c = mode == "all_atoms" ? "center_unlocked" : (mode == "global_od" ? "center_global_modulated" : "center_locked")
        tag_a = mode == "global_od" ? "ancilla_global_modulated" : "ancilla_grape"
        atom_cols = [(@sprintf("atom_%02d_%s_w%d", i - 1, ((i - 1) in cset ? tag_c : tag_a), prob.emb_weights[i])) for i in 1:prob.n]
        println(io, join(vcat(["slice", "t_mid_us"], atom_cols), ","))
        for s in 1:K
            row = [@sprintf("%d", s), @sprintf("%.6f", sched.t_mid[s])]
            db_MHz = sched.delta_base_slice[s] / (2π)
            for i in 1:prob.n
                d_val = if mode == "global_od"
                    prob.w_tilde[i] * (db_MHz + delta_opt[2, s] / (2π))
                else
                    ch = atom_to_ch[i]
                    prob.w_tilde[i] * db_MHz + (ch > 0 ? delta_opt[ch, s] / (2π) : 0.0)
                end
                push!(row, @sprintf("%.6f", d_val))
            end
            println(io, join(row, ","))
        end
    end

    # Evaluate opt-grid psi and independent 2x fine-grid psi
    ws = Workspace(prob.D, Threads.nthreads())
    t0 = time()
    psi_opt = mode == "global_od" ?
        forward_only_global(prob, sched, delta_opt, ws) :
        forward_only(prob, sched, delta_opt, atom_to_ch, ws)
    probs_opt = abs2.(psi_opt)
    probs_opt ./= sum(probs_opt)
    P_opt_grid = sum(probs_opt[k] for k in prob.opt_indices)
    mean_w_opt_grid = dot(probs_opt, Float64.(prob.Wd_int))

    sched_fine = build_schedule(prob, sched.T_max, 0.5 * sched.dt)
    @assert sched_fine.K == sched.K
    psi_fine = mode == "global_od" ?
        forward_only_global(prob, sched_fine, delta_opt, ws) :
        forward_only(prob, sched_fine, delta_opt, atom_to_ch, ws)
    verify_wall = time() - t0
    norm_err_fine = abs(norm(psi_fine) - 1.0)
    probs_fine = abs2.(psi_fine)
    probs_fine ./= sum(probs_fine)

    overlap_fidelity = abs2(dot(psi_opt, psi_fine)) / (dot(psi_opt, psi_opt) |> real |> x -> x * real(dot(psi_fine, psi_fine)))
    max_prob_diff = maximum(abs.(probs_opt .- probs_fine))
    P_opt_fine = sum(probs_fine[k] for k in prob.opt_indices)
    mean_w_fine = dot(probs_fine, Float64.(prob.Wd_int))

    # Top-10 embedded states on fine grid
    perm10 = partialsortperm(probs_fine, 1:10; rev=true)
    top10 = [Dict{String,Any}(
        "rank" => r,
        "prob" => round(probs_fine[idx]; digits=6),
        "emb_w" => prob.Wd_int[idx],
        "is_opt" => (prob.Wd_int[idx] == prob.opt_emb_w),
        "bitstring" => mask_to_bitstring(prob.masks[idx], prob.n),
    ) for (r, idx) in enumerate(perm10)]

    # Per-atom Rydberg densities <n_i> on fine grid
    densities = zeros(Float64, prob.n)
    for k in 1:prob.D
        pk = probs_fine[k]
        pk < 1e-15 && continue
        tmp = prob.masks[k]
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            densities[i] += pk
            tmp &= tmp - UInt32(1)
        end
    end
    open(joinpath(out_dir, "site_densities.csv"), "w") do io
        println(io, "atom_idx,grid_x,grid_y,emb_weight,w_tilde,is_center,rydberg_density")
        for i in 1:prob.n
            @printf(io, "%d,%.1f,%.1f,%d,%.6f,%s,%.8f\n",
                    i - 1, prob.coords[i][1], prob.coords[i][2],
                    prob.emb_weights[i], prob.w_tilde[i],
                    ((i - 1) in cset ? "true" : "false"), densities[i])
        end
    end

    # Draw 4,096 projective measurement shots from fine-grid state (deterministic per-run seed)
    n_shots = 4096
    shot_seed = Int(mod(hash((20261205, mode, round(Int, 10 * sched.T_max), prob.n, prob.opt_emb_w)), typemax(Int32)))
    rng = MersenneTwister(shot_seed)
    cdf = cumsum(probs_fine)
    cdf[end] = 1.0
    shot_indices = Vector{Int}(undef, n_shots)
    for s in 1:n_shots
        shot_indices[s] = min(prob.D, searchsortedfirst(cdf, rand(rng)))
    end
    open(joinpath(out_dir, "shots_emb.txt"), "w") do io
        for idx in shot_indices
            m = prob.masks[idx]
            println(io, join([((m >> (i - 1)) & UInt32(1)) for i in 1:prob.n], " "))
        end
    end
    shot_emb_opt_count = count(idx -> prob.Wd_int[idx] == prob.opt_emb_w, shot_indices)

    max_abs_delta_MHz = mode == "global_od" ? maximum(abs, @view(delta_opt[2, :])) / (2π) : maximum(abs, delta_opt) / (2π)
    max_abs_omega_MHz = mode == "global_od" ? maximum(abs, @view(delta_opt[1, :])) / (2π) : 0.0
    b_delta_t0_MHz = mode == "global_od" ? abs(delta_opt[2, 1]) / (2π) : maximum(abs, @view(delta_opt[:, 1])) / (2π)
    b_delta_tT_MHz = mode == "global_od" ? abs(delta_opt[2, end]) / (2π) : maximum(abs, @view(delta_opt[:, end])) / (2π)
    centers_locked_out = (mode == "all_atoms" || mode == "global_od") ? Int[] : prob.center_atoms
    center_control_policy = mode == "all_atoms" ? "center_unlocked" : (mode == "global_od" ? "global_modulated" : "center_locked")
    summary = Dict{String,Any}(
        "mode" => mode,
        "T_max_us" => sched.T_max,
        "n_emb" => prob.n,
        "m_emb" => prob.m_emb,
        "D" => prob.D,
        "n_channels" => M,
        "channel_names" => ch_names,
        "center_control_policy" => center_control_policy,
        "center_atoms_locked" => centers_locked_out,
        "K_slices" => K,
        "q_opt" => sched.q,
        "dt_opt_us" => sched.dt,
        "q_verify" => sched_fine.q,
        "dt_verify_us" => sched_fine.dt,
        "lambda_smooth" => lambda_smooth,
        "max_u_MHz" => max_u_MHz,
        "max_abs_delta_MHz" => round(max_abs_delta_MHz; digits=6),
        "max_abs_omega_offset_MHz" => round(max_abs_omega_MHz; digits=6),
        "boundary_envelope_t0_tT_MHz" => 0.0,
        "boundary_delta_t0_MHz" => round(b_delta_t0_MHz; digits=8),
        "boundary_delta_tT_MHz" => round(b_delta_tT_MHz; digits=8),
        "shot_rng_seed" => shot_seed,
        "objective" => "answer_blind_negative_mean_emb_weight_plus_smooth",
        "a_um" => a_um,
        "Rb_um" => rb_um,
        "opt_emb_weight" => prob.opt_emb_w,
        "iters_accepted" => iters_done,
        "fg_evals" => length(history_rows),
        "stop_reason" => stop_reason,
        "opt_wall_sec" => round(opt_wall_sec; digits=2),
        "verify_wall_sec" => round(verify_wall; digits=2),
        "baseline_P_emb_opt" => isempty(history_rows) ? P_opt_fine : history_rows[1].P_emb_opt,
        "baseline_mean_emb_w" => isempty(history_rows) ? mean_w_fine : history_rows[1].mean_emb_w,
        "opt_grid_P_emb_opt" => P_opt_grid,
        "opt_grid_mean_emb_w" => mean_w_opt_grid,
        "fine_grid_P_emb_opt" => P_opt_fine,
        "fine_grid_mean_emb_w" => mean_w_fine,
        "overlap_fidelity_opt_vs_fine" => overlap_fidelity,
        "max_prob_diff_opt_vs_fine" => max_prob_diff,
        "norm_err_fine" => norm_err_fine,
        "n_shots" => n_shots,
        "shot_emb_opt_count" => shot_emb_opt_count,
        "shot_emb_opt_rate" => shot_emb_opt_count / n_shots,
        "top10_fine" => top10,
        "center_densities" => [round(densities[c + 1]; digits=6) for c in prob.center_atoms],
        "site_densities" => [round(d; digits=6) for d in densities],
    )
    open(joinpath(out_dir, "run_summary.json"), "w") do io
        println(io, to_json(summary))
    end

    @printf("\n=== DONE [%s | T=%.1fus] ===\n", mode, sched.T_max)
    if !isempty(history_rows)
        @printf("  Baseline: P_opt=%.6f, <W>=%.4f\n", history_rows[1].P_emb_opt, history_rows[1].mean_emb_w)
    end
    @printf("  Fine-grid verified: P_opt=%.6f, <W>=%.4f | overlap=%.9f | max|dP|=%.3e | 4096-shot=%d/4096 (%.4f)\n",
            P_opt_fine, mean_w_fine, overlap_fidelity, max_prob_diff, shot_emb_opt_count, shot_emb_opt_count / n_shots)
end

function run_optimization(prob::ProblemData, mode::String, T_max::Float64,
                          dt_opt::Float64, max_iters::Int, max_fun::Int, out_dir::String;
                          a_um::Float64=5.2, role_json::String="")
    mkpath(out_dir)
    rb_um = 8.2
    max_u_MHz = 12.0
    atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                             coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    lambda_smooth = 0.01 / M
    sched = build_schedule(prob, T_max, dt_opt)
    K = sched.K
    nvars = M * K

    policy_str = mode == "all_atoms" ? "center_unlocked" : (mode == "global_od" ? "global_modulated" : "center_locked")
    @printf("\n=== Ancilla-Only GRAPE [%s | policy=%s | T=%.1f us] ===\n", mode, policy_str, T_max)
    @printf("  D=%d, n=%d, centers=%s (%s), ancillas=%d -> M=%d channels, K=%d slices, q=%d, dt=%.5f us\n",
            prob.D, prob.n, string(prob.center_atoms), policy_str, prob.n - length(prob.center_atoms), M, K, sched.q, sched.dt)
    @printf("  lambda_smooth=%.6f, bounds=+/-%.1f MHz, max_iters=%d, max_fun=%d\n",
            lambda_smooth, max_u_MHz, max_iters, max_fun)
    flush(stdout)

    ws = Workspace(prob.D, Threads.nthreads())
    all_psis = [Vector{ComplexF64}(undef, prob.D) for _ in 1:(K * sched.q + 1)]
    phi_buf = Vector{ComplexF64}(undef, prob.D)

    x0 = zeros(Float64, nvars)
    lower = fill(-2π * max_u_MHz, nvars)
    upper = fill(+2π * max_u_MHz, nvars)
    if mode == "global_od"
        omega_cap = 2π * 3.5
        for s in 1:K
            om_min = minimum(@view sched.omega_sub[:, s])
            om_max = maximum(@view sched.omega_sub[:, s])
            idx1 = 2 * (s - 1) + 1
            lower[idx1] = max(-2π * max_u_MHz, -om_min / sched.win[s])
            upper[idx1] = min(+2π * max_u_MHz, (omega_cap - om_max) / sched.win[s])
        end
    end
    bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))
    optimizer = GRAPE.LBFGSB.L_BFGS_B(nvars, 10)

    history_rows = NamedTuple[]
    best_cost = Inf
    best_u = zeros(Float64, M, K)
    t_start = time()
    hist_path = joinpath(out_dir, "optimization_history.csv")
    open(hist_path, "w") do io
        println(io, "fg_eval,iter,total_cost,energy_cost,smooth_cost,mean_emb_w,P_emb_opt,grad_norm,norm_err,wall_sec")
    end

    cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()

    function fg(x::Vector{Float64})
        if haskey(cache, x)
            v, g = cache[x]
            return v, copy(g)
        end
        u_mat = reshape(copy(x), M, K)
        res = mode == "global_od" ?
            evaluate_fg_global(prob, sched, u_mat, lambda_smooth, ws, all_psis, phi_buf) :
            evaluate_fg(prob, sched, u_mat, atom_to_ch, lambda_smooth, ws, all_psis, phi_buf)
        g_vec = vec(res.grad_u)
        wall = time() - t_start
        fg_idx = length(history_rows) + 1
        cur_iter = Int(optimizer.isave[30])
        gnorm = norm(g_vec)
        row = (fg_eval=fg_idx, iter=cur_iter, total_cost=res.total_cost,
               energy_cost=res.energy_cost, smooth_cost=res.smooth_cost,
               mean_emb_w=res.mean_emb_w, P_emb_opt=res.P_emb_opt,
               grad_norm=gnorm, norm_err=res.norm_err, wall_sec=wall)
        push!(history_rows, row)
        open(hist_path, "a") do io
            @printf(io, "%d,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.6e,%.3e,%.2f\n",
                    row.fg_eval, row.iter, row.total_cost, row.energy_cost, row.smooth_cost,
                    row.mean_emb_w, row.P_emb_opt, row.grad_norm, row.norm_err, row.wall_sec)
        end
        @printf("  FG %2d (iter %2d) | J=%.5f (E=%.5f, S=%.5f) | <W>=%.4f | P_opt=%.6f | |g|=%.3e | %.1fs\n",
                row.fg_eval, row.iter, row.total_cost, row.energy_cost, row.smooth_cost,
                row.mean_emb_w, row.P_emb_opt, row.grad_norm, row.wall_sec)
        flush(stdout)

        if res.total_cost < best_cost
            best_cost = res.total_cost
            best_u .= u_mat
            open(joinpath(out_dir, "best_u_checkpoint.csv"), "w") do io
                for m in 1:M
                    println(io, join([@sprintf("%.10f", best_u[m, s]) for s in 1:K], ","))
                end
            end
        end
        cache[copy(x)] = (res.total_cost, copy(g_vec))
        return res.total_cost, g_vec
    end

    _val, _xopt = optimizer(fg, x0, bounds; m=10, factr=1e4, pgtol=1e-10,
                            iprint=-1, maxiter=max_iters, maxfun=max_fun)
    opt_wall = time() - t_start
    stop_reason = String(strip(String(copy(optimizer.task))))
    iters_done = Int(optimizer.isave[30])

    write_pulse_and_eval(prob, sched, best_u, atom_to_ch, ch_names, out_dir, mode,
                         history_rows, iters_done, stop_reason, opt_wall,
                         a_um, rb_um, lambda_smooth, max_u_MHz)
end

function run_baseline_shots(prob::ProblemData, T_max::Float64, dt_opt::Float64, out_dir::String; a_um::Float64=5.2)
    mkpath(out_dir)
    rb_um = 8.2
    atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, "grouped")
    M = length(ch_names)
    sched = build_schedule(prob, T_max, dt_opt)
    K = sched.K
    u_zero = zeros(Float64, M, K)
    hist_stub = NamedTuple[]
    write_pulse_and_eval(prob, sched, u_zero, atom_to_ch, ch_names, out_dir, "baseline_linear",
                         hist_stub, 0, "BASELINE_ONLY", 0.0, a_um, rb_um, 0.01, 6.0)
end

function run_eval_pulse(prob::ProblemData, pulse_csv::String, out_json::String)
    lines = readlines(pulse_csv)
    header = split(strip(lines[1]), ',')
    K = length(lines) - 1
    M = length(header) - 5
    @assert M == 2 "--eval-pulse supports M=2 grouped pulse generalization, got M=$M"
    src_ch_names = [replace(String(h), "_delta_MHz" => "") for h in header[6:end]]
    t_mids = Float64[]
    delta_mat = zeros(Float64, M, K)
    for (idx, ln) in enumerate(lines[2:end])
        toks = split(strip(ln), ',')
        push!(t_mids, parse(Float64, toks[2]))
        for m in 1:M
            delta_mat[m, idx] = 2π * parse(Float64, toks[5 + m])
        end
    end
    slice_dt = t_mids[2] - t_mids[1]
    T_max = round(K * slice_dt; digits=6)
    sched = build_schedule(prob, T_max, 0.0125; slice_dt=slice_dt)
    atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, "grouped")
    @assert startswith(src_ch_names[1], "anc_chain_") && startswith(ch_names[1], "anc_chain_") "Channel 1 mismatch: $(src_ch_names[1]) vs $(ch_names[1])"
    @assert startswith(src_ch_names[2], "anc_end_") && startswith(ch_names[2], "anc_end_") "Channel 2 mismatch: $(src_ch_names[2]) vs $(ch_names[2])"
    ws = Workspace(prob.D, Threads.nthreads())

    psi_base = forward_only(prob, sched, zeros(Float64, M, K), atom_to_ch, ws)
    probs_base = abs2.(psi_base); probs_base ./= sum(probs_base)
    P_base = sum(probs_base[k] for k in prob.opt_indices)
    W_base = dot(probs_base, Float64.(prob.Wd_int))

    psi_tx = forward_only(prob, sched, delta_mat, atom_to_ch, ws)
    probs_tx = abs2.(psi_tx); probs_tx ./= sum(probs_tx)
    P_tx = sum(probs_tx[k] for k in prob.opt_indices)
    W_tx = dot(probs_tx, Float64.(prob.Wd_int))

    res = Dict{String,Any}(
        "pulse_csv" => pulse_csv,
        "source_channels" => src_ch_names,
        "target_channels" => ch_names,
        "eval_dt_us" => sched.dt,
        "T_max_us" => T_max,
        "target_opt_emb_w" => prob.opt_emb_w,
        "baseline_P_emb_opt" => P_base,
        "baseline_mean_emb_w" => W_base,
        "transfer_P_emb_opt" => P_tx,
        "transfer_mean_emb_w" => W_tx,
        "gain_P_opt_ratio" => P_tx / P_base,
        "gain_P_opt_pp" => 100.0 * (P_tx - P_base),
    )
    mkpath(dirname(out_json))
    open(out_json, "w") do io
        println(io, to_json(res))
    end
    @printf("Cross-weight eval [T=%.1fus] on opt_emb_w=%d: base P=%.6f (<W>=%.3f) -> transfer P=%.6f (<W>=%.3f) [%.2fx, %+.2f pp]\n",
            T_max, prob.opt_emb_w, P_base, W_base, P_tx, W_tx, P_tx / P_base, 100.0 * (P_tx - P_base))
end

function main()
    in_dir = _arg_val("--in-dir", joinpath(HERE, "planA_v2_cyclic"))
    role_json = _arg_val("--role-json", joinpath(in_dir, "atom_roles.json"))
    a_um = parse(Float64, _arg_val("--a-um", "5.2"))
    prob = load_problem(in_dir; a_um=a_um)
    @printf("Loaded problem from %s: n=%d, m=%d, D=%d, opt_emb_w=%d (deg=%d), a_um=%.2f, threads=%d\n",
            in_dir, prob.n, prob.m_emb, prob.D, prob.opt_emb_w, length(prob.opt_indices), a_um, Threads.nthreads())

    if "--benchmark-only" in ARGS
        run_benchmark(prob)
    elseif "--grad-check" in ARGS
        ms = run_grad_check(prob)
        out_log = _arg_val("--out-log", joinpath(HERE, "planA_v2_grad_check_main.json"))
        mkpath(dirname(out_log))
        open(out_log, "w") do io
            println(io, to_json(Dict("instance_dir" => in_dir, "D" => prob.D, "modes" => ms)))
        end
    elseif "--grad-check-ablation" in ARGS
        ms = run_grad_check_ablation(prob)
        out_log = _arg_val("--out-log", joinpath(HERE, "planA_v2_grad_check_ablation.json"))
        mkpath(dirname(out_log))
        open(out_log, "w") do io
            println(io, to_json(Dict("instance_dir" => in_dir, "D" => prob.D, "modes" => ms)))
        end
    elseif "--grad-check-roles" in ARGS
        ms = run_grad_check_roles(prob; role_json=role_json)
        out_log = _arg_val("--out-log", joinpath(HERE, "role_grad_check.json"))
        mkpath(dirname(out_log))
        open(out_log, "w") do io
            println(io, to_json(Dict("instance_dir" => in_dir, "D" => prob.D, "modes" => ms)))
        end
    elseif "--baseline-shots" in ARGS
        T_max = parse(Float64, _arg_val("--t-max", "2.0"))
        dt_opt = parse(Float64, _arg_val("--dt-opt", "0.025"))
        out_dir = _arg_val("--out-dir", joinpath(HERE, "baseline_shots_out"))
        run_baseline_shots(prob, T_max, dt_opt, out_dir; a_um=a_um)
    elseif "--eval-pulse" in ARGS
        pulse_csv = _arg_val("--eval-pulse", "")
        out_json = _arg_val("--out-json", joinpath(in_dir, "eval_pulse.json"))
        run_eval_pulse(prob, pulse_csv, out_json)
    else
        mode = _arg_val("--mode", "grouped")
        T_max = parse(Float64, _arg_val("--t-max", "2.0"))
        dt_opt = parse(Float64, _arg_val("--dt-opt", "0.025"))
        max_iters = parse(Int, _arg_val("--iters", "25"))
        max_fun = parse(Int, _arg_val("--maxfun", "45"))
        out_dir = _arg_val("--out-dir", joinpath(HERE, "ancilla_grape_out"))
        run_optimization(prob, mode, T_max, dt_opt, max_iters, max_fun, out_dir; a_um=a_um, role_json=role_json)
    end
end

if !("--skip-main" in ARGS)
    main()
end

