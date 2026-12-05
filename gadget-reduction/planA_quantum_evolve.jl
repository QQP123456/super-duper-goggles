#!/usr/bin/env julia
# =============================================================================
# planA_quantum_evolve.jl
#
# Exact Rydberg Quantum Adiabatic Evolution in the D = 1,096,580 blockade
# subspace of the 31-atom Weighted K_{2,3} King's-Grid Gadget.
#
# Usage:
#   julia --threads=6 --project=@v1.12 planA_quantum_evolve.jl [--check-only]
# =============================================================================

using DifferentialEquations
using LinearAlgebra
using Printf
using Random

const HERE = @__DIR__
function _arg_val(flag::String, default::String)
    for i in 1:(length(ARGS) - 1)
        if ARGS[i] == flag
            return ARGS[i + 1]
        end
    end
    return default
end
const OUT_DIR = _arg_val("--out-dir", joinpath(HERE, "planA_showcase"))
const C6_RAD = 2π * 862690.0  # rad * um^6 / us (87Rb 70S_{1/2})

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
    return rowptr, colval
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

# ---------- Ground State Verification ----------

function check_ground_state(Vd::Vector{Float64}, Wd::Vector{Float64},
                              Wd_int::Vector{Int}, opt_emb_w::Int,
                              delta_end_rad::Float64)
    D = length(Vd)
    best_idx = 1
    best_E = Inf
    second_nonopt_E = Inf
    best_opt_E = Inf
    worst_opt_E = -Inf

    for k in 1:D
        E = Vd[k] - delta_end_rad * Wd[k]
        if E < best_E
            best_E = E
            best_idx = k
        end
        if Wd_int[k] == opt_emb_w
            E < best_opt_E && (best_opt_E = E)
            E > worst_opt_E && (worst_opt_E = E)
        else
            E < second_nonopt_E && (second_nonopt_E = E)
        end
    end

    gs_is_opt = (Wd_int[best_idx] == opt_emb_w)
    gap_MHz = (second_nonopt_E - best_opt_E) / (2π)
    return (
        gs_is_opt=gs_is_opt,
        best_idx=best_idx,
        gs_w_int=Wd_int[best_idx],
        best_E_MHz=best_E / (2π),
        gap_to_nonopt_MHz=gap_MHz,
        opt_band_width_MHz=(worst_opt_E - best_opt_E) / (2π),
    )
end

# ---------- Adiabatic Pulse & ODE RHS ----------

struct SimParams
    rowptr::Vector{Int}
    colval::Vector{Int32}
    Vd::Vector{Float64}
    Wd::Vector{Float64}
    T_max::Float64
    t_ramp::Float64
    omega_max::Float64
    delta_start::Float64
    delta_end::Float64
    mid_V::Float64
    mid_W::Float64
end

@inline function pulse_omega(t::Float64, p::SimParams)::Float64
    if t <= 0.0 || t >= p.T_max
        return 0.0
    elseif t < p.t_ramp
        return p.omega_max * (t / p.t_ramp)
    elseif t > p.T_max - p.t_ramp
        return p.omega_max * ((p.T_max - t) / p.t_ramp)
    else
        return p.omega_max
    end
end

@inline function pulse_delta(t::Float64, p::SimParams)::Float64
    if t <= p.t_ramp
        return p.delta_start
    elseif t >= p.T_max - p.t_ramp
        return p.delta_end
    else
        frac = (t - p.t_ramp) / (p.T_max - 2.0 * p.t_ramp)
        return p.delta_start + frac * (p.delta_end - p.delta_start)
    end
end

function schrodinger_rhs!(dpsi::Vector{ComplexF64}, psi::Vector{ComplexF64}, p::SimParams, t::Float64)
    D = length(psi)
    half_omega = 0.5 * pulse_omega(t, p)
    delta = pulse_delta(t, p)
    e_shift = p.mid_V - delta * p.mid_W
    rowptr = p.rowptr
    colval = p.colval
    Vd = p.Vd
    Wd = p.Wd
    nt = Threads.nthreads()

    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            acc = zero(ComplexF64)
            p1 = rowptr[k]
            p2 = rowptr[k + 1] - 1
            for ptr in p1:p2
                acc += psi[colval[ptr]]
            end
            dpsi[k] = -im * (half_omega * acc + (Vd[k] - delta * Wd[k] - e_shift) * psi[k])
        end
    end
    return nothing
end

function mask_to_bitstring(mask::UInt32, n::Int)
    return join([((mask >> (i - 1)) & UInt32(1)) == 1 ? '1' : '0' for i in 1:n])
end

function main()
    check_only = "--check-only" in ARGS
    coords_path = joinpath(OUT_DIR, "kernel_emb.coords.tsv")
    metis_path = joinpath(OUT_DIR, "kernel_emb.metis")
    json_path = joinpath(OUT_DIR, "kernel_emb.json")

    coords, emb_weights = load_coords_tsv(coords_path)
    n = length(coords)
    adj_mask, m_emb = load_metis_adj(metis_path, n)
    center_atoms = load_center_atoms(json_path)

    # Verify King's UDG edges (dx^2 + dy^2 <= 2) match METIS
    for i in 1:(n - 1)
        for j in (i + 1):n
            d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
            is_edge = ((adj_mask[i] >> (j - 1)) & UInt32(1)) == 1
            @assert (d2 <= 2.25) == is_edge
        end
    end

    t0 = time()
    masks = enumerate_independent_sets(n, adj_mask)
    D = length(masks)
    t_basis = time() - t0
    @printf("Blockade basis enumerated: n=%d m=%d D=%d (%.3fs, threads=%d)\n",
            n, m_emb, D, t_basis, Threads.nthreads())

    if check_only
        println("\nScanning realistic 87Rb parameters (a_um, delta_end_MHz) for physical H(T) ground state:")
        for a_um in [4.5, 5.0, 5.2, 5.5, 5.8, 6.0]
            Vd, Wd, Wd_int, _ = compute_diagonals(n, coords, adj_mask, emb_weights, masks, a_um)
            opt_emb_w = maximum(Wd_int)
            v_diag_edge = 862690.0 / (sqrt(2) * a_um)^6
            v_nonedge_2a = 862690.0 / (2 * a_um)^6
            for d_MHz in [15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 80.0]
                res = check_ground_state(Vd, Wd, Wd_int, opt_emb_w, 2π * d_MHz)
                if res.gs_is_opt
                    @printf("  a=%.1f um | V_edge_min=%.2f MHz | V_2a=%.3f MHz | Delta_end=%.1f MHz | GS_OPT=%s (w=%d/%d) | gap=%.4f MHz\n",
                            a_um, v_diag_edge, v_nonedge_2a, d_MHz, string(res.gs_is_opt),
                            res.gs_w_int, opt_emb_w, res.gap_to_nonopt_MHz)
                end
            end
        end
        return
    end

    # Selected realistic 87Rb parameters (verified via --check-only)
    a_um = parse(Float64, _arg_val("--a-um", "5.2"))
    rb_um = parse(Float64, _arg_val("--rb-um", "8.2"))
    omega_max_MHz = parse(Float64, _arg_val("--omega-max", "3.5"))
    delta_start_MHz = parse(Float64, _arg_val("--delta-start", "-4.0"))
    delta_end_MHz = parse(Float64, _arg_val("--delta-end", "16.0"))

    omega_max = 2π * omega_max_MHz
    delta_start = 2π * delta_start_MHz
    delta_end = 2π * delta_end_MHz

    t_op = time()
    rowptr, colval = build_x_csr(n, adj_mask, masks)
    Vd, Wd, Wd_int, w_tilde = compute_diagonals(n, coords, adj_mask, emb_weights, masks, a_um)
    mid_V = 0.5 * (minimum(Vd) + maximum(Vd))
    mid_W = 0.5 * (minimum(Wd) + maximum(Wd))
    t_op_sec = time() - t_op
    @printf("Operators built: nnz=%d (%.3fs)\n", length(colval), t_op_sec)
    flush(stdout)

    opt_emb_w = maximum(Wd_int)
    opt_indices = findall(==(opt_emb_w), Wd_int)
    near_opt_indices = findall(>=(opt_emb_w - 2), Wd_int)

    gs_check = check_ground_state(Vd, Wd, Wd_int, opt_emb_w, delta_end)
    v_diag_edge_MHz = 862690.0 / (sqrt(2) * a_um)^6
    v_nonedge_2a_MHz = 862690.0 / (2 * a_um)^6
    @printf("Physical H(T) Ground-State Check: a=%.2f um, Rb=%.2f um, V(sqrt(2)a)=%.3f MHz (> Omega_max=%.2f MHz), V(2a)=%.3f MHz\n",
            a_um, rb_um, v_diag_edge_MHz, omega_max_MHz, v_nonedge_2a_MHz)
    @printf("  opt_emb_w=%d (degeneracy=%d), GS w=%d, GS_is_opt=%s, spectral_gap_to_nonopt=%.4f MHz\n",
            opt_emb_w, length(opt_indices), gs_check.gs_w_int, string(gs_check.gs_is_opt), gs_check.gap_to_nonopt_MHz)
    flush(stdout)
    @assert gs_check.gs_is_opt "Physical ground state of H(T) must be an exact embedded MWIS!"

    # Save emb_coords.csv
    open(joinpath(OUT_DIR, "emb_coords.csv"), "w") do io
        println(io, "idx,grid_x,grid_y,pos_x_um,pos_y_um,emb_weight,w_tilde,is_center")
        cset = Set(center_atoms)
        for i in 1:n
            @printf(io, "%d,%.1f,%.1f,%.3f,%.3f,%d,%.6f,%s\n",
                    i - 1, coords[i][1], coords[i][2],
                    coords[i][1] * a_um, coords[i][2] * a_um,
                    emb_weights[i], w_tilde[i], (i - 1) in cset ? "true" : "false")
        end
    end

    # Time sweep
    T_values = [1.0, 2.0, 3.0, 4.0]
    sweep_rows = Dict{String,Any}[]
    best_T = 0.0
    best_P_opt = -1.0
    best_probs = Float64[]

    # Pre-warm JIT with tiny 0.02 us call
    p_warm = SimParams(rowptr, colval, Vd, Wd, 0.02, 0.002, omega_max, delta_start, delta_end, mid_V, mid_W)
    psi_warm = zeros(ComplexF64, D); psi_warm[1] = 1.0 + 0.0im
    solve(ODEProblem(schrodinger_rhs!, psi_warm, (0.0, 0.02), p_warm), Tsit5();
          reltol=1e-6, abstol=1e-8, save_everystep=false, save_start=false, save_end=true)
    psi_warm = nothing
    GC.gc()

    for T_max in T_values
        t_ramp = 0.1 * T_max
        p = SimParams(rowptr, colval, Vd, Wd, T_max, t_ramp, omega_max, delta_start, delta_end, mid_V, mid_W)
        psi0 = zeros(ComplexF64, D)
        psi0[1] = 1.0 + 0.0im
        prob = ODEProblem(schrodinger_rhs!, psi0, (0.0, T_max), p)

        t_run = time()
        sol = solve(prob, Tsit5(); reltol=1e-6, abstol=1e-8,
                    save_everystep=false, save_start=false, save_end=true)
        elapsed = time() - t_run
        psi_end = sol.u[end]
        norm_val = norm(psi_end)
        norm_err = abs(norm_val - 1.0)

        probs = abs2.(psi_end)
        probs ./= sum(probs)

        P_opt = sum(probs[k] for k in opt_indices)
        P_near_opt = sum(probs[k] for k in near_opt_indices)
        mean_emb_w = dot(probs, Float64.(Wd_int))

        perm = partialsortperm(probs, 1:5; rev=true)
        top5 = [Dict{String,Any}(
            "rank" => r,
            "prob" => round(probs[idx]; digits=6),
            "emb_w" => Wd_int[idx],
            "is_opt" => (Wd_int[idx] == opt_emb_w),
            "bitstring" => mask_to_bitstring(masks[idx], n),
        ) for (r, idx) in enumerate(perm)]

        @printf("T_max=%.1f us | t_ramp=%.2f us | wall=%.2fs | norm_err=%.2e | P_emb_opt=%.6f | P_near_opt=%.6f | <W_emb>=%.3f\n",
                T_max, t_ramp, elapsed, norm_err, P_opt, P_near_opt, mean_emb_w)
        flush(stdout)

        push!(sweep_rows, Dict{String,Any}(
            "T_max_us" => T_max,
            "t_ramp_us" => t_ramp,
            "wall_sec" => round(elapsed; digits=3),
            "norm_err" => norm_err,
            "P_emb_opt" => P_opt,
            "P_emb_near_opt" => P_near_opt,
            "mean_emb_weight" => mean_emb_w,
            "top5" => top5,
        ))

        if P_opt > best_P_opt
            best_P_opt = P_opt
            best_T = T_max
            best_probs = probs
        end
        sol = nothing
        psi0 = nothing
        GC.gc()
    end

    # Write sweep_results.csv
    open(joinpath(OUT_DIR, "sweep_results.csv"), "w") do io
        println(io, "T_max_us,t_ramp_us,wall_sec,norm_err,P_emb_opt,P_emb_near_opt,mean_emb_weight")
        for row in sweep_rows
            @printf(io, "%.2f,%.3f,%.3f,%.3e,%.8f,%.8f,%.6f\n",
                    row["T_max_us"], row["t_ramp_us"], row["wall_sec"], row["norm_err"],
                    row["P_emb_opt"], row["P_emb_near_opt"], row["mean_emb_weight"])
        end
    end

    # Per-atom Rydberg densities <n_i> for best T_max
    densities = zeros(Float64, n)
    for k in 1:D
        pk = best_probs[k]
        pk < 1e-15 && continue
        tmp = masks[k]
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            densities[i] += pk
            tmp &= tmp - UInt32(1)
        end
    end

    cset = Set(center_atoms)
    open(joinpath(OUT_DIR, "site_densities.csv"), "w") do io
        println(io, "atom_idx,grid_x,grid_y,emb_weight,w_tilde,is_center,rydberg_density")
        for i in 1:n
            @printf(io, "%d,%.1f,%.1f,%d,%.6f,%s,%.8f\n",
                    i - 1, coords[i][1], coords[i][2],
                    emb_weights[i], w_tilde[i], (i - 1) in cset ? "true" : "false",
                    densities[i])
        end
    end

    # Draw 4,096 projective measurement shots from best_probs
    n_shots = 4096
    rng = MersenneTwister(20261205)
    cdf = cumsum(best_probs)
    cdf[end] = 1.0
    shot_indices = Vector{Int}(undef, n_shots)
    for s in 1:n_shots
        u = rand(rng)
        shot_indices[s] = min(D, searchsortedfirst(cdf, u))
    end

    open(joinpath(OUT_DIR, "shots_emb.txt"), "w") do io
        for idx in shot_indices
            m = masks[idx]
            println(io, join([((m >> (i - 1)) & UInt32(1)) for i in 1:n], " "))
        end
    end

    shot_emb_opt_count = count(idx -> Wd_int[idx] == opt_emb_w, shot_indices)
    @printf("\nBest T_max=%.1f us: P_emb_opt=%.6f | 4096-shot emb_opt=%d/4096 (%.4f)\n",
            best_T, best_P_opt, shot_emb_opt_count, shot_emb_opt_count / n_shots)

    summary = Dict{String,Any}(
        "n_emb" => n,
        "m_emb" => m_emb,
        "D" => D,
        "nnz_X" => length(colval),
        "basis_enum_sec" => round(t_basis; digits=3),
        "op_build_sec" => round(t_op_sec; digits=3),
        "threads" => Threads.nthreads(),
        "physics" => Dict{String,Any}(
            "species" => "87Rb 70S_1/2",
            "C6_2pi_MHz_um6" => 862690.0,
            "a_um" => a_um,
            "Rb_um" => rb_um,
            "V_diag_edge_MHz" => round(v_diag_edge_MHz; digits=4),
            "V_nonedge_2a_MHz" => round(v_nonedge_2a_MHz; digits=4),
            "omega_max_MHz" => omega_max_MHz,
            "delta_start_MHz" => delta_start_MHz,
            "delta_end_MHz" => delta_end_MHz,
            "pulse_shape" => "piecewise_linear_t_ramp=0.1*T_max",
            "opt_emb_weight" => opt_emb_w,
            "opt_emb_degeneracy" => length(opt_indices),
            "gs_is_exact_opt" => gs_check.gs_is_opt,
            "gs_gap_to_nonopt_MHz" => round(gs_check.gap_to_nonopt_MHz; digits=5),
            "opt_band_width_MHz" => round(gs_check.opt_band_width_MHz; digits=5),
        ),
        "best_T_max_us" => best_T,
        "best_P_emb_opt" => best_P_opt,
        "n_shots" => n_shots,
        "shot_emb_opt_count" => shot_emb_opt_count,
        "shot_emb_opt_rate" => shot_emb_opt_count / n_shots,
        "sweep" => sweep_rows,
        "center_atoms" => center_atoms,
        "center_densities" => [round(densities[c + 1]; digits=6) for c in center_atoms],
        "site_densities" => [round(d; digits=6) for d in densities],
    )

    open(joinpath(OUT_DIR, "quantum_sim_summary.json"), "w") do io
        println(io, to_json(summary))
    end
end

main()
