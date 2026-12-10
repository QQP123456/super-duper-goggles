#!/usr/bin/env julia
# =============================================================================
# planA_v2_mcwf_eval.jl
#
# Open-System Quantum Trajectory (MCWF) & Exact Non-Hermitian Loss Evaluator
# for Weighted King's-Grid Gadget Pulses.
#
# Reuses exact blockade-subspace Hamiltonian & Strang-Chebyshev propagator from
# planA_v2_ancilla_grape.jl, combined with the Lindblad / MCWF physics from
# Bloqade_MIS_MCWF.jl:
#   d rho / dt = -i[H, rho]
#                + sum_i f * gamma * D[sigma_i^-] rho
#                + sum_i (1 - f) * gamma * D[|lost><r|_i] rho
#                + sum_i gamma_deph * D[n_i] rho
#
# Acceleration without approximation:
#   1. When f == 0 and gamma_deph == 0 (pure loss), every surviving trajectory
#      equals the deterministic no-jump state psi_nojump(T): exact survival,
#      P_joint, and P_post from 1 deterministic evolution (0 statistical error).
#   2. When f > 0 or gamma_deph > 0, uses Exact No-Jump + Conditional First-Jump
#      Stratification: compute no-jump branch weight P0 = ||psi_0(T)||^2 once,
#      then sample N_cond trajectories conditioned on jumping in (0, T] at
#      exact cumulative probability levels r1 ~ Uniform(P0, 1).
#
# Usage:
#   julia --threads=6 --project=@v1.12 planA_v2_mcwf_eval.jl --validate-lindblad
#   julia --threads=6 --project=@v1.12 planA_v2_mcwf_eval.jl --validate-unitary
#   julia --threads=6 --project=@v1.12 planA_v2_mcwf_eval.jl --batch-run ...
# =============================================================================

using LinearAlgebra
using Printf
using Random
using Statistics

if !("--skip-main" in ARGS)
    push!(ARGS, "--skip-main")
end
include(joinpath(@__DIR__, "planA_v2_ancilla_grape.jl"))

function _mcwf_has_flag(flag::String)
    return flag in ARGS
end

function _mcwf_arg_val(flag::String, default::String)
    for i in 1:(length(ARGS) - 1)
        if ARGS[i] == flag
            return ARGS[i + 1]
        end
    end
    return default
end

# ---------- Universal Saved-Pulse Loader ----------

function load_atom_detuning_csv(csv_path::AbstractString, prob::ProblemData, dt_target::Float64)
    lines = readlines(csv_path)
    @assert length(lines) >= 3 "Expected >= 3 lines in $csv_path"
    header = split(strip(lines[1]), ',')
    @assert length(header) == 2 + prob.n "Header columns $(length(header)) != 2 + n ($(2 + prob.n)) in $csv_path"

    K = length(lines) - 1
    t_mids = Vector{Float64}(undef, K)
    atom_det_MHz = Matrix{Float64}(undef, prob.n, K)
    for idx in 1:K
        toks = split(strip(lines[idx + 1]), ',')
        @assert length(toks) == 2 + prob.n "Row $idx col mismatch in $csv_path"
        t_mids[idx] = parse(Float64, toks[2])
        for i in 1:prob.n
            atom_det_MHz[i, idx] = parse(Float64, toks[2 + i])
        end
    end
    slice_dt = t_mids[2] - t_mids[1]
    T_max = round(K * slice_dt; digits=6)
    sched = build_schedule(prob, T_max, dt_target; slice_dt=slice_dt)

    delta_atom_rad = Matrix{Float64}(undef, prob.n, K)
    for s in 1:K
        db_MHz = sched.delta_base_slice[s] / (2π)
        for i in 1:prob.n
            delta_atom_rad[i, s] = 2π * (atom_det_MHz[i, s] - prob.w_tilde[i] * db_MHz)
        end
    end
    atom_to_ch = collect(1:prob.n)
    return sched, delta_atom_rad, atom_to_ch
end

function read_run_summary_ref(run_dir::AbstractString)
    path = joinpath(run_dir, "run_summary.json")
    isfile(path) || return (mode="unknown", n_channels=-1, P_opt_ref=NaN, mean_w_ref=NaN)
    txt = read(path, String)
    m_mode = match(r"\"mode\"\s*:\s*\"([^\"]+)\"", txt)
    m_ch = match(r"\"n_channels\"\s*:\s*(-?\d+)", txt)
    m_popt = match(r"\"fine_grid_P_emb_opt\"\s*:\s*([0-9eE.+\-]+)", txt)
    m_mw = match(r"\"fine_grid_mean_emb_w\"\s*:\s*([0-9eE.+\-]+)", txt)
    return (
        mode = m_mode === nothing ? "unknown" : String(m_mode.captures[1]),
        n_channels = m_ch === nothing ? -1 : parse(Int, m_ch.captures[1]),
        P_opt_ref = m_popt === nothing ? NaN : parse(Float64, m_popt.captures[1]),
        mean_w_ref = m_mw === nothing ? NaN : parse(Float64, m_mw.captures[1]),
    )
end

# ---------- Non-Hermitian Strang-Chebyshev Propagator ----------

function make_damp_lut(gamma_eff::Float64, dt::Float64)
    # Half-step diagonal propagator exp(-0.5 * (gamma_eff/2) * N_r * dt) = exp(-0.25 * gamma_eff * dt * N_r)
    return [exp(-0.25 * gamma_eff * dt * Float64(nr)) for nr in 0:31]
end

function apply_diag_half_damped!(psi::Vector{ComplexF64}, masks::Vector{UInt32},
                                 Vd::Vector{Float64}, Wd::Vector{Float64},
                                 delta_base::Float64, e_shift::Float64, half_dt::Float64,
                                 damp_lut::Vector{Float64}, ws::Workspace)
    D = length(psi)
    nt = Threads.nthreads()
    l0 = ws.lut0; l1 = ws.lut1; l2 = ws.lut2; l3 = ws.lut3
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            m = masks[k]
            anc = l0[(m & 0xff) + 1] + l1[((m >> 8) & 0xff) + 1] +
                  l2[((m >> 16) & 0xff) + 1] + l3[((m >> 24) & 0xff) + 1]
            E = Vd[k] - delta_base * Wd[k] - anc - e_shift
            s, c = sincos(-half_dt * E)
            d = damp_lut[count_ones(m) + 1]
            psi[k] *= ComplexF64(d * c, d * s)
        end
    end
end

function apply_diag_half_damped_out!(dst::Vector{ComplexF64}, src::Vector{ComplexF64}, masks::Vector{UInt32},
                                     Vd::Vector{Float64}, Wd::Vector{Float64},
                                     delta_base::Float64, e_shift::Float64, half_dt::Float64,
                                     damp_lut::Vector{Float64}, ws::Workspace)
    D = length(src)
    nt = Threads.nthreads()
    l0 = ws.lut0; l1 = ws.lut1; l2 = ws.lut2; l3 = ws.lut3
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            m = masks[k]
            anc = l0[(m & 0xff) + 1] + l1[((m >> 8) & 0xff) + 1] +
                  l2[((m >> 16) & 0xff) + 1] + l3[((m >> 24) & 0xff) + 1]
            E = Vd[k] - delta_base * Wd[k] - anc - e_shift
            s, c = sincos(-half_dt * E)
            d = damp_lut[count_ones(m) + 1]
            dst[k] = src[k] * ComplexF64(d * c, d * s)
        end
    end
end

@inline function step_substep_damped!(psi::Vector{ComplexF64}, prob::ProblemData,
                                      sched::PulseSchedule, s::Int, r::Int,
                                      damp_lut::Vector{Float64}, ws::Workspace)
    db = sched.delta_base_sub[r, s]
    es = sched.e_shift_sub[r, s]
    alpha = 0.5 * sched.omega_sub[r, s] * sched.dt
    half_dt = 0.5 * sched.dt
    apply_diag_half_damped!(psi, prob.masks, prob.Vd, prob.Wd, db, es, half_dt, damp_lut, ws)
    apply_exp_X!(ws.out, psi, alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
    apply_diag_half_damped_out!(psi, ws.out, prob.masks, prob.Vd, prob.Wd, db, es, half_dt, damp_lut, ws)
    return nothing
end

# ---------- Threaded Observables & Quantum Jump Operators ----------

function calc_norm2_and_nr(psi::Vector{ComplexF64}, masks::Vector{UInt32})
    D = length(psi)
    nt = Threads.nthreads()
    sn = zeros(Float64, nt)
    sr = zeros(Float64, nt)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        ln = 0.0
        lr = 0.0
        @inbounds for k in lo:hi
            pk = abs2(psi[k])
            ln += pk
            lr += Float64(count_ones(masks[k])) * pk
        end
        sn[tid] = ln
        sr[tid] = lr
    end
    nrm2 = sum(sn)
    nr_avg = nrm2 > 0.0 ? sum(sr) / nrm2 : 0.0
    return nrm2, nr_avg
end

function calc_norm2(psi::Vector{ComplexF64})
    D = length(psi)
    nt = Threads.nthreads()
    sn = zeros(Float64, nt)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        ln = 0.0
        @inbounds for k in lo:hi
            ln += abs2(psi[k])
        end
        sn[tid] = ln
    end
    return sum(sn)
end

function calc_final_obs(psi::Vector{ComplexF64}, prob::ProblemData)
    D = length(psi)
    nt = Threads.nthreads()
    sn = zeros(Float64, nt)
    sw = zeros(Float64, nt)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        ln = 0.0
        lw = 0.0
        @inbounds for k in lo:hi
            pk = abs2(psi[k])
            ln += pk
            lw += Float64(prob.Wd_int[k]) * pk
        end
        sn[tid] = ln
        sw[tid] = lw
    end
    nrm2 = sum(sn)
    if nrm2 <= 0.0
        return (norm2=0.0, p_opt=0.0, mean_w=0.0)
    end
    popt_sum = 0.0
    @inbounds for k in prob.opt_indices
        popt_sum += abs2(psi[k])
    end
    return (norm2=nrm2, p_opt=popt_sum / nrm2, mean_w=sum(sw) / nrm2)
end

function calc_occ_weights!(w::Vector{Float64}, psi::Vector{ComplexF64}, masks::Vector{UInt32}, n::Int)
    nt = Threads.nthreads()
    D = length(psi)
    w_loc = zeros(Float64, n, nt)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            pk = abs2(psi[k])
            pk == 0.0 && continue
            c = masks[k]
            while c != UInt32(0)
                i = trailing_zeros(c) + 1
                w_loc[i, tid] += pk
                c &= c - UInt32(1)
            end
        end
    end
    fill!(w, 0.0)
    @inbounds for tid in 1:nt, i in 1:n
        w[i] += w_loc[i, tid]
    end
    return w
end

function normalize_psi!(psi::Vector{ComplexF64}, nrm2::Float64)
    inv_nrm = 1.0 / sqrt(nrm2)
    D = length(psi)
    nt = Threads.nthreads()
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            psi[k] *= inv_nrm
        end
    end
end

function apply_jump!(psi::Vector{ComplexF64}, buf::Vector{ComplexF64}, masks::Vector{UInt32}, n::Int,
                     gamma_tot::Float64, frac_to_g::Float64, gamma_deph::Float64,
                     w_scratch::Vector{Float64}, rng::AbstractRNG)
    calc_occ_weights!(w_scratch, psi, masks, n)
    W = sum(w_scratch)
    if W <= 0.0
        return (:none, 0)
    end
    x = rand(rng) * W
    i = 1
    acc = w_scratch[1]
    while acc < x && i < n
        i += 1
        acc += w_scratch[i]
    end
    bitmask = UInt32(1) << (i - 1)
    gamma_eff = gamma_tot + gamma_deph
    xi = rand(rng) * gamma_eff
    D = length(psi)
    nt = Threads.nthreads()

    if xi < frac_to_g * gamma_tot
        # Recycling: sigma_i^- |psi>
        fill!(buf, zero(ComplexF64))
        Threads.@threads for tid in 1:nt
            lo = fld((tid - 1) * D, nt) + 1
            hi = fld(tid * D, nt)
            @inbounds for k in lo:hi
                c = masks[k]
                if (c & bitmask) != UInt32(0)
                    k2 = searchsortedfirst(masks, c ⊻ bitmask)
                    buf[k2] = psi[k]
                end
            end
        end
        copyto!(psi, buf)
        nrm2 = calc_norm2(psi)
        nrm2 <= 0.0 && return (:loss, i)
        normalize_psi!(psi, nrm2)
        return (:recycle, i)
    elseif xi < gamma_tot
        # Irreversible loss out of {g, r}
        return (:loss, i)
    else
        # Pure dephasing: n_i |psi>
        Threads.@threads for tid in 1:nt
            lo = fld((tid - 1) * D, nt) + 1
            hi = fld(tid * D, nt)
            @inbounds for k in lo:hi
                if (masks[k] & bitmask) == UInt32(0)
                    psi[k] = zero(ComplexF64)
                end
            end
        end
        nrm2 = calc_norm2(psi)
        nrm2 <= 0.0 && return (:loss, i)
        normalize_psi!(psi, nrm2)
        return (:dephasing, i)
    end
end

# ---------- Exact No-Jump + Conditional First-Jump MCWF Evaluator ----------

function evaluate_open_system(prob::ProblemData, sched::PulseSchedule,
                              delta_atom_rad::Matrix{Float64}, atom_to_ch::Vector{Int},
                              tau_us::Float64, frac_to_g::Float64, gamma_deph::Float64,
                              n_cond::Int, seed::Int)
    t_start = time()
    gamma_tot = tau_us > 0.0 ? 1.0 / tau_us : 0.0
    gamma_eff = gamma_tot + gamma_deph
    has_jumps = (frac_to_g > 0.0 && gamma_tot > 0.0) || (gamma_deph > 0.0)
    damp_lut = make_damp_lut(gamma_eff, sched.dt)
    ws = Workspace(prob.D, Threads.nthreads())

    K = sched.K
    q = sched.q
    n_steps = K * q

    S_hist = Vector{Float64}(undef, n_steps)
    Nr_hist = Vector{Float64}(undef, n_steps)
    psi_hist = has_jumps ? Vector{Vector{ComplexF64}}(undef, n_steps) : Vector{Vector{ComplexF64}}()

    psi = zeros(ComplexF64, prob.D)
    psi[1] = 1.0 + 0.0im

    step_idx = 0
    for s in 1:K
        fill_luts!(ws, @view(delta_atom_rad[:, s]), atom_to_ch, prob.n)
        for r in 1:q
            step_idx += 1
            step_substep_damped!(psi, prob, sched, s, r, damp_lut, ws)
            nrm2, nr_avg = calc_norm2_and_nr(psi, prob.masks)
            S_hist[step_idx] = nrm2
            Nr_hist[step_idx] = nr_avg
            if has_jumps
                psi_hist[step_idx] = copy(psi)
            end
        end
    end

    obs0 = calc_final_obs(psi, prob)
    P0 = obs0.norm2
    p_opt_0 = obs0.p_opt
    mean_w_0 = obs0.mean_w
    time_avg_Nr_nojump = mean(Nr_hist)
    nojump_wall = time() - t_start

    if !has_jumps || gamma_eff == 0.0
        return Dict{String,Any}(
            "method" => gamma_eff == 0.0 ? "unitary_exact" : "exact_nojump_pure_loss",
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

    # Conditional First-Jump Stratified MCWF
    surv_vec = zeros(Float64, n_cond)
    popt_vec = zeros(Float64, n_cond)
    w_vec = zeros(Float64, n_cond)
    njump_vec = zeros(Float64, n_cond)
    cnt_loss = 0
    cnt_rec = 0
    cnt_deph = 0

    buf = Vector{ComplexF64}(undef, prob.D)
    w_scratch = zeros(Float64, prob.n)

    for t_idx in 1:n_cond
        rng = Random.Xoshiro(seed + 10007 * t_idx)
        r1 = P0 + rand(rng) * (1.0 - P0)
        # S_hist is monotonically decreasing in j (or flat when nr=0). Find first j1 with S_hist[j1] <= r1
        j1 = n_steps
        for j in 1:n_steps
            if S_hist[j] <= r1
                j1 = j
                break
            end
        end
        copyto!(psi, psi_hist[j1])
        jtype, _ = apply_jump!(psi, buf, prob.masks, prob.n, gamma_tot, frac_to_g, gamma_deph, w_scratch, rng)
        nj = 1
        if jtype == :loss
            cnt_loss += 1
            surv_vec[t_idx] = 0.0
            popt_vec[t_idx] = 0.0
            w_vec[t_idx] = 0.0
            njump_vec[t_idx] = nj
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
                fill_luts!(ws, @view(delta_atom_rad[:, s]), atom_to_ch, prob.n)
                cur_s = s
            end
            step_substep_damped!(psi, prob, sched, s, r, damp_lut, ws)
            nrm2 = calc_norm2(psi)
            if nrm2 <= r_next
                jtype, _ = apply_jump!(psi, buf, prob.masks, prob.n, gamma_tot, frac_to_g, gamma_deph, w_scratch, rng)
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
        else
            obs = calc_final_obs(psi, prob)
            surv_vec[t_idx] = 1.0
            popt_vec[t_idx] = obs.p_opt
            w_vec[t_idx] = obs.mean_w
        end
    end

    # Free trajectory history buffers explicitly
    empty!(psi_hist)
    psi_hist = Vector{Vector{ComplexF64}}()
    GC.gc()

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

    return Dict{String,Any}(
        "method" => "stratified_conditional_first_jump_mcwf",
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

# ---------- Validation Self-Tests ----------

function build_toy_problem(; a_um::Float64=5.2)
    n = 5
    coords = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    emb_weights = [10, 20, 15, 20, 12]
    center_atoms = [0, 2, 4]
    adj_mask = zeros(UInt32, n)
    for i in 1:(n - 1), j in (i + 1):n
        d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
        if d2 <= 2.25
            adj_mask[i] |= (UInt32(1) << (j - 1))
            adj_mask[j] |= (UInt32(1) << (i - 1))
        end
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
    return ProblemData(n, 4, D, coords, emb_weights, w_tilde, center_atoms,
                       masks, rowptr, colval, lambda_max,
                       Vd, Wd, Wd_int, mid_V, mid_W, opt_emb_w, opt_indices)
end

function exact_lindblad_rk4(prob::ProblemData, sched::PulseSchedule, delta_atom_rad::Matrix{Float64},
                            tau_us::Float64, frac_to_g::Float64, gamma_deph::Float64; n_rk_per_slice::Int=50)
    D = prob.D
    n = prob.n
    gamma_tot = tau_us > 0.0 ? 1.0 / tau_us : 0.0

    Xdense = zeros(Float64, D, D)
    for k in 1:D
        for ptr in prob.rowptr[k]:(prob.rowptr[k + 1] - 1)
            Xdense[prob.colval[ptr], k] = 1.0
        end
    end

    # Recycling pairs: (k_to, k_from) for each atom i
    sig_pairs = Vector{Vector{Tuple{Int,Int}}}(undef, n)
    ni_diag = [zeros(Float64, D) for _ in 1:n]
    for i in 1:n
        bit = UInt32(1) << (i - 1)
        pairs = Tuple{Int,Int}[]
        for k in 1:D
            if (prob.masks[k] & bit) != UInt32(0)
                ni_diag[i][k] = 1.0
                k_to = searchsortedfirst(prob.masks, prob.masks[k] ⊻ bit)
                push!(pairs, (k_to, k))
            end
        end
        sig_pairs[i] = pairs
    end

    # Pure dephasing coefficient: -0.5 * gamma_deph * sum_i (n_i(a) - n_i(b))^2 = -0.5 * gamma_deph * hamming_dist(a, b)
    deph_mat = zeros(Float64, D, D)
    for a in 1:D, b in 1:D
        hd = count_ones(prob.masks[a] ⊻ prob.masks[b])
        deph_mat[a, b] = -0.5 * gamma_deph * Float64(hd)
    end
    loss_vec = [0.5 * gamma_tot * Float64(count_ones(m)) for m in prob.masks]

    rho = zeros(ComplexF64, D, D)
    rho[1, 1] = 1.0 + 0.0im

    K = sched.K
    slice_dt = sched.T_max / K
    h = slice_dt / n_rk_per_slice
    t_ramp = 0.1 * sched.T_max
    omega_max = 2π * 3.5
    d_start = 2π * (-4.0)
    d_end = 2π * 16.0

    H = zeros(ComplexF64, D, D)
    diagE = zeros(Float64, D)
    rec_rate = frac_to_g * gamma_tot

    function rhs_rho!(drho, r_mat, t, s)
        om = pulse_omega(t, sched.T_max, t_ramp, omega_max)
        db = pulse_delta(t, sched.T_max, t_ramp, d_start, d_end)
        for k in 1:D
            m = prob.masks[k]
            anc = 0.0
            for i in 1:n
                if ((m >> (i - 1)) & UInt32(1)) == UInt32(1)
                    anc += delta_atom_rad[i, s]
                end
            end
            diagE[k] = prob.Vd[k] - db * prob.Wd[k] - anc
        end
        fill!(H, zero(ComplexF64))
        for a in 1:D, b in 1:D
            H[a, b] = 0.5 * om * Xdense[a, b]
        end
        for k in 1:D
            H[k, k] += diagE[k]
        end
        # -i (H rho - rho H)
        mul!(drho, H, r_mat)
        drho .= (-im) .* (drho .- r_mat * H)
        # - loss anticommutator - dephasing
        for b in 1:D, a in 1:D
            drho[a, b] += (-loss_vec[a] - loss_vec[b] + deph_mat[a, b]) * r_mat[a, b]
        end
        # + recycling jump term
        if rec_rate > 0.0
            for i in 1:n
                for (a_to, a_from) in sig_pairs[i]
                    for (b_to, b_from) in sig_pairs[i]
                        drho[a_to, b_to] += rec_rate * r_mat[a_from, b_from]
                    end
                end
            end
        end
    end

    k1 = similar(rho); k2 = similar(rho); k3 = similar(rho); k4 = similar(rho); tmp = similar(rho)
    for s in 1:K
        t0 = (s - 1) * slice_dt
        for step in 0:(n_rk_per_slice - 1)
            t = t0 + step * h
            rhs_rho!(k1, rho, t, s)
            tmp .= rho .+ (0.5 * h) .* k1
            rhs_rho!(k2, tmp, t + 0.5 * h, s)
            tmp .= rho .+ (0.5 * h) .* k2
            rhs_rho!(k3, tmp, t + 0.5 * h, s)
            tmp .= rho .+ h .* k3
            rhs_rho!(k4, tmp, t + h, s)
            rho .+= (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        end
    end

    S = real(sum(rho[k, k] for k in 1:D))
    Pj = real(sum(rho[k, k] for k in prob.opt_indices))
    Ppost = Pj / S
    Wpost = real(sum(Float64(prob.Wd_int[k]) * rho[k, k] for k in 1:D)) / S
    return (survival=S, P_joint=Pj, P_post=Ppost, W_post=Wpost)
end

function run_validate_lindblad()
    println("=== Running --validate-lindblad on 5-atom weighted chain (D=13) ===")
    prob = build_toy_problem()
    T_max = 1.5
    slice_dt = 0.05
    sched = build_schedule(prob, T_max, 0.002; slice_dt=slice_dt)
    K = sched.K
    delta_atom_rad = zeros(Float64, prob.n, K)
    cset = Set(prob.center_atoms)
    for s in 1:K, i in 1:prob.n
        if !((i - 1) in cset)
            delta_atom_rad[i, s] = 2π * (1.2 * sin(2π * sched.t_mid[s] / T_max) - 0.6 * cos(π * i * sched.t_mid[s] / T_max)) * sched.win[s]
        end
    end
    atom_to_ch = collect(1:prob.n)

    # Test 1a: Pure loss (tau=10.0 us, f=0, gamma_deph=0)
    ref1a = exact_lindblad_rk4(prob, sched, delta_atom_rad, 10.0, 0.0, 0.0)
    mc1a = evaluate_open_system(prob, sched, delta_atom_rad, atom_to_ch, 10.0, 0.0, 0.0, 0, 1)
    dS1a = abs(mc1a["survival"] - ref1a.survival)
    dPj1a = abs(mc1a["P_emb_opt_joint"] - ref1a.P_joint)
    dPp1a = abs(mc1a["P_emb_opt_post"] - ref1a.P_post)
    dW1a = abs(mc1a["mean_emb_w_post"] - ref1a.W_post)
    @printf("[Test 1a Pure Loss] Lindblad=(S=%.6f, Pj=%.6f, Pp=%.6f, W=%.4f) | ExactNoJump=(%.6f, %.6f, %.6f, %.4f) | max_diff=%.2e\n",
            ref1a.survival, ref1a.P_joint, ref1a.P_post, ref1a.W_post,
            mc1a["survival"], mc1a["P_emb_opt_joint"], mc1a["P_emb_opt_post"], mc1a["mean_emb_w_post"],
            max(dS1a, dPj1a, dPp1a))
    @assert max(dS1a, dPj1a, dPp1a) < 5e-4 "Test 1a mismatch"
    @assert dW1a < 5e-2 "Test 1a W mismatch: $dW1a"

    # Test 1b: Full open system (tau=12.5 us, f=0.3, gamma_deph=0.12 /us)
    ref1b = exact_lindblad_rk4(prob, sched, delta_atom_rad, 12.5, 0.3, 0.12)
    mc1b = evaluate_open_system(prob, sched, delta_atom_rad, atom_to_ch, 12.5, 0.3, 0.12, 4000, 20261209)
    dS1b = abs(mc1b["survival"] - ref1b.survival)
    dPj1b = abs(mc1b["P_emb_opt_joint"] - ref1b.P_joint)
    dPp1b = abs(mc1b["P_emb_opt_post"] - ref1b.P_post)
    dW1b = abs(mc1b["mean_emb_w_post"] - ref1b.W_post)
    tolS = max(3.5 * mc1b["se_survival"], 0.006)
    tolPj = max(3.5 * mc1b["se_P_emb_opt_joint"], 0.006)
    tolPp = max(3.5 * mc1b["se_P_emb_opt_post"], 0.006)
    @printf("[Test 1b Full MCWF] Lindblad=(S=%.5f, Pj=%.5f, Pp=%.5f, W=%.4f) | StratMCWF=(%.5f+-%.5f, %.5f+-%.5f, %.5f+-%.5f, %.4f)\n",
            ref1b.survival, ref1b.P_joint, ref1b.P_post, ref1b.W_post,
            mc1b["survival"], mc1b["se_survival"],
            mc1b["P_emb_opt_joint"], mc1b["se_P_emb_opt_joint"],
            mc1b["P_emb_opt_post"], mc1b["se_P_emb_opt_post"],
            mc1b["mean_emb_w_post"])
    @printf("  Diffs: dS=%.5f (tol=%.5f), dPj=%.5f (tol=%.5f), dPp=%.5f (tol=%.5f), dW=%.4f\n",
            dS1b, tolS, dPj1b, tolPj, dPp1b, tolPp, dW1b)
    @assert dS1b <= tolS && dPj1b <= tolPj && dPp1b <= tolPp "Test 1b exceeded statistical tolerance"
    println("PASSED --validate-lindblad!")
end

function run_validate_unitary()
    println("=== Running --validate-unitary on K23 grouped_T2 ===")
    in_dir = joinpath(@__DIR__, "planA_v2_cyclic")
    prob = load_problem(in_dir; a_um=5.2)
    csv_path = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape\grouped_T2\best_atom_detuning_MHz.csv"
    sched, delta_atom_rad, atom_to_ch = load_atom_detuning_csv(csv_path, prob, 0.0125)
    res = evaluate_open_system(prob, sched, delta_atom_rad, atom_to_ch, 0.0, 0.0, 0.0, 0, 1)
    ref_P = 0.5025726711478151
    diff = abs(res["P_emb_opt_post"] - ref_P)
    @printf("K23 grouped_T2 unitary check: eval P_opt = %.8f, ref = %.8f, diff = %.2e (wall=%.2fs)\n",
            res["P_emb_opt_post"], ref_P, diff, res["total_wall_sec"])
    @assert diff < 2e-5 "Unitary reconstruction diff too large: $diff"
    println("PASSED --validate-unitary!")
end

function run_batch()
    in_dir = _mcwf_arg_val("--in-dir", joinpath(@__DIR__, "planA_v2_cyclic"))
    runs_root = _mcwf_arg_val("--runs-root", raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape")
    runs_csv = _mcwf_arg_val("--runs", "baseline_T2,baseline_T4,grouped_T2,grouped_T4,per_ancilla_T2,per_ancilla_T4")
    topo_tag = _mcwf_arg_val("--topology-tag", "k23")
    regime_tag = _mcwf_arg_val("--regime-tag", "pure_loss")
    tau_us = parse(Float64, _mcwf_arg_val("--tau-us", "150.0"))
    frac_to_g = parse(Float64, _mcwf_arg_val("--frac-to-g", "0.0"))
    gamma_deph = parse(Float64, _mcwf_arg_val("--gamma-deph", "0.0"))
    dt_target = parse(Float64, _mcwf_arg_val("--dt", "0.0125"))
    n_cond_t2 = parse(Int, _mcwf_arg_val("--n-cond-t2", "32"))
    n_cond_t4 = parse(Int, _mcwf_arg_val("--n-cond-t4", "36"))
    base_seed = parse(Int, _mcwf_arg_val("--seed", "20261209"))
    out_dir = _mcwf_arg_val("--out-dir", raw"D:\Desktop\DATA\gadget-runs\open_system_mcwf\legacy")
    a_um = parse(Float64, _mcwf_arg_val("--a-um", "5.2"))
    resume = _mcwf_has_flag("--resume")

    mkpath(out_dir)
    prob = load_problem(in_dir; a_um=a_um)
    @printf("Loaded %s (topology=%s): n=%d, m=%d, D=%d, opt_emb_w=%d, threads=%d\n",
            in_dir, topo_tag, prob.n, prob.m_emb, prob.D, prob.opt_emb_w, Threads.nthreads())

    run_names = [strip(r) for r in split(runs_csv, ',') if !isempty(strip(r))]
    for (ridx, rname) in enumerate(run_names)
        out_json = joinpath(out_dir, "$(topo_tag)_$(rname)_$(regime_tag).json")
        if resume && isfile(out_json)
            println("[SKIP resume] $out_json already exists.")
            continue
        end
        run_dir = joinpath(runs_root, rname)
        csv_path = joinpath(run_dir, "best_atom_detuning_MHz.csv")
        @assert isfile(csv_path) "Missing pulse file: $csv_path"

        ref = read_run_summary_ref(run_dir)
        sched, delta_atom_rad, atom_to_ch = load_atom_detuning_csv(csv_path, prob, dt_target)
        n_cond = sched.T_max <= 2.5 ? n_cond_t2 : n_cond_t4
        seed = base_seed + 100000 * ridx
        @printf("\n[%d/%d] Evaluating %s / %s (%s): T=%.1fus, dt=%.4fus, tau=%.1fus, f=%.2f, gdeph=%.4f, n_cond=%d\n",
                ridx, length(run_names), topo_tag, rname, regime_tag,
                sched.T_max, sched.dt, tau_us, frac_to_g, gamma_deph, n_cond)
        flush(stdout)

        res = evaluate_open_system(prob, sched, delta_atom_rad, atom_to_ch,
                                   tau_us, frac_to_g, gamma_deph, n_cond, seed)
        res["topology"] = topo_tag
        res["run_name"] = rname
        res["regime"] = regime_tag
        res["in_dir"] = in_dir
        res["run_dir"] = run_dir
        res["unitary_mode"] = ref.mode
        res["n_channels"] = ref.n_channels
        res["unitary_P_emb_opt_ref"] = isfinite(ref.P_opt_ref) ? ref.P_opt_ref : nothing
        res["unitary_mean_emb_w_ref"] = isfinite(ref.mean_w_ref) ? ref.mean_w_ref : nothing
        res["n_emb"] = prob.n
        res["D"] = prob.D
        res["opt_emb_w"] = prob.opt_emb_w

        open(out_json, "w") do io
            println(io, to_json(res))
        end
        @printf("  -> S=%.4f+-%.4f | P_joint=%.4f+-%.4f | P_post=%.4f+-%.4f | P0=%.4f | <Nr>=%.2f | wall=%.1fs\n",
                res["survival"], res["se_survival"],
                res["P_emb_opt_joint"], res["se_P_emb_opt_joint"],
                res["P_emb_opt_post"], res["se_P_emb_opt_post"],
                res["P0_nojump"], res["time_avg_Nr_nojump"], res["total_wall_sec"])
        flush(stdout)
    end
end

function mcwf_main()
    if _mcwf_has_flag("--validate-lindblad")
        run_validate_lindblad()
    elseif _mcwf_has_flag("--validate-unitary")
        run_validate_unitary()
    elseif _mcwf_has_flag("--batch-run")
        run_batch()
    else
        println("Specify --validate-lindblad, --validate-unitary, or --batch-run")
    end
end

if !("--skip-main" in ARGS) || _mcwf_has_flag("--validate-lindblad") || _mcwf_has_flag("--validate-unitary") || _mcwf_has_flag("--batch-run")
    mcwf_main()
end
