# =============================================================================
# scripts/revision_80S/common_80S.jl
#
# Shared 87Rb 80S1/2 safe-ground-state regime configuration & helpers:
#   - ARC exact constants:
#       C6 / 2pi = 4161.714 GHz*um^6 (4,161,714.2 MHz*um^6)
#       tau_300K = 203.71 us, frac_to_g = 0.25, gamma_deph = 0.04 us^-1
#   - Safe ground-state lattice & detuning:
#       a = 6.50 um, Delta_start = -4.0 MHz, Delta_end = +20.0 MHz
#       Omega_max = 3.5 MHz, t_ramp = 0.25 us
#   - Verified K23 & C5 unique physical ground states (gaps 0.70 / 0.59 MHz)
# =============================================================================

using LinearAlgebra
using Printf
using Random
using Statistics
using LBFGSB

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GR_DIR = joinpath(REPO_ROOT, "gadget-reduction")
const DATA_80S_ROOT = raw"D:\Desktop\DATA\gadget-runs\runs_80S_safe"
const RESULTS_80S_DIR = joinpath(REPO_ROOT, "results", "revision_80S")
mkpath(DATA_80S_ROOT)
mkpath(RESULTS_80S_DIR)

include(joinpath(GR_DIR, "hip_gpu", "planA_v2_grape_hip.jl"))

const C6_80S_MHz = 4161714.2
const A_80S_UM = 6.50
const DELTA_START_80S_MHz = -4.0
const DELTA_END_80S_MHz = 20.0
const OMEGA_MAX_80S_MHz = 3.5
const TAU_80S_US = 203.71
const FRAC_TO_G_80S = 0.25
const GAMMA_DEPH_80S = 0.04

function load_problem_80S(in_dir::AbstractString)
    base = load_problem(in_dir; a_um=5.2)
    scale = (C6_80S_MHz / 862690.0) * (5.2 / A_80S_UM)^6
    Vd80 = base.Vd .* scale
    mid_V80 = 0.5 * (minimum(Vd80) + maximum(Vd80))
    return ProblemData(
        base.n, base.m_emb, base.D, base.coords, base.emb_weights, base.w_tilde,
        base.center_atoms, base.masks, base.rowptr, base.colval, base.lambda_max,
        Vd80, base.Wd, base.Wd_int, mid_V80, base.mid_W, base.opt_emb_w, base.opt_indices
    )
end

function build_schedule_80S(prob::ProblemData, T_max::Float64, dt_target::Float64; slice_dt::Float64=0.05)
    t_ramp = 0.25
    omega_max = 2π * OMEGA_MAX_80S_MHz
    delta_start = 2π * DELTA_START_80S_MHz
    delta_end = 2π * DELTA_END_80S_MHz
    K = Int(round(T_max / slice_dt))
    @assert abs(K * slice_dt - T_max) < 1e-9
    q = max(1, Int(round(slice_dt / dt_target)))
    dt = slice_dt / q
    t_mid = [(s - 0.5) * slice_dt for s in 1:K]
    win = [sin(π * t / T_max)^2 for t in t_mid]
    omega_slice = [pulse_omega(t, T_max, t_ramp, omega_max) for t in t_mid]
    delta_base_slice = [pulse_delta(t, T_max, t_ramp, delta_start, delta_end) for t in t_mid]
    omega_sub = Matrix{Float64}(undef, q, K)
    delta_base_sub = Matrix{Float64}(undef, q, K)
    e_shift_sub = Matrix{Float64}(undef, q, K)
    for s in 1:K
        t0 = (s - 1) * slice_dt
        for r in 1:q
            t = t0 + (r - 0.5) * dt
            omega_sub[r, s] = pulse_omega(t, T_max, t_ramp, omega_max)
            db = pulse_delta(t, T_max, t_ramp, delta_start, delta_end)
            delta_base_sub[r, s] = db
            e_shift_sub[r, s] = prob.mid_V - db * prob.mid_W
        end
    end
    return PulseSchedule(T_max, K, q, dt, t_mid, win,
                         omega_sub, delta_base_sub, e_shift_sub,
                         omega_slice, delta_base_slice)
end

function build_channel_map_80S(n::Int, center_atoms::Vector{Int}, emb_weights::Vector{Int}, mode::String;
                               coords::Union{Nothing,Vector{Tuple{Float64,Float64}}}=nothing,
                               role_json::String="", rand_seed::Int=0, rand_M::Int=0)
    if mode == "baseline"
        return zeros(Int, n), String[]
    elseif mode == "global_delta"
        return ones(Int, n), ["global_delta"]
    elseif mode == "all_atoms"
        return collect(1:n), [@sprintf("atom_%02d", i - 1) for i in 1:n]
    elseif mode == "random_group"
        @assert rand_M >= 1
        cset = Set(center_atoms)
        anc = [i for i in 1:n if !((i - 1) in cset)]
        rng = MersenneTwister(rand_seed)
        perm = anc[randperm(rng, length(anc))]
        atom_to_ch = zeros(Int, n)
        for (idx, a) in enumerate(perm)
            atom_to_ch[a] = mod1(idx, rand_M)
        end
        return atom_to_ch, [@sprintf("rand_g%02d", g) for g in 1:rand_M]
    else
        return build_channel_map_gpu(n, center_atoms, emb_weights, mode; coords=coords, role_json=role_json)
    end
end

function save_waveform_csv_80S(csv_path::String, prob::ProblemData, sched::PulseSchedule, delta_atom_rad::Matrix{Float64})
    mkpath(dirname(csv_path))
    K = sched.K
    open(csv_path, "w") do io
        println(io, "slice_idx,t_mid_us," * join(["atom_$(a - 1)_MHz" for a in 1:prob.n], ","))
        for s in 1:K
            db_MHz = sched.delta_base_slice[s] / (2π)
            vals = [@sprintf("%.8f", prob.w_tilde[a] * db_MHz + delta_atom_rad[a, s] / (2π)) for a in 1:prob.n]
            @printf(io, "%d,%.6f,%s\n", s, sched.t_mid[s], join(vals, ","))
        end
    end
end

function load_waveform_csv_80S(csv_path::String, prob::ProblemData, dt_eval::Float64)
    lns = [strip(l) for l in readlines(csv_path) if !isempty(strip(l))]
    K = length(lns) - 1
    t_mids = Vector{Float64}(undef, K)
    tot_MHz = Matrix{Float64}(undef, prob.n, K)
    for s in 1:K
        parts = split(lns[s + 1], ',')
        t_mids[s] = parse(Float64, parts[2])
        for a in 1:prob.n
            tot_MHz[a, s] = parse(Float64, parts[2 + a])
        end
    end
    slice_dt = K >= 2 ? round(t_mids[2] - t_mids[1]; digits=6) : 0.05
    T_max = round(K * slice_dt; digits=4)
    sched = build_schedule_80S(prob, T_max, dt_eval; slice_dt=slice_dt)
    delta_atom_rad = Matrix{Float64}(undef, prob.n, K)
    for s in 1:K
        db_MHz = sched.delta_base_slice[s] / (2π)
        for a in 1:prob.n
            delta_atom_rad[a, s] = 2π * (tot_MHz[a, s] - prob.w_tilde[a] * db_MHz)
        end
    end
    return sched, delta_atom_rad, T_max, slice_dt
end

function optimize_and_save_80S(prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                               mode::String, T_max::Float64, out_dir::String;
                               role_json::String="", max_iters::Int=40, max_fun::Int=65,
                               rand_seed::Int=0, rand_M::Int=0, resume::Bool=true)
    csv_path = joinpath(out_dir, "best_atom_detuning_MHz.csv")
    sum_path = joinpath(out_dir, "run_summary.json")
    if resume && isfile(csv_path) && isfile(sum_path)
        println("  [SKIP opt] $out_dir already exists")
        return csv_path, sum_path
    end
    mkpath(out_dir)
    atom_to_ch, ch_names = build_channel_map_80S(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                 coords=prob.coords, role_json=role_json,
                                                 rand_seed=rand_seed, rand_M=rand_M)
    M = length(ch_names)
    sched = build_schedule_80S(prob, T_max, 0.025)
    K = sched.K
    delta_atom_rad = zeros(Float64, prob.n, K)
    opt_wall = 0.0
    fg_count = 0
    stop_reason = "baseline_no_opt"
    max_abs_delta_MHz = 0.0

    if M > 0
        lambda_smooth = 0.01 / M
        nvars = M * K
        all_psis_gpu = [hip_alloc(ComplexF64, prob.D) for _ in 1:(K * sched.q + 1)]
        d_phi = hip_alloc(ComplexF64, prob.D)
        d_chi = hip_alloc(ComplexF64, prob.D)
        d_gk = hip_alloc(Float64, prob.D)

        max_u_MHz = 12.0
        x0 = zeros(Float64, nvars)
        lower = fill(-2π * max_u_MHz, nvars)
        upper = fill(+2π * max_u_MHz, nvars)
        bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))
        optimizer = L_BFGS_B(nvars, 10)
        best_cost = Inf
        best_u = zeros(Float64, M, K)
        t_start = time()
        cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()

        function fg(x::Vector{Float64})
            if haskey(cache, x)
                v, g = cache[x]; return v, copy(g)
            end
            u_mat = reshape(copy(x), M, K)
            res = evaluate_fg_gpu(gprob, sched, u_mat, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)
            g_vec = vec(res.grad_u)
            fg_count += 1
            if res.total_cost < best_cost
                best_cost = res.total_cost; best_u .= u_mat
            end
            cache[copy(x)] = (res.total_cost, copy(g_vec))
            return res.total_cost, g_vec
        end

        optimizer(fg, x0, bounds; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=max_iters, maxfun=max_fun)
        opt_wall = time() - t_start
        stop_reason = String(strip(String(copy(optimizer.task))))
        for v in all_psis_gpu; hip_free!(v); end
        hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk)
        GC.gc(false)

        best_delta = Matrix{Float64}(undef, M, K)
        @inbounds for s in 1:K, m in 1:M
            best_delta[m, s] = sched.win[s] * best_u[m, s]
        end
        max_abs_delta_MHz = maximum(abs.(best_delta)) / (2π)
        for s in 1:K, a in 1:prob.n
            ch = atom_to_ch[a]
            delta_atom_rad[a, s] = ch > 0 ? best_delta[ch, s] : 0.0
        end
    end

    save_waveform_csv_80S(csv_path, prob, sched, delta_atom_rad)
    sched_fine = build_schedule_80S(prob, T_max, 0.0125; slice_dt=0.05)
    fine_res = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_atom_rad, collect(1:prob.n), 0.0, 0.0, 0.0, 0, 1)
    summary = Dict{String,Any}(
        "regime" => "87Rb_80S1_2_a6.50um_d20MHz",
        "device" => hip_device_name(),
        "mode" => mode,
        "n_channels" => M == 0 ? 2 : M,
        "n_opt_channels" => M,
        "channel_names" => ch_names,
        "T_max_us" => T_max,
        "max_iters" => max_iters,
        "fg_evals" => fg_count,
        "opt_wall_sec" => round(opt_wall; digits=2),
        "stop_reason" => stop_reason,
        "max_abs_delta_MHz" => round(max_abs_delta_MHz; digits=6),
        "fine_grid_P_emb_opt" => fine_res["P_emb_opt_joint"],
        "fine_grid_mean_emb_w" => fine_res["mean_emb_w_post"],
    )
    open(sum_path, "w") do io; write(io, to_json(summary)); end
    @printf("  [OPT DONE] %-22s | M=%2d | fine_P_opt=%.4f | <W>=%.3f | max|d|=%.3f MHz | wall=%.1fs\n",
            basename(out_dir), M, fine_res["P_emb_opt_joint"], fine_res["mean_emb_w_post"], max_abs_delta_MHz, opt_wall)
    flush(stdout)
    return csv_path, sum_path
end
