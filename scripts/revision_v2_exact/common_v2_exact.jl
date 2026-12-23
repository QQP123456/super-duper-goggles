# =============================================================================
# scripts/revision_v2_exact/common_v2_exact.jl
#
# DEFINITIVE BLOCKADE-SELF-CONSISTENT PHYSICAL REGIME (v2_exact):
#   - 87Rb 80S_{1/2} (ARC exact):
#       C6 / 2pi = 4161.714 GHz*um^6 (4,161,714.2 MHz*um^6)
#       tau_300K = 203.71 us, frac_to_g = 0.25, gamma_deph = 0.04 us^-1
#   - Lattice & Global Pulse:
#       a = 5.60 um (V_NN = 134.9 MHz, V_diag = 16.87 MHz > Delta_end = 16.0 MHz,
#                    V_2a = 2.11 MHz)
#       Delta_base / 2pi: -10.0 -> +16.0 MHz, Omega_max / 2pi = 3.5 MHz, t_ramp = 0.25 us
#   - Exact Zero-Free-Parameter Time-Independent Ising Spin-Centering (c_tail = 1/2):
#       Uses exact identity V_ij n_i n_j - (1/2) V_ij (n_i + n_j) = (1/4) V_ij (Z_i Z_j - 1)
#       for all non-edge pairs (r_ij > 1.55a), applied directly as a static local offset:
#         Delta_i^{static-tail} = +(1/2) * sum_{j: r_ij > 1.55a} V_ij  (constant at all t)
#       100% pure-geometry, zero tunable constants, zero answer/weight leakage.
#   - Full [0, 1] UnitDiskMapping Weight Range:
#       K23: w_max=10, opt_w=131 (gap 0.784 MHz in ALL 24.18M NN-only zero-diag-trunc space!)
#       C5:  w_max=20, opt_w=179 (gap 0.756 MHz in ALL  9.07M NN-only zero-diag-trunc space!)
#       topo3_large_turn: w_max=19, opt_w=219 (gap 0.156 MHz!)
# =============================================================================

using LinearAlgebra
using Printf
using Random
using SHA
using Statistics
using LBFGSB

const REGIME_V2_EXACT = "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50"
const PIPELINE_VERSION_V2 = "v2_exact_r2"

file_sha256(path::String) = bytes2hex(sha256(read(path)))

function write_json_atomic(path::String, obj)
    mkpath(dirname(path))
    tmp = path * ".tmp." * string(getpid())
    open(tmp, "w") do io
        write(io, to_json(obj))
    end
    mv(tmp, path; force=true)
    return path
end

function read_json_string_field(path::String, key::String)
    isfile(path) || return nothing
    txt = read(path, String)
    m = match(Regex("\"" * key * "\"\\s*:\\s*\"([^\"]*)\""), txt)
    return m === nothing ? nothing : String(m.captures[1])
end

function read_json_int_field(path::String, key::String)
    isfile(path) || return nothing
    txt = read(path, String)
    m = match(Regex("\"" * key * "\"\\s*:\\s*(-?\\d+)"), txt)
    return m === nothing ? nothing : parse(Int, m.captures[1])
end

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GR_DIR = joinpath(REPO_ROOT, "gadget-reduction")
const DATA_V2_ROOT = get(ENV, "V2_DATA_ROOT", raw"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact")
const RESULTS_V2_DIR = get(ENV, "V2_RESULTS_DIR", joinpath(REPO_ROOT, "results", "revision_v2_exact"))
const TOPO_V2_ROOT = get(ENV, "V2_TOPO_ROOT", "")
mkpath(DATA_V2_ROOT)
mkpath(RESULTS_V2_DIR)

if get(ENV, "V2_BACKEND", "hip") == "cuda"
    include(joinpath(GR_DIR, "cuda_gpu", "planA_v2_grape_cuda.jl"))
    const HipBuf{T} = CuVector{T}
    hip_alloc(::Type{T}, n::Integer) where {T} = CuVector{T}(undef, Int(n))
    hip_free!(x) = CUDA.unsafe_free!(x)
    hip_upload!(dst, src) = copyto!(dst, src)
    hip_to_host(d) = Array(d)
    hip_clone(d) = copy(d)
    hip_copy_d2d!(dst, src) = copyto!(dst, src)
    hip_set_unit_state!(d) = (fill!(d, zero(ComplexF64)); copyto!(d, 1, ComplexF64[1.0 + 0.0im], 1, 1); nothing)
    hip_sync() = CUDA.synchronize()
    hip_device_name() = CUDA.name(CUDA.device())
else
    include(joinpath(GR_DIR, "hip_gpu", "planA_v2_grape_hip.jl"))
end

const C6_80S_MHz = 4161714.2
const A_EXACT_UM = 5.60
const DELTA_START_MHz = -10.0
const DELTA_END_MHz = 16.0
const OMEGA_MAX_MHz = 3.5
const C_TAIL_EXACT = 0.50
const TAU_80S_US = 203.71
const FRAC_TO_G_80S = 0.25
const GAMMA_DEPH_80S = 0.04

function problem_fingerprint(prob::ProblemData, regime::String=REGIME_V2_EXACT)
    io = IOBuffer()
    println(io, "regime=", regime)
    println(io, "n=", prob.n, ";D=", prob.D, ";opt_w=", prob.opt_emb_w)
    println(io, "weights=", join(prob.emb_weights, ","))
    println(io, "centers=", join(prob.center_atoms, ","))
    for (x, y) in prob.coords
        @printf(io, "%.6f,%.6f;", x, y)
    end
    return bytes2hex(sha256(take!(io)))
end

function compress_full_range_weights(base::ProblemData, w_in::Vector{Int}, orig_denom::Int)
    n = base.n
    new_denom = maximum(w_in)
    c_map = Dict(base.center_atoms[k] + 1 => w_in[k] for k in eachindex(w_in))
    new_w = Vector{Int}(undef, n)
    for i in 1:n
        if haskey(c_map, i)
            g_i = div(base.emb_weights[i] - c_map[i], orig_denom)
            @assert g_i * orig_denom + c_map[i] == base.emb_weights[i]
            new_w[i] = g_i * new_denom + c_map[i]
        else
            g_i = div(base.emb_weights[i], orig_denom)
            @assert g_i * orig_denom == base.emb_weights[i]
            new_w[i] = g_i * new_denom
        end
    end
    return new_w
end

function build_exact_v2_problem(base::ProblemData, new_w::Vector{Int};
                                a_um::Float64=A_EXACT_UM,
                                d_end_MHz::Float64=DELTA_END_MHz,
                                c_tail::Float64=C_TAIL_EXACT)
    n = base.n
    D = base.D
    scale = (C6_80S_MHz / 862690.0) * (5.2 / a_um)^6
    Vd80 = base.Vd .* scale

    # Pure-geometry TIME-INDEPENDENT Ising spin-centering static tail offset (r > 1.55a):
    #   V_ij n_i n_j - (1/2) V_ij (n_i + n_j) = (1/4) V_ij (Z_i Z_j - 1) at ALL times t!
    # Absorbed directly into Vd_centered; Wd remains pure normalized MWIS weight w_tilde.
    ts_rad = zeros(Float64, n)
    for i in 1:(n-1), j in (i+1):n
        r = hypot(base.coords[i][1] - base.coords[j][1], base.coords[i][2] - base.coords[j][2])
        if r > 1.55
            v = 2π * C6_80S_MHz / ((a_um * r)^6)
            ts_rad[i] += v
            ts_rad[j] += v
        end
    end

    w_tilde = new_w ./ Float64(maximum(new_w))

    Vd_centered = Vector{Float64}(undef, D)
    Wd = Vector{Float64}(undef, D)
    Wd_int = Vector{Int}(undef, D)
    masks = base.masks
    Threads.@threads for k in 1:D
        m = masks[k]
        td = 0.0; wt = 0.0; wi = 0
        tmp = m
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            @inbounds begin
                td += ts_rad[i]
                wt += w_tilde[i]
                wi += new_w[i]
            end
            tmp &= tmp - UInt32(1)
        end
        @inbounds begin
            Vd_centered[k] = Vd80[k] - c_tail * td
            Wd[k] = wt
            Wd_int[k] = wi
        end
    end
    opt_emb_w = maximum(Wd_int)
    opt_indices = findall(==(opt_emb_w), Wd_int)
    mid_V = 0.5 * (minimum(Vd_centered) + maximum(Vd_centered))
    mid_W = 0.5 * (minimum(Wd) + maximum(Wd))

    return ProblemData(
        n, base.m_emb, D, base.coords, new_w, w_tilde,
        base.center_atoms, masks, base.rowptr, base.colval, base.lambda_max,
        Vd_centered, Wd, Wd_int, mid_V, mid_W, opt_emb_w, opt_indices
    )
end

function load_problem_v2(topo::String)
    if topo == "k23"
        dir = isempty(TOPO_V2_ROOT) ? raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic" : joinpath(TOPO_V2_ROOT, "planA_v2_cyclic")
        base = load_problem(dir; a_um=5.2)
        new_w = compress_full_range_weights(base, [5, 3, 4, 3, 4], 10)
        return build_exact_v2_problem(base, new_w), dir
    elseif topo == "c5"
        dir = isempty(TOPO_V2_ROOT) ? raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5" : joinpath(TOPO_V2_ROOT, "planA_v3_c5")
        base = load_problem(dir; a_um=5.2)
        new_w = compress_full_range_weights(base, [7, 6, 4, 1, 3], 14)
        return build_exact_v2_problem(base, new_w), dir
    elseif topo == "topo3"
        dir = isempty(TOPO_V2_ROOT) ? raw"D:\Desktop\DATA\gadget-runs\runs_80S_safe\topo3_large_turn" : joinpath(TOPO_V2_ROOT, "topo3_large_turn")
        base = load_problem(dir; a_um=5.2)
        return build_exact_v2_problem(base, base.emb_weights), dir
    else
        error("Unknown topo $topo")
    end
end

function build_schedule_v2(prob::ProblemData, T_max::Float64, dt_target::Float64;
                           slice_dt::Float64=0.05, omega_max_MHz::Float64=OMEGA_MAX_MHz,
                           delta_start_MHz::Float64=DELTA_START_MHz,
                           delta_end_MHz::Float64=DELTA_END_MHz)
    t_ramp = 0.25
    omega_max = 2π * omega_max_MHz
    delta_start = 2π * delta_start_MHz
    delta_end = 2π * delta_end_MHz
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

function build_channel_map_v2(n::Int, center_atoms::Vector{Int}, emb_weights::Vector{Int}, mode::String;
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

function save_waveform_csv_v2(csv_path::String, prob::ProblemData, sched::PulseSchedule, delta_atom_rad::Matrix{Float64})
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

function load_waveform_csv_v2(csv_path::String, prob::ProblemData, dt_eval::Float64)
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
    sched = build_schedule_v2(prob, T_max, dt_eval; slice_dt=slice_dt)
    delta_atom_rad = Matrix{Float64}(undef, prob.n, K)
    for s in 1:K
        db_MHz = sched.delta_base_slice[s] / (2π)
        for a in 1:prob.n
            delta_atom_rad[a, s] = 2π * (tot_MHz[a, s] - prob.w_tilde[a] * db_MHz)
        end
    end
    return sched, delta_atom_rad, T_max, slice_dt
end

# Paired-trajectory-saving Full 3-Channel MCWF evaluator on GPU
function evaluate_open_system_gpu_paired(gprob::GPUProblem, prob_cpu::ProblemData, gws::GPUWorkspace,
                                         sched::PulseSchedule, delta_atom_rad::Matrix{Float64},
                                         atom_to_ch::Vector{Int}, tau_us::Float64,
                                         frac_to_g::Float64, gamma_deph::Float64,
                                         n_cond::Int, seed::Int;
                                         save_shots::Int=0, shots_out_path::String="",
                                         pulse_csv_sha256::String="", problem_sha256::String="",
                                         topology::String="", run_name::String="",
                                         mode::String="", regime::String=REGIME_V2_EXACT)
    hip_sync()
    t_start = time()
    gamma_tot = tau_us > 0.0 ? 1.0 / tau_us : 0.0
    gamma_eff = gamma_tot + gamma_deph
    has_jumps = (frac_to_g > 0.0 && gamma_tot > 0.0) || (gamma_deph > 0.0)
    hip_upload!(gws.d_damp_lut, make_damp_lut_cpu(gamma_eff, sched.dt))

    K = sched.K; q = sched.q; n_steps = K * q
    S_hist = Vector{Float64}(undef, n_steps)
    Nr_hist = Vector{Float64}(undef, n_steps)
    psi_hist_gpu = has_jumps ? Vector{HipBuf{ComplexF64}}(undef, n_steps) : HipBuf{ComplexF64}[]

    d_psi = hip_alloc(ComplexF64, gprob.D)
    try
        hip_set_unit_state!(d_psi)
        step_idx = 0
        for s in 1:K
            upload_luts!(gws, @view(delta_atom_rad[:, s]), atom_to_ch, gprob.n)
            for r in 1:q
                step_idx += 1
                step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
                nrm2, nr_avg = calc_norm2_and_nr_gpu(d_psi, gprob, gws)
                S_hist[step_idx] = nrm2
                Nr_hist[step_idx] = nr_avg
                if has_jumps; psi_hist_gpu[step_idx] = hip_clone(d_psi); end
            end
        end
        obs0 = calc_final_obs_gpu(d_psi, gprob, gws)
        P0 = obs0.norm2; p_opt_0 = obs0.p_opt; mean_w_0 = obs0.mean_w
        time_avg_Nr_nojump = mean(Nr_hist)
        hip_sync()
        nojump_wall = time() - t_start

        shots_rng = Random.Xoshiro(seed + 777777)
        sampled_bitstrings = String[]
        n_lost_shots = 0

        if !has_jumps || gamma_eff == 0.0
            res_u = Dict{String,Any}(
                "device" => hip_device_name(), "method" => "unitary_exact_gpu",
                "tau_us" => tau_us, "frac_to_g" => frac_to_g, "gamma_deph_per_us" => gamma_deph,
                "dt_us" => sched.dt, "T_max_us" => sched.T_max, "n_cond_traj" => 0,
                "P0_nojump" => P0, "survival" => P0, "se_survival" => 0.0,
                "P_emb_opt_joint" => P0 * p_opt_0, "se_P_emb_opt_joint" => 0.0,
                "P_emb_opt_post" => p_opt_0, "se_P_emb_opt_post" => 0.0,
                "mean_emb_w_post" => mean_w_0, "time_avg_Nr_nojump" => time_avg_Nr_nojump,
                "total_wall_sec" => round(time() - t_start; digits=3),
            )
            if !isempty(pulse_csv_sha256); res_u["pulse_csv_sha256"] = pulse_csv_sha256; end
            if !isempty(problem_sha256);   res_u["problem_sha256"] = problem_sha256; end
            return res_u
        end

        shot_alloc_cond = zeros(Int, n_cond)
        n0_shots = 0
        if save_shots > 0 && !isempty(shots_out_path)
            for _ in 1:save_shots
                if rand(shots_rng) < P0; n0_shots += 1
                else; shot_alloc_cond[rand(shots_rng, 1:n_cond)] += 1; end
            end
            if n0_shots > 0
                h_psi0 = hip_to_host(d_psi)
                for idx in sample_indices_from_probs(abs2.(h_psi0), n0_shots, shots_rng)
                    push!(sampled_bitstrings, mask_to_bitstring(prob_cpu.masks[idx], prob_cpu.n))
                end
            end
        end

        surv_vec = zeros(Float64, n_cond)
        popt_vec = zeros(Float64, n_cond)
        w_vec = zeros(Float64, n_cond)
        njump_vec = zeros(Float64, n_cond)
        cnt_loss = 0; cnt_rec = 0; cnt_deph = 0
        w_scratch = zeros(Float64, gprob.n)

        for t_idx in 1:n_cond
            rng = Random.Xoshiro(seed + 10007 * t_idx)
            r1 = P0 + rand(rng) * (1.0 - P0)
            j1 = n_steps
            for j in 1:n_steps
                if S_hist[j] <= r1; j1 = j; break; end
            end
            hip_copy_d2d!(d_psi, psi_hist_gpu[j1])
            jtype, _ = apply_jump_gpu!(d_psi, gprob, gws, gamma_tot, frac_to_g, gamma_deph, w_scratch, rng)
            nj = 1
            if jtype == :loss
                cnt_loss += 1; surv_vec[t_idx] = 0.0; popt_vec[t_idx] = 0.0; w_vec[t_idx] = 0.0; njump_vec[t_idx] = nj
                n_lost_shots += shot_alloc_cond[t_idx]
                continue
            elseif jtype == :recycle; cnt_rec += 1
            elseif jtype == :dephasing; cnt_deph += 1; end

            r_next = rand(rng); lost = false; cur_s = -1
            for j in (j1 + 1):n_steps
                s = fld(j - 1, q) + 1; r = mod(j - 1, q) + 1
                if s != cur_s
                    upload_luts!(gws, @view(delta_atom_rad[:, s]), atom_to_ch, gprob.n)
                    cur_s = s
                end
                step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
                nrm2 = calc_norm2_gpu(d_psi, gprob, gws)
                if nrm2 <= r_next
                    jtype, _ = apply_jump_gpu!(d_psi, gprob, gws, gamma_tot, frac_to_g, gamma_deph, w_scratch, rng)
                    nj += 1
                    if jtype == :loss; cnt_loss += 1; lost = true; break
                    elseif jtype == :recycle; cnt_rec += 1
                    elseif jtype == :dephasing; cnt_deph += 1; end
                    r_next = rand(rng)
                end
            end
            njump_vec[t_idx] = Float64(nj)
            if lost
                surv_vec[t_idx] = 0.0; popt_vec[t_idx] = 0.0; w_vec[t_idx] = 0.0
                n_lost_shots += shot_alloc_cond[t_idx]
            else
                obs = calc_final_obs_gpu(d_psi, gprob, gws)
                surv_vec[t_idx] = 1.0; popt_vec[t_idx] = obs.p_opt; w_vec[t_idx] = obs.mean_w
                if shot_alloc_cond[t_idx] > 0
                    h_psif = hip_to_host(d_psi)
                    for idx in sample_indices_from_probs(abs2.(h_psif), shot_alloc_cond[t_idx], shots_rng)
                        push!(sampled_bitstrings, mask_to_bitstring(prob_cpu.masks[idx], prob_cpu.n))
                    end
                end
            end
        end

        if save_shots > 0 && !isempty(shots_out_path)
            shots_obj = Dict{String,Any}(
                "n_shots_total" => save_shots, "n_shots_survived" => length(sampled_bitstrings),
                "n_shots_lost" => n_lost_shots, "bitstrings_survived" => sampled_bitstrings,
                "seed" => seed, "n_cond_traj" => n_cond, "T_max_us" => sched.T_max,
                "regime" => regime, "pipeline_version" => PIPELINE_VERSION_V2,
            )
            if !isempty(pulse_csv_sha256); shots_obj["pulse_csv_sha256"] = pulse_csv_sha256; end
            if !isempty(problem_sha256);   shots_obj["problem_sha256"] = problem_sha256; end
            if !isempty(topology);         shots_obj["topology"] = topology; end
            if !isempty(run_name);         shots_obj["run_name"] = run_name; end
            if !isempty(mode);             shots_obj["mode"] = mode; end
            write_json_atomic(shots_out_path, shots_obj)
        end

        # Stratified per-trajectory estimators (mean == stratified estimate, std/sqrt(n) == SE)
        traj_surv = [P0 + (1.0 - P0) * s for s in surv_vec]
        traj_pj   = [P0 * p_opt_0 + (1.0 - P0) * p for p in popt_vec]

        S = mean(traj_surv)
        se_S = n_cond > 1 ? std(traj_surv) / sqrt(n_cond) : 0.0
        P_joint = mean(traj_pj)
        se_Pj = n_cond > 1 ? std(traj_pj) / sqrt(n_cond) : 0.0
        P_post = S > 0.0 ? P_joint / S : 0.0
        # Delta-method SE for P_post
        ratio_vec = [(traj_pj[i] - P_post * traj_surv[i]) / max(S, 1e-12) for i in 1:n_cond]
        se_Ppost = n_cond > 1 ? std(ratio_vec) / sqrt(n_cond) : 0.0
        mean_w_post = S > 0.0 ? (P0 * mean_w_0 + (1.0 - P0) * mean(w_vec)) / S : 0.0

        out_res = Dict{String,Any}(
            "device" => hip_device_name(),
            "method" => "stratified_conditional_first_jump_mcwf_gpu_paired",
            "regime" => regime, "pipeline_version" => PIPELINE_VERSION_V2,
            "tau_us" => tau_us, "gamma_tot_per_us" => gamma_tot,
            "frac_to_g" => frac_to_g, "gamma_deph_per_us" => gamma_deph,
            "dt_us" => sched.dt, "T_max_us" => sched.T_max, "n_cond_traj" => n_cond, "seed" => seed,
            "P0_nojump" => P0, "P_opt_nojump_post" => p_opt_0, "time_avg_Nr_nojump" => time_avg_Nr_nojump,
            "survival" => S, "se_survival" => se_S,
            "P_emb_opt_joint" => P_joint, "se_P_emb_opt_joint" => se_Pj,
            "P_emb_opt_post" => P_post, "se_P_emb_opt_post" => se_Ppost,
            "mean_emb_w_post" => mean_w_post,
            "mean_jumps_per_traj" => (1.0 - P0) * mean(njump_vec),
            "cond_surv_count" => count(==(1.0), surv_vec),
            "jump_counts" => Dict("loss" => cnt_loss, "recycle" => cnt_rec, "dephasing" => cnt_deph),
            "traj_P_joint_strat" => [round(x; digits=6) for x in traj_pj],
            "traj_surv_strat" => [round(x; digits=6) for x in traj_surv],
            "nojump_wall_sec" => round(nojump_wall; digits=3),
            "total_wall_sec" => round(time() - t_start; digits=3),
        )
        if !isempty(pulse_csv_sha256); out_res["pulse_csv_sha256"] = pulse_csv_sha256; end
        if !isempty(problem_sha256);   out_res["problem_sha256"] = problem_sha256; end
        if !isempty(topology);         out_res["topology"] = topology; end
        if !isempty(run_name);         out_res["run_name"] = run_name; end
        if !isempty(mode);             out_res["mode"] = mode; end
        return out_res
    finally
        for idx in eachindex(psi_hist_gpu)
            isassigned(psi_hist_gpu, idx) && hip_free!(psi_hist_gpu[idx])
        end
        empty!(psi_hist_gpu)
        hip_free!(d_psi)
        # Always restore unit damping LUT so subsequent unitary GPU calls can never inherit MCWF damping
        hip_upload!(gws.d_damp_lut, ones(Float64, 32))
        GC.gc(false)
    end
end

function optimize_grape_v2(prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                           mode::String, T_max::Float64, out_dir::String;
                           role_json::String="", max_iters::Int=40, max_fun::Int=65,
                           rand_seed::Int=0, rand_M::Int=0, resume::Bool=true,
                           multistart_if_below::Float64=0.0, multistart_seeds::Int=4)
    csv_path = joinpath(out_dir, "best_atom_detuning_MHz.csv")
    sum_path = joinpath(out_dir, "run_summary.json")
    prob_fp = problem_fingerprint(prob, REGIME_V2_EXACT)
    if resume && isfile(csv_path) && isfile(sum_path)
        cur_sha = file_sha256(csv_path)
        s_sha = read_json_string_field(sum_path, "pulse_csv_sha256")
        s_prob = read_json_string_field(sum_path, "problem_sha256")
        s_mode = read_json_string_field(sum_path, "mode")
        s_reg = read_json_string_field(sum_path, "regime")
        if s_sha == cur_sha && s_prob == prob_fp && s_mode == mode && s_reg == REGIME_V2_EXACT
            println("  [SKIP opt] $out_dir verified (sha=$(cur_sha[1:12]))")
            return csv_path, sum_path
        else
            println("  [RECOMPUTE opt] $out_dir fingerprint mismatch/missing (stored=$(s_sha), cur=$(cur_sha[1:12]))")
        end
    end
    mkpath(out_dir)
    atom_to_ch, ch_names = build_channel_map_v2(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                coords=prob.coords, role_json=role_json,
                                                rand_seed=rand_seed, rand_M=rand_M)
    M = length(ch_names)
    sched = build_schedule_v2(prob, T_max, 0.025)
    K = sched.K
    delta_atom_rad = zeros(Float64, prob.n, K)
    opt_wall = 0.0; fg_count = 0; stop_reason = "baseline_no_opt"; max_abs_delta_MHz = 0.0
    n_starts_used = 0

    if M > 0
        lambda_smooth = 0.01 / M
        nvars = M * K
        all_psis_gpu = [hip_alloc(ComplexF64, prob.D) for _ in 1:(K * sched.q + 1)]
        d_phi = hip_alloc(ComplexF64, prob.D)
        d_chi = hip_alloc(ComplexF64, prob.D)
        d_gk = hip_alloc(Float64, prob.D)

        max_u_MHz = 10.0
        lower = fill(-2π * max_u_MHz, nvars)
        upper = fill(+2π * max_u_MHz, nvars)
        bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))

        best_overall_u = zeros(Float64, M, K)
        best_overall_popt = -1.0
        t_start = time()

        function run_single_start(x0_vec::Vector{Float64})
            optimizer = L_BFGS_B(nvars, 10)
            b_cost = Inf; b_u = zeros(Float64, M, K)
            cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()
            function fg(x::Vector{Float64})
                if haskey(cache, x); v, g = cache[x]; return v, copy(g); end
                u_mat = reshape(copy(x), M, K)
                res = evaluate_fg_gpu(gprob, sched, u_mat, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)
                g_vec = vec(res.grad_u)
                fg_count += 1
                if res.total_cost < b_cost; b_cost = res.total_cost; b_u .= u_mat; end
                cache[copy(x)] = (res.total_cost, copy(g_vec))
                return res.total_cost, g_vec
            end
            optimizer(fg, x0_vec, bounds; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=max_iters, maxfun=max_fun)
            stop_r = String(strip(String(copy(optimizer.task))))
            # Quick eval of b_u
            d_tmp = zeros(Float64, prob.n, K)
            for s in 1:K, a in 1:prob.n
                ch = atom_to_ch[a]
                d_tmp[a, s] = ch > 0 ? sched.win[s] * b_u[ch, s] : 0.0
            end
            rq = evaluate_open_system_gpu(gprob, prob, gws, sched, d_tmp, collect(1:prob.n), 0.0, 0.0, 0.0, 0, 1)
            return b_u, rq["P_emb_opt_joint"], stop_r
        end

        n_starts_used = 1
        u0, p0, stop_reason = run_single_start(zeros(Float64, nvars))
        best_overall_u .= u0; best_overall_popt = p0

        if multistart_if_below > 0.0 && best_overall_popt < multistart_if_below
            rng_ms = MersenneTwister(20269900 + M * 100 + Int(round(T_max * 10)))
            for ms in 1:multistart_seeds
                n_starts_used += 1
                x0_r = (2π * 0.6) .* randn(rng_ms, nvars)
                ur, pr, sr = run_single_start(x0_r)
                if pr > best_overall_popt
                    best_overall_popt = pr; best_overall_u .= ur; stop_reason = sr
                end
                best_overall_popt >= multistart_if_below && break
            end
        end

        opt_wall = time() - t_start
        for v in all_psis_gpu; hip_free!(v); end
        hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk)
        GC.gc(false)

        best_delta = Matrix{Float64}(undef, M, K)
        @inbounds for s in 1:K, m in 1:M; best_delta[m, s] = sched.win[s] * best_overall_u[m, s]; end
        max_abs_delta_MHz = maximum(abs.(best_delta)) / (2π)
        for s in 1:K, a in 1:prob.n
            ch = atom_to_ch[a]
            delta_atom_rad[a, s] = ch > 0 ? best_delta[ch, s] : 0.0
        end
    end

    save_waveform_csv_v2(csv_path, prob, sched, delta_atom_rad)
    pulse_sha = file_sha256(csv_path)
    sched_fine = build_schedule_v2(prob, T_max, 0.0125; slice_dt=0.05)
    fine_res = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_atom_rad, collect(1:prob.n), 0.0, 0.0, 0.0, 0, 1)
    summary = Dict{String,Any}(
        "regime" => REGIME_V2_EXACT, "pipeline_version" => PIPELINE_VERSION_V2,
        "pulse_csv_sha256" => pulse_sha, "problem_sha256" => prob_fp,
        "device" => hip_device_name(), "mode" => mode,
        "n_channels" => M == 0 ? 2 : M, "n_opt_channels" => M, "channel_names" => ch_names,
        "T_max_us" => T_max, "max_iters" => max_iters, "fg_evals" => fg_count,
        "n_starts_used" => n_starts_used, "opt_wall_sec" => round(opt_wall; digits=2),
        "stop_reason" => stop_reason, "max_abs_delta_MHz" => round(max_abs_delta_MHz; digits=6),
        "fine_grid_P_emb_opt" => fine_res["P_emb_opt_joint"],
        "fine_grid_mean_emb_w" => fine_res["mean_emb_w_post"],
    )
    write_json_atomic(sum_path, summary)
    @printf("  [OPT DONE] %-22s | M=%2d (s=%d) | fine_P_opt=%.4f | <W>=%.2f/%d | max|d|=%.3f MHz | wall=%.1fs\n",
            basename(out_dir), M, n_starts_used, fine_res["P_emb_opt_joint"],
            fine_res["mean_emb_w_post"], prob.opt_emb_w, max_abs_delta_MHz, opt_wall)
    flush(stdout)
    return csv_path, sum_path
end
