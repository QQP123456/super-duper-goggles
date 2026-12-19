#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/refresh_k23_gadget_T2_downstream.jl
#
# Targeted incremental GPU refresh after promoting the converged 150-iter
# K23 9ch gadget_role_T2 pulse (closed 95.66% / open 76.00% +- 1.28%):
#   1) m2: 31-atom K23 24.18M zero-diagonal-truncation direct GPU verification
#   2) m6: K23 Lanczos low-5 spectrum + 8 counterfactual time-window ablations
#   3) m7: K23 T2 dephasing/tau/f_to_g scans, AC Stark crosstalk, position/Rabi/
#          detuning jitter, and 16-instance transfer for gadget_role
# Writes clean patch JSONs for apply_k23_gadget_T2_update.py --patch-and-rebuild.
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))
using KrylovKit

function enumerate_nn_only_is(coords::Vector{Tuple{Float64,Float64}})
    n = length(coords)
    adj_nn = zeros(UInt32, n)
    for i in 1:n, j in 1:n
        if i != j && hypot(coords[i][1]-coords[j][1], coords[i][2]-coords[j][2]) <= 1.05
            adj_nn[i] |= (UInt32(1) << (j - 1))
        end
    end
    masks = UInt32[]
    function dfs(idx::Int, cur::UInt32, forb::UInt32)
        if idx > n; push!(masks, cur); return; end
        dfs(idx + 1, cur, forb)
        bit = UInt32(1) << (idx - 1)
        if (forb & bit) == UInt32(0); dfs(idx + 1, cur | bit, forb | adj_nn[idx]); end
    end
    dfs(1, UInt32(0), UInt32(0))
    return masks, adj_nn
end

function run_m2_patch()
    println("\n============================================================================")
    println("=== Refresh 1/3 [m2]: K23 24.18M NoDiag Verification (gadget_role_T2) ===")
    println("============================================================================")
    prob_king, _ = load_problem_v2("k23")
    n = prob_king.n
    king_opt_mask = UInt32(prob_king.masks[prob_king.opt_indices[1]])

    t0 = time()
    masks, adj_nn = enumerate_nn_only_is(prob_king.coords)
    D = length(masks)
    r2d = [hypot(prob_king.coords[i][1]-prob_king.coords[j][1], prob_king.coords[i][2]-prob_king.coords[j][2]) for i in 1:n, j in 1:n]
    V_rad = zeros(Float64, n, n); ts_rad = zeros(Float64, n); is_dg = falses(n, n)
    for i in 1:(n-1), j in (i+1):n
        v = 2π * C6_80S_MHz / ((A_EXACT_UM * r2d[i, j])^6)
        V_rad[i, j] = v; V_rad[j, i] = v
        if 1.05 < r2d[i, j] <= 1.55; is_dg[i, j] = true; is_dg[j, i] = true
        elseif r2d[i, j] > 1.55; ts_rad[i] += v; ts_rad[j] += v; end
    end
    w_tilde = prob_king.w_tilde; emb_w = prob_king.emb_weights
    idx_map = Dict{UInt32,Int32}(); sizehint!(idx_map, D)
    @inbounds for k in 1:D; idx_map[masks[k]] = Int32(k); end
    deg = Vector{Int32}(undef, D); Vd = Vector{Float64}(undef, D)
    Wd = Vector{Float64}(undef, D); Wd_int = Vector{Int}(undef, D); has_dg = Vector{Bool}(undef, D)
    Threads.@threads for k in 1:D
        m = masks[k]; d = Int32(0); v = 0.0; td = 0.0; w = 0.0; wi = 0; dg = false
        for i in 1:n
            bit = UInt32(1) << (i - 1)
            if (m & bit) != UInt32(0)
                d += Int32(1); w += w_tilde[i]; td += ts_rad[i]; wi += emb_w[i]
                for j in (i+1):n
                    if ((m >> (j - 1)) & UInt32(1)) == UInt32(1)
                        v += V_rad[i, j]
                        if is_dg[i, j]; dg = true; end
                    end
                end
            elseif (m & adj_nn[i]) == UInt32(0)
                d += Int32(1)
            end
        end
        deg[k] = d; Vd[k] = v - C_TAIL_EXACT * td; Wd[k] = w; Wd_int[k] = wi; has_dg[k] = dg
    end
    rowptr = Vector{Int64}(undef, D + 1); rowptr[1] = 1
    @inbounds for k in 1:D; rowptr[k + 1] = rowptr[k] + Int64(deg[k]); end
    colval = Vector{Int32}(undef, rowptr[D + 1] - 1)
    Threads.@threads for k in 1:D
        m = masks[k]; p = rowptr[k]
        for i in 1:n
            bit = UInt32(1) << (i - 1)
            if (m & bit) != UInt32(0); colval[p] = idx_map[m ⊻ bit]; p += 1
            elseif (m & adj_nn[i]) == UInt32(0); colval[p] = idx_map[m | bit]; p += 1; end
        end
    end
    opt_idx = findfirst(==(king_opt_mask), masks)
    db_end = 2π * DELTA_END_MHz; db_init = 2π * DELTA_START_MHz
    e1 = Inf; e2 = Inf; gs_idx = 1; init_e = Inf; init_idx = 1
    @inbounds for k in 1:D
        ei = Vd[k] - db_init * Wd[k]
        if ei < init_e; init_e = ei; init_idx = k; end
        ef = Vd[k] - db_end * Wd[k]
        if ef < e1; e2 = e1; e1 = ef; gs_idx = k
        elseif ef < e2; e2 = ef; end
    end
    nn_init_ok = (masks[init_idx] == UInt32(0))
    nn_gs_ok = (gs_idx == opt_idx)
    nn_gs_has_diag = has_dg[gs_idx]
    nn_gap_MHz = (e2 - e1) / (2π)
    mid_V = 0.5 * (minimum(Vd) + maximum(Vd)); mid_W = 0.5 * (minimum(Wd) + maximum(Wd))
    prob_nn = ProblemData(n, 0, D, prob_king.coords, emb_w, w_tilde, prob_king.center_atoms, masks,
                          rowptr, colval, Float64(n), Vd, Wd, Wd_int, mid_V, mid_W, Wd_int[opt_idx], [opt_idx])
    empty!(idx_map); GC.gc()

    gprob_nn = to_gpu_problem(prob_nn)
    gws_nn = GPUWorkspace(D, n)
    d_psi = hip_alloc(ComplexF64, D)
    hip_upload!(gws_nn.d_damp_lut, ones(Float64, 32))
    atom_all = collect(1:n)
    csv_path = joinpath(DATA_V2_ROOT, "pulses_k23", "gadget_role_T2", "best_atom_detuning_MHz.csv")
    sum_path = joinpath(DATA_V2_ROOT, "pulses_k23", "gadget_role_T2", "run_summary.json")
    dt_alias_free = 0.005
    sched_nn, delta_rad, _, _ = load_waveform_csv_v2(csv_path, prob_nn, dt_alias_free)

    t_ev = time()
    hip_set_unit_state!(d_psi)
    for s in 1:sched_nn.K
        upload_luts!(gws_nn, @view(delta_rad[:, s]), atom_all, n)
        for r in 1:sched_nn.q; step_substep_damped_gpu!(d_psi, gprob_nn, sched_nn, s, r, gws_nn); end
    end
    hip_sync()
    h_psi = hip_to_host(d_psi)
    p_opt_full = abs2(h_psi[opt_idx])
    p_dg_tot = 0.0
    @inbounds for k in 1:D
        if has_dg[k]; p_dg_tot += abs2(h_psi[k]); end
    end
    stxt = read(sum_path, String)
    m_f = match(r"\"fine_grid_P_emb_opt\"\s*:\s*([0-9.eE+-]+)", stxt)
    p_opt_king = m_f === nothing ? NaN : parse(Float64, m_f.captures[1])
    wall = time() - t_ev
    @printf("  [FULL-31A D=%.2fM] gadget_role_T2 | King=%.2f%% | NoDiag=%.2f%% (diff=%+.2f pp) | P_diag_leak=%.2f%% | %.1fs\n",
            D/1e6, 100*p_opt_king, 100*p_opt_full, 100*(p_opt_full - p_opt_king), 100*p_dg_tot, wall)
    flush(stdout)

    row = Dict{String,Any}(
        "topology" => "k23", "run_name" => "gadget_role_T2", "n_atoms" => n, "D_king" => prob_king.D,
        "D_NN_no_diag_trunc" => D, "dt_us" => dt_alias_free,
        "nn_init_zero_ok" => nn_init_ok, "nn_gs_is_mwis_opt" => nn_gs_ok,
        "nn_gs_has_diag" => nn_gs_has_diag, "nn_exact_gap_MHz" => round(nn_gap_MHz; digits=4),
        "P_opt_king_blockade" => p_opt_king, "P_opt_full_no_diag_trunc" => p_opt_full,
        "diff_pp" => 100.0 * (p_opt_full - p_opt_king),
        "P_diag_leak_total_array" => p_dg_tot, "wall_sec" => round(wall; digits=2),
    )
    open(joinpath(RESULTS_V2_DIR, "_patch_m2_k23_gr.json"), "w") do io; write(io, to_json(row)); end

    hip_free!(d_psi)
    hip_free!(gprob_nn.d_masks); hip_free!(gprob_nn.d_rowptr); hip_free!(gprob_nn.d_colval)
    hip_free!(gprob_nn.d_Vd); hip_free!(gprob_nn.d_Wd); hip_free!(gprob_nn.d_Wd_int)
    hip_free!(gws_nn.d_w0); hip_free!(gws_nn.d_w1); hip_free!(gws_nn.d_w2); hip_free!(gws_nn.d_out); hip_free!(gws_nn.d_buf)
    hip_free!(gws_nn.d_l0); hip_free!(gws_nn.d_l1); hip_free!(gws_nn.d_l2); hip_free!(gws_nn.d_l3); hip_free!(gws_nn.d_damp_lut)
    hip_free!(gws_nn.d_red1); hip_free!(gws_nn.d_red2); hip_free!(gws_nn.d_occ_blocks)
    GC.gc()
end

function compute_spectrum_for_pulse(prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                                    pulse_csv::String, label::String)
    sched, delta_rad, _, _ = load_waveform_csv_v2(pulse_csv, prob, 0.025)
    K = sched.K; q = sched.q; n = prob.n; D = prob.D; atom_all = collect(1:n)
    eval_slices = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40]
    snap_set = Set(eval_slices); snaps = Dict{Int,Vector{ComplexF64}}()
    d_psi = hip_alloc(ComplexF64, D); hip_set_unit_state!(d_psi); hip_upload!(gws.d_damp_lut, ones(Float64, 32))
    for s in 1:K
        upload_luts!(gws, @view(delta_rad[:, s]), atom_all, n)
        for r in 1:q; step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws); end
        if s in snap_set; snaps[s] = hip_to_host(d_psi); end
    end
    hip_free!(d_psi)
    rowptr = prob.rowptr; colval = prob.colval; masks = prob.masks; Vd = prob.Vd; Wd = prob.Wd
    H_diag = Vector{Float64}(undef, D); rows = Dict{String,Any}[]; min_gap = Inf
    for s in eval_slices
        t_us = sched.t_mid[s]; om = sched.omega_slice[s]; db = sched.delta_base_slice[s]; ds = @view(delta_rad[:, s])
        Threads.@threads for k in 1:D
            m = masks[k]; e_ext = 0.0; tmp = m
            while tmp != 0
                i = trailing_zeros(tmp) + 1
                @inbounds e_ext -= ds[i]
                tmp &= tmp - UInt32(1)
            end
            @inbounds H_diag[k] = Vd[k] - db * Wd[k] + e_ext
        end
        half_om = 0.5 * om
        function h_mv(v::Vector{Float64})
            y = Vector{Float64}(undef, D)
            Threads.@threads for k in 1:D
                @inbounds begin
                    acc = H_diag[k] * v[k]; p1 = rowptr[k]; p2 = rowptr[k + 1] - 1; sx = 0.0
                    for p in p1:p2; sx += v[colval[p]]; end
                    y[k] = acc + half_om * sx
                end
            end
            return y
        end
        vals, vecs, _ = eigsolve(h_mv, D, 5, :SR; ishermitian=true, krylovdim=22, tol=1e-7, maxiter=80)
        e_MHz = [real(vals[j]) / (2π) for j in 1:5]; gap10 = e_MHz[2] - e_MHz[1]
        if gap10 < min_gap; min_gap = gap10; end
        psi = snaps[s]; ovs = [abs2(dot(vecs[j], psi)) for j in 1:5]
        push!(rows, Dict("slice"=>s, "t_us"=>t_us, "e_MHz"=>e_MHz, "gap10_MHz"=>gap10,
                         "ov_gs"=>ovs[1], "ov_low5"=>sum(ovs), "ov_each"=>ovs))
        @printf("  t=%5.3fus | gap10=%6.4f MHz | ov_gs=%6.2f%% | ov_low5=%6.2f%%\n",
                t_us, gap10, 100*ovs[1], 100*sum(ovs))
        flush(stdout)
    end
    return Dict("label"=>label, "min_gap10_MHz"=>min_gap, "slices"=>rows)
end

function compute_Vd_perturbed_v2(prob::ProblemData, coords_pert::Vector{Tuple{Float64,Float64}}, ts_nom_rad::Vector{Float64})
    n = prob.n; D = prob.D; C6_rad = 2π * C6_80S_MHz
    V_pair = zeros(Float64, n, n)
    for i in 1:(n-1), j in (i+1):n
        dg0 = hypot(prob.coords[i][1] - prob.coords[j][1], prob.coords[i][2] - prob.coords[j][2])
        dg0 <= 1.55 && continue
        dx = coords_pert[i][1] - coords_pert[j][1]; dy = coords_pert[i][2] - coords_pert[j][2]
        r2 = dx*dx + dy*dy; V_pair[i, j] = C6_rad / (r2 * r2 * r2)
    end
    Vd = Vector{Float64}(undef, D); masks = prob.masks
    Threads.@threads for k in 1:D
        s = masks[k]; vd = 0.0; td = 0.0; tmp = s
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            @inbounds td += ts_nom_rad[i]
            tmp2 = tmp & ~(UInt32(1) << (i - 1))
            while tmp2 != 0
                j = trailing_zeros(tmp2) + 1
                @inbounds vd += V_pair[i, j]
                tmp2 &= tmp2 - UInt32(1)
            end
            tmp &= tmp - UInt32(1)
        end
        @inbounds Vd[k] = vd - C_TAIL_EXACT * td
    end
    return Vd
end

function generate_16_k23_v2_instances(base_raw::ProblemData)
    rng = MersenneTwister(20269701)
    same_list = Vector{Vector{Int}}(); flip_list = Vector{Vector{Int}}()
    seen = Set{Vector{Int}}(); push!(seen, [5, 3, 4, 3, 4])
    while length(same_list) < 8 || length(flip_list) < 8
        w_in = [rand(rng, 2:7) for _ in 1:5]
        w_in in seen && continue
        wA = w_in[1] + w_in[2]; wB = w_in[3] + w_in[4] + w_in[5]
        wA == wB && continue
        c_map_old = Dict(base_raw.center_atoms[k] + 1 => [5, 3, 4, 3, 4][k] for k in 1:5)
        c_map_new = Dict(base_raw.center_atoms[k] + 1 => w_in[k] for k in 1:5)
        new_denom = maximum(w_in)
        new_w = [haskey(c_map_old, i) ? div(base_raw.emb_weights[i] - c_map_old[i], 10)*new_denom + c_map_new[i] :
                 div(base_raw.emb_weights[i], 10)*new_denom for i in 1:base_raw.n]
        prob_i = build_exact_v2_problem(base_raw, new_w)
        length(prob_i.opt_indices) != 1 && continue
        db = 2π * DELTA_END_MHz; best_E = Inf; best_k = 1
        @inbounds for k in 1:prob_i.D
            E = prob_i.Vd[k] - db * prob_i.Wd[k]
            if E < best_E; best_E = E; best_k = k; end
        end
        prob_i.Wd_int[best_k] != prob_i.opt_emb_w && continue
        push!(seen, w_in)
        if wB > wA && length(same_list) < 8; push!(same_list, w_in)
        elseif wA > wB && length(flip_list) < 8; push!(flip_list, w_in); end
    end
    insts = NamedTuple[]
    for (idx, w_in) in enumerate(same_list); push!(insts, (id="same_$idx", group="same_partB", w_in=w_in)); end
    for (idx, w_in) in enumerate(flip_list); push!(insts, (id="flip_$idx", group="flip_partA", w_in=w_in)); end
    return insts
end

function build_k23_instance_v2(base_raw::ProblemData, w_in::Vector{Int})
    c_map_old = Dict(base_raw.center_atoms[k] + 1 => [5, 3, 4, 3, 4][k] for k in 1:5)
    c_map_new = Dict(base_raw.center_atoms[k] + 1 => w_in[k] for k in 1:5)
    new_denom = maximum(w_in)
    new_w = [haskey(c_map_old, i) ? div(base_raw.emb_weights[i] - c_map_old[i], 10)*new_denom + c_map_new[i] :
             div(base_raw.emb_weights[i], 10)*new_denom for i in 1:base_raw.n]
    return build_exact_v2_problem(base_raw, new_w)
end

function run_m6_and_m7_patches()
    base_raw = load_problem(raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"; a_um=5.2)
    prob, _ = load_problem_v2("k23")
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    n = prob.n; atom_all = collect(1:n)
    csv_T2 = joinpath(DATA_V2_ROOT, "pulses_k23", "gadget_role_T2", "best_atom_detuning_MHz.csv")

    # ---- m6 patch ----
    println("\n============================================================================")
    println("=== Refresh 2/3 [m6]: K23 Spectrum + Counterfactual (gadget_role_T2) ===")
    println("============================================================================")
    spec_gr = compute_spectrum_for_pulse(prob, gprob, gws, csv_T2, "k23_gadget_role_T2")

    sc2, d2, T_max, _ = load_waveform_csv_v2(csv_T2, prob, 0.025)
    sc2_fine = build_schedule_v2(prob, T_max, 0.0125)
    K = sc2.K
    variants = [
        ("full_gadget_role",        t -> true),
        ("baseline_zero",           t -> false),
        ("ablate_critical_075_135", t -> !(0.75 <= t <= 1.35)),
        ("only_critical_075_135",   t -> (0.75 <= t <= 1.35)),
        ("only_early_000_075",      t -> (t < 0.75)),
        ("only_late_135_200",       t -> (t > 1.35)),
        ("ablate_mid_060_150",      t -> !(0.60 <= t <= 1.50)),
        ("only_mid_060_150",        t -> (0.60 <= t <= 1.50)),
    ]
    cf_rows = Dict{String,Any}[]
    for (vname, keep_fn) in variants
        d_mod = zeros(Float64, n, K)
        for s in 1:K
            if keep_fn(sc2.t_mid[s]); d_mod[:, s] .= d2[:, s]; end
        end
        rf = evaluate_open_system_gpu(gprob, prob, gws, sc2_fine, d_mod, atom_all, 0.0, 0.0, 0.0, 0, 1)
        rm = evaluate_open_system_gpu_paired(gprob, prob, gws, sc2, d_mod, atom_all, TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20269002)
        @printf("  %-26s | closed=%6.2f%% | MCWF S=%5.2f%% | P_j=%6.2f%% +- %4.2f%%\n",
                vname, 100*rf["P_emb_opt_joint"], 100*rm["survival"], 100*rm["P_emb_opt_joint"], 100*rm["se_P_emb_opt_joint"])
        flush(stdout)
        push!(cf_rows, Dict("variant"=>vname, "fine_P_opt"=>rf["P_emb_opt_joint"], "mcwf"=>rm))
    end
    open(joinpath(RESULTS_V2_DIR, "_patch_m6_k23_gr.json"), "w") do io
        write(io, to_json(Dict("spectrum_gadget_role_T2"=>spec_gr, "counterfactual_ablation"=>cf_rows)))
    end

    # ---- m7 patch (ONLY T2 & gadget_role entries!) ----
    println("\n============================================================================")
    println("=== Refresh 3/3 [m7]: K23 T2 Scans, Crosstalk, Jitter & 16-Inst Transfer ===")
    println("============================================================================")
    deph_T2 = Dict{String,Any}[]
    for gd in [0.00, 0.01, 0.02, 0.04, 0.08]
        r2 = evaluate_open_system_gpu_paired(gprob, prob, gws, sc2, d2, atom_all, TAU_80S_US, FRAC_TO_G_80S, gd, 256, 20269002)
        @printf("  gamma_deph=%.2f | T2 P_j=%.4f+-%.4f (S=%.4f)\n", gd, r2["P_emb_opt_joint"], r2["se_P_emb_opt_joint"], r2["survival"])
        push!(deph_T2, Dict("gamma_deph_per_us"=>gd, "T2"=>r2))
    end
    tau_T2 = Dict{String,Any}[]
    for tau_us in [75.0, 150.0, TAU_80S_US, 300.0, 500.0]
        r2 = evaluate_open_system_gpu_paired(gprob, prob, gws, sc2, d2, atom_all, tau_us, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20269002)
        @printf("  tau=%6.2fus | T2 P_j=%.4f+-%.4f (S=%.4f)\n", tau_us, r2["P_emb_opt_joint"], r2["se_P_emb_opt_joint"], r2["survival"])
        push!(tau_T2, Dict("tau_us"=>tau_us, "T2"=>r2))
    end
    f_T2 = Dict{String,Any}[]
    for fg in [0.00, 0.25, 0.50]
        r2 = evaluate_open_system_gpu_paired(gprob, prob, gws, sc2, d2, atom_all, TAU_80S_US, fg, GAMMA_DEPH_80S, 256, 20269002)
        @printf("  f_to_g=%.2f | T2 S=%.4f P_j=%.4f+-%.4f\n", fg, r2["survival"], r2["P_emb_opt_joint"], r2["se_P_emb_opt_joint"])
        push!(f_T2, Dict("frac_to_g"=>fg, "T2"=>r2))
    end

    p_ref = evaluate_open_system_gpu(gprob, prob, gws, sc2_fine, d2, atom_all, 0.0, 0.0, 0.0, 0, 1)["P_emb_opt_joint"]
    p_ref_open = evaluate_open_system_gpu_paired(gprob, prob, gws, sc2, d2, atom_all, TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20269002)["P_emb_opt_joint"]

    xtalk_rows = Dict{String,Any}[]
    for eps in [0.01, 0.03, 0.05]
        d_xt = copy(d2)
        for i in 1:n, j in 1:n
            i == j && continue
            r = hypot(prob.coords[i][1] - prob.coords[j][1], prob.coords[i][2] - prob.coords[j][2])
            fac = r <= 1.05 ? eps : (r <= 1.55 ? 0.25 * eps : 0.0)
            fac == 0.0 && continue
            for s in 1:K; d_xt[i, s] += fac * d2[j, s]; end
        end
        rf = evaluate_open_system_gpu(gprob, prob, gws, sc2_fine, d_xt, atom_all, 0.0, 0.0, 0.0, 0, 1)
        rm = evaluate_open_system_gpu_paired(gprob, prob, gws, sc2, d_xt, atom_all, TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20269002)
        @printf("  AC Stark eps=%2.0f%% | closed=%.4f (ret=%.1f%%) | open=%.4f+-%.4f (ret=%.1f%%)\n",
                100*eps, rf["P_emb_opt_joint"], 100*rf["P_emb_opt_joint"]/p_ref,
                rm["P_emb_opt_joint"], rm["se_P_emb_opt_joint"], 100*rm["P_emb_opt_joint"]/p_ref_open)
        push!(xtalk_rows, Dict("eps_nn"=>eps, "eps_diag"=>0.25*eps,
                               "closed_P_opt"=>rf["P_emb_opt_joint"], "closed_ret_pct"=>100*rf["P_emb_opt_joint"]/p_ref,
                               "open_P_joint"=>rm["P_emb_opt_joint"], "open_se"=>rm["se_P_emb_opt_joint"],
                               "open_ret_pct"=>100*rm["P_emb_opt_joint"]/p_ref_open))
    end

    ts_nom_rad = zeros(Float64, n)
    for i in 1:(n-1), j in (i+1):n
        r = hypot(prob.coords[i][1] - prob.coords[j][1], prob.coords[i][2] - prob.coords[j][2])
        if r > 1.55; v = 2π * C6_80S_MHz / ((A_EXACT_UM * r)^6); ts_nom_rad[i] += v; ts_nom_rad[j] += v; end
    end
    pos_closed = Dict{String,Any}[]; pos_open = Dict{String,Any}[]
    for (idx, sig_r) in enumerate([0.05, 0.10])
        rng = MersenneTwister(20269600 + idx)
        pvals = Vector{Float64}(undef, 30); pvals_open = Vector{Float64}(undef, 8)
        for k in 1:30
            c_pert = [(prob.coords[i][1] * A_EXACT_UM + sig_r * randn(rng),
                       prob.coords[i][2] * A_EXACT_UM + sig_r * randn(rng)) for i in 1:n]
            hip_upload!(gprob.d_Vd, compute_Vd_perturbed_v2(prob, c_pert, ts_nom_rad))
            pvals[k] = evaluate_open_system_gpu(gprob, prob, gws, sc2_fine, d2, atom_all, 0.0, 0.0, 0.0, 0, 1)["P_emb_opt_joint"]
            if k <= 8
                pvals_open[k] = evaluate_open_system_gpu_paired(gprob, prob, gws, sc2, d2, atom_all, TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 128, 20269002 + k)["P_emb_opt_joint"]
            end
        end
        hip_upload!(gprob.d_Vd, prob.Vd)
        @printf("  Pos jitter %.2fum | closed=%.4f+-%.4f (ret=%.1f%%) | open=%.4f+-%.4f (ret=%.1f%%)\n",
                sig_r, mean(pvals), std(pvals), 100*mean(pvals)/p_ref, mean(pvals_open), std(pvals_open), 100*mean(pvals_open)/p_ref_open)
        push!(pos_closed, Dict("sigma_r_um"=>sig_r, "mean"=>mean(pvals), "std"=>std(pvals), "min"=>minimum(pvals), "ret_pct"=>100*mean(pvals)/p_ref))
        push!(pos_open, Dict("sigma_r_um"=>sig_r, "n_mc"=>8, "mean"=>mean(pvals_open), "std"=>std(pvals_open), "ret_pct"=>100*mean(pvals_open)/p_ref_open))
    end
    rabi_rows = Dict{String,Any}[]
    for (idx, sig_om) in enumerate([0.02, 0.05])
        rng = MersenneTwister(20269620 + idx); pvals = Vector{Float64}(undef, 30)
        for k in 1:30
            fac = 1.0 + sig_om * randn(rng)
            sc_p = PulseSchedule(sc2_fine.T_max, sc2_fine.K, sc2_fine.q, sc2_fine.dt, sc2_fine.t_mid, sc2_fine.win,
                                 sc2_fine.omega_sub .* fac, sc2_fine.delta_base_sub, sc2_fine.e_shift_sub,
                                 sc2_fine.omega_slice .* fac, sc2_fine.delta_base_slice)
            pvals[k] = evaluate_open_system_gpu(gprob, prob, gws, sc_p, d2, atom_all, 0.0, 0.0, 0.0, 0, 1)["P_emb_opt_joint"]
        end
        @printf("  Rabi jitter %.0f%% | closed=%.4f+-%.4f (ret=%.1f%%)\n", 100*sig_om, mean(pvals), std(pvals), 100*mean(pvals)/p_ref)
        push!(rabi_rows, Dict("sigma_omega_frac"=>sig_om, "mean"=>mean(pvals), "std"=>std(pvals), "min"=>minimum(pvals), "ret_pct"=>100*mean(pvals)/p_ref))
    end
    det_rows = Dict{String,Any}[]; d_pert = similar(d2)
    for (idx, sig_d) in enumerate([0.05, 0.10, 0.20])
        rng = MersenneTwister(20269640 + idx); pvals = Vector{Float64}(undef, 30)
        for k in 1:30
            err = (2π * sig_d) .* randn(rng, n)
            for s in 1:K, a in 1:n; d_pert[a, s] = d2[a, s] + err[a]; end
            pvals[k] = evaluate_open_system_gpu(gprob, prob, gws, sc2_fine, d_pert, atom_all, 0.0, 0.0, 0.0, 0, 1)["P_emb_opt_joint"]
        end
        @printf("  Detuning jitter %.2fMHz | closed=%.4f+-%.4f (ret=%.1f%%)\n", sig_d, mean(pvals), std(pvals), 100*mean(pvals)/p_ref)
        push!(det_rows, Dict("sigma_MHz"=>sig_d, "mean"=>mean(pvals), "std"=>std(pvals), "min"=>minimum(pvals), "ret_pct"=>100*mean(pvals)/p_ref))
    end

    insts = generate_16_k23_v2_instances(base_raw)
    same_c = Float64[]; flip_c = Float64[]; same_o = Float64[]; flip_o = Float64[]
    for (i_idx, inst) in enumerate(insts)
        pi = build_k23_instance_v2(base_raw, inst.w_in)
        gpi = to_gpu_problem(pi)
        scf = build_schedule_v2(pi, 2.0, 0.0125); scm = build_schedule_v2(pi, 2.0, 0.025)
        rf = evaluate_open_system_gpu(gpi, pi, gws, scf, d2, atom_all, 0.0, 0.0, 0.0, 0, 1)
        rm = evaluate_open_system_gpu_paired(gpi, pi, gws, scm, d2, atom_all, TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 128, 20269800 + i_idx)
        if inst.group == "same_partB"
            push!(same_c, rf["P_emb_opt_joint"]); push!(same_o, rm["P_emb_opt_joint"])
        else
            push!(flip_c, rf["P_emb_opt_joint"]); push!(flip_o, rm["P_emb_opt_joint"])
        end
        hip_free!(gpi.d_masks); hip_free!(gpi.d_rowptr); hip_free!(gpi.d_colval)
        hip_free!(gpi.d_Vd); hip_free!(gpi.d_Wd); hip_free!(gpi.d_Wd_int)
    end
    @printf("  [Transfer gadget_role] same(n=8): closed=%5.2f%%+-%4.2f%% open=%5.2f%%+-%4.2f%% | flip(n=8): closed=%5.2f%% open=%5.2f%%\n",
            100*mean(same_c), 100*std(same_c), 100*mean(same_o), 100*std(same_o), 100*mean(flip_c), 100*mean(flip_o))
    tr_gr = Dict(
        "same_closed_mean"=>mean(same_c), "same_closed_std"=>std(same_c), "same_closed_all"=>same_c,
        "same_open_mean"=>mean(same_o), "same_open_std"=>std(same_o), "same_open_all"=>same_o,
        "flip_closed_mean"=>mean(flip_c), "flip_closed_std"=>std(flip_c),
        "flip_open_mean"=>mean(flip_o), "flip_open_std"=>std(flip_o),
    )

    open(joinpath(RESULTS_V2_DIR, "_patch_m7_k23_gr.json"), "w") do io
        write(io, to_json(Dict(
            "ref_closed_P_opt" => p_ref, "ref_open_P_joint" => p_ref_open,
            "dephasing_scan_T2" => deph_T2, "tau_scan_T2" => tau_T2, "branching_ratio_scan_T2" => f_T2,
            "ac_stark_crosstalk" => xtalk_rows,
            "position_jitter_closed" => pos_closed, "position_jitter_open" => pos_open,
            "rabi_jitter" => rabi_rows, "detuning_jitter" => det_rows,
            "transfer_gadget_role" => tr_gr,
        )))
    end
end

function main()
    t0 = time()
    run_m2_patch()
    run_m6_and_m7_patches()
    @printf("\n=== ALL K23 gadget_role_T2 DOWNSTREAM REFRESHES DONE in %.2f min ===\n", (time() - t0) / 60.0)
end

main()
