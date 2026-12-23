#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m10_extract_rydberg_densities.jl
#
# Extracts exact per-atom Rydberg excitation densities <n_i(t)> on the RX 9070 XT
# across all v2_exact control schemes, counterfactual ablations, pure shot-based
# closed-loop pulses (m5 CRAB, m5b CRAB, m5c WinKnot), and time-evolution snapshots
# (t = 0.0, 0.5, 0.9, 1.2, 1.6, 2.0 us) for K23 (31 atoms) and C5 (30 atoms).
#
# Output: results/revision_v2_exact/m10_rydberg_densities_v2_exact.json
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

function extract_json_float_array(txt::String, key::String, after_keys::Vector{String}=String[])
    sub = txt
    for ak in after_keys
        idx = findfirst(ak, sub)
        idx === nothing && error("Key $ak not found")
        sub = sub[first(idx):end]
    end
    m = match(Regex("\"$key\"\\s*:\\s*\\[([^\\]]+)\\]"), sub)
    m === nothing && error("Float array $key not found")
    return [parse(Float64, strip(s)) for s in split(m.captures[1], ',')]
end

function build_crab_phi(sched::PulseSchedule, B::Int)
    K = sched.K; T = sched.T_max
    Phi = Matrix{Float64}(undef, B, K)
    @inbounds for s in 1:K
        t = sched.t_mid[s]
        for b in 1:B
            Phi[b, s] = 2π * sin(b * π * t / T)
        end
    end
    return Phi
end

function build_window_knots_phi(sched::PulseSchedule, B::Int; t_lo::Float64=0.35, t_hi::Float64=1.70)
    K = sched.K
    centers = B == 1 ? [0.5 * (t_lo + t_hi)] : collect(range(t_lo, t_hi; length=B))
    h = B == 1 ? (t_hi - t_lo) : (centers[2] - centers[1]) * 1.15
    Phi = zeros(Float64, B, K)
    @inbounds for s in 1:K
        t = sched.t_mid[s]
        for b in 1:B
            d = abs(t - centers[b])
            if d < h
                Phi[b, s] = 2π * 0.5 * (1.0 + cos(π * d / h))
            end
        end
    end
    return Phi
end

function theta_to_delta_rad(theta_vec::Vector{Float64}, Phi::Matrix{Float64},
                            sched::PulseSchedule, atom_to_ch::Vector{Int}, M::Int, n::Int)
    B = size(Phi, 1)
    u_mat = reshape(theta_vec, M, B) * Phi
    K = sched.K
    dr = zeros(Float64, n, K)
    @inbounds for s in 1:K
        w = sched.win[s]
        for a in 1:n
            ch = atom_to_ch[a]
            if ch > 0; dr[a, s] = w * u_mat[ch, s]; end
        end
    end
    return dr
end

function compute_site_densities(h_psi::Vector{ComplexF64}, prob::ProblemData)
    n = prob.n
    occ = zeros(Float64, n)
    p_opt = 0.0
    @inbounds for i in 1:prob.D
        p = abs2(h_psi[i])
        p < 1e-18 && continue
        if prob.Wd_int[i] == prob.opt_emb_w
            p_opt += p
        end
        m = prob.masks[i]
        while m != 0
            tz = trailing_zeros(m)
            occ[tz + 1] += p
            m &= m - UInt64(1)
        end
    end
    return occ, p_opt
end

function evolve_and_record(gprob::GPUProblem, prob::ProblemData, gws::GPUWorkspace,
                           sched::PulseSchedule, delta_rad::Matrix{Float64},
                           atom_all::Vector{Int}, target_bits::Vector{Int};
                           snap_slices::Vector{Int}=Int[])
    d_psi = hip_alloc(ComplexF64, prob.D)
    hip_set_unit_state!(d_psi)
    snaps = Dict{String,Any}()
    if 0 in snap_slices
        snaps["0.00"] = zeros(Float64, prob.n)
    end
    for s in 1:sched.K
        upload_luts!(gws, @view(delta_rad[:, s]), atom_all, prob.n)
        for r in 1:sched.q
            step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
        end
        if s in snap_slices
            h_cur = hip_to_host(d_psi)
            occ_s, p_s = compute_site_densities(h_cur, prob)
            t_us = s * (sched.T_max / sched.K)
            snaps[@sprintf("%.2f", t_us)] = Dict{String,Any}(
                "t_us" => round(t_us; digits=3),
                "occ" => round.(occ_s; digits=5),
                "P_opt" => round(p_s; digits=6)
            )
        end
    end
    h_fin = hip_to_host(d_psi)
    occ, p_opt = compute_site_densities(h_fin, prob)
    hip_free!(d_psi)
    l1_err = mean(abs.(occ .- Float64.(target_bits)))
    return Dict{String,Any}(
        "occ" => round.(occ; digits=5),
        "P_opt" => round(p_opt; digits=6),
        "mean_l1_err" => round(l1_err; digits=5),
        "snapshots" => snaps
    )
end

function run_topology(topo::String)
    println("=== Extracting Rydberg densities for $topo ===")
    prob, src_dir = load_problem_v2(topo)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    role_json = joinpath(src_dir, "atom_roles.json")
    atom_to_ch, ch_names = build_channel_map_v2(prob.n, prob.center_atoms, prob.emb_weights, "gadget_role";
                                                coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    atom_all = collect(1:prob.n)

    # Exact target MWIS bitstring
    opt_idx = findfirst(==(prob.opt_emb_w), prob.Wd_int)
    opt_mask = prob.masks[opt_idx]
    target_bits = [Int((opt_mask >> (a - 1)) & UInt64(1)) for a in 1:prob.n]

    # King edges (0-based pairs)
    edges = Vector{Int}[]
    for i in 1:(prob.n - 1), j in (i + 1):prob.n
        if hypot(prob.coords[i][1] - prob.coords[j][1], prob.coords[i][2] - prob.coords[j][2]) <= 1.55
            push!(edges, [i - 1, j - 1])
        end
    end

    # Parse gadget_role_channels list from atom_roles.json
    rtxt = read(role_json, String)
    rm = match(r"\"gadget_role_channels\"\s*:\s*\[([^\]]+)\]", rtxt)
    g_roles = [strip(replace(s, "\"" => "")) for s in split(rm.captures[1], ',')]

    pdir = joinpath(DATA_V2_ROOT, "pulses_$(topo)")
    sched_T2 = build_schedule_v2(prob, 2.0, 0.025)
    # Snapshots at t = 0.0, 0.50, 0.90, 1.20, 1.60, 2.00 us -> slice indices 0, 10, 18, 24, 32, 40 (slice_dt=0.05)
    snap_idx = [0, 10, 18, 24, 32, 40]

    modes = topo == "k23" ?
        ["baseline", "global_d", "grouped", "parity_role", "gadget_role", "per_ancilla", "all31"] :
        ["baseline", "global_d", "grouped", "parity_role", "gadget_role", "per_ancilla"]

    results = Dict{String,Any}()
    dr_gadget_T2 = zeros(Float64, prob.n, sched_T2.K)

    for md in modes
        csv_p = joinpath(pdir, "$(md)_T2", "best_atom_detuning_MHz.csv")
        sched, dr, _, _ = load_waveform_csv_v2(csv_p, prob, 0.025)
        if md == "gadget_role"; dr_gadget_T2 = copy(dr); end
        do_snaps = (md == "baseline" || md == "gadget_role") ? snap_idx : Int[]
        r = evolve_and_record(gprob, prob, gws, sched, dr, atom_all, target_bits; snap_slices=do_snaps)
        results["$(md)_T2"] = r
        @printf("  [%s %-18s] P_opt=%.4f  mean_L1=%.4f\n", topo, "$(md)_T2", r["P_opt"], r["mean_l1_err"])
    end

    # Also gadget_role_T4
    csv_t4 = joinpath(pdir, "gadget_role_T4", "best_atom_detuning_MHz.csv")
    sched_t4, dr_t4, _, _ = load_waveform_csv_v2(csv_t4, prob, 0.025)
    r_t4 = evolve_and_record(gprob, prob, gws, sched_t4, dr_t4, atom_all, target_bits)
    results["gadget_role_T4"] = r_t4
    @printf("  [%s %-18s] P_opt=%.4f  mean_L1=%.4f\n", topo, "gadget_role_T4", r_t4["P_opt"], r_t4["mean_l1_err"])

    # Counterfactual ablations on gadget_role_T2
    for (vname, keep_fn) in [
        ("ablate_075_135", t -> !(0.75 <= t <= 1.35)),
        ("only_060_150",   t ->  (0.60 <= t <= 1.50))
    ]
        dr_cf = copy(dr_gadget_T2)
        for s in 1:sched_T2.K
            if !keep_fn(sched_T2.t_mid[s]); dr_cf[:, s] .= 0.0; end
        end
        r_cf = evolve_and_record(gprob, prob, gws, sched_T2, dr_cf, atom_all, target_bits)
        results[vname] = r_cf
        @printf("  [%s %-18s] P_opt=%.4f  mean_L1=%.4f\n", topo, vname, r_cf["P_opt"], r_cf["mean_l1_err"])
    end

    # Pure shot-based closed-loop pulses!
    res_dir = joinpath(@__DIR__, "..", "..", "results", "revision_v2_exact")
    if topo == "k23"
        # m5 CRAB 36p shot-based
        m5_txt = read(joinpath(res_dir, "m5_adaptive_crab_closedloop.json"), String)
        th_c36 = extract_json_float_array(m5_txt, "mean_theta", ["\"part_B_adaptive_cvar_cmaes\"", "\"stage2_36p\""])
        dr_c36 = theta_to_delta_rad(th_c36, build_crab_phi(sched_T2, 4), sched_T2, atom_to_ch, M, prob.n)
        r_c36 = evolve_and_record(gprob, prob, gws, sched_T2, dr_c36, atom_all, target_bits)
        results["m5_crab36_shot"] = r_c36
        @printf("  [%s %-18s] P_opt=%.4f  mean_L1=%.4f\n", topo, "m5_crab36_shot", r_c36["P_opt"], r_c36["mean_l1_err"])

        # m5c WinKnot 18p & 36p shot-based
        m5c_txt = read(joinpath(res_dir, "m5c_winknot_closedloop.json"), String)
        th_w18 = extract_json_float_array(m5c_txt, "best_theta", ["\"k23\"", "\"stage1_B2\""])
        th_w36 = extract_json_float_array(m5c_txt, "best_theta", ["\"k23\"", "\"stage2_B4\""])
        dr_w18 = theta_to_delta_rad(th_w18, build_window_knots_phi(sched_T2, 2; t_lo=0.55, t_hi=1.45), sched_T2, atom_to_ch, M, prob.n)
        dr_w36 = theta_to_delta_rad(th_w36, build_window_knots_phi(sched_T2, 4; t_lo=0.35, t_hi=1.70), sched_T2, atom_to_ch, M, prob.n)
        r_w18 = evolve_and_record(gprob, prob, gws, sched_T2, dr_w18, atom_all, target_bits)
        r_w36 = evolve_and_record(gprob, prob, gws, sched_T2, dr_w36, atom_all, target_bits)
        results["m5c_winknot18_shot"] = r_w18
        results["m5c_winknot36_shot"] = r_w36
        @printf("  [%s %-18s] P_opt=%.4f  mean_L1=%.4f\n", topo, "m5c_winknot18_shot", r_w18["P_opt"], r_w18["mean_l1_err"])
        @printf("  [%s %-18s] P_opt=%.4f  mean_L1=%.4f\n", topo, "m5c_winknot36_shot", r_w36["P_opt"], r_w36["mean_l1_err"])
    else
        # C5: m5b CRAB 60p shot-based
        m5b_txt = read(joinpath(res_dir, "m5b_hardware_closedloop_enhanced.json"), String)
        th_c60 = extract_json_float_array(m5b_txt, "mean_theta", ["\"c5_10ch\"", "\"shot_based_stage2\""])
        dr_c60 = theta_to_delta_rad(th_c60, build_crab_phi(sched_T2, 6), sched_T2, atom_to_ch, M, prob.n)
        r_c60 = evolve_and_record(gprob, prob, gws, sched_T2, dr_c60, atom_all, target_bits)
        results["m5b_crab60_shot"] = r_c60
        @printf("  [%s %-18s] P_opt=%.4f  mean_L1=%.4f\n", topo, "m5b_crab60_shot", r_c60["P_opt"], r_c60["mean_l1_err"])
    end

    hip_free!(gprob.d_masks); hip_free!(gprob.d_rowptr); hip_free!(gprob.d_colval)
    hip_free!(gprob.d_Vd); hip_free!(gprob.d_Wd); hip_free!(gprob.d_Wd_int)
    hip_free!(gws.d_w0); hip_free!(gws.d_w1); hip_free!(gws.d_w2); hip_free!(gws.d_out); hip_free!(gws.d_buf)
    hip_free!(gws.d_l0); hip_free!(gws.d_l1); hip_free!(gws.d_l2); hip_free!(gws.d_l3); hip_free!(gws.d_damp_lut)
    hip_free!(gws.d_red1); hip_free!(gws.d_red2); hip_free!(gws.d_occ_blocks)
    GC.gc(false)

    return Dict{String,Any}(
        "n" => prob.n,
        "coords" => [[p[1], p[2]] for p in prob.coords],
        "edges" => edges,
        "weights" => prob.emb_weights,
        "center_atoms" => prob.center_atoms,
        "gadget_roles" => g_roles,
        "target_bits" => target_bits,
        "opt_emb_w" => prob.opt_emb_w,
        "pulses" => results
    )
end

function main()
    t0 = time()
    out = Dict{String,Any}(
        "stage" => "m10_rydberg_densities_v2_exact",
        "k23" => run_topology("k23"),
        "c5"  => run_topology("c5"),
        "elapsed_s" => round(time() - t0; digits=2)
    )
    out_path = joinpath(@__DIR__, "..", "..", "results", "revision_v2_exact", "m10_rydberg_densities_v2_exact.json")
    open(out_path, "w") do io
        write(io, to_json(out))
    end
    println("Saved $out_path ($(round(time()-t0, digits=2))s)")
end

main()
