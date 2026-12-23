#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m1_main_table.jl
#
# Stage 1: Full Table I (closed-system 40-iter GRAPE + multi-start safeguard) &
# Table II (open-system 3-channel Full MCWF, N_cond=256 CRN-paired saving exact
# per-trajectory stratified arrays + 4,096 shots) for K23 (7 modes x 2T = 14)
# and C5 (6 modes x 2T = 12) in the EXACT BLOCKADE-SELF-CONSISTENT regime:
#   87Rb 80S_{1/2}, a=5.60 um, Delta_end=16.0 MHz, c_tail=0.50 (Ising-centered),
#   full [0,1] UnitDiskMapping weights, tau_300K=203.71 us, f=0.25, gamma_deph=0.04.
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

function run_topo_m1(topo::String, modes::Vector{Tuple{String,String}})
    println("\n============================================================================")
    println("=== Stage 1 [$topo] 80S1/2 Exact Blockade (a=5.60um, d=16MHz, c=0.50) ===")
    println("============================================================================")
    prob, src_dir = load_problem_v2(topo)
    @printf("  Loaded %s: n=%d, D=%d, w_max=%d, opt_w=%d (n_opt=%d)\n",
            topo, prob.n, prob.D, maximum(prob.emb_weights), prob.opt_emb_w, length(prob.opt_indices))
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    role_json = joinpath(src_dir, "atom_roles.json")
    pulses_root = joinpath(DATA_V2_ROOT, "pulses_$(topo)")
    mcwf_root = joinpath(DATA_V2_ROOT, "mcwf_main")
    mkpath(pulses_root); mkpath(mcwf_root)

    atom_all = collect(1:prob.n)
    prob_fp = problem_fingerprint(prob, REGIME_V2_EXACT)
    crn_seed_T2 = topo == "k23" ? 20269002 : 20269102
    crn_seed_T4 = topo == "k23" ? 20269004 : 20269104

    for (tag, mode) in modes
        for T_max in (2.0, 4.0)
            rname = "$(tag)_T$(Int(T_max))"
            pdir = joinpath(pulses_root, rname)
            ms_thresh = (mode in ("parity_role", "gadget_role", "per_ancilla", "all_atoms")) ? 0.72 : 0.0
            csv_path, _ = optimize_grape_v2(prob, gprob, gws, mode, T_max, pdir;
                                            role_json=role_json, max_iters=40, max_fun=65,
                                            resume=true, multistart_if_below=ms_thresh, multistart_seeds=4)

            cur_pulse_sha = file_sha256(csv_path)
            seed = T_max <= 2.5 ? crn_seed_T2 : crn_seed_T4
            mcwf_json = joinpath(mcwf_root, "$(topo)_$(rname)_full_mcwf.json")
            shots_json = joinpath(mcwf_root, "$(topo)_$(rname)_full_mcwf_shots.json")
            if isfile(mcwf_json) && isfile(shots_json)
                m_sha = read_json_string_field(mcwf_json, "pulse_csv_sha256")
                s_sha = read_json_string_field(shots_json, "pulse_csv_sha256")
                m_prob = read_json_string_field(mcwf_json, "problem_sha256")
                m_seed = read_json_int_field(mcwf_json, "seed")
                m_nc = read_json_int_field(mcwf_json, "n_cond_traj")
                if m_sha == cur_pulse_sha && s_sha == cur_pulse_sha && m_prob == prob_fp && m_seed == seed && m_nc == 256
                    println("  [SKIP MCWF] $mcwf_json verified (sha=$(cur_pulse_sha[1:12]))")
                    continue
                else
                    println("  [RECOMPUTE MCWF] $mcwf_json fingerprint mismatch/missing (m_sha=$(m_sha), s_sha=$(s_sha), cur=$(cur_pulse_sha[1:12]))")
                end
            end
            sched_m, delta_rad, _, _ = load_waveform_csv_v2(csv_path, prob, 0.025)
            res = evaluate_open_system_gpu_paired(
                gprob, prob, gws, sched_m, delta_rad, atom_all,
                TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed;
                save_shots=4096, shots_out_path=shots_json,
                pulse_csv_sha256=cur_pulse_sha, problem_sha256=prob_fp,
                topology=topo, run_name=rname, mode=mode, regime=REGIME_V2_EXACT,
            )
            res["opt_emb_w"] = prob.opt_emb_w
            write_json_atomic(mcwf_json, res)
            @printf("  [MCWF N=256] %-18s | S=%.4f+-%.4f | P_j=%.4f+-%.4f | P_post=%.4f | wall=%.1fs\n",
                    rname, res["survival"], res["se_survival"],
                    res["P_emb_opt_joint"], res["se_P_emb_opt_joint"],
                    res["P_emb_opt_post"], res["total_wall_sec"])
            flush(stdout)
        end
    end
    hip_free!(gprob.d_masks); hip_free!(gprob.d_rowptr); hip_free!(gprob.d_colval)
    hip_free!(gprob.d_Vd); hip_free!(gprob.d_Wd); hip_free!(gprob.d_Wd_int)
    hip_free!(gws.d_w0); hip_free!(gws.d_w1); hip_free!(gws.d_w2); hip_free!(gws.d_out); hip_free!(gws.d_buf)
    hip_free!(gws.d_l0); hip_free!(gws.d_l1); hip_free!(gws.d_l2); hip_free!(gws.d_l3); hip_free!(gws.d_damp_lut)
    hip_free!(gws.d_red1); hip_free!(gws.d_red2); hip_free!(gws.d_occ_blocks)
    GC.gc(false)
end

function main()
    t0 = time()
    k23_modes = [
        ("baseline",    "baseline"),
        ("global_d",    "global_delta"),
        ("grouped",     "grouped"),
        ("parity_role", "parity_role"),
        ("gadget_role", "gadget_role"),
        ("per_ancilla", "per_ancilla"),
        ("all31",       "all_atoms"),
    ]
    c5_modes = [
        ("baseline",    "baseline"),
        ("global_d",    "global_delta"),
        ("grouped",     "grouped"),
        ("parity_role", "parity_role"),
        ("gadget_role", "gadget_role"),
        ("per_ancilla", "per_ancilla"),
    ]
    run_topo_m1("k23", k23_modes)
    run_topo_m1("c5",  c5_modes)
    @printf("\n=== STAGE 1 COMPLETE (total wall %.1f min) ===\n", (time() - t0) / 60.0)
end

main()
