#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/audit_and_stamp_v2_fingerprints.jl
#
# Numerically audits all 26 existing Stage-1 (m1) v2_exact runs on GPU:
#   - Computes exact SHA-256 of each `best_atom_detuning_MHz.csv` and `problem_sha256`
#   - Re-evaluates fine-grid unitary P_emb_opt (dt=0.0125) and exact no-jump
#     damped (P0_nojump, P_opt_nojump_post) (dt=0.025) from the CSV on disk
#   - Writes `results/revision_v2_exact/_m1_fingerprint_audit.json` so Python
#     `stamp_v2_fingerprints.py` can cross-check against existing `run_summary.json`,
#     `full_mcwf.json`, and `full_mcwf_shots.json` and stamp SHA-256 ONLY if
#     all numerical values agree within 1e-6!
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

function audit_topo(topo::String, runs::Vector{Tuple{String,String}})
    prob, _ = load_problem_v2(topo)
    prob_fp = problem_fingerprint(prob, REGIME_V2_EXACT)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_all = collect(1:prob.n)
    gamma_eff = (1.0 / TAU_80S_US) + GAMMA_DEPH_80S
    d_psi = hip_alloc(ComplexF64, prob.D)

    out_rows = Dict{String,Any}[]
    for (rname, mode) in runs
        csv_path = joinpath(DATA_V2_ROOT, "pulses_$(topo)", rname, "best_atom_detuning_MHz.csv")
        pulse_sha = file_sha256(csv_path)

        # 1. Fine-grid unitary P_emb_opt (dt = 0.0125)
        sched_f, dr_f, T_max, _ = load_waveform_csv_v2(csv_path, prob, 0.0125)
        r_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_f, dr_f, atom_all, 0.0, 0.0, 0.0, 0, 1)

        # 2. Exact no-jump damped evolution (dt = 0.025, matching MCWF P0_nojump & P_opt_nojump_post)
        sched_m, dr_m, _, _ = load_waveform_csv_v2(csv_path, prob, 0.025)
        hip_upload!(gws.d_damp_lut, make_damp_lut_cpu(gamma_eff, sched_m.dt))
        hip_set_unit_state!(d_psi)
        for s in 1:sched_m.K
            upload_luts!(gws, @view(dr_m[:, s]), atom_all, prob.n)
            for r in 1:sched_m.q
                step_substep_damped_gpu!(d_psi, gprob, sched_m, s, r, gws)
            end
        end
        obs0 = calc_final_obs_gpu(d_psi, gprob, gws)
        hip_upload!(gws.d_damp_lut, ones(Float64, 32))

        push!(out_rows, Dict{String,Any}(
            "topology" => topo,
            "run_name" => rname,
            "mode" => mode,
            "T_max_us" => T_max,
            "pulse_csv_sha256" => pulse_sha,
            "problem_sha256" => prob_fp,
            "recomputed_fine_P_opt" => r_fine["P_emb_opt_joint"],
            "recomputed_P0_nojump" => obs0.norm2,
            "recomputed_P_opt_nojump_post" => obs0.p_opt,
        ))
        @printf("  [AUDIT] %-3s %-16s | sha=%s | fine=%.6f | P0=%.6f | p0_post=%.6f\n",
                topo, rname, pulse_sha[1:12], r_fine["P_emb_opt_joint"], obs0.norm2, obs0.p_opt)
        flush(stdout)
    end

    hip_free!(d_psi)
    hip_free!(gprob.d_masks); hip_free!(gprob.d_rowptr); hip_free!(gprob.d_colval)
    hip_free!(gprob.d_Vd); hip_free!(gprob.d_Wd); hip_free!(gprob.d_Wd_int)
    hip_free!(gws.d_w0); hip_free!(gws.d_w1); hip_free!(gws.d_w2); hip_free!(gws.d_out); hip_free!(gws.d_buf)
    hip_free!(gws.d_l0); hip_free!(gws.d_l1); hip_free!(gws.d_l2); hip_free!(gws.d_l3); hip_free!(gws.d_damp_lut)
    hip_free!(gws.d_red1); hip_free!(gws.d_red2); hip_free!(gws.d_occ_blocks)
    GC.gc(false)
    return out_rows
end

function main()
    t0 = time()
    k23_runs = [
        ("baseline_T2", "baseline"), ("global_d_T2", "global_delta"), ("grouped_T2", "grouped"),
        ("parity_role_T2", "parity_role"), ("gadget_role_T2", "gadget_role"), ("per_ancilla_T2", "per_ancilla"), ("all31_T2", "all_atoms"),
        ("baseline_T4", "baseline"), ("global_d_T4", "global_delta"), ("grouped_T4", "grouped"),
        ("parity_role_T4", "parity_role"), ("gadget_role_T4", "gadget_role"), ("per_ancilla_T4", "per_ancilla"), ("all31_T4", "all_atoms"),
    ]
    c5_runs = [
        ("baseline_T2", "baseline"), ("global_d_T2", "global_delta"), ("grouped_T2", "grouped"),
        ("parity_role_T2", "parity_role"), ("gadget_role_T2", "gadget_role"), ("per_ancilla_T2", "per_ancilla"),
        ("baseline_T4", "baseline"), ("global_d_T4", "global_delta"), ("grouped_T4", "grouped"),
        ("parity_role_T4", "parity_role"), ("gadget_role_T4", "gadget_role"), ("per_ancilla_T4", "per_ancilla"),
    ]
    rows = vcat(audit_topo("k23", k23_runs), audit_topo("c5", c5_runs))
    out_path = joinpath(RESULTS_V2_DIR, "_m1_fingerprint_audit.json")
    write_json_atomic(out_path, Dict{String,Any}(
        "regime" => REGIME_V2_EXACT,
        "pipeline_version" => PIPELINE_VERSION_V2,
        "n_runs" => length(rows),
        "rows" => rows,
        "wall_sec" => round(time() - t0; digits=2),
    ))
    @printf("Audit complete in %.2fs -> %s\n", time() - t0, out_path)
end

main()
