#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/p0_1_run_80S_main.jl
#
# P0-1: Recompute Table I (closed-system 40-iter GRAPE) & Table II (open-system
# 3-channel Full MCWF with N_cond=256 + common-random-number paired seed +
# 4,096 shots) for BOTH K23 (7 modes x 2T = 14) and C5 (6 modes x 2T = 12) in
# the 87Rb 80S1/2 safe ground-state regime (a=6.50 um, Delta_end=20.0 MHz,
# tau_300K=203.71 us, f=0.25, gamma_deph=0.04 us^-1).
#
# Full per-run resume support. Writes strictly to runs_80S_safe/.
# =============================================================================

include(joinpath(@__DIR__, "common_80S.jl"))

function run_topo_p0_1(topo::String, in_dir::String, modes::Vector{Tuple{String,String}})
    println("\n=====================================================================")
    println("=== P0-1 [$topo] 87Rb 80S1/2 (a=6.50um, d_end=20MHz, tau=203.71us) ===")
    println("=====================================================================")
    prob = load_problem_80S(in_dir)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    role_json = joinpath(in_dir, "atom_roles.json")
    pulses_root = joinpath(DATA_80S_ROOT, "pulses_$(topo)")
    mcwf_root = joinpath(DATA_80S_ROOT, "mcwf_main")
    mkpath(pulses_root); mkpath(mcwf_root)

    atom_all = collect(1:prob.n)
    # Common Random Number (CRN) paired seed per (topology, T_max) for paired t-test!
    crn_seed_T2 = topo == "k23" ? 20268002 : 20268102
    crn_seed_T4 = topo == "k23" ? 20268004 : 20268104

    for (tag, mode) in modes
        for T_max in (2.0, 4.0)
            rname = "$(tag)_T$(Int(T_max))"
            pdir = joinpath(pulses_root, rname)
            csv_path, _ = optimize_and_save_80S(prob, gprob, gws, mode, T_max, pdir;
                                                role_json=role_json, max_iters=40, max_fun=65, resume=true)

            mcwf_json = joinpath(mcwf_root, "$(topo)_$(rname)_full_mcwf.json")
            shots_json = joinpath(mcwf_root, "$(topo)_$(rname)_full_mcwf_shots.json")
            if isfile(mcwf_json) && isfile(shots_json)
                println("  [SKIP MCWF] $mcwf_json already exists")
                continue
            end
            sched_m, delta_rad, _, _ = load_waveform_csv_80S(csv_path, prob, 0.025)
            seed = T_max <= 2.5 ? crn_seed_T2 : crn_seed_T4
            res = evaluate_open_system_gpu(
                gprob, prob, gws, sched_m, delta_rad, atom_all,
                TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed;
                save_shots=4096, shots_out_path=shots_json,
            )
            res["topology"] = topo
            res["run_name"] = rname
            res["mode"] = mode
            res["regime"] = "87Rb_80S1_2_a6.50um_d20MHz_tau203.71us"
            res["opt_emb_w"] = prob.opt_emb_w
            open(mcwf_json, "w") do io; write(io, to_json(res)); end
            @printf("  [MCWF N=256] %-18s | S=%.4f+-%.4f | P_j=%.4f+-%.4f | P_post=%.4f | wall=%.1fs\n",
                    rname, res["survival"], res["se_survival"],
                    res["P_emb_opt_joint"], res["se_P_emb_opt_joint"],
                    res["P_emb_opt_post"], res["total_wall_sec"])
            flush(stdout)
        end
    end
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
    run_topo_p0_1("k23", raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic", k23_modes)
    run_topo_p0_1("c5",  raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5",     c5_modes)
    @printf("\n=== P0-1 COMPLETE (total wall %.1f min) ===\n", (time() - t0) / 60.0)
end

main()
