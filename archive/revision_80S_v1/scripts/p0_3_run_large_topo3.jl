#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/p0_3_run_large_topo3.jl
#
# P0-3: Prospective Validation on Brand-New Large Non-UDG Topology
#   Topology: topo3_large_turn (n_emb = 32, m_emb = 37, D = 3,452,389 -- 15.8x
#             larger Hilbert space than K23/C5! ~5.2 GB VRAM on RX 9070 XT)
#   Pre-registered prediction:
#     Contains Turn + BranchFix + Cross{true} + TCon -> baseline & 2ch grouped
#     and 6ch parity_role will struggle, while zero-modification auto-classified
#     10ch gadget_role will jump sharply toward the 27ch per_ancilla upper bound!
#
# Regime: 87Rb 80S1/2 (a=6.50 um, Delta_end=20.0 MHz, tau_300K=203.71 us)
# Budget: T=2.0 us, 35-iter L-BFGS-B (maxfun=55) + N_cond=128 CRN-paired MCWF.
# =============================================================================

include(joinpath(@__DIR__, "common_80S.jl"))

function main()
    t0 = time()
    in_dir = joinpath(DATA_80S_ROOT, "topo3_large_turn")
    role_json = joinpath(in_dir, "atom_roles.json")
    pulses_root = joinpath(DATA_80S_ROOT, "pulses_topo3")
    mcwf_root = joinpath(DATA_80S_ROOT, "mcwf_topo3")
    mkpath(pulses_root); mkpath(mcwf_root)

    println("==========================================================================")
    println("=== P0-3 Prospective 3.45M-dim Validation: topo3_large_turn on RX 9070 XT ===")
    println("==========================================================================")
    prob = load_problem_80S(in_dir)
    @printf("Loaded topo3_large_turn: n=%d, m=%d, D=%d (%.2fM), opt_emb_w=%d, n_opt=%d\n",
            prob.n, prob.m_emb, prob.D, prob.D/1e6, prob.opt_emb_w, length(prob.opt_indices))
    flush(stdout)

    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_all = collect(1:prob.n)
    T_max = 2.0
    crn_seed = 20268302

    modes = [
        ("baseline",    "baseline"),
        ("grouped",     "grouped"),
        ("parity_role", "parity_role"),
        ("gadget_role", "gadget_role"),
        ("per_ancilla", "per_ancilla"),
    ]

    summary_rows = Dict{String,Any}[]
    for (tag, mode) in modes
        rname = "$(tag)_T2"
        pdir = joinpath(pulses_root, rname)
        csv_path, sum_path = optimize_and_save_80S(prob, gprob, gws, mode, T_max, pdir;
                                                   role_json=role_json, max_iters=35, max_fun=55, resume=true)
        # Read fine_P_opt from run_summary.json
        stxt = read(sum_path, String)
        mf = match(r"\"fine_grid_P_emb_opt\"\s*:\s*([0-9eE.+\-]+)", stxt)
        mc = match(r"\"n_channels\"\s*:\s*([0-9]+)", stxt)
        fine_p = parse(Float64, mf.captures[1])
        n_ch = parse(Int, mc.captures[1])

        mcwf_json = joinpath(mcwf_root, "topo3_$(rname)_full_mcwf.json")
        if isfile(mcwf_json)
            println("  [SKIP MCWF] $mcwf_json")
            mtxt = read(mcwf_json, String)
            ms = parse(Float64, match(r"\"survival\"\s*:\s*([0-9eE.+\-]+)", mtxt).captures[1])
            mj = parse(Float64, match(r"\"P_emb_opt_joint\"\s*:\s*([0-9eE.+\-]+)", mtxt).captures[1])
            mse = parse(Float64, match(r"\"se_P_emb_opt_joint\"\s*:\s*([0-9eE.+\-]+)", mtxt).captures[1])
            mp = parse(Float64, match(r"\"P_emb_opt_post\"\s*:\s*([0-9eE.+\-]+)", mtxt).captures[1])
            push!(summary_rows, Dict("mode"=>mode, "n_channels"=>n_ch, "fine_P_opt"=>fine_p,
                                     "survival"=>ms, "P_joint"=>mj, "se_P_joint"=>mse, "P_post"=>mp))
            continue
        end
        sched_m, delta_rad, _, _ = load_waveform_csv_80S(csv_path, prob, 0.025)
        res = evaluate_open_system_gpu(
            gprob, prob, gws, sched_m, delta_rad, atom_all,
            TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 128, crn_seed
        )
        res["topology"] = "topo3_large_turn"
        res["run_name"] = rname
        res["mode"] = mode
        res["n_channels"] = n_ch
        res["fine_P_opt"] = fine_p
        res["D"] = prob.D
        open(mcwf_json, "w") do io; write(io, to_json(res)); end
        @printf("  [3.45M MCWF N=128] %-15s (%2dch) | fine=%.4f | S=%.4f+-%.4f | P_j=%.4f+-%.4f | P_post=%.4f | wall=%.1fs\n",
                rname, n_ch, fine_p, res["survival"], res["se_survival"],
                res["P_emb_opt_joint"], res["se_P_emb_opt_joint"], res["P_emb_opt_post"], res["total_wall_sec"])
        flush(stdout)
        push!(summary_rows, Dict("mode"=>mode, "n_channels"=>n_ch, "fine_P_opt"=>fine_p,
                                 "survival"=>res["survival"], "se_survival"=>res["se_survival"],
                                 "P_joint"=>res["P_emb_opt_joint"], "se_P_joint"=>res["se_P_emb_opt_joint"],
                                 "P_post"=>res["P_emb_opt_post"]))
    end

    out_json = joinpath(RESULTS_80S_DIR, "p0_3_large_topo3_3p45M.json")
    open(out_json, "w") do io
        write(io, to_json(Dict("topology"=>"topo3_large_turn", "n_emb"=>prob.n, "m_emb"=>prob.m_emb,
                               "D"=>prob.D, "opt_emb_w"=>prob.opt_emb_w, "T_max_us"=>T_max,
                               "total_wall_min"=>round((time()-t0)/60; digits=2), "rows"=>summary_rows)))
    end
    @printf("\n=== P0-3 3.45M-dim COMPLETE! Saved %s (wall %.1f min) ===\n", out_json, (time()-t0)/60)
end

main()
