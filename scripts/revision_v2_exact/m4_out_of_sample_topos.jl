#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m4_out_of_sample_topos.jl
#
# Stage 4: Out-of-Sample Large Topology Verification (topo3_large_turn,
# n=32 physical atoms, m=37 edges, D=3,452,389 [3.45M]) in the exact
# blockade-self-consistent v2_exact regime (a=5.60 um, Delta_end=16.0 MHz,
# Ising spin-centering c_tail=0.50), upgraded to N_cond=256 CRN-paired Full MCWF
# (matching main Table II precision, addressing Referee Point #1)!
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

function main()
    t0 = time()
    println("============================================================================")
    println("=== Stage 4: Out-of-Sample 3.45M-dim topo3_large_turn (N_cond=256 CRN) ===")
    println("============================================================================")
    prob, src_dir = load_problem_v2("topo3")
    role_json = joinpath(src_dir, "atom_roles.json")
    @printf("Loaded topo3_large_turn: n=%d, m=%d, D=%d (3.45M), opt_w=%d, n_opt=%d\n",
            prob.n, prob.m_emb, prob.D, prob.opt_emb_w, length(prob.opt_indices))

    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_all = collect(1:prob.n)
    T_max = 2.0
    crn_seed = 20269402

    # Note: for D=3.45M, K=40, q=1 (dt=0.05 us -> 41 states ~ 2.2 GB VRAM for GRAPE;
    # MCWF uses dt=0.025 us -> 80 history states ~ 4.4 GB VRAM, comfortably within 16 GB!).
    modes = [
        ("baseline",    "baseline"),
        ("grouped",     "grouped"),
        ("parity_role", "parity_role"),
        ("gadget_role", "gadget_role"),
        ("per_ancilla", "per_ancilla"),
    ]
    pulses_root = joinpath(DATA_V2_ROOT, "pulses_topo3")
    mkpath(pulses_root)
    rows = Dict{String,Any}[]

    for (tag, mode) in modes
        rname = "$(tag)_T2"
        pdir = joinpath(pulses_root, rname)
        csv_p = joinpath(pdir, "best_atom_detuning_MHz.csv")
        sum_p = joinpath(pdir, "run_summary.json")
        mkpath(pdir)

        atom_to_ch, ch_names = build_channel_map_v2(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                    coords=prob.coords, role_json=role_json)
        M = length(ch_names)
        sched_opt = build_schedule_v2(prob, T_max, 0.05; slice_dt=0.05) # 41 states = 2.2 GB VRAM
        K = sched_opt.K
        delta_rad = zeros(Float64, prob.n, K)
        if isfile(csv_p) && isfile(sum_p)
            _, delta_rad, _, _ = load_waveform_csv_v2(csv_p, prob, 0.05)
            println("  [SKIP opt] $pdir already exists")
        else
            if M > 0
                nvars = M * K
                all_psis = [hip_alloc(ComplexF64, prob.D) for _ in 1:(K * sched_opt.q + 1)]
                d_phi = hip_alloc(ComplexF64, prob.D); d_chi = hip_alloc(ComplexF64, prob.D); d_gk = hip_alloc(Float64, prob.D)
                lower = fill(-2π * 10.0, nvars); upper = fill(2π * 10.0, nvars)
                bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))
                opt = L_BFGS_B(nvars, 10)
                bc = Inf; bu = zeros(Float64, M, K)
                cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()
                function fg(x::Vector{Float64})
                    haskey(cache, x) && return (cache[x][1], copy(cache[x][2]))
                    um = reshape(copy(x), M, K)
                    res = evaluate_fg_gpu(gprob, sched_opt, um, atom_to_ch, 0.01/M, gws, all_psis, d_phi, d_chi, d_gk)
                    gv = vec(res.grad_u)
                    if res.total_cost < bc; bc = res.total_cost; bu .= um; end
                    cache[copy(x)] = (res.total_cost, copy(gv))
                    return res.total_cost, gv
                end
                t_o = time()
                opt(fg, zeros(Float64, nvars), bounds; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=35, maxfun=55)
                for v in all_psis; hip_free!(v); end; hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk); GC.gc(false)
                for s in 1:K, a in 1:prob.n
                    ch = atom_to_ch[a]
                    delta_rad[a, s] = ch > 0 ? sched_opt.win[s] * bu[ch, s] : 0.0
                end
                @printf("  [OPT DONE 3.45M] %-18s | M=%2d | opt_wall=%.1fs\n", rname, M, time()-t_o)
            end
            save_waveform_csv_v2(csv_p, prob, sched_opt, delta_rad)
        end

        sched_fine = build_schedule_v2(prob, T_max, 0.0125; slice_dt=0.05)
        rf = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
        open(sum_p, "w") do io
            write(io, to_json(Dict("mode"=>mode, "n_channels"=>M==0 ? 2 : M, "fine_grid_P_emb_opt"=>rf["P_emb_opt_joint"])))
        end
        sched_m = build_schedule_v2(prob, T_max, 0.025; slice_dt=0.05)
        rm = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_m, delta_rad, atom_all,
                                             TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, crn_seed)
        @printf("  [3.45M MCWF N=256] %-16s (%2dch) | fine=%6.2f%% | S=%5.2f%%+-%4.2f%% | P_j=%6.2f%%+-%4.2f%% | P_post=%6.2f%% | %.1fs\n",
                rname, M==0 ? 2 : M, 100*rf["P_emb_opt_joint"], 100*rm["survival"], 100*rm["se_survival"],
                100*rm["P_emb_opt_joint"], 100*rm["se_P_emb_opt_joint"], 100*rm["P_emb_opt_post"], rm["total_wall_sec"])
        flush(stdout)
        push!(rows, Dict("mode"=>mode, "n_channels"=>M==0 ? 2 : M,
                         "fine_P_opt"=>rf["P_emb_opt_joint"], "mcwf"=>rm))
    end

    out_json = joinpath(RESULTS_V2_DIR, "m4_out_of_sample_topo3_3p45M.json")
    open(out_json, "w") do io
        write(io, to_json(Dict(
            "regime" => "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50",
            "topology" => "topo3_large_turn", "n_emb" => prob.n, "m_emb" => prob.m_emb,
            "D" => prob.D, "T_max_us" => T_max, "n_cond_traj" => 256,
            "total_wall_min" => round((time()-t0)/60.0; digits=2), "rows" => rows,
        )))
    end
    println("\nSaved:", out_json)
end

main()
