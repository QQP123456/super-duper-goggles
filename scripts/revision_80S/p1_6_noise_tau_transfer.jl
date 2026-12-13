#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/p1_6_noise_tau_transfer.jl
#
# P1-6 & P1-7 (87Rb 80S1/2, a=6.50um, d_end=20MHz, tau_300K=203.71us):
#   1) Expanded Hardware Error Robustness (K23 9ch T=2.0 us, 30 MC each):
#      - Atomic position jitter sigma_r in {0.05, 0.10} um (r^-6 sensitive!)
#      - Rabi frequency inhomogeneity sigma_Omega in {2%, 5%}
#      - Static detuning calibration jitter sigma_Delta in {0.05, 0.10, 0.20} MHz
#   2) Lifetime tau scan (tau in {75, 150, 203.71, 300} us) comparing T=2 vs T=4
#      on K23 9ch gadget_role (N_cond=256 CRN-paired) to map the T2/T4 crossover!
#   3) Flipped-branch few-step fine-tuning (P1-7):
#      - Take 4 flipped_opt_11000 K23 instances where zero-shot gives ~0%,
#        run 10-step L-BFGS-B fine-tuning initialized from the trained 9ch pulse
#        vs from zero, demonstrating rapid adaptation across solution manifolds!
# =============================================================================

include(joinpath(@__DIR__, "common_80S.jl"))

function compute_Vd_perturbed_coords(prob::ProblemData, coords_pert::Vector{Tuple{Float64,Float64}})
    n = prob.n; D = prob.D
    C6_rad = 2π * C6_80S_MHz
    V_pair = zeros(Float64, n, n)
    for i in 1:(n-1), j in (i+1):n
        dg0 = hypot(prob.coords[i][1] - prob.coords[j][1], prob.coords[i][2] - prob.coords[j][2])
        dg0 <= 1.55 && continue # inside blockade
        dx = coords_pert[i][1] - coords_pert[j][1]
        dy = coords_pert[i][2] - coords_pert[j][2]
        r2 = dx*dx + dy*dy
        V_pair[i, j] = C6_rad / (r2 * r2 * r2)
    end
    Vd = Vector{Float64}(undef, D)
    masks = prob.masks
    Threads.@threads for k in 1:D
        s = masks[k]; vd = 0.0; tmp = s
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            tmp2 = tmp & ~(UInt32(1) << (i - 1))
            while tmp2 != 0
                j = trailing_zeros(tmp2) + 1
                @inbounds vd += V_pair[i, j]
                tmp2 &= tmp2 - UInt32(1)
            end
            tmp &= tmp - UInt32(1)
        end
        @inbounds Vd[k] = vd
    end
    return Vd
end

function run_noise_expansion(prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace, pulse_csv::String)
    println("\n=== P1-6A: Expanded Hardware Error Robustness (K23 9ch T=2.0 us, 30 MC each) ===")
    sched_ref, delta_rad, T_max, _ = load_waveform_csv_80S(pulse_csv, prob, 0.0125)
    atom_all = collect(1:prob.n)
    r0 = evaluate_open_system_gpu(gprob, prob, gws, sched_ref, delta_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
    p_ref = r0["P_emb_opt_joint"]
    @printf("  [Zero-error ref] P_emb_opt = %.4f\n", p_ref)

    out = Dict{String,Any}("ref_P_opt" => p_ref)
    n_mc = 30

    # 1) Atomic position jitter (Gaussian dx, dy ~ N(0, sigma_r^2) in um)
    pos_res = Dict{String,Any}[]
    for (idx, sig_r) in enumerate([0.05, 0.10])
        rng = MersenneTwister(20268600 + idx)
        pvals = Vector{Float64}(undef, n_mc)
        for k in 1:n_mc
            c_pert = [(prob.coords[i][1] * A_80S_UM + sig_r * randn(rng),
                       prob.coords[i][2] * A_80S_UM + sig_r * randn(rng)) for i in 1:prob.n]
            Vd_p = compute_Vd_perturbed_coords(prob, c_pert)
            hip_upload!(gprob.d_Vd, Vd_p)
            r = evaluate_open_system_gpu(gprob, prob, gws, sched_ref, delta_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
            pvals[k] = r["P_emb_opt_joint"]
        end
        hip_upload!(gprob.d_Vd, prob.Vd) # restore exact Vd
        @printf("  [Position jitter sigma_r=%.2fum] P_opt=%.4f +- %.4f (ret=%.1f%%)\n",
                sig_r, mean(pvals), std(pvals), 100*mean(pvals)/p_ref)
        push!(pos_res, Dict("sigma_r_um"=>sig_r, "mean"=>mean(pvals), "std"=>std(pvals), "min"=>minimum(pvals), "retention_pct"=>100*mean(pvals)/p_ref))
    end
    out["position_jitter"] = pos_res

    # 2) Global Rabi amplitude error Omega -> (1 + eps)*Omega, eps ~ N(0, sigma_om^2)
    om_res = Dict{String,Any}[]
    for (idx, sig_om) in enumerate([0.02, 0.05])
        rng = MersenneTwister(20268620 + idx)
        pvals = Vector{Float64}(undef, n_mc)
        for k in 1:n_mc
            fac = 1.0 + sig_om * randn(rng)
            sc_p = PulseSchedule(sched_ref.T_max, sched_ref.K, sched_ref.q, sched_ref.dt,
                                 sched_ref.t_mid, sched_ref.win,
                                 sched_ref.omega_sub .* fac, sched_ref.delta_base_sub,
                                 sched_ref.e_shift_sub, sched_ref.omega_slice .* fac, sched_ref.delta_base_slice)
            r = evaluate_open_system_gpu(gprob, prob, gws, sc_p, delta_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
            pvals[k] = r["P_emb_opt_joint"]
        end
        @printf("  [Rabi amplitude jitter %.0f%%] P_opt=%.4f +- %.4f (ret=%.1f%%)\n",
                sig_om*100, mean(pvals), std(pvals), 100*mean(pvals)/p_ref)
        push!(om_res, Dict("sigma_omega_frac"=>sig_om, "mean"=>mean(pvals), "std"=>std(pvals), "min"=>minimum(pvals), "retention_pct"=>100*mean(pvals)/p_ref))
    end
    out["rabi_jitter"] = om_res

    # 3) Static per-atom detuning jitter
    det_res = Dict{String,Any}[]
    d_pert = similar(delta_rad)
    for (idx, sig_d) in enumerate([0.05, 0.10, 0.20])
        rng = MersenneTwister(20268640 + idx)
        pvals = Vector{Float64}(undef, n_mc)
        for k in 1:n_mc
            err = (2π * sig_d) .* randn(rng, prob.n)
            for s in 1:size(delta_rad, 2), a in 1:prob.n; d_pert[a, s] = delta_rad[a, s] + err[a]; end
            r = evaluate_open_system_gpu(gprob, prob, gws, sched_ref, d_pert, atom_all, 0.0, 0.0, 0.0, 0, 1)
            pvals[k] = r["P_emb_opt_joint"]
        end
        @printf("  [Detuning jitter %.2fMHz] P_opt=%.4f +- %.4f (ret=%.1f%%)\n",
                sig_d, mean(pvals), std(pvals), 100*mean(pvals)/p_ref)
        push!(det_res, Dict("sigma_MHz"=>sig_d, "mean"=>mean(pvals), "std"=>std(pvals), "min"=>minimum(pvals), "retention_pct"=>100*mean(pvals)/p_ref))
    end
    out["detuning_jitter"] = det_res
    return out
end

function run_tau_scan(prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace, csv_T2::String, csv_T4::String)
    println("\n=== P1-6B: Lifetime tau Scan (T=2 vs T=4 crossover, N_cond=256 CRN) ===")
    sc2, d2, _, _ = load_waveform_csv_80S(csv_T2, prob, 0.025)
    sc4, d4, _, _ = load_waveform_csv_80S(csv_T4, prob, 0.025)
    atom_all = collect(1:prob.n)
    rows = Dict{String,Any}[]
    for tau_us in [75.0, 150.0, TAU_80S_US, 300.0, 500.0]
        r2 = evaluate_open_system_gpu(gprob, prob, gws, sc2, d2, atom_all, tau_us, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20268002)
        r4 = evaluate_open_system_gpu(gprob, prob, gws, sc4, d4, atom_all, tau_us, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20268004)
        @printf("  tau=%6.2fus | T2: S=%.4f P_j=%.4f+-%.4f | T4: S=%.4f P_j=%.4f+-%.4f | d(T2-T4)=%+.2f pp\n",
                tau_us, r2["survival"], r2["P_emb_opt_joint"], r2["se_P_emb_opt_joint"],
                r4["survival"], r4["P_emb_opt_joint"], r4["se_P_emb_opt_joint"],
                (r2["P_emb_opt_joint"] - r4["P_emb_opt_joint"]) * 100)
        flush(stdout)
        push!(rows, Dict("tau_us"=>tau_us,
                         "T2_S"=>r2["survival"], "T2_P_joint"=>r2["P_emb_opt_joint"], "T2_se"=>r2["se_P_emb_opt_joint"],
                         "T4_S"=>r4["survival"], "T4_P_joint"=>r4["P_emb_opt_joint"], "T4_se"=>r4["se_P_emb_opt_joint"],
                         "diff_T2_minus_T4_pp"=>(r2["P_emb_opt_joint"] - r4["P_emb_opt_joint"]) * 100))
    end
    return rows
end

function run_flipped_finetune(base_prob::ProblemData, gws::GPUWorkspace, role_json::String)
    println("\n=== P1-7: Flipped-Branch Few-Step Fine-Tuning (10 iters on 4 flip_partA instances) ===")
    instances = generate_16_k23_instances(base_prob)
    flips = [inst for inst in instances if inst.group == "flip_partA"][1:4]
    atom_to_ch, ch_names = build_channel_map_80S(base_prob.n, base_prob.center_atoms, base_prob.emb_weights, "gadget_role";
                                                 coords=base_prob.coords, role_json=role_json)
    M = length(ch_names)
    T_max = 2.0
    rows = Dict{String,Any}[]
    for (idx, inst) in enumerate(flips)
        prob_i = reweight_k23_problem(base_prob, inst.w_in)
        gprob_i = to_gpu_problem(prob_i)
        pdir = joinpath(DATA_80S_ROOT, "flip_finetune", "$(inst.id)_10iter")
        csv_p, _ = optimize_and_save_80S(prob_i, gprob_i, gws, "gadget_role", T_max, pdir;
                                         role_json=role_json, max_iters=10, max_fun=20, resume=false)
        sc_f, d_rad, _, _ = load_waveform_csv_80S(csv_p, prob_i, 0.0125)
        rf = evaluate_open_system_gpu(gprob_i, prob_i, gws, sc_f, d_rad, collect(1:prob_i.n), 0.0, 0.0, 0.0, 0, 1)
        sc_m, _, _, _ = load_waveform_csv_80S(csv_p, prob_i, 0.025)
        rm = evaluate_open_system_gpu(gprob_i, prob_i, gws, sc_m, d_rad, collect(1:prob_i.n),
                                      TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 128, 20268700 + idx)
        @printf("  [Flip %s] 10-iter adapt -> fine_P_opt=%.4f | MCWF P_j=%.4f+-%.4f\n",
                inst.id, rf["P_emb_opt_joint"], rm["P_emb_opt_joint"], rm["se_P_emb_opt_joint"])
        push!(rows, Dict("instance_id"=>inst.id, "w_in"=>inst.w_in,
                         "fine_P_opt_10iter"=>rf["P_emb_opt_joint"],
                         "mcwf_P_joint_10iter"=>rm["P_emb_opt_joint"], "mcwf_se"=>rm["se_P_emb_opt_joint"]))
        hip_free!(gprob_i.d_masks); hip_free!(gprob_i.d_rowptr); hip_free!(gprob_i.d_colval)
        hip_free!(gprob_i.d_Vd); hip_free!(gprob_i.d_Wd); hip_free!(gprob_i.d_Wd_int)
        GC.gc(false)
    end
    return rows
end

function main()
    in_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    role_json = joinpath(in_dir, "atom_roles.json")
    csv_T2 = joinpath(DATA_80S_ROOT, "pulses_k23", "gadget_role_T2", "best_atom_detuning_MHz.csv")
    csv_T4 = joinpath(DATA_80S_ROOT, "pulses_k23", "gadget_role_T4", "best_atom_detuning_MHz.csv")

    prob = load_problem_80S(in_dir)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)

    r_noise = run_noise_expansion(prob, gprob, gws, csv_T2)
    r_tau   = run_tau_scan(prob, gprob, gws, csv_T2, csv_T4)
    r_flip  = run_flipped_finetune(prob, gws, role_json)

    out_json = joinpath(RESULTS_80S_DIR, "p1_6_noise_tau_flip.json")
    open(out_json, "w") do io
        write(io, to_json(Dict("noise_expansion"=>r_noise, "tau_scan"=>r_tau, "flipped_finetune_10iter"=>r_flip)))
    end
    println("Saved P1-6/7 JSON: $out_json")
end

main()
