#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m5c_winknot_closedloop.jl
#
# Clean, Damping-Isolated, Budget-Matched Simulated Shot-Based Closed-Loop
# Benchmark: Critical-Window Localized Basis (WinKnot) vs Global CRAB
# under Progressive Adaptive-alpha CVaR-CMA-ES (v2_exact).
#
# Simulation Notice:
#   Bitstring shots (1,024 shots/eval) are sampled via the Born rule from GPU
#   statevector evolution (zero gradient, zero answer access, zero statevector
#   passed to the optimizer; simulated shot-based closed-loop, NOT physical
#   neutral-atom hardware execution).
#
# Audit Remediations Applied (r2):
#   1. Damping LUT Isolation: `eval_shot_cvar_adaptive!` explicitly uploads
#      unit damping (`ones(Float64, 32)`) before every unitary shot-sampling
#      evolution, AND all open-system MCWF evaluations run strictly AFTER
#      both CMA-ES stages finish (eliminating the Stage-2 Gen-1 stale MCWF
#      damping leak).
#   2. Strict Budget-Matched & Multi-Seed Comparison: Both `WinKnot` and `CRAB`
#      run under identical budgets (S1: B=2, 20x45 = 900 evals; S2: B=4,
#      24x70 = 1,680 evals; total 2,580 evals x 1,024 shots), identical
#      hyperparameters, identical RNG seeds, plus logged S2 gen=7 (1,068-eval)
#      milestone for direct alignment with `m5` (1,060 evals).
#   3. Full Atomic Per-Run Provenance: Zero hardcoded constants and zero
#      partial overwrites of `m5c_winknot_closedloop.json`. Every run saves
#      complete `best_theta`, `history`, `mcwf`, seeds, and metadata atomically
#      to `results/revision_v2_exact/m5c_runs/<run_id>.json`. Run
#      `merge_m5c_runs.py` to validate and publish the combined summary JSON.
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

const SIMULATION_NOTICE = "Simulated shot-based closed-loop: 1,024 bitstring shots per evaluation are drawn via Born-rule sampling from GPU statevector evolution (not physical neutral-atom hardware execution)."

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

function basis_theta_to_delta_rad(th::Matrix{Float64}, Phi::Matrix{Float64},
                                  sched::PulseSchedule, atom_to_ch::Vector{Int}, n::Int)
    u_mat = th * Phi
    K = sched.K
    delta_rad = zeros(Float64, n, K)
    @inbounds for s in 1:K
        w = sched.win[s]
        for a in 1:n
            ch = atom_to_ch[a]
            if ch > 0; delta_rad[a, s] = w * u_mat[ch, s]; end
        end
    end
    return delta_rad
end

function sample_shots_weights!(d_psi::HipBuf{ComplexF64}, prob::ProblemData,
                               n_shots::Int, rng::AbstractRNG, shot_buf::Vector{Float64},
                               cdf::Vector{Float64})
    h_cur = hip_to_host(d_psi)
    D = prob.D
    acc = 0.0
    @inbounds for i in 1:D
        acc += abs2(h_cur[i])
        cdf[i] = acc
    end
    @inbounds for k in 1:n_shots
        u = rand(rng) * acc
        idx = min(searchsortedfirst(cdf, u), D)
        shot_buf[k] = Float64(prob.Wd_int[idx])
    end
    sort!(shot_buf; rev=true)
    return shot_buf
end

function eval_shot_cvar_adaptive!(d_psi::HipBuf{ComplexF64}, theta_vec::Vector{Float64},
                                  M::Int, B::Int, Phi::Matrix{Float64},
                                  prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                                  sched::PulseSchedule, atom_to_ch::Vector{Int}, atom_all::Vector{Int},
                                  n_shots::Int, alpha::Float64, rng::AbstractRNG,
                                  shot_buf::Vector{Float64}, cdf::Vector{Float64},
                                  unit_damp::Vector{Float64})
    th = reshape(theta_vec, M, B)
    delta_rad = basis_theta_to_delta_rad(th, Phi, sched, atom_to_ch, prob.n)
    # Explicitly guarantee unit damping LUT on every unitary shot-sampling call
    hip_upload!(gws.d_damp_lut, unit_damp)
    hip_set_unit_state!(d_psi)
    for s in 1:sched.K
        upload_luts!(gws, @view(delta_rad[:, s]), atom_all, prob.n)
        for r in 1:sched.q; step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws); end
    end
    sample_shots_weights!(d_psi, prob, n_shots, rng, shot_buf, cdf)
    k_top = max(1, round(Int, alpha * n_shots))
    cvar = mean(@view(shot_buf[1:k_top]))
    w_max_obs = shot_buf[1]
    return cvar, w_max_obs
end

function run_adaptive_cvar_cmaes(eval_fn::Function, x0::Vector{Float64}, sigma0::Float64;
                                 popsize::Int, max_gens::Int, alpha_init::Float64=0.05,
                                 lo::Float64=-7.0, hi::Float64=7.0, rng::AbstractRNG,
                                 diag_fn=nothing, stage_label::String="",
                                 extra_log_gens::Set{Int}=Set{Int}(),
                                 eval_offset::Int=0)
    N = length(x0); lam = popsize; mu = lam ÷ 2
    raw_w = [log(mu + 0.5) - log(i) for i in 1:mu]
    weights = raw_w ./ sum(raw_w); mu_eff = 1.0 / sum(weights .^ 2)
    cc = (4.0 + mu_eff/N) / (N + 4.0 + 2.0*mu_eff/N)
    cs = (mu_eff + 2.0) / (N + mu_eff + 5.0)
    c1 = 2.0 / ((N + 1.3)^2 + mu_eff)
    cmu = min(1.0 - c1, 2.0*(mu_eff - 2.0 + 1.0/mu_eff) / ((N + 2.0)^2 + mu_eff))
    damps = 1.0 + 2.0*max(0.0, sqrt((mu_eff-1.0)/(N+1.0)) - 1.0) + cs
    chiN = sqrt(N)*(1.0 - 1.0/(4.0*N) + 1.0/(21.0*N^2))

    m = copy(x0); sigma = sigma0
    pc = zeros(Float64, N); ps = zeros(Float64, N)
    C = Matrix{Float64}(I, N, N); Bmat = Matrix{Float64}(I, N, N); Dvec = ones(Float64, N)
    alpha = alpha_init
    w_record_seen = -Inf
    hist = Dict{String,Any}[]
    milestones = Dict{String,Any}()
    t0 = time()

    for gen in 1:max_gens
        ys = Vector{Vector{Float64}}(undef, lam)
        fs = Vector{Float64}(undef, lam)
        for k in 1:lam
            z = randn(rng, N)
            y = Bmat * (Dvec .* z)
            x = clamp.(m .+ sigma .* y, lo, hi)
            ys[k] = (x .- m) ./ max(sigma, 1e-12)
            cvar, w_obs = eval_fn(x, alpha)
            fs[k] = cvar
            if w_obs > w_record_seen; w_record_seen = w_obs; end
        end
        ord = sortperm(fs; rev=true)
        y_w = sum(weights[i] .* ys[ord[i]] for i in 1:mu)
        m .= clamp.(m .+ sigma .* y_w, lo, hi)

        invsqrt_yw = Bmat * ((Bmat' * y_w) ./ Dvec)
        ps .= (1.0 - cs).*ps .+ sqrt(cs*(2.0-cs)*mu_eff).*invsqrt_yw
        ps_norm = norm(ps)
        hsig = ps_norm / sqrt(1.0 - (1.0-cs)^(2*gen)) < (1.4 + 2.0/(N+1.0))*chiN ? 1.0 : 0.0
        pc .= (1.0 - cc).*pc .+ hsig*sqrt(cc*(2.0-cc)*mu_eff).*y_w
        C_mu = sum(weights[i] .* (ys[ord[i]] * ys[ord[i]]') for i in 1:mu)
        c1a = c1*(1.0 - (1.0-hsig)*cc*(2.0-cc))
        C .= (1.0 - c1a - cmu).*C .+ c1.*(pc*pc') .+ cmu.*C_mu
        C .= 0.5.*(C .+ C')
        sigma = clamp(sigma * exp((cs/damps)*(ps_norm/chiN - 1.0)), 0.04, 3.0)
        ev = eigen(Symmetric(C)); Dvec .= sqrt.(max.(ev.values, 1e-10)); Bmat .= ev.vectors

        # Answer-blind adaptive-alpha widening: uses ONLY observed max shot weight
        med_elite_cvar = mean([fs[ord[i]] for i in 1:min(3, mu)])
        if med_elite_cvar >= w_record_seen - 0.15 && alpha < 0.85
            alpha = min(0.85, round(alpha + 0.10; digits=2))
            @printf("  [%s gen %2d] Adaptive-alpha widened -> alpha=%.2f (obs_max=%.0f, elite_cvar=%.2f)\n",
                    stage_label, gen, alpha, w_record_seen, med_elite_cvar)
        end

        if gen == 1 || gen % 5 == 0 || gen == max_gens || (gen in extra_log_gens)
            dinfo = diag_fn(m)
            cum_evals = eval_offset + gen * lam
            @printf("  [%s gen %2d/%2d | %4d evals (cum %4d)] alpha=%.2f sigma=%.3f | best_CVaR=%.2f | mean_exact_P_opt=%.4f | %.1fs\n",
                    stage_label, gen, max_gens, gen*lam, cum_evals, alpha, sigma, fs[ord[1]], dinfo["P_emb_opt_joint"], time()-t0)
            flush(stdout)
            entry = Dict{String,Any}(
                "stage" => stage_label, "gen" => gen, "evals" => gen*lam, "cum_evals" => cum_evals,
                "alpha" => alpha, "sigma" => round(sigma; digits=4),
                "best_cvar" => round(fs[ord[1]]; digits=3),
                "mean_exact_P_opt" => dinfo["P_emb_opt_joint"],
                "mean_exact_W" => dinfo["mean_emb_w_post"],
            )
            push!(hist, entry)
            if gen in extra_log_gens
                milestones["evals_$(cum_evals)"] = Dict{String,Any}(
                    "gen" => gen, "cum_evals" => cum_evals, "alpha" => alpha,
                    "mean_exact_P_opt_coarse" => dinfo["P_emb_opt_joint"],
                    "theta" => copy(m),
                )
            end
        end
    end
    return m, alpha, hist, milestones
end

function run_closedloop_experiment(run_id::String, topo::String, basis_family::String,
                                   seed_mcwf::Int, rng_seed::Int)
    t0 = time()
    println("\n============================================================================")
    println("=== m5c [$run_id] topo=$topo basis=$basis_family (rng=$rng_seed, mcwf=$seed_mcwf) ===")
    println("============================================================================")
    prob, src_dir = load_problem_v2(topo)
    prob_fp = problem_fingerprint(prob, REGIME_V2_EXACT)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    role_json = joinpath(src_dir, "atom_roles.json")
    atom_to_ch, ch_names = build_channel_map_v2(prob.n, prob.center_atoms, prob.emb_weights, "gadget_role";
                                                coords=prob.coords, role_json=role_json)
    M = length(ch_names); T_max = 2.0
    sched_opt = build_schedule_v2(prob, T_max, 0.025)
    sched_fine = build_schedule_v2(prob, T_max, 0.0125)
    atom_all = collect(1:prob.n)
    unit_damp = ones(Float64, 32)

    if basis_family == "WinKnot"
        Phi_s1 = build_window_knots_phi(sched_opt, 2; t_lo=0.55, t_hi=1.45)
        Phi_s2 = build_window_knots_phi(sched_opt, 4; t_lo=0.35, t_hi=1.70)
        s1_win = [0.55, 1.45]
        s2_win = [0.35, 1.70]
    elseif basis_family == "CRAB"
        Phi_s1 = build_crab_phi(sched_opt, 2)
        Phi_s2 = build_crab_phi(sched_opt, 4)
        s1_win = [0.0, T_max]
        s2_win = [0.0, T_max]
    else
        error("Unsupported basis_family: $basis_family")
    end

    n_shots = 1024
    pop1, gens1 = 20, 45
    pop2, gens2 = 24, 70
    d_psi = hip_alloc(ComplexF64, prob.D)
    shot_buf = Vector{Float64}(undef, n_shots)
    cdf = Vector{Float64}(undef, prob.D)
    rng = MersenneTwister(rng_seed)

    # Stage 1: B=2 (18p K23 / 20p C5), 900 evals — strictly unitary shot sampling
    hip_upload!(gws.d_damp_lut, unit_damp)
    @printf("\n  --- Stage 1: %s_B2 (%dp, %dx%d=%d evals, 1,024 shots/eval, alpha_init=0.05) ---\n",
            basis_family, 2 * M, pop1, gens1, pop1 * gens1)
    flush(stdout)
    eval_s1 = (x, al) -> eval_shot_cvar_adaptive!(d_psi, x, M, 2, Phi_s1, prob, gprob, gws,
                                                   sched_opt, atom_to_ch, atom_all, n_shots, al, rng,
                                                   shot_buf, cdf, unit_damp)
    diag_s1 = x -> begin
        dr = basis_theta_to_delta_rad(reshape(x, M, 2), Phi_s1, sched_opt, atom_to_ch, prob.n)
        evaluate_open_system_gpu(gprob, prob, gws, sched_opt, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
    end
    m1, alpha1, hist1, _ = run_adaptive_cvar_cmaes(
        eval_s1, zeros(Float64, 2 * M), 1.6;
        popsize=pop1, max_gens=gens1, alpha_init=0.05,
        lo=-7.0, hi=7.0, rng=rng, diag_fn=diag_s1,
        stage_label="$(topo)_$(basis_family)_S1_$(2*M)p",
        eval_offset=0,
    )

    # Exact least-squares warm-start projection from Stage 1 (B=2) -> Stage 2 (B=4)
    th1_mat = reshape(m1, M, 2)
    if basis_family == "WinKnot"
        th2_init_mat = clamp.((th1_mat * Phi_s1) * pinv(Phi_s2), -6.5, 6.5)
    else
        th2_init_mat = zeros(Float64, M, 4)
        th2_init_mat[:, 1:2] .= clamp.(th1_mat, -6.5, 6.5)
    end
    x0_s2 = vec(th2_init_mat)

    # Stage 2: B=4 (36p K23 / 40p C5), 1,680 evals — runs IMMEDIATELY after S1 with ZERO interleaved MCWF!
    # Also captures gen=7 (cumulative 900 + 168 = 1,068 evals) to align directly with m5 (1,060 evals).
    hip_upload!(gws.d_damp_lut, unit_damp)
    @printf("\n  --- Stage 2: %s_B4 (%dp, %dx%d=%d evals, warm-start, 1,024 shots/eval) ---\n",
            basis_family, 4 * M, pop2, gens2, pop2 * gens2)
    flush(stdout)
    eval_s2 = (x, al) -> eval_shot_cvar_adaptive!(d_psi, x, M, 4, Phi_s2, prob, gprob, gws,
                                                   sched_opt, atom_to_ch, atom_all, n_shots, al, rng,
                                                   shot_buf, cdf, unit_damp)
    diag_s2 = x -> begin
        dr = basis_theta_to_delta_rad(reshape(x, M, 4), Phi_s2, sched_opt, atom_to_ch, prob.n)
        evaluate_open_system_gpu(gprob, prob, gws, sched_opt, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
    end
    m2, alpha2, hist2, milestones2 = run_adaptive_cvar_cmaes(
        eval_s2, x0_s2, 1.0;
        popsize=pop2, max_gens=gens2, alpha_init=max(0.10, alpha1 - 0.05),
        lo=-7.0, hi=7.0, rng=rng, diag_fn=diag_s2,
        stage_label="$(topo)_$(basis_family)_S2_$(4*M)p",
        extra_log_gens=Set([7]),
        eval_offset=pop1 * gens1,
    )

    hip_free!(d_psi)

    # Post-optimization evaluations (fine-grid closed + N_cond=256 CRN open-system MCWF)
    # Strictly separated from closed-loop training!
    dr1 = basis_theta_to_delta_rad(reshape(m1, M, 2), Phi_s1, sched_opt, atom_to_ch, prob.n)
    r1_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, dr1, atom_all, 0.0, 0.0, 0.0, 0, 1)
    mcwf1 = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, dr1, atom_all,
                                            TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_mcwf;
                                            problem_sha256=prob_fp, topology=topo, run_name="$(run_id)_S1",
                                            mode="m5c_$(basis_family)_B2")
    @printf("  >>> S1 (%dp) RESULT: fine=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | max|d|=%.2f MHz | alpha_end=%.2f\n",
            2*M, r1_fine["P_emb_opt_joint"], mcwf1["survival"], mcwf1["P_emb_opt_joint"],
            mcwf1["se_P_emb_opt_joint"], maximum(abs.(dr1))/(2π), alpha1)

    # Fine-grid + MCWF at the 1,068-eval milestone (directly comparable to m5's 1,060 evals)
    m1068_info = Dict{String,Any}()
    if haskey(milestones2, "evals_1068")
        ms = milestones2["evals_1068"]
        dr_ms = basis_theta_to_delta_rad(reshape(ms["theta"], M, 4), Phi_s2, sched_opt, atom_to_ch, prob.n)
        r_ms_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, dr_ms, atom_all, 0.0, 0.0, 0.0, 0, 1)
        mcwf_ms = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, dr_ms, atom_all,
                                                  TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_mcwf;
                                                  problem_sha256=prob_fp, topology=topo, run_name="$(run_id)_e1068",
                                                  mode="m5c_$(basis_family)_B4_e1068")
        m1068_info = Dict{String,Any}(
            "cum_evals" => 1068, "gen_in_stage2" => 7, "alpha" => ms["alpha"],
            "fine_P_opt" => r_ms_fine["P_emb_opt_joint"],
            "max_abs_delta_MHz" => round(maximum(abs.(dr_ms))/(2π); digits=4),
            "mcwf" => mcwf_ms, "best_theta" => ms["theta"],
        )
        @printf("  >>> Milestone 1068 evals: fine=%.4f | MCWF P_j=%.4f+-%.4f\n",
                r_ms_fine["P_emb_opt_joint"], mcwf_ms["P_emb_opt_joint"], mcwf_ms["se_P_emb_opt_joint"])
    end

    dr2 = basis_theta_to_delta_rad(reshape(m2, M, 4), Phi_s2, sched_opt, atom_to_ch, prob.n)
    r2_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, dr2, atom_all, 0.0, 0.0, 0.0, 0, 1)
    mcwf2 = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, dr2, atom_all,
                                            TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_mcwf;
                                            problem_sha256=prob_fp, topology=topo, run_name="$(run_id)_S2",
                                            mode="m5c_$(basis_family)_B4")
    @printf("  >>> S2 (%dp) RESULT: fine=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | max|d|=%.2f MHz | alpha_end=%.2f\n",
            4*M, r2_fine["P_emb_opt_joint"], mcwf2["survival"], mcwf2["P_emb_opt_joint"],
            mcwf2["se_P_emb_opt_joint"], maximum(abs.(dr2))/(2π), alpha2)
    flush(stdout)

    hip_free!(gprob.d_masks); hip_free!(gprob.d_rowptr); hip_free!(gprob.d_colval)
    hip_free!(gprob.d_Vd); hip_free!(gprob.d_Wd); hip_free!(gprob.d_Wd_int)
    hip_free!(gws.d_w0); hip_free!(gws.d_w1); hip_free!(gws.d_w2); hip_free!(gws.d_out); hip_free!(gws.d_buf)
    hip_free!(gws.d_l0); hip_free!(gws.d_l1); hip_free!(gws.d_l2); hip_free!(gws.d_l3); hip_free!(gws.d_damp_lut)
    hip_free!(gws.d_red1); hip_free!(gws.d_red2); hip_free!(gws.d_occ_blocks)
    GC.gc(false)

    return Dict{String,Any}(
        "run_id" => run_id,
        "regime" => REGIME_V2_EXACT,
        "pipeline_version" => PIPELINE_VERSION_V2,
        "problem_sha256" => prob_fp,
        "damping_lut_isolated" => true,
        "simulation_notice" => SIMULATION_NOTICE,
        "topology" => topo,
        "n_channels" => M,
        "ch_names" => ch_names,
        "basis_family" => basis_family,
        "n_shots_per_eval" => n_shots,
        "rng_seed" => rng_seed,
        "mcwf_seed" => seed_mcwf,
        "total_evals" => pop1 * gens1 + pop2 * gens2,
        "total_shots_budget" => (pop1 * gens1 + pop2 * gens2) * n_shots,
        "stage1_B2" => Dict{String,Any}(
            "n_params" => 2 * M, "t_window" => s1_win,
            "n_evals" => pop1 * gens1, "final_alpha" => alpha1,
            "fine_P_opt" => r1_fine["P_emb_opt_joint"],
            "max_abs_delta_MHz" => round(maximum(abs.(dr1))/(2π); digits=4),
            "mcwf" => mcwf1, "best_theta" => m1, "history" => hist1
        ),
        "milestone_1068" => m1068_info,
        "stage2_B4" => Dict{String,Any}(
            "n_params" => 4 * M, "t_window" => s2_win,
            "n_evals" => pop2 * gens2, "final_alpha" => alpha2,
            "fine_P_opt" => r2_fine["P_emb_opt_joint"],
            "max_abs_delta_MHz" => round(maximum(abs.(dr2))/(2π); digits=4),
            "mcwf" => mcwf2, "best_theta" => m2, "history" => hist2
        ),
        "wall_min" => round((time() - t0) / 60.0; digits=2)
    )
end

const RUN_SPECS = Dict{String,NamedTuple{(:topo,:basis,:mcwf_seed,:rng_seed),Tuple{String,String,Int,Int}}}(
    "k23_winknot_s1" => (topo="k23", basis="WinKnot", mcwf_seed=20269002, rng_seed=202612212),
    "k23_crab_s1"    => (topo="k23", basis="CRAB",    mcwf_seed=20269002, rng_seed=202612212),
    "c5_winknot_s1"  => (topo="c5",  basis="WinKnot", mcwf_seed=20269012, rng_seed=202612211),
    "c5_crab_s1"     => (topo="c5",  basis="CRAB",    mcwf_seed=20269012, rng_seed=202612211),
    "k23_winknot_s2" => (topo="k23", basis="WinKnot", mcwf_seed=20269002, rng_seed=202612222),
    "k23_crab_s2"    => (topo="k23", basis="CRAB",    mcwf_seed=20269002, rng_seed=202612222),
    "k23_winknot_s3" => (topo="k23", basis="WinKnot", mcwf_seed=20269002, rng_seed=202612232),
    "k23_crab_s3"    => (topo="k23", basis="CRAB",    mcwf_seed=20269002, rng_seed=202612232),
)

const DEFAULT_ORDER = [
    "k23_winknot_s1", "k23_crab_s1",
    "c5_winknot_s1",  "c5_crab_s1",
    "k23_winknot_s2", "k23_crab_s2",
    "k23_winknot_s3", "k23_crab_s3",
]

function is_valid_completed_run(path::String)
    isfile(path) || return false
    txt = read(path, String)
    return occursin("\"damping_lut_isolated\": true", txt) &&
           occursin("\"stage2_B4\"", txt) &&
           occursin("\"best_theta\"", txt) &&
           occursin("\"history\"", txt)
end

function main()
    t_all = time()
    runs_dir = joinpath(RESULTS_V2_DIR, "m5c_runs")
    mkpath(runs_dir)
    force = get(ENV, "M5C_FORCE", "0") == "1"
    raw_list = strip(get(ENV, "M5C_RUNS", ""))
    run_ids = isempty(raw_list) ? DEFAULT_ORDER : [String(strip(s)) for s in split(raw_list, ',') if !isempty(strip(s))]

    for rid in run_ids
        haskey(RUN_SPECS, rid) || error("Unknown M5C run_id: $rid (valid: $(join(sort(collect(keys(RUN_SPECS))), ", ")))")
        out_path = joinpath(runs_dir, "$(rid).json")
        if !force && is_valid_completed_run(out_path)
            println("  [SKIP m5c] $rid already complete & verified -> $out_path")
            continue
        end
        sp = RUN_SPECS[rid]
        res = run_closedloop_experiment(rid, sp.topo, sp.basis, sp.mcwf_seed, sp.rng_seed)
        write_json_atomic(out_path, res)
        @printf("  [SAVED] %s -> %s (%.2f min)\n", rid, out_path, res["wall_min"])
        flush(stdout)
    end

    @printf("\n=== m5c RUNS FINISHED in %.2f min (run merge_m5c_runs.py to validate & publish) ===\n",
            (time() - t_all) / 60.0)
end

main()
