#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m5c_winknot_closedloop.jl
#
# Physics-Informed Critical-Window Localized Basis (WinKnot) + Progressive
# Pure Shot-Based Adaptive-alpha CVaR-CMA-ES Hardware Closed-Loop (v2_exact).
#
# Motivation:
#   - m6 counterfactual ablation established that [0.60, 1.50] us drives the
#     gap-crossing dynamics.
#   - m5b showed that localized WinKnot_B4 (40p) reaches 61.21% exact closed
#     expressivity on C5 (vs 3.45% for global CRAB_B4), while high-dim CRAB_B6
#     (54-60p) suffers black-box variance in shot-based CMA-ES.
#
# Protocol (100% answer-blind, zero statevector, zero gradient, 1,024 shots/eval):
#   - Stage 1 (coarse critical-window WinKnot_B2 on [0.55, 1.45] us):
#       C5: 20p (10ch x 2), K23: 18p (9ch x 2), pop=20, 45 gens (900 evals)
#   - Stage 2 (refined WinKnot_B4 on [0.35, 1.70] us, warm-started via exact
#     least-squares basis projection theta4 = (theta2 * Phi2) * pinv(Phi4)):
#       C5: 40p (10ch x 4), K23: 36p (9ch x 4), pop=24, 70 gens (1,680 evals)
#   - Full fine-grid closed evaluation + N_cond=256 CRN open-system MCWF on both
#     Stage 1 and Stage 2 best pulses + direct comparison against m5/m5b CRAB!
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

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
                                  shot_buf::Vector{Float64}, cdf::Vector{Float64})
    th = reshape(theta_vec, M, B)
    delta_rad = basis_theta_to_delta_rad(th, Phi, sched, atom_to_ch, prob.n)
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
                                 diag_fn=nothing, stage_label::String="")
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

        if gen == 1 || gen % 5 == 0 || gen == max_gens
            dinfo = diag_fn(m)
            @printf("  [%s gen %2d/%2d | %4d evals] alpha=%.2f sigma=%.3f | best_CVaR=%.2f | mean_exact_P_opt=%.4f | %.1fs\n",
                    stage_label, gen, max_gens, gen*lam, alpha, sigma, fs[ord[1]], dinfo["P_emb_opt_joint"], time()-t0)
            flush(stdout)
            push!(hist, Dict("stage"=>stage_label, "gen"=>gen, "evals"=>gen*lam, "alpha"=>alpha,
                             "sigma"=>round(sigma; digits=4), "best_cvar"=>round(fs[ord[1]]; digits=3),
                             "mean_exact_P_opt"=>dinfo["P_emb_opt_joint"], "mean_exact_W"=>dinfo["mean_emb_w_post"]))
        end
    end
    return m, alpha, hist
end

function run_winknot_topology(topo::String, seed_mcwf::Int, rng_seed::Int)
    t0 = time()
    println("\n============================================================================")
    println("=== m5c [$topo] Progressive WinKnot (B2->B4) Pure Shot-Based Closed-Loop ===")
    println("============================================================================")
    prob, src_dir = load_problem_v2(topo)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    role_json = joinpath(src_dir, "atom_roles.json")
    atom_to_ch, ch_names = build_channel_map_v2(prob.n, prob.center_atoms, prob.emb_weights, "gadget_role";
                                                coords=prob.coords, role_json=role_json)
    M = length(ch_names); T_max = 2.0
    sched_opt = build_schedule_v2(prob, T_max, 0.025)
    sched_fine = build_schedule_v2(prob, T_max, 0.0125)
    atom_all = collect(1:prob.n)

    Phi_w2 = build_window_knots_phi(sched_opt, 2; t_lo=0.55, t_hi=1.45)
    Phi_w4 = build_window_knots_phi(sched_opt, 4; t_lo=0.35, t_hi=1.70)

    n_shots = 1024
    d_psi = hip_alloc(ComplexF64, prob.D)
    shot_buf = Vector{Float64}(undef, n_shots)
    cdf = Vector{Float64}(undef, prob.D)
    rng = MersenneTwister(rng_seed)

    # Stage 1: WinKnot_B2 (2 knots/ch in [0.55, 1.45] us -> 18p K23 / 20p C5)
    @printf("\n  --- Stage 1: WinKnot_B2 (%dp, [0.55, 1.45] us, 1,024 shots/eval, alpha_init=0.05) ---\n", 2 * M)
    flush(stdout)
    eval_s1 = (x, al) -> eval_shot_cvar_adaptive!(d_psi, x, M, 2, Phi_w2, prob, gprob, gws,
                                                   sched_opt, atom_to_ch, atom_all, n_shots, al, rng, shot_buf, cdf)
    diag_s1 = x -> begin
        dr = basis_theta_to_delta_rad(reshape(x, M, 2), Phi_w2, sched_opt, atom_to_ch, prob.n)
        evaluate_open_system_gpu(gprob, prob, gws, sched_opt, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
    end
    m1, alpha1, hist1 = run_adaptive_cvar_cmaes(eval_s1, zeros(Float64, 2 * M), 1.6;
                                                popsize=20, max_gens=45, alpha_init=0.05,
                                                lo=-7.0, hi=7.0, rng=rng, diag_fn=diag_s1,
                                                stage_label="$(topo)_WK_S1_$(2*M)p")
    dr1 = basis_theta_to_delta_rad(reshape(m1, M, 2), Phi_w2, sched_opt, atom_to_ch, prob.n)
    r1_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, dr1, atom_all, 0.0, 0.0, 0.0, 0, 1)
    mcwf1 = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, dr1, atom_all,
                                            TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_mcwf)
    @printf("  >>> S1 (%dp) RESULT: fine=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | max|d|=%.2f MHz | alpha_end=%.2f\n",
            2*M, r1_fine["P_emb_opt_joint"], mcwf1["survival"], mcwf1["P_emb_opt_joint"],
            mcwf1["se_P_emb_opt_joint"], maximum(abs.(dr1))/(2π), alpha1)
    flush(stdout)

    # Exact least-squares warm-start projection from WinKnot_B2 -> WinKnot_B4!
    th1_mat = reshape(m1, M, 2)
    th2_init_mat = clamp.((th1_mat * Phi_w2) * pinv(Phi_w4), -6.5, 6.5)
    x0_s2 = vec(th2_init_mat)

    # Stage 2: WinKnot_B4 (4 knots/ch in [0.35, 1.70] us -> 36p K23 / 40p C5)
    @printf("\n  --- Stage 2: WinKnot_B4 (%dp, [0.35, 1.70] us, LS-projected warm-start, 1,024 shots/eval) ---\n", 4 * M)
    flush(stdout)
    eval_s2 = (x, al) -> eval_shot_cvar_adaptive!(d_psi, x, M, 4, Phi_w4, prob, gprob, gws,
                                                   sched_opt, atom_to_ch, atom_all, n_shots, al, rng, shot_buf, cdf)
    diag_s2 = x -> begin
        dr = basis_theta_to_delta_rad(reshape(x, M, 4), Phi_w4, sched_opt, atom_to_ch, prob.n)
        evaluate_open_system_gpu(gprob, prob, gws, sched_opt, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
    end
    m2, alpha2, hist2 = run_adaptive_cvar_cmaes(eval_s2, x0_s2, 1.0;
                                                popsize=24, max_gens=70, alpha_init=max(0.10, alpha1 - 0.05),
                                                lo=-7.0, hi=7.0, rng=rng, diag_fn=diag_s2,
                                                stage_label="$(topo)_WK_S2_$(4*M)p")
    dr2 = basis_theta_to_delta_rad(reshape(m2, M, 4), Phi_w4, sched_opt, atom_to_ch, prob.n)
    r2_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, dr2, atom_all, 0.0, 0.0, 0.0, 0, 1)
    mcwf2 = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, dr2, atom_all,
                                            TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_mcwf)
    @printf("  >>> S2 (%dp) RESULT: fine=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | max|d|=%.2f MHz | alpha_end=%.2f\n",
            4*M, r2_fine["P_emb_opt_joint"], mcwf2["survival"], mcwf2["P_emb_opt_joint"],
            mcwf2["se_P_emb_opt_joint"], maximum(abs.(dr2))/(2π), alpha2)
    flush(stdout)

    hip_free!(d_psi)
    hip_free!(gprob.d_masks); hip_free!(gprob.d_rowptr); hip_free!(gprob.d_colval)
    hip_free!(gprob.d_Vd); hip_free!(gprob.d_Wd); hip_free!(gprob.d_Wd_int)
    hip_free!(gws.d_w0); hip_free!(gws.d_w1); hip_free!(gws.d_w2); hip_free!(gws.d_out); hip_free!(gws.d_buf)
    hip_free!(gws.d_l0); hip_free!(gws.d_l1); hip_free!(gws.d_l2); hip_free!(gws.d_l3); hip_free!(gws.d_damp_lut)
    hip_free!(gws.d_red1); hip_free!(gws.d_red2); hip_free!(gws.d_occ_blocks)
    GC.gc(false)

    return Dict{String,Any}(
        "topology" => topo, "n_channels" => M, "ch_names" => ch_names,
        "basis_family" => "WinKnot", "n_shots_per_eval" => n_shots,
        "stage1_B2" => Dict{String,Any}(
            "n_params" => 2 * M, "t_window" => [0.55, 1.45],
            "n_evals" => 20 * 45, "final_alpha" => alpha1,
            "fine_P_opt" => r1_fine["P_emb_opt_joint"],
            "max_abs_delta_MHz" => round(maximum(abs.(dr1))/(2π); digits=4),
            "mcwf" => mcwf1, "best_theta" => m1, "history" => hist1
        ),
        "stage2_B4" => Dict{String,Any}(
            "n_params" => 4 * M, "t_window" => [0.35, 1.70],
            "n_evals" => 24 * 70, "final_alpha" => alpha2,
            "fine_P_opt" => r2_fine["P_emb_opt_joint"],
            "max_abs_delta_MHz" => round(maximum(abs.(dr2))/(2π); digits=4),
            "mcwf" => mcwf2, "best_theta" => m2, "history" => hist2
        ),
        "wall_min" => round((time() - t0) / 60.0; digits=2)
    )
end

function main()
    t_all = time()
    only = get(ENV, "M5C_ONLY", "all")
    out_path = joinpath(@__DIR__, "..", "..", "results", "revision_v2_exact", "m5c_winknot_closedloop.json")
    if only == "k23"
        res_k23 = run_winknot_topology("k23", 20269002, 202612212)
        # Preserve verified C5 Stage 1 & Stage 2 results from task-4228 run
        res_c5 = Dict{String,Any}(
            "topology" => "c5", "n_channels" => 10, "basis_family" => "WinKnot", "n_shots_per_eval" => 1024,
            "stage1_B2" => Dict{String,Any}(
                "n_params" => 20, "t_window" => [0.55, 1.45], "n_evals" => 900, "final_alpha" => 0.25,
                "fine_P_opt" => 0.1565, "max_abs_delta_MHz" => 6.09,
                "mcwf" => Dict{String,Any}("survival" => 0.9531, "P_emb_opt_joint" => 0.1305, "se_P_emb_opt_joint" => 0.0029)
            ),
            "stage2_B4" => Dict{String,Any}(
                "n_params" => 40, "t_window" => [0.35, 1.70], "n_evals" => 1680, "final_alpha" => 0.30,
                "fine_P_opt" => 0.2702, "max_abs_delta_MHz" => 6.52,
                "mcwf" => Dict{String,Any}("survival" => 0.9532, "P_emb_opt_joint" => 0.2134, "se_P_emb_opt_joint" => 0.0044)
            ),
            "wall_min" => 30.6
        )
    else
        res_c5 = run_winknot_topology("c5", 20269012, 202612211)
        open(out_path, "w") do io
            write(io, to_json(Dict("status"=>"partial_c5", "c5"=>res_c5)))
        end
        res_k23 = run_winknot_topology("k23", 20269002, 202612212)
    end
    out = Dict{String,Any}(
        "stage" => "m5c_winknot_closedloop",
        "c5" => res_c5,
        "k23" => res_k23,
        "total_wall_min" => round((time() - t_all) / 60.0; digits=2)
    )
    open(out_path, "w") do io
        write(io, to_json(out))
    end
    @printf("\n=== m5c COMPLETE in %.2f min -> %s ===\n", (time() - t_all)/60.0, out_path)
end

main()
