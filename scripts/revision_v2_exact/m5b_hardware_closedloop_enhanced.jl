#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m5b_hardware_closedloop_enhanced.jl
#
# Enhanced Hardware-in-the-Loop Pure Shot-Based Closed-Loop Benchmarks (v2_exact):
#   Key algorithmic upgrades from m5 diagnostics:
#     1) Compares smooth full-window CRAB (B=6) vs physics-informed critical-window
#        localized hat/spline knots ([0.40, 1.65] us, B=4 & B=6) via exact L-BFGS-B
#        expressivity upper bound, then runs pure shot-based closed-loop on the
#        winning low-dimensional parameterization.
#     2) Tighter answer-blind adaptive-alpha CVaR schedule starting at alpha_init=0.05
#        (top ~51 / 1,024 shots) to lock onto the true optimal peak without being
#        distracted by broad W*-2 trap states, widening +0.10 whenever elite CVaR
#        saturates observed max shot weight (100% answer-blind, zero statevector/grad).
#     3) Incremental JSON checkpointing after each topology (C5, then K23).
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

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
    # Smooth raised-cosine bumps localized across [t_lo, t_hi] where gap crossing occurs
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

function exact_basis_upper_bound(gprob::GPUProblem, prob::ProblemData, gws::GPUWorkspace,
                                 sched_opt::PulseSchedule, sched_fine::PulseSchedule,
                                 Phi::Matrix{Float64}, atom_to_ch::Vector{Int}, M::Int,
                                 seed_mcwf::Int; max_iters::Int=90, max_fun::Int=130,
                                 bound_MHz::Float64=7.0, label::String="")
    B = size(Phi, 1)
    nvars = M * B
    all_psis = [hip_alloc(ComplexF64, prob.D) for _ in 1:(sched_opt.K * sched_opt.q + 1)]
    d_phi = hip_alloc(ComplexF64, prob.D); d_chi = hip_alloc(ComplexF64, prob.D); d_gk = hip_alloc(Float64, prob.D)
    lower = fill(-bound_MHz, nvars); upper = fill(bound_MHz, nvars)
    bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))

    rng_s = MersenneTwister(20261220 + nvars)
    inits = [zeros(Float64, nvars), 0.7 .* randn(rng_s, nvars)]
    best_fine_p = -1.0
    best_th = zeros(Float64, M, B)
    best_delta = zeros(Float64, prob.n, sched_opt.K)
    atom_all = collect(1:prob.n)

    for x0 in inits
        opt = L_BFGS_B(nvars, 10)
        bc = Inf; bth = zeros(Float64, M, B)
        cache = Dict{Vector{Float64}, Tuple{Float64, Vector{Float64}}}()
        function fg(x::Vector{Float64})
            haskey(cache, x) && return (cache[x][1], copy(cache[x][2]))
            th = reshape(copy(x), M, B)
            res = evaluate_fg_gpu(gprob, sched_opt, th * Phi, atom_to_ch, 0.01 / M, gws, all_psis, d_phi, d_chi, d_gk)
            gv = vec(res.grad_u * Phi')
            if res.total_cost < bc; bc = res.total_cost; bth .= th; end
            cache[copy(x)] = (res.total_cost, copy(gv))
            return res.total_cost, gv
        end
        opt(fg, x0, bounds; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=max_iters, maxfun=max_fun)
        dr = basis_theta_to_delta_rad(bth, Phi, sched_opt, atom_to_ch, prob.n)
        rf = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
        if rf["P_emb_opt_joint"] > best_fine_p
            best_fine_p = rf["P_emb_opt_joint"]; best_th .= bth; best_delta .= dr
        end
    end
    for v in all_psis; hip_free!(v); end; hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk); GC.gc(false)

    mcwf = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, best_delta, atom_all,
                                           TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_mcwf)
    max_d = maximum(abs.(best_delta)) / (2π)
    @printf("  [EXACT UB %-24s] %2dp | fine=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | max|d|=%.2f MHz\n",
            label, nvars, best_fine_p, mcwf["survival"], mcwf["P_emb_opt_joint"], mcwf["se_P_emb_opt_joint"], max_d)
    flush(stdout)
    return Dict{String,Any}(
        "label" => label, "n_params" => nvars, "fine_P_opt" => best_fine_p,
        "max_abs_delta_MHz" => round(max_d; digits=4),
        "mcwf" => mcwf, "best_theta" => vec(best_th),
    )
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
    frac_at_max = count(x -> x >= w_max_obs - 0.5, shot_buf) / n_shots
    return cvar, w_max_obs, frac_at_max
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
            cvar, w_obs, _ = eval_fn(x, alpha)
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

function run_topology_closedloop(topo::String, seed_mcwf::Int, rng_seed::Int)
    t0 = time()
    println("\n============================================================================")
    println("=== m5b [$topo] Enhanced Pure Shot-Based Closed-Loop (gadget_role, T=2us) ===")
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

    Phi_w4  = build_window_knots_phi(sched_opt, 4)
    Phi_w6  = build_window_knots_phi(sched_opt, 6)
    Phi_c3  = build_crab_phi(sched_opt, 3)
    Phi_c6  = build_crab_phi(sched_opt, 6)

    ub_w4 = exact_basis_upper_bound(gprob, prob, gws, sched_opt, sched_fine, Phi_w4, atom_to_ch, M, seed_mcwf;
                                    max_iters=90, max_fun=130, bound_MHz=7.0, label="$(topo)_WinKnot_B4")
    ub_w6 = exact_basis_upper_bound(gprob, prob, gws, sched_opt, sched_fine, Phi_w6, atom_to_ch, M, seed_mcwf;
                                    max_iters=90, max_fun=130, bound_MHz=7.0, label="$(topo)_WinKnot_B6")
    ub_c6 = exact_basis_upper_bound(gprob, prob, gws, sched_opt, sched_fine, Phi_c6, atom_to_ch, M, seed_mcwf;
                                    max_iters=90, max_fun=130, bound_MHz=6.0, label="$(topo)_CRAB_B6")

    # Pick the higher-expressivity 6-basis family for pure shot-based closed-loop!
    use_win = ub_w6["fine_P_opt"] >= ub_c6["fine_P_opt"]
    basis_family = use_win ? "WinKnot" : "CRAB"
    @printf("  >>> Selected basis family for [%s] pure shot-based loop: %s (WinKnot_B6=%.4f vs CRAB_B6=%.4f)\n",
            topo, basis_family, ub_w6["fine_P_opt"], ub_c6["fine_P_opt"])
    flush(stdout)

    n_shots = 1024
    rng = MersenneTwister(rng_seed)
    d_psi = hip_alloc(ComplexF64, prob.D)
    shot_buf = Vector{Float64}(undef, n_shots)
    cdf = Vector{Float64}(undef, prob.D)
    hip_upload!(gws.d_damp_lut, ones(Float64, 32))

    # Two-stage progressive shot-based CMA-ES:
    #   If WinKnot: Stage 1 B=4 (40p/36p, 40 gens x 16 = 640 evals) -> Stage 2 B=6 (60p/54p, 50 gens x 18 = 900 evals, least-squares warm-start!)
    #   If CRAB:    Stage 1 B=3 (30p/27p, 35 gens x 16 = 560 evals) -> Stage 2 B=6 (60p/54p, 55 gens x 18 = 990 evals, direct pad warm-start!)
    if use_win
        B1 = 4; Phi1 = Phi_w4; g1 = 40; p1 = 16
        B2 = 6; Phi2 = Phi_w6; g2 = 50; p2 = 18
        lo = -7.0; hi = 7.0
    else
        B1 = 3; Phi1 = Phi_c3; g1 = 35; p1 = 16
        B2 = 6; Phi2 = Phi_c6; g2 = 55; p2 = 18
        lo = -6.0; hi = 6.0
    end

    println("\n--- [$topo] Stage 1: $(M*B1)p $basis_family (B=$B1) + Adaptive-alpha CVaR-CMA-ES (alpha0=0.05) ---")
    m1, alpha1, hist1 = run_adaptive_cvar_cmaes(
        (x, al) -> eval_shot_cvar_adaptive!(d_psi, x, M, B1, Phi1, prob, gprob, gws, sched_opt, atom_to_ch, atom_all, n_shots, al, rng, shot_buf, cdf),
        zeros(Float64, M * B1), 1.6; popsize=p1, max_gens=g1, alpha_init=0.05, lo=lo, hi=hi, rng=rng,
        stage_label="$(topo)_S1_$(M*B1)p",
        diag_fn = mv -> evaluate_open_system_gpu(gprob, prob, gws, sched_opt, basis_theta_to_delta_rad(reshape(mv, M, B1), Phi1, sched_opt, atom_to_ch, prob.n), atom_all, 0.0, 0.0, 0.0, 0, 1)
    )

    # Project Stage 1 pulse onto Stage 2 basis cleanly
    th1 = reshape(m1, M, B1)
    if use_win
        # Least-squares projection: th2 * Phi2 ≈ th1 * Phi1
        u1 = th1 * Phi1
        th2_init = clamp.(u1 * pinv(Phi2), lo, hi)
    else
        th2_init = zeros(Float64, M, B2)
        th2_init[:, 1:B1] .= th1
    end

    println("\n--- [$topo] Stage 2: $(M*B2)p $basis_family (B=$B2, warm-start) + Adaptive-alpha CVaR-CMA-ES ---")
    m2, alpha2, hist2 = run_adaptive_cvar_cmaes(
        (x, al) -> eval_shot_cvar_adaptive!(d_psi, x, M, B2, Phi2, prob, gprob, gws, sched_opt, atom_to_ch, atom_all, n_shots, al, rng, shot_buf, cdf),
        vec(th2_init), 0.7; popsize=p2, max_gens=g2, alpha_init=alpha1, lo=lo, hi=hi, rng=rng,
        stage_label="$(topo)_S2_$(M*B2)p",
        diag_fn = mv -> evaluate_open_system_gpu(gprob, prob, gws, sched_opt, basis_theta_to_delta_rad(reshape(mv, M, B2), Phi2, sched_opt, atom_to_ch, prob.n), atom_all, 0.0, 0.0, 0.0, 0, 1)
    )
    hip_free!(d_psi)

    function eval_stage(mvec, B, Phi, slabel, alpha_end)
        dr = basis_theta_to_delta_rad(reshape(mvec, M, B), Phi, sched_opt, atom_to_ch, prob.n)
        rf = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
        mc = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, dr, atom_all,
                                             TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_mcwf)
        max_d = maximum(abs.(dr)) / (2π)
        @printf("  [SHOT-BASED %-16s] alpha=%.2f | fine=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | max|d|=%.2f MHz\n",
                slabel, alpha_end, rf["P_emb_opt_joint"], mc["survival"], mc["P_emb_opt_joint"], mc["se_P_emb_opt_joint"], max_d)
        flush(stdout)
        return Dict{String,Any}(
            "basis_family" => basis_family, "n_params" => M * B, "final_alpha" => alpha_end,
            "fine_P_opt" => rf["P_emb_opt_joint"], "max_abs_delta_MHz" => round(max_d; digits=4),
            "mcwf" => mc, "mean_theta" => mvec,
        ), dr
    end

    res_s1, dr1 = eval_stage(m1, B1, Phi1, "S1_$(M*B1)p", alpha1)
    res_s2, dr2 = eval_stage(m2, B2, Phi2, "S2_$(M*B2)p", alpha2)

    pdir = joinpath(DATA_V2_ROOT, "closedloop_enhanced_$(topo)")
    mkpath(pdir)
    save_waveform_csv_v2(joinpath(pdir, "best_s1_atom_detuning_MHz.csv"), prob, sched_opt, dr1)
    save_waveform_csv_v2(joinpath(pdir, "best_s2_atom_detuning_MHz.csv"), prob, sched_opt, dr2)

    hip_free!(gprob.d_masks); hip_free!(gprob.d_rowptr); hip_free!(gprob.d_colval)
    hip_free!(gprob.d_Vd); hip_free!(gprob.d_Wd); hip_free!(gprob.d_Wd_int)
    hip_free!(gws.d_w0); hip_free!(gws.d_w1); hip_free!(gws.d_w2); hip_free!(gws.d_out); hip_free!(gws.d_buf)
    hip_free!(gws.d_l0); hip_free!(gws.d_l1); hip_free!(gws.d_l2); hip_free!(gws.d_l3); hip_free!(gws.d_damp_lut)
    hip_free!(gws.d_red1); hip_free!(gws.d_red2); hip_free!(gws.d_occ_blocks)
    GC.gc(false)

    total_evals = g1*p1 + g2*p2
    res = Dict{String,Any}(
        "topology" => topo, "n_channels" => M, "T_max_us" => T_max,
        "selected_basis_family" => basis_family,
        "n_shots_per_eval" => n_shots, "total_evals" => total_evals, "total_shots_budget" => total_evals * n_shots,
        "exact_ub_winknot_B4" => ub_w4,
        "exact_ub_winknot_B6" => ub_w6,
        "exact_ub_crab_B6" => ub_c6,
        "shot_based_stage1" => res_s1,
        "shot_based_stage2" => res_s2,
        "history" => vcat(hist1, hist2),
        "wall_min" => round((time() - t0) / 60.0; digits=2),
    )
    # Incremental checkpoint per topology
    ckpt = joinpath(RESULTS_V2_DIR, "m5b_ckpt_$(topo).json")
    open(ckpt, "w") do io; write(io, to_json(res)); end
    println("  Saved checkpoint: ", ckpt)
    return res
end

function main()
    t0 = time()
    res_c5  = run_topology_closedloop("c5",  20269102, 20261255)
    res_k23 = run_topology_closedloop("k23", 20269002, 20261256)

    out_json = joinpath(RESULTS_V2_DIR, "m5b_hardware_closedloop_enhanced.json")
    open(out_json, "w") do io
        write(io, to_json(Dict(
            "regime" => "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50",
            "c5_10ch" => res_c5,
            "k23_9ch" => res_k23,
            "total_wall_min" => round((time() - t0) / 60.0; digits=2),
        )))
    end
    println("\nSaved: ", out_json)
    @printf("=== m5b ALL DONE in %.2f min ===\n", (time() - t0) / 60.0)
end

main()
