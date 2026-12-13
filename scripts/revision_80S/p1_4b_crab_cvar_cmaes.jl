#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/p1_4b_crab_cvar_cmaes.jl
#
# Upgraded P1-4:
#   Part A: Expressivity Upper Bound of 36-param Smooth CRAB Basis
#           (9 gadget_role channels x 4 sine modes, 10x compression vs 360)
#           optimized via exact adjoint L-BFGS-B + Full MCWF (N_cond=256).
#   Part B: Hardware-Executable Shot-Based Gradient-Free Closed-Loop
#           Progressive CVaR-CMA-ES (alpha=0.15 top-tail mean, 1,024 shots/eval,
#           ZERO statevector / gradient / answer access):
#             Stage 1: 2 sine modes/ch (18 params), 25 gens x 14 pop = 350 evals
#             Stage 2: 4 sine modes/ch (36 params, warm-started), 30 gens x 16 pop = 480 evals
#           Evaluates CMA-ES distribution mean on fine-grid + Full MCWF (N_cond=256).
# =============================================================================

include(joinpath(@__DIR__, "common_80S.jl"))
using LinearAlgebra

function build_crab_phi(sched::PulseSchedule, B::Int)
    K = sched.K
    T = sched.T_max
    Phi = Matrix{Float64}(undef, B, K)
    @inbounds for s in 1:K
        t = sched.t_mid[s]
        for b in 1:B
            Phi[b, s] = 2π * sin(b * π * t / T) # rad/us per MHz coeff
        end
    end
    return Phi
end

function crab_theta_to_delta_rad(theta_mat::Matrix{Float64}, Phi::Matrix{Float64},
                                 sched::PulseSchedule, atom_to_ch::Vector{Int}, n::Int)
    u_mat = theta_mat * Phi # M x K (rad/us before window)
    K = sched.K
    delta_atom_rad = zeros(Float64, n, K)
    @inbounds for s in 1:K
        w = sched.win[s]
        for a in 1:n
            ch = atom_to_ch[a]
            if ch > 0
                delta_atom_rad[a, s] = w * u_mat[ch, s]
            end
        end
    end
    return delta_atom_rad
end

function measure_shot_cvar!(h_psi::Vector{ComplexF64}, d_psi::HipBuf{ComplexF64},
                            prob::ProblemData, n_shots::Int, alpha::Float64,
                            rng::AbstractRNG, shot_buf::Vector{Float64})
    h_cur = hip_to_host(d_psi)
    D = prob.D
    cdf = Vector{Float64}(undef, D)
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
    k_top = max(1, round(Int, alpha * n_shots))
    cvar = 0.0
    @inbounds for k in 1:k_top
        cvar += shot_buf[k]
    end
    return cvar / k_top
end

function eval_shot_cvar_gpu!(d_psi::HipBuf{ComplexF64}, h_psi::Vector{ComplexF64},
                             theta_vec::Vector{Float64}, M::Int, B::Int, Phi::Matrix{Float64},
                             prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                             sched::PulseSchedule, atom_to_ch::Vector{Int}, atom_all::Vector{Int},
                             n_shots::Int, alpha::Float64, rng::AbstractRNG, shot_buf::Vector{Float64})
    th = reshape(theta_vec, M, B)
    delta_rad = crab_theta_to_delta_rad(th, Phi, sched, atom_to_ch, prob.n)
    hip_set_unit_state!(d_psi)
    for s in 1:sched.K
        upload_luts!(gws, @view(delta_rad[:, s]), atom_all, prob.n)
        for r in 1:sched.q
            step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
        end
    end
    return measure_shot_cvar!(h_psi, d_psi, prob, n_shots, alpha, rng, shot_buf)
end

# Standard Full CMA-ES (Hansen 2016) maximizing f(x)
function run_cmaes(eval_fn::Function, x0::Vector{Float64}, sigma0::Float64;
                   popsize::Int, max_gens::Int, lo::Float64=-8.0, hi::Float64=8.0,
                   rng::AbstractRNG, diag_fn=nothing, stage_label::String="")
    N = length(x0)
    lam = popsize
    mu = lam ÷ 2
    raw_w = [log(mu + 0.5) - log(i) for i in 1:mu]
    weights = raw_w ./ sum(raw_w)
    mu_eff = 1.0 / sum(weights .^ 2)

    cc = (4.0 + mu_eff / N) / (N + 4.0 + 2.0 * mu_eff / N)
    cs = (mu_eff + 2.0) / (N + mu_eff + 5.0)
    c1 = 2.0 / ((N + 1.3)^2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((N + 2.0)^2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, sqrt((mu_eff - 1.0) / (N + 1.0)) - 1.0) + cs
    chiN = sqrt(N) * (1.0 - 1.0 / (4.0 * N) + 1.0 / (21.0 * N^2))

    m = copy(x0)
    sigma = sigma0
    pc = zeros(Float64, N)
    ps = zeros(Float64, N)
    C = Matrix{Float64}(I, N, N)
    Bmat = Matrix{Float64}(I, N, N)
    Dvec = ones(Float64, N)

    hist = Dict{String,Any}[]
    best_x = copy(x0)
    best_f = -Inf
    t0 = time()

    for gen in 1:max_gens
        # Sample population
        xs = Vector{Vector{Float64}}(undef, lam)
        ys = Vector{Vector{Float64}}(undef, lam)
        zs = Vector{Vector{Float64}}(undef, lam)
        fs = Vector{Float64}(undef, lam)
        for k in 1:lam
            z = randn(rng, N)
            y = Bmat * (Dvec .* z)
            x = clamp.(m .+ sigma .* y, lo, hi)
            xs[k] = x; ys[k] = (x .- m) ./ max(sigma, 1e-12); zs[k] = z
            fs[k] = eval_fn(x)
            if fs[k] > best_f
                best_f = fs[k]; best_x .= x
            end
        end

        order = sortperm(fs; rev=true)
        y_w = zeros(Float64, N)
        for i in 1:mu
            y_w .+= weights[i] .* ys[order[i]]
        end
        m .= clamp.(m .+ sigma .* y_w, lo, hi)

        # C^{-1/2} y_w
        invsqrt_yw = Bmat * ((Bmat' * y_w) ./ Dvec)
        ps .= (1.0 - cs) .* ps .+ sqrt(cs * (2.0 - cs) * mu_eff) .* invsqrt_yw
        ps_norm = norm(ps)
        hsig = ps_norm / sqrt(1.0 - (1.0 - cs)^(2 * gen)) < (1.4 + 2.0 / (N + 1.0)) * chiN ? 1.0 : 0.0
        pc .= (1.0 - cc) .* pc .+ hsig * sqrt(cc * (2.0 - cc) * mu_eff) .* y_w

        # Rank-1 + Rank-mu covariance update
        C_mu = zeros(Float64, N, N)
        for i in 1:mu
            yi = ys[order[i]]
            C_mu .+= weights[i] .* (yi * yi')
        end
        c1a = c1 * (1.0 - (1.0 - hsig) * cc * (2.0 - cc))
        C .= (1.0 - c1a - cmu) .* C .+ c1 .* (pc * pc') .+ cmu .* C_mu
        C .= 0.5 .* (C .+ C')

        sigma *= exp((cs / damps) * (ps_norm / chiN - 1.0))
        sigma = clamp(sigma, 0.02, 4.0)

        # Eigendecomposition
        ev = eigen(Symmetric(C))
        Dvec .= sqrt.(max.(ev.values, 1e-10))
        Bmat .= ev.vectors

        if gen == 1 || gen % 5 == 0 || gen == max_gens
            entry = Dict{String,Any}("stage"=>stage_label, "gen"=>gen, "evals"=>gen*lam,
                                     "sigma"=>round(sigma; digits=4),
                                     "gen_best_cvar"=>round(fs[order[1]]; digits=4),
                                     "gen_med_cvar"=>round(fs[order[mu]]; digits=4))
            if diag_fn !== nothing
                dinfo = diag_fn(m)
                entry["mean_exact_P_opt"] = dinfo["P_emb_opt_joint"]
                entry["mean_exact_W"] = dinfo["mean_emb_w_post"]
                @printf("  [%s gen %2d/%2d | %3d evals] sigma=%.3f | best_CVaR=%.3f | mean_exact_P_opt=%.4f | <W>=%.3f | %.1fs\n",
                        stage_label, gen, max_gens, gen*lam, sigma, fs[order[1]],
                        dinfo["P_emb_opt_joint"], dinfo["mean_emb_w_post"], time() - t0)
                flush(stdout)
            end
            push!(hist, entry)
        end
    end
    return m, best_x, best_f, hist
end

function main()
    in_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    role_json = joinpath(in_dir, "atom_roles.json")
    prob = load_problem_80S(in_dir)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_to_ch, ch_names = build_channel_map_80S(prob.n, prob.center_atoms, prob.emb_weights, "gadget_role";
                                                 coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    T_max = 2.0
    sched_opt = build_schedule_80S(prob, T_max, 0.025)
    sched_fine = build_schedule_80S(prob, T_max, 0.0125; slice_dt=0.05)
    atom_all = collect(1:prob.n)

    # =========================================================================
    # PART A: Exact Gradient Expressivity Upper Bound (36-param CRAB, B=4)
    # =========================================================================
    B_full = 4
    Phi4 = build_crab_phi(sched_opt, B_full)
    nvars_full = M * B_full
    println("=== P1-4b Part A: 36-param CRAB Expressivity Upper Bound (L-BFGS-B, 10x compression) ===")
    all_psis_gpu = [hip_alloc(ComplexF64, prob.D) for _ in 1:(sched_opt.K * sched_opt.q + 1)]
    d_phi = hip_alloc(ComplexF64, prob.D)
    d_chi = hip_alloc(ComplexF64, prob.D)
    d_gk = hip_alloc(Float64, prob.D)

    lambda_smooth = 0.01 / M
    x0_a = zeros(Float64, nvars_full)
    lower_a = fill(-8.0, nvars_full)
    upper_a = fill(+8.0, nvars_full)
    bounds_a = vcat(reshape(fill(2.0, nvars_full), 1, :), reshape(lower_a, 1, :), reshape(upper_a, 1, :))
    opt_a = L_BFGS_B(nvars_full, 10)
    best_cost_a = Inf
    best_th_a = zeros(Float64, M, B_full)
    fg_a_count = 0
    t_a0 = time()
    cache_a = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()

    function fg_crab(x::Vector{Float64})
        if haskey(cache_a, x)
            v, g = cache_a[x]; return v, copy(g)
        end
        th = reshape(copy(x), M, B_full)
        u_mat = th * Phi4
        res = evaluate_fg_gpu(gprob, sched_opt, u_mat, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)
        grad_th = res.grad_u * Phi4'
        g_vec = vec(grad_th)
        fg_a_count += 1
        if res.total_cost < best_cost_a
            best_cost_a = res.total_cost
            best_th_a .= th
        end
        cache_a[copy(x)] = (res.total_cost, copy(g_vec))
        return res.total_cost, g_vec
    end

    opt_a(fg_crab, x0_a, bounds_a; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=40, maxfun=65)
    wall_a_opt = time() - t_a0
    for v in all_psis_gpu; hip_free!(v); end
    hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk)
    GC.gc(false)

    delta_a = crab_theta_to_delta_rad(best_th_a, Phi4, sched_opt, atom_to_ch, prob.n)
    fine_a = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_a, atom_all, 0.0, 0.0, 0.0, 0, 1)
    mcwf_a = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, delta_a, atom_all,
                                      TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20268002)
    @printf("  [Part A DONE] 36-param CRAB L-BFGS-B | fg=%d | fine_P_opt=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | opt=%.1fs\n",
            fg_a_count, fine_a["P_emb_opt_joint"], mcwf_a["survival"], mcwf_a["P_emb_opt_joint"], mcwf_a["se_P_emb_opt_joint"], wall_a_opt)
    flush(stdout)

    # =========================================================================
    # PART B: Shot-Based Gradient-Free Progressive CVaR-CMA-ES
    # =========================================================================
    n_shots = 1024
    alpha = 0.15
    rng = MersenneTwister(20268402)
    d_psi = hip_alloc(ComplexF64, prob.D)
    h_psi = Vector{ComplexF64}(undef, prob.D)
    shot_buf = Vector{Float64}(undef, n_shots)
    hip_upload!(gws.d_damp_lut, ones(Float64, 32))

    # Stage 1: B=2 (18 params, 20x compression), 25 gens x 14 pop = 350 evals
    B1 = 2
    Phi2 = build_crab_phi(sched_opt, B1)
    println("\n=== P1-4b Part B Stage 1: 18-param CRAB (B=2) + CVaR(alpha=0.15) CMA-ES (1024 shots/eval) ===")
    t_b0 = time()
    m1, best1, bf1, hist1 = run_cmaes(
        x -> eval_shot_cvar_gpu!(d_psi, h_psi, x, M, B1, Phi2, prob, gprob, gws, sched_opt, atom_to_ch, atom_all, n_shots, alpha, rng, shot_buf),
        zeros(Float64, M * B1), 1.5;
        popsize=14, max_gens=25, lo=-6.0, hi=6.0, rng=rng, stage_label="S1_18p",
        diag_fn = mvec -> begin
            dr = crab_theta_to_delta_rad(reshape(mvec, M, B1), Phi2, sched_opt, atom_to_ch, prob.n)
            evaluate_open_system_gpu(gprob, prob, gws, sched_opt, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
        end
    )

    # Stage 2: Warm-start B=4 (36 params, 10x compression), 30 gens x 16 pop = 480 evals
    th2_init = zeros(Float64, M, B_full)
    th2_init[:, 1:B1] .= reshape(m1, M, B1)
    println("\n=== P1-4b Part B Stage 2: 36-param CRAB (B=4, warm-start) + CVaR(alpha=0.15) CMA-ES ===")
    m2, best2, bf2, hist2 = run_cmaes(
        x -> eval_shot_cvar_gpu!(d_psi, h_psi, x, M, B_full, Phi4, prob, gprob, gws, sched_opt, atom_to_ch, atom_all, n_shots, alpha, rng, shot_buf),
        vec(th2_init), 0.7;
        popsize=16, max_gens=30, lo=-6.0, hi=6.0, rng=rng, stage_label="S2_36p",
        diag_fn = mvec -> begin
            dr = crab_theta_to_delta_rad(reshape(mvec, M, B_full), Phi4, sched_opt, atom_to_ch, prob.n)
            evaluate_open_system_gpu(gprob, prob, gws, sched_opt, dr, atom_all, 0.0, 0.0, 0.0, 0, 1)
        end
    )
    wall_b_opt = time() - t_b0
    hip_free!(d_psi)

    # Evaluate final CMA-ES distribution mean m2 (and Stage-1 mean m1)
    delta_b1 = crab_theta_to_delta_rad(reshape(m1, M, B1), Phi2, sched_opt, atom_to_ch, prob.n)
    fine_b1 = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_b1, atom_all, 0.0, 0.0, 0.0, 0, 1)
    mcwf_b1 = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, delta_b1, atom_all,
                                       TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20268002)

    delta_b2 = crab_theta_to_delta_rad(reshape(m2, M, B_full), Phi4, sched_opt, atom_to_ch, prob.n)
    fine_b2 = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_b2, atom_all, 0.0, 0.0, 0.0, 0, 1)
    mcwf_b2 = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, delta_b2, atom_all,
                                       TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20268002)

    @printf("\n=== DONE P1-4b ===\n")
    @printf("  Part A (36p CRAB L-BFGS-B upper bound): fine=%.4f | MCWF P_j=%.4f+-%.4f\n",
            fine_a["P_emb_opt_joint"], mcwf_a["P_emb_opt_joint"], mcwf_a["se_P_emb_opt_joint"])
    @printf("  Part B Stage1 (18p CVaR-CMA-ES, 350e):  fine=%.4f | MCWF P_j=%.4f+-%.4f\n",
            fine_b1["P_emb_opt_joint"], mcwf_b1["P_emb_opt_joint"], mcwf_b1["se_P_emb_opt_joint"])
    @printf("  Part B Stage2 (36p CVaR-CMA-ES, 830e):  fine=%.4f | MCWF P_j=%.4f+-%.4f (opt=%.1fs)\n",
            fine_b2["P_emb_opt_joint"], mcwf_b2["P_emb_opt_joint"], mcwf_b2["se_P_emb_opt_joint"], wall_b_opt)

    payload = Dict(
        "regime" => "87Rb_80S1_2_a6.50um_d20MHz",
        "n_channels" => M,
        "part_A_crab_lbfgsb_36p" => Dict(
            "n_basis_per_ch" => B_full, "total_params" => nvars_full, "compression_vs_360" => 10.0,
            "fg_evals" => fg_a_count, "opt_wall_sec" => round(wall_a_opt; digits=1),
            "max_abs_delta_MHz" => round(maximum(abs.(delta_a)) / (2π); digits=4),
            "fine_P_opt" => fine_a["P_emb_opt_joint"], "fine_mean_w" => fine_a["mean_emb_w_post"],
            "mcwf" => mcwf_a, "best_theta" => vec(best_th_a),
        ),
        "part_B_cvar_cmaes_shot_based" => Dict(
            "n_shots_per_eval" => n_shots, "cvar_alpha" => alpha,
            "stage1_evals" => 25 * 14, "stage2_evals" => 30 * 16, "total_evals" => 25*14 + 30*16,
            "total_shots_budget" => (25*14 + 30*16) * n_shots,
            "opt_wall_sec" => round(wall_b_opt; digits=1),
            "stage1_18p" => Dict(
                "fine_P_opt" => fine_b1["P_emb_opt_joint"], "fine_mean_w" => fine_b1["mean_emb_w_post"],
                "mcwf" => mcwf_b1, "mean_theta" => m1,
            ),
            "stage2_36p" => Dict(
                "max_abs_delta_MHz" => round(maximum(abs.(delta_b2)) / (2π); digits=4),
                "fine_P_opt" => fine_b2["P_emb_opt_joint"], "fine_mean_w" => fine_b2["mean_emb_w_post"],
                "mcwf" => mcwf_b2, "mean_theta" => m2,
            ),
            "history" => vcat(hist1, hist2),
        ),
    )
    out_json = joinpath(RESULTS_80S_DIR, "p1_4b_crab_cvar_cmaes.json")
    open(out_json, "w") do io; write(io, to_json(payload)); end
    println("Saved:", out_json)
end

main()
