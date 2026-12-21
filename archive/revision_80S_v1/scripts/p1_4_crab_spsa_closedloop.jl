#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/p1_4_crab_spsa_closedloop.jl
#
# P1-4: Hardware-Executable Low-Dim CRAB Basis (4 sine modes per channel ->
# 36 params for 9ch K23, 10x compression vs 360) + Shot-Based Gradient-Free
# Closed-Loop SPSA Optimization (1,024 measured bitstring shots per eval,
# ZERO statevector/adjoint access!).
#
# Demonstrates that our role-grouped pulses can be trained directly in a
# hardware-in-the-loop Rydberg experiment without classical simulation.
# =============================================================================

include(joinpath(@__DIR__, "common_80S.jl"))

function crab_params_to_delta(theta::Matrix{Float64}, sched::PulseSchedule, atom_to_ch::Vector{Int}, n::Int)
    M, B = size(theta) # B = 4 sine basis functions
    K = sched.K
    delta_atom_rad = zeros(Float64, n, K)
    T = sched.T_max
    @inbounds for s in 1:K
        t = sched.t_mid[s]
        w = sched.win[s]
        for a in 1:n
            ch = atom_to_ch[a]
            ch == 0 && continue
            val_MHz = 0.0
            for b in 1:B
                val_MHz += theta[ch, b] * sin(b * π * t / T)
            end
            delta_atom_rad[a, s] = 2π * w * val_MHz
        end
    end
    return delta_atom_rad
end

function measure_shot_mean_w(d_psi::HipBuf{ComplexF64}, prob::ProblemData, n_shots::Int, rng::AbstractRNG)
    h_psi = hip_to_host(d_psi)
    probs = abs2.(h_psi)
    cdf = cumsum(probs)
    tot = cdf[end]
    s = 0.0
    @inbounds for _ in 1:n_shots
        u = rand(rng) * tot
        idx = min(searchsortedfirst(cdf, u), prob.D)
        s += Float64(prob.Wd_int[idx])
    end
    return s / n_shots
end

function eval_shot_cost(theta_vec::Vector{Float64}, M::Int, B::Int,
                        prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                        sched::PulseSchedule, atom_to_ch::Vector{Int},
                        n_shots::Int, rng::AbstractRNG)
    th = reshape(theta_vec, M, B)
    delta_rad = crab_params_to_delta(th, sched, atom_to_ch, prob.n)
    d_psi = hip_alloc(ComplexF64, prob.D)
    hip_set_unit_state!(d_psi)
    hip_upload!(gws.d_damp_lut, ones(Float64, 32))
    atom_all = collect(1:prob.n)
    for s in 1:sched.K
        upload_luts!(gws, @view(delta_rad[:, s]), atom_all, prob.n)
        for r in 1:sched.q
            step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
        end
    end
    w_hat = measure_shot_mean_w(d_psi, prob, n_shots, rng)
    hip_free!(d_psi)
    return w_hat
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
    B = 4
    nvars = M * B # 9 * 4 = 36 params!
    T_max = 2.0
    n_shots = 1024
    n_iters = 150
    sched_opt = build_schedule_80S(prob, T_max, 0.025)

    println("=== P1-4: Low-Dim CRAB ($M ch x $B modes = $nvars params) + Shot-Based SPSA ($n_shots shots/eval, $n_iters iters) ===")
    rng = MersenneTwister(20268401)
    theta = zeros(Float64, nvars)
    best_theta = copy(theta)
    best_w_hat = -Inf
    history = Dict{String,Any}[]
    t0 = time()

    for it in 1:n_iters
        ak = 0.35 / (it + 15.0)^0.602
        ck = 0.25 / (it + 1.0)^0.101
        dir = [rand(rng, (-1.0, 1.0)) for _ in 1:nvars]
        tp = clamp.(theta .+ ck .* dir, -6.0, 6.0)
        tm = clamp.(theta .- ck .* dir, -6.0, 6.0)
        wp = eval_shot_cost(tp, M, B, prob, gprob, gws, sched_opt, atom_to_ch, n_shots, rng)
        wm = eval_shot_cost(tm, M, B, prob, gprob, gws, sched_opt, atom_to_ch, n_shots, rng)
        if wp > best_w_hat; best_w_hat = wp; best_theta .= tp; end
        if wm > best_w_hat; best_w_hat = wm; best_theta .= tm; end
        ghat = (wp - wm) / (2.0 * ck)
        theta .= clamp.(theta .+ ak .* ghat .* dir, -6.0, 6.0)
        if it == 1 || it % 15 == 0 || it == n_iters
            # Exact diagnostic check (not used by optimizer!)
            d_rad = crab_params_to_delta(reshape(best_theta, M, B), sched_opt, atom_to_ch, prob.n)
            r_diag = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, d_rad, collect(1:prob.n), 0.0, 0.0, 0.0, 0, 1)
            @printf("  SPSA iter %3d/%d | shot_W_best=%.3f | exact_P_opt=%.4f | exact_<W>=%.3f | %.1fs\n",
                    it, n_iters, best_w_hat, r_diag["P_emb_opt_joint"], r_diag["mean_emb_w_post"], time() - t0)
            flush(stdout)
            push!(history, Dict("iter"=>it, "best_shot_w"=>best_w_hat,
                                "exact_P_opt"=>r_diag["P_emb_opt_joint"], "exact_mean_w"=>r_diag["mean_emb_w_post"]))
        end
    end

    # Final fine-grid unitary + Full MCWF (N_cond=256) evaluation
    delta_final = crab_params_to_delta(reshape(best_theta, M, B), sched_opt, atom_to_ch, prob.n)
    sched_fine = build_schedule_80S(prob, T_max, 0.0125)
    r_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_final, collect(1:prob.n), 0.0, 0.0, 0.0, 0, 1)
    r_mcwf = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, delta_final, collect(1:prob.n),
                                      TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20268002)
    @printf("\n=== DONE P1-4 CRAB+SPSA | 36 params (10x compression) | fine_P_opt=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f | wall=%.1fs ===\n",
            r_fine["P_emb_opt_joint"], r_mcwf["survival"], r_mcwf["P_emb_opt_joint"], r_mcwf["se_P_emb_opt_joint"], time() - t0)

    payload = Dict(
        "n_channels" => M, "n_basis_per_ch" => B, "total_params" => nvars,
        "n_shots_per_eval" => n_shots, "n_iters" => n_iters,
        "total_shots_budget" => 2 * n_iters * n_shots,
        "best_theta" => best_theta, "history" => history,
        "fine_P_opt" => r_fine["P_emb_opt_joint"], "fine_mean_w" => r_fine["mean_emb_w_post"],
        "mcwf" => r_mcwf, "wall_sec" => round(time() - t0; digits=1),
    )
    out_json = joinpath(RESULTS_80S_DIR, "p1_4_crab_spsa_closedloop.json")
    open(out_json, "w") do io; write(io, to_json(payload)); end
    println("Saved:", out_json)
end

main()
