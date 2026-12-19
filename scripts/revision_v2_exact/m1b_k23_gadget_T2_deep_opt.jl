#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m1b_k23_gadget_T2_deep_opt.jl
#
# Deep optimization ceiling probe for K23 9ch gadget_role at T=2.0 us (v2_exact).
# Investigates whether the 67.07% closed / 52.00% open result in m1 (which hit
# max_iters=40 in all 5 starts) is a true physical symmetry ceiling or an
# under-convergence artifact, without overwriting m1's original pulse directory.
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

function extract_channel_u_from_csv(csv_path::String, prob::ProblemData, sched::PulseSchedule,
                                    atom_to_ch::Vector{Int}, M::Int)
    _, delta_atom_rad, _, _ = load_waveform_csv_v2(csv_path, prob, sched.dt)
    u_mat = zeros(Float64, M, sched.K)
    counts = zeros(Int, M)
    for a in 1:prob.n
        ch = atom_to_ch[a]
        if ch > 0
            counts[ch] += 1
            for s in 1:sched.K
                w = sched.win[s]
                u_mat[ch, s] += w > 1e-6 ? (delta_atom_rad[a, s] / w) : 0.0
            end
        end
    end
    for ch in 1:M
        if counts[ch] > 0
            u_mat[ch, :] ./= counts[ch]
        end
    end
    return u_mat
end

function make_smooth_random_u(M::Int, K::Int, sched::PulseSchedule, rng::AbstractRNG; amp_MHz::Float64=2.5, n_modes::Int=4)
    u_mat = zeros(Float64, M, K)
    T = sched.T_max
    for ch in 1:M
        for b in 1:n_modes
            c = (2π * amp_MHz / sqrt(n_modes)) * randn(rng) / b
            for s in 1:K
                u_mat[ch, s] += c * sin(b * π * sched.t_mid[s] / T)
            end
        end
    end
    return clamp.(u_mat, -2π * 9.0, 2π * 9.0)
end

function main()
    t0 = time()
    println("============================================================================")
    println("=== m1b: K23 9ch gadget_role T=2.0 us Deep Optimization Ceiling Probe ===")
    println("============================================================================")

    prob, src_dir = load_problem_v2("k23")
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    role_json = joinpath(src_dir, "atom_roles.json")
    atom_to_ch, ch_names = build_channel_map_v2(prob.n, prob.center_atoms, prob.emb_weights, "gadget_role";
                                                coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    T_max = 2.0
    sched = build_schedule_v2(prob, T_max, 0.025)
    sched_fine = build_schedule_v2(prob, T_max, 0.0125)
    K = sched.K
    nvars = M * K
    atom_all = collect(1:prob.n)

    all_psis_gpu = [hip_alloc(ComplexF64, prob.D) for _ in 1:(K * sched.q + 1)]
    d_phi = hip_alloc(ComplexF64, prob.D)
    d_chi = hip_alloc(ComplexF64, prob.D)
    d_gk  = hip_alloc(Float64, prob.D)

    max_u_MHz = 10.0
    lower = fill(-2π * max_u_MHz, nvars)
    upper = fill(+2π * max_u_MHz, nvars)
    bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))

    # Build 5 diverse starts:
    #   1) warm-start from existing m1 gadget_role_T2 pulse (continue to 150 iters, same lambda_smooth)
    #   2) zero init with 150 iters (same lambda_smooth)
    #   3-5) 3 smooth low-freq random starts with 150 iters (same lambda_smooth)
    #   6) relaxed smoothness (lambda_smooth = 0.001 / M) from best start so far (diagnostic: is smoothness limiting?)
    old_csv = joinpath(DATA_V2_ROOT, "pulses_k23", "gadget_role_T2", "best_atom_detuning_MHz.csv")
    u_warm = isfile(old_csv) ? extract_channel_u_from_csv(old_csv, prob, sched, atom_to_ch, M) : zeros(Float64, M, K)

    rng = MersenneTwister(20261218)
    starts = Tuple{String, Vector{Float64}, Float64}[
        ("warm_from_m1_lam001", vec(u_warm), 0.01 / M),
        ("zero_init_lam001",    zeros(Float64, nvars), 0.01 / M),
        ("smooth_rand1_lam001", vec(make_smooth_random_u(M, K, sched, rng; amp_MHz=2.5, n_modes=4)), 0.01 / M),
        ("smooth_rand2_lam001", vec(make_smooth_random_u(M, K, sched, rng; amp_MHz=3.5, n_modes=5)), 0.01 / M),
        ("smooth_rand3_lam001", vec(make_smooth_random_u(M, K, sched, rng; amp_MHz=2.0, n_modes=3)), 0.01 / M),
    ]

    function run_probe_start(label::String, x0::Vector{Float64}, lam_s::Float64; max_iters::Int=150, max_fun::Int=220)
        ts = time()
        optimizer = L_BFGS_B(nvars, 10)
        b_cost = Inf; b_u = zeros(Float64, M, K); fgc = 0
        cache = Dict{Vector{Float64}, Tuple{Float64, Vector{Float64}}}()
        function fg(x::Vector{Float64})
            if haskey(cache, x); v, g = cache[x]; return v, copy(g); end
            u_mat = reshape(copy(x), M, K)
            res = evaluate_fg_gpu(gprob, sched, u_mat, atom_to_ch, lam_s, gws, all_psis_gpu, d_phi, d_chi, d_gk)
            g_vec = vec(res.grad_u)
            fgc += 1
            if res.total_cost < b_cost; b_cost = res.total_cost; b_u .= u_mat; end
            cache[copy(x)] = (res.total_cost, copy(g_vec))
            return res.total_cost, g_vec
        end
        optimizer(fg, copy(x0), bounds; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=max_iters, maxfun=max_fun)
        stop_r = String(strip(String(copy(optimizer.task))))

        delta_rad = zeros(Float64, prob.n, K)
        max_d = 0.0
        for s in 1:K, a in 1:prob.n
            ch = atom_to_ch[a]
            if ch > 0
                d = sched.win[s] * b_u[ch, s]
                delta_rad[a, s] = d
                if abs(d) > max_d; max_d = abs(d); end
            end
        end
        rf = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
        wall = time() - ts
        @printf("  [%-22s] fine_P_opt=%.4f | <W>=%.2f/%d | max|d|=%.3f MHz | fg=%3d | wall=%.1fs | %s\n",
                label, rf["P_emb_opt_joint"], rf["mean_emb_w_post"], prob.opt_emb_w, max_d / (2π), fgc, wall, stop_r)
        flush(stdout)
        return Dict{String,Any}(
            "label" => label, "lambda_smooth" => lam_s, "max_iters" => max_iters, "fg_evals" => fgc,
            "stop_reason" => stop_r, "wall_sec" => round(wall; digits=2),
            "max_abs_delta_MHz" => round(max_d / (2π); digits=4),
            "fine_P_emb_opt" => rf["P_emb_opt_joint"],
            "fine_mean_emb_w" => rf["mean_emb_w_post"],
        ), b_u, delta_rad
    end

    trial_logs = Dict{String,Any}[]
    best_std_p = -1.0; best_std_u = zeros(Float64, M, K); best_std_delta = zeros(Float64, prob.n, K); best_std_label = ""

    for (label, x0, lam_s) in starts
        info, bu, dr = run_probe_start(label, x0, lam_s; max_iters=150, max_fun=220)
        push!(trial_logs, info)
        if info["fine_P_emb_opt"] > best_std_p
            best_std_p = info["fine_P_emb_opt"]
            best_std_u .= bu
            best_std_delta .= dr
            best_std_label = label
        end
    end

    # Also test relaxed smoothness from best_std_u to see if lambda_smooth was the bottleneck
    info_rel, bu_rel, dr_rel = run_probe_start("relaxed_lam0001_from_best", vec(best_std_u), 0.001 / M; max_iters=150, max_fun=220)
    push!(trial_logs, info_rel)

    for v in all_psis_gpu; hip_free!(v); end
    hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk); GC.gc(false)

    # Save best standard-smoothness pulse in separate dir (never overwrite original m1!)
    out_dir = joinpath(DATA_V2_ROOT, "pulses_k23", "gadget_role_T2_deep")
    mkpath(out_dir)
    save_waveform_csv_v2(joinpath(out_dir, "best_atom_detuning_MHz.csv"), prob, sched, best_std_delta)

    # Evaluate MCWF N_cond=256 CRN-paired (identical seed 20269002 as m1!)
    println("\nRunning CRN-paired MCWF (N_cond=256, seed=20269002) on best standard-smoothness deep pulse ($best_std_label)...")
    mcwf_std = evaluate_open_system_gpu_paired(
        gprob, prob, gws, sched, best_std_delta, atom_all,
        TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20269002;
        save_shots=4096, shots_out_path=joinpath(out_dir, "k23_gadget_role_T2_deep_shots.json"),
    )
    @printf("  [MCWF STD BEST %-20s] fine=%.4f | S=%.4f+-%.4f | P_j=%.4f+-%.4f | P_post=%.4f\n",
            best_std_label, best_std_p, mcwf_std["survival"], mcwf_std["se_survival"],
            mcwf_std["P_emb_opt_joint"], mcwf_std["se_P_emb_opt_joint"], mcwf_std["P_emb_opt_post"])

    mcwf_rel = nothing
    if info_rel["fine_P_emb_opt"] > best_std_p + 0.01
        println("\nRelaxed-smoothness pulse gained >1 pp; running MCWF (N_cond=256, seed=20269002)...")
        save_waveform_csv_v2(joinpath(out_dir, "best_relaxed_atom_detuning_MHz.csv"), prob, sched, dr_rel)
        mcwf_rel = evaluate_open_system_gpu_paired(
            gprob, prob, gws, sched, dr_rel, atom_all,
            TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20269002,
        )
        @printf("  [MCWF RELAXED] fine=%.4f | S=%.4f+-%.4f | P_j=%.4f+-%.4f | P_post=%.4f\n",
                info_rel["fine_P_emb_opt"], mcwf_rel["survival"], mcwf_rel["se_survival"],
                mcwf_rel["P_emb_opt_joint"], mcwf_rel["se_P_emb_opt_joint"], mcwf_rel["P_emb_opt_post"])
    end

    out_json = joinpath(RESULTS_V2_DIR, "m1b_k23_gadget_T2_deep_opt.json")
    open(out_json, "w") do io
        write(io, to_json(Dict(
            "regime" => "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50",
            "topology" => "k23", "mode" => "gadget_role", "n_channels" => M, "T_max_us" => T_max,
            "m1_reference_40iter" => Dict("fine_P_emb_opt" => 0.670692, "open_P_joint" => 0.5200),
            "trials" => trial_logs,
            "best_std_label" => best_std_label,
            "best_std_fine_P_emb_opt" => best_std_p,
            "best_std_mcwf" => mcwf_std,
            "relaxed_fine_P_emb_opt" => info_rel["fine_P_emb_opt"],
            "relaxed_mcwf" => mcwf_rel,
            "total_wall_min" => round((time() - t0) / 60.0; digits=2),
        )))
    end
    println("\nSaved: ", out_json)
    @printf("=== m1b DONE in %.2f min ===\n", (time() - t0) / 60.0)
end

main()
