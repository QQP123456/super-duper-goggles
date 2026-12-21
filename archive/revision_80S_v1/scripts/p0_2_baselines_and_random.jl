#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/p0_2_baselines_and_random.jl
#
# P0-2 (87Rb 80S1/2, a=6.50um, d_end=20MHz, tau=203.71us):
#   1) Strong Baseline B1: Joint nonlinear global Omega(t) + Delta(t) optimization
#      (8 low-dim smooth CRAB params, coordinate/SPSA-refined on GPU, K23 & C5, T=2us)
#   2) Strong Baseline B2 (Scheme 1): Static spatial ancilla slope scaling
#      (static per-role multiplier on linear ramp, single global waveform)
#   3) Random-Group Controls (same channel count as parity_role & gadget_role):
#      - K23 T=2.0 us: 5 random seeds of 6-ch & 5 random seeds of 9-ch
#      - C5  T=2.0 us: 5 random seeds of 6-ch & 5 random seeds of 10-ch
#      Each evaluated with 40-iter GRAPE + N_cond=256 CRN-paired Full MCWF!
# =============================================================================

include(joinpath(@__DIR__, "common_80S.jl"))

function build_custom_schedule_80S(prob::ProblemData, T_max::Float64, dt_target::Float64,
                                   c_om::Vector{Float64}, c_db::Vector{Float64}; slice_dt::Float64=0.05)
    t_ramp = 0.25
    omega_max = 2π * OMEGA_MAX_80S_MHz
    delta_start = 2π * DELTA_START_80S_MHz
    delta_end = 2π * DELTA_END_80S_MHz
    K = Int(round(T_max / slice_dt))
    q = max(1, Int(round(slice_dt / dt_target)))
    dt = slice_dt / q
    t_mid = [(s - 0.5) * slice_dt for s in 1:K]
    win = [sin(π * t / T_max)^2 for t in t_mid]

    function eval_om(t)
        base = pulse_omega(t, T_max, t_ramp, omega_max)
        w = sin(π * t / T_max)^2
        mod = 1.0
        for (k, ck) in enumerate(c_om)
            mod += ck * w * sin(k * π * t / T_max)
        end
        return clamp(base * mod, 0.0, 2π * 5.0)
    end
    function eval_db(t)
        base = pulse_delta(t, T_max, t_ramp, delta_start, delta_end)
        w = sin(π * t / T_max)^2
        add = 0.0
        for (k, ck) in enumerate(c_db)
            add += (2π * ck) * w * sin(k * π * t / T_max)
        end
        return base + add
    end

    omega_slice = [eval_om(t) for t in t_mid]
    delta_base_slice = [eval_db(t) for t in t_mid]
    omega_sub = Matrix{Float64}(undef, q, K)
    delta_base_sub = Matrix{Float64}(undef, q, K)
    e_shift_sub = Matrix{Float64}(undef, q, K)
    for s in 1:K
        t0 = (s - 1) * slice_dt
        for r in 1:q
            t = t0 + (r - 0.5) * dt
            omega_sub[r, s] = eval_om(t)
            db = eval_db(t)
            delta_base_sub[r, s] = db
            e_shift_sub[r, s] = prob.mid_V - db * prob.mid_W
        end
    end
    return PulseSchedule(T_max, K, q, dt, t_mid, win,
                         omega_sub, delta_base_sub, e_shift_sub,
                         omega_slice, delta_base_slice)
end

function run_joint_global_opt(topo::String, prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace, T_max::Float64, seed_crn::Int)
    println("\n--- [Strong Baseline B1: Joint Nonlinear Omega(t)+Delta(t)] $topo T=$(T_max)us ---")
    atom_all = collect(1:prob.n)
    zero_delta = zeros(Float64, prob.n, Int(round(T_max / 0.05)))
    # 8-dim parameter vector: 4 Fourier modes for Omega(t) scaling + 4 modes for Delta_base(t) MHz
    theta = zeros(Float64, 8)
    best_theta = copy(theta)
    best_w = -Inf
    rng = MersenneTwister(20268201)

    function eval_theta(th::Vector{Float64})
        sc = build_custom_schedule_80S(prob, T_max, 0.025, th[1:4], th[5:8])
        r = evaluate_open_system_gpu(gprob, prob, gws, sc, zero_delta, atom_all, 0.0, 0.0, 0.0, 0, 1)
        return r["mean_emb_w_post"], r["P_emb_opt_joint"]
    end

    # 80-iter SPSA with step decay (160 fast GPU forward evals ~ 75s)
    scales = [0.25, 0.25, 0.20, 0.20, 3.0, 3.0, 2.0, 2.0]
    for it in 1:80
        ak = 0.20 / (it + 10.0)^0.602
        ck = 0.15 / (it + 1.0)^0.101
        delta_dir = [rand(rng, (-1.0, 1.0)) for _ in 1:8]
        tp = theta .+ ck .* scales .* delta_dir
        tm = theta .- ck .* scales .* delta_dir
        wp, pp = eval_theta(tp)
        wm, pm = eval_theta(tm)
        if wp > best_w; best_w = wp; best_theta .= tp; end
        if wm > best_w; best_w = wm; best_theta .= tm; end
        ghat = (wp - wm) / (2.0 * ck)
        theta .+= ak .* scales .* ghat .* delta_dir
        # Clamp reasonable physical bounds
        for i in 1:4; theta[i] = clamp(theta[i], -0.45, 0.45); end
        for i in 5:8; theta[i] = clamp(theta[i], -6.0, 6.0); end
    end
    sc_fine = build_custom_schedule_80S(prob, T_max, 0.0125, best_theta[1:4], best_theta[5:8])
    r_fine = evaluate_open_system_gpu(gprob, prob, gws, sc_fine, zero_delta, atom_all, 0.0, 0.0, 0.0, 0, 1)
    sc_mcwf = build_custom_schedule_80S(prob, T_max, 0.025, best_theta[1:4], best_theta[5:8])
    r_mcwf = evaluate_open_system_gpu(gprob, prob, gws, sc_mcwf, zero_delta, atom_all,
                                      TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_crn)
    @printf("  [Joint Global Omega+Delta %s T=%.0f] fine_P_opt=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f\n",
            topo, T_max, r_fine["P_emb_opt_joint"], r_mcwf["survival"], r_mcwf["P_emb_opt_joint"], r_mcwf["se_P_emb_opt_joint"])
    return Dict("best_theta"=>best_theta, "fine_P_opt"=>r_fine["P_emb_opt_joint"],
                "fine_mean_w"=>r_fine["mean_emb_w_post"], "mcwf"=>r_mcwf)
end

function run_static_slope_baseline(topo::String, prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace, T_max::Float64, seed_crn::Int)
    println("\n--- [Strong Baseline B2: Static Ancilla Slope Scaling (Scheme 1)] $topo T=$(T_max)us ---")
    # Pure static spatial pattern x single global time waveform:
    # delta_a(t) = (alpha_role[a] - 1.0) * w_tilde[a] * delta_base(t), locked centers (alpha=1)
    cset = Set(prob.center_atoms)
    max_w = maximum(prob.emb_weights)
    sched_opt = build_schedule_80S(prob, T_max, 0.025)
    K = sched_opt.K
    atom_all = collect(1:prob.n)
    delta_mat = zeros(Float64, prob.n, K)

    # Grid search over (s_chain, s_end) in [0.85..1.15]^2 -> 7x7 = 49 GPU evals (~22s)
    best_w = -Inf
    best_pair = (1.0, 1.0)
    for sc in range(0.85, 1.15; length=7), se in range(0.85, 1.15; length=7)
        for s in 1:K
            db = sched_opt.delta_base_slice[s]
            for a in 1:prob.n
                if (a - 1) in cset
                    delta_mat[a, s] = 0.0
                else
                    fac = (prob.emb_weights[a] == max_w) ? (sc - 1.0) : (se - 1.0)
                    delta_mat[a, s] = fac * prob.w_tilde[a] * db
                end
            end
        end
        r = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, delta_mat, atom_all, 0.0, 0.0, 0.0, 0, 1)
        if r["mean_emb_w_post"] > best_w
            best_w = r["mean_emb_w_post"]
            best_pair = (sc, se)
        end
    end
    sc, se = best_pair
    for s in 1:K
        db = sched_opt.delta_base_slice[s]
        for a in 1:prob.n
            if (a - 1) in cset
                delta_mat[a, s] = 0.0
            else
                fac = (prob.emb_weights[a] == max_w) ? (sc - 1.0) : (se - 1.0)
                delta_mat[a, s] = fac * prob.w_tilde[a] * db
            end
        end
    end
    sched_fine = build_schedule_80S(prob, T_max, 0.0125)
    r_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_mat, atom_all, 0.0, 0.0, 0.0, 0, 1)
    r_mcwf = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, delta_mat, atom_all,
                                      TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_crn)
    @printf("  [Static Slope %s T=%.0f] best=(%.2f,%.2f) | fine_P_opt=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f\n",
            topo, T_max, sc, se, r_fine["P_emb_opt_joint"], r_mcwf["survival"], r_mcwf["P_emb_opt_joint"], r_mcwf["se_P_emb_opt_joint"])
    return Dict("best_scales"=>[sc, se], "fine_P_opt"=>r_fine["P_emb_opt_joint"],
                "fine_mean_w"=>r_fine["mean_emb_w_post"], "mcwf"=>r_mcwf)
end

function run_random_controls(topo::String, prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                             M_list::Vector{Int}, n_seeds::Int, T_max::Float64, seed_crn::Int)
    out = Dict{String,Any}()
    atom_all = collect(1:prob.n)
    rand_root = joinpath(DATA_80S_ROOT, "random_controls_$(topo)")
    mkpath(rand_root)

    for M in M_list
        p_fine_list = Float64[]
        p_mcwf_list = Float64[]
        s_mcwf_list = Float64[]
        recs = Dict{String,Any}[]
        println("\n--- [Random-Group Control] $topo M=$(M)ch x $(n_seeds) seeds (T=$(T_max)us) ---")
        for k in 1:n_seeds
            rseed = (topo == "k23" ? 91000 : 92000) + 100 * M + k
            pdir = joinpath(rand_root, "rand_$(M)ch_s$(k)_T$(Int(T_max))")
            csv_path, sum_path = optimize_and_save_80S(prob, gprob, gws, "random_group", T_max, pdir;
                                                       max_iters=40, max_fun=65, rand_seed=rseed, rand_M=M, resume=true)
            sched_f, delta_rad, _, _ = load_waveform_csv_80S(csv_path, prob, 0.0125)
            rf = evaluate_open_system_gpu(gprob, prob, gws, sched_f, delta_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
            sched_m, _, _, _ = load_waveform_csv_80S(csv_path, prob, 0.025)
            rm = evaluate_open_system_gpu(gprob, prob, gws, sched_m, delta_rad, atom_all,
                                          TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_crn)
            push!(p_fine_list, rf["P_emb_opt_joint"])
            push!(p_mcwf_list, rm["P_emb_opt_joint"])
            push!(s_mcwf_list, rm["survival"])
            push!(recs, Dict("seed"=>rseed, "fine_P_opt"=>rf["P_emb_opt_joint"],
                             "mcwf_S"=>rm["survival"], "mcwf_P_joint"=>rm["P_emb_opt_joint"],
                             "mcwf_se_P_joint"=>rm["se_P_emb_opt_joint"]))
            @printf("    seed %d/%d | fine_P_opt=%.4f | MCWF P_j=%.4f+-%.4f\n",
                    k, n_seeds, rf["P_emb_opt_joint"], rm["P_emb_opt_joint"], rm["se_P_emb_opt_joint"])
            flush(stdout)
        end
        out["$(M)ch"] = Dict(
            "M" => M, "n_seeds" => n_seeds,
            "fine_P_opt_mean" => mean(p_fine_list), "fine_P_opt_std" => std(p_fine_list),
            "mcwf_P_joint_mean" => mean(p_mcwf_list), "mcwf_P_joint_std" => std(p_mcwf_list),
            "mcwf_S_mean" => mean(s_mcwf_list), "records" => recs,
        )
        @printf("  ==> [Random %s %dch Summary] fine_P_opt=%.2f%% +- %.2f%% | MCWF P_j=%.2f%% +- %.2f%%\n",
                topo, M, mean(p_fine_list)*100, std(p_fine_list)*100, mean(p_mcwf_list)*100, std(p_mcwf_list)*100)
    end
    return out
end

function main()
    t0 = time()
    all_res = Dict{String,Any}()
    for (topo, in_dir, m_list, seed_crn) in [
        ("k23", raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic", [6, 9],  20268002),
        ("c5",  raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5",     [6, 10], 20268102),
    ]
        prob = load_problem_80S(in_dir)
        gprob = to_gpu_problem(prob)
        gws = GPUWorkspace(prob.D, prob.n)
        res_t = Dict{String,Any}()
        res_t["joint_global_T2"] = run_joint_global_opt(topo, prob, gprob, gws, 2.0, seed_crn)
        res_t["static_slope_T2"] = run_static_slope_baseline(topo, prob, gprob, gws, 2.0, seed_crn)
        res_t["random_controls_T2"] = run_random_controls(topo, prob, gprob, gws, m_list, 5, 2.0, seed_crn)
        all_res[topo] = res_t
    end
    out_json = joinpath(RESULTS_80S_DIR, "p0_2_baselines_and_random.json")
    open(out_json, "w") do io; write(io, to_json(all_res)); end
    @printf("\n=== P0-2 COMPLETE! Saved %s (wall %.1f min) ===\n", out_json, (time() - t0) / 60.0)
end

main()
