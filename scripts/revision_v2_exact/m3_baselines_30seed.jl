#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m3_baselines_30seed.jl
#
# Stage 3 (DESTROYS Referee Points #3 & #7):
#   1) Strong Baseline B1: 16-param Joint Nonlinear Global Omega(t) + Delta(t)
#      optimized by global Full CMA-ES (no local SPSA trap!) + N_cond=256 MCWF
#      on K23 & C5 (T=2.0 us).
#   2) Strong Baseline B2: Long Quasi-Adiabatic Sweeps T = 6.0, 8.0 us
#      (both linear baseline AND optimized global_delta!) in closed + Open MCWF
#      (N_cond=256) on K23 & C5 -> directly refutes "just sweep slower" critique.
#   3) Strong Baseline B3: Static Spatial Slope Scaling (Scheme 1) in v2_exact.
#   4) 30-Seed Random-Partition Distribution (C5 10ch x 30 seeds, K23 9ch x 30 seeds,
#      40-iter GRAPE each!) -> exact CDF, median, IQR, catastrophic-failure rate,
#      and exact empirical percentile of deterministic gadget_role!
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

function build_joint_global_sched(prob::ProblemData, T_max::Float64, dt_target::Float64,
                                  c_om::Vector{Float64}, c_db::Vector{Float64}; slice_dt::Float64=0.05)
    t_ramp = 0.25
    omega_max = 2π * OMEGA_MAX_MHz
    delta_start = 2π * DELTA_START_MHz
    delta_end = 2π * DELTA_END_MHz
    K = Int(round(T_max / slice_dt))
    q = max(1, Int(round(slice_dt / dt_target)))
    dt = slice_dt / q
    t_mid = [(s - 0.5) * slice_dt for s in 1:K]
    win = [sin(π * t / T_max)^2 for t in t_mid]

    function eval_om(t)
        base = pulse_omega(t, T_max, t_ramp, omega_max)
        w = sin(π * t / T_max)^2
        mod = 1.0
        for (k, ck) in enumerate(c_om); mod += ck * w * sin(k * π * t / T_max); end
        return clamp(base * mod, 0.0, 2π * 5.0)
    end
    function eval_db(t)
        base = pulse_delta(t, T_max, t_ramp, delta_start, delta_end)
        w = sin(π * t / T_max)^2
        add = 0.0
        for (k, ck) in enumerate(c_db); add += (2π * ck) * w * sin(k * π * t / T_max); end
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

function run_cmaes_global_16p(topo::String, prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                              T_max::Float64, seed_crn::Int)
    println("\n--- [B1: 16-param Joint Global Omega(t)+Delta(t) via CMA-ES] $topo T=$(T_max)us ---")
    atom_all = collect(1:prob.n)
    zero_delta = zeros(Float64, prob.n, Int(round(T_max / 0.05)))
    # Scaled coordinates in [-1, 1]^16 -> c_om in [-0.45, 0.45]^8, c_db in [-6.0, 6.0]^8
    scales = vcat(fill(0.45, 8), fill(6.0, 8))
    N = 16; lam = 12; mu = 6
    raw_w = [log(mu + 0.5) - log(i) for i in 1:mu]
    weights = raw_w ./ sum(raw_w); mu_eff = 1.0 / sum(weights .^ 2)
    cc = (4.0 + mu_eff/N) / (N + 4.0 + 2.0*mu_eff/N)
    cs = (mu_eff + 2.0) / (N + mu_eff + 5.0)
    c1 = 2.0 / ((N + 1.3)^2 + mu_eff)
    cmu = min(1.0 - c1, 2.0*(mu_eff - 2.0 + 1.0/mu_eff) / ((N + 2.0)^2 + mu_eff))
    damps = 1.0 + 2.0*max(0.0, sqrt((mu_eff-1.0)/(N+1.0)) - 1.0) + cs
    chiN = sqrt(N)*(1.0 - 1.0/(4.0*N) + 1.0/(21.0*N^2))

    m = zeros(Float64, N); sigma = 0.35
    pc = zeros(Float64, N); ps = zeros(Float64, N)
    C = Matrix{Float64}(I, N, N); Bmat = Matrix{Float64}(I, N, N); Dvec = ones(Float64, N)
    rng = MersenneTwister(topo == "k23" ? 20269301 : 20269302)
    best_x = zeros(Float64, N); best_f = -Inf

    for gen in 1:35
        ys = Vector{Vector{Float64}}(undef, lam)
        fs = Vector{Float64}(undef, lam)
        for k in 1:lam
            z = randn(rng, N)
            y = Bmat * (Dvec .* z)
            x = clamp.(m .+ sigma .* y, -1.0, 1.0)
            ys[k] = (x .- m) ./ max(sigma, 1e-12)
            th = x .* scales
            sc = build_joint_global_sched(prob, T_max, 0.025, th[1:8], th[9:16])
            r = evaluate_open_system_gpu(gprob, prob, gws, sc, zero_delta, atom_all, 0.0, 0.0, 0.0, 0, 1)
            fs[k] = r["mean_emb_w_post"]
            if fs[k] > best_f; best_f = fs[k]; best_x .= x; end
        end
        ord = sortperm(fs; rev=true)
        y_w = sum(weights[i] .* ys[ord[i]] for i in 1:mu)
        m .= clamp.(m .+ sigma .* y_w, -1.0, 1.0)
        invsqrt_yw = Bmat * ((Bmat' * y_w) ./ Dvec)
        ps .= (1.0 - cs).*ps .+ sqrt(cs*(2.0-cs)*mu_eff).*invsqrt_yw
        ps_norm = norm(ps)
        hsig = ps_norm / sqrt(1.0 - (1.0-cs)^(2*gen)) < (1.4 + 2.0/(N+1.0))*chiN ? 1.0 : 0.0
        pc .= (1.0 - cc).*pc .+ hsig*sqrt(cc*(2.0-cc)*mu_eff).*y_w
        C_mu = sum(weights[i] .* (ys[ord[i]] * ys[ord[i]]') for i in 1:mu)
        c1a = c1*(1.0 - (1.0-hsig)*cc*(2.0-cc))
        C .= (1.0 - c1a - cmu).*C .+ c1.*(pc*pc') .+ cmu.*C_mu
        C .= 0.5.*(C .+ C')
        sigma = clamp(sigma * exp((cs/damps)*(ps_norm/chiN - 1.0)), 0.01, 1.0)
        ev = eigen(Symmetric(C)); Dvec .= sqrt.(max.(ev.values, 1e-10)); Bmat .= ev.vectors
    end
    best_th = best_x .* scales
    sc_fine = build_joint_global_sched(prob, T_max, 0.0125, best_th[1:8], best_th[9:16])
    r_fine = evaluate_open_system_gpu(gprob, prob, gws, sc_fine, zero_delta, atom_all, 0.0, 0.0, 0.0, 0, 1)
    sc_mcwf = build_joint_global_sched(prob, T_max, 0.025, best_th[1:8], best_th[9:16])
    r_mcwf = evaluate_open_system_gpu_paired(gprob, prob, gws, sc_mcwf, zero_delta, atom_all,
                                             TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_crn)
    @printf("  [Joint Global 16p CMA-ES %s T=%.0f] fine=%.4f | MCWF S=%.4f | P_j=%.4f+-%.4f\n",
            topo, T_max, r_fine["P_emb_opt_joint"], r_mcwf["survival"], r_mcwf["P_emb_opt_joint"], r_mcwf["se_P_emb_opt_joint"])
    flush(stdout)
    return Dict("best_theta"=>best_th, "fine_P_opt"=>r_fine["P_emb_opt_joint"],
                "fine_mean_w"=>r_fine["mean_emb_w_post"], "mcwf"=>r_mcwf)
end

function run_long_quasi_adiabatic(topo::String, prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace, role_json::String)
    println("\n--- [B2: Long Quasi-Adiabatic Sweeps T=6.0, 8.0 us (Linear + Optimized Global)] $topo ---")
    atom_all = collect(1:prob.n)
    rows = Dict{String,Any}[]
    for T_max in (6.0, 8.0)
        seed_crn = (topo == "k23" ? 20269000 : 20269100) + Int(T_max)
        for (tag, mode) in [("baseline", "baseline"), ("global_d", "global_delta")]
            pdir = joinpath(DATA_V2_ROOT, "long_sweeps", "$(topo)_$(tag)_T$(Int(T_max))")
            # For T=6,8 use slice_dt=0.10 (60/80 slices) to keep GRAPE VRAM <= 5 GB!
            csv_path = joinpath(pdir, "best_atom_detuning_MHz.csv")
            mkpath(pdir)
            sched_opt = build_schedule_v2(prob, T_max, 0.05; slice_dt=0.10) # dt=0.05 for fast T=6,8 opt
            K = sched_opt.K
            delta_rad = zeros(Float64, prob.n, K)
            if mode == "global_delta"
                atom_to_ch = ones(Int, prob.n)
                M = 1; nvars = K
                all_psis = [hip_alloc(ComplexF64, prob.D) for _ in 1:(K * sched_opt.q + 1)]
                d_phi = hip_alloc(ComplexF64, prob.D); d_chi = hip_alloc(ComplexF64, prob.D); d_gk = hip_alloc(Float64, prob.D)
                lower = fill(-2π*10.0, nvars); upper = fill(2π*10.0, nvars)
                bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))
                opt = L_BFGS_B(nvars, 10)
                bc = Inf; bu = zeros(Float64, 1, K)
                cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()
                function fg(x::Vector{Float64})
                    haskey(cache, x) && return (cache[x][1], copy(cache[x][2]))
                    um = reshape(copy(x), 1, K)
                    res = evaluate_fg_gpu(gprob, sched_opt, um, atom_to_ch, 0.01, gws, all_psis, d_phi, d_chi, d_gk)
                    gv = vec(res.grad_u)
                    if res.total_cost < bc; bc = res.total_cost; bu .= um; end
                    cache[copy(x)] = (res.total_cost, copy(gv))
                    return res.total_cost, gv
                end
                opt(fg, zeros(Float64, nvars), bounds; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=40, maxfun=65)
                for v in all_psis; hip_free!(v); end
                hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk); GC.gc(false)
                for s in 1:K, a in 1:prob.n; delta_rad[a, s] = sched_opt.win[s] * bu[1, s]; end
            end
            save_waveform_csv_v2(csv_path, prob, sched_opt, delta_rad)
            sc_fine = build_schedule_v2(prob, T_max, 0.0125; slice_dt=0.10)
            rf = evaluate_open_system_gpu(gprob, prob, gws, sc_fine, delta_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
            sc_mcwf = build_schedule_v2(prob, T_max, 0.05; slice_dt=0.10) # 120/160 steps -> ~2.6 GB VRAM
            rm = evaluate_open_system_gpu_paired(gprob, prob, gws, sc_mcwf, delta_rad, atom_all,
                                                 TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_crn)
            @printf("  [Long %s %s T=%.0fus] fine=%.4f | MCWF S=%.4f+-%.4f | P_j=%.4f+-%.4f | P_post=%.4f\n",
                    topo, tag, T_max, rf["P_emb_opt_joint"], rm["survival"], rm["se_survival"],
                    rm["P_emb_opt_joint"], rm["se_P_emb_opt_joint"], rm["P_emb_opt_post"])
            flush(stdout)
            push!(rows, Dict("topology"=>topo, "mode"=>tag, "T_max_us"=>T_max,
                             "fine_P_opt"=>rf["P_emb_opt_joint"], "mcwf"=>rm))
        end
    end
    return rows
end

function run_static_slope_v2(topo::String, prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace, T_max::Float64, seed_crn::Int)
    println("\n--- [B3: Static Spatial Slope Scaling (Scheme 1)] $topo T=$(T_max)us ---")
    cset = Set(prob.center_atoms); max_w = maximum(prob.emb_weights)
    sched_opt = build_schedule_v2(prob, T_max, 0.025); K = sched_opt.K
    atom_all = collect(1:prob.n); delta_mat = zeros(Float64, prob.n, K)
    best_w = -Inf; best_pair = (1.0, 1.0)
    for sc in range(0.85, 1.15; length=7), se in range(0.85, 1.15; length=7)
        for s in 1:K
            db = sched_opt.delta_base_slice[s]
            for a in 1:prob.n
                if (a - 1) in cset; delta_mat[a, s] = 0.0
                else
                    fac = (prob.emb_weights[a] == max_w) ? (sc - 1.0) : (se - 1.0)
                    delta_mat[a, s] = fac * prob.w_tilde[a] * db
                end
            end
        end
        r = evaluate_open_system_gpu(gprob, prob, gws, sched_opt, delta_mat, atom_all, 0.0, 0.0, 0.0, 0, 1)
        if r["mean_emb_w_post"] > best_w; best_w = r["mean_emb_w_post"]; best_pair = (sc, se); end
    end
    sc, se = best_pair
    for s in 1:K
        db = sched_opt.delta_base_slice[s]
        for a in 1:prob.n
            if (a - 1) in cset; delta_mat[a, s] = 0.0
            else
                fac = (prob.emb_weights[a] == max_w) ? (sc - 1.0) : (se - 1.0)
                delta_mat[a, s] = fac * prob.w_tilde[a] * db
            end
        end
    end
    rf = evaluate_open_system_gpu(gprob, prob, gws, build_schedule_v2(prob, T_max, 0.0125), delta_mat, atom_all, 0.0, 0.0, 0.0, 0, 1)
    rm = evaluate_open_system_gpu_paired(gprob, prob, gws, sched_opt, delta_mat, atom_all,
                                         TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_crn)
    @printf("  [Static Slope %s T=%.0f] scales=(%.2f,%.2f) | fine=%.4f | MCWF P_j=%.4f+-%.4f\n",
            topo, T_max, sc, se, rf["P_emb_opt_joint"], rm["P_emb_opt_joint"], rm["se_P_emb_opt_joint"])
    return Dict("best_scales"=>[sc, se], "fine_P_opt"=>rf["P_emb_opt_joint"], "mcwf"=>rm)
end

function run_30seed_random_dist(topo::String, prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                                M::Int, seed_base::Int, seed_crn::Int; n_seeds::Int=30)
    println("\n--- [30-Seed Random-Partition Distribution] $topo M=$(M)ch T=2.0us ($n_seeds seeds) ---")
    T_max = 2.0; atom_all = collect(1:prob.n)
    recs = Dict{String,Any}[]
    for idx in 1:n_seeds
        rs = seed_base + idx
        pdir = joinpath(DATA_V2_ROOT, "random_dist_30", "$(topo)_rand$(M)ch_s$(rs)_T2")
        csv_p, sum_p = optimize_grape_v2(prob, gprob, gws, "random_group", T_max, pdir;
                                         rand_seed=rs, rand_M=M, max_iters=40, max_fun=65, resume=true)
        stxt = read(sum_p, String)
        mf = match(r"\"fine_grid_P_emb_opt\"\s*:\s*([0-9.eE+-]+)", stxt)
        fp = parse(Float64, mf.captures[1])
        push!(recs, Dict("seed"=>rs, "csv"=>csv_p, "fine_P_opt"=>fp))
    end
    # Sort by fine_P_opt and evaluate Open MCWF (N_cond=256) on 5 quantiles (min, Q25, med, Q75, max)!
    pvals = [r["fine_P_opt"] for r in recs]
    ord = sortperm(pvals)
    q_idxs = unique([ord[1], ord[max(1, n_seeds ÷ 4)], ord[(n_seeds + 1) ÷ 2], ord[min(n_seeds, (3 * n_seeds) ÷ 4)], ord[end]])
    q_mcwf = Dict{String,Any}[]
    for qi in q_idxs
        rec = recs[qi]
        sc_m, dr, _, _ = load_waveform_csv_v2(rec["csv"], prob, 0.025)
        rm = evaluate_open_system_gpu_paired(gprob, prob, gws, sc_m, dr, atom_all,
                                             TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, seed_crn)
        push!(q_mcwf, Dict("seed"=>rec["seed"], "fine_P_opt"=>rec["fine_P_opt"],
                           "mcwf_P_joint"=>rm["P_emb_opt_joint"], "mcwf_se"=>rm["se_P_emb_opt_joint"],
                           "mcwf_S"=>rm["survival"]))
    end
    # Also read deterministic gadget_role fine_P_opt for exact percentile rank!
    gr_sum = joinpath(DATA_V2_ROOT, "pulses_$(topo)", "gadget_role_T2", "run_summary.json")
    gr_fine = NaN
    pct_rank = NaN
    if isfile(gr_sum)
        mf = match(r"\"fine_grid_P_emb_opt\"\s*:\s*([0-9.eE+-]+)", read(gr_sum, String))
        if mf !== nothing
            gr_fine = parse(Float64, mf.captures[1])
            pct_rank = 100.0 * count(x -> x <= gr_fine, pvals) / n_seeds
        end
    end
    n_fail_10 = count(x -> x < 0.10, pvals)
    n_fail_50 = count(x -> x < 0.50, pvals)
    @printf("  [SUMMARY %s rand %dch (N=%d)] mean=%.2f%% std=%.2f%% | min=%.2f%% Q25=%.2f%% med=%.2f%% Q75=%.2f%% max=%.2f%% | fail(<10%%)=%d/%d | fail(<50%%)=%d/%d | gadget_role=%.2f%% (pct=%.1f%%)\n",
            topo, M, n_seeds, 100*mean(pvals), 100*std(pvals),
            100*minimum(pvals), 100*quantile(pvals, 0.25), 100*median(pvals), 100*quantile(pvals, 0.75), 100*maximum(pvals),
            n_fail_10, n_seeds, n_fail_50, n_seeds, 100*gr_fine, pct_rank)
    flush(stdout)
    return Dict(
        "M" => M, "n_seeds" => n_seeds,
        "fine_P_opt_all" => pvals, "seeds" => [r["seed"] for r in recs],
        "mean" => mean(pvals), "std" => std(pvals),
        "min" => minimum(pvals), "q25" => quantile(pvals, 0.25), "median" => median(pvals),
        "q75" => quantile(pvals, 0.75), "max" => maximum(pvals),
        "n_fail_below_10pct" => n_fail_10, "n_fail_below_50pct" => n_fail_50,
        "gadget_role_fine_P_opt" => gr_fine, "gadget_role_percentile" => pct_rank,
        "quantile_mcwf_records" => q_mcwf,
    )
end

function main()
    t0 = time()
    only_topo = get(ENV, "V2_M3_TOPO", "all")
    all_specs = [("k23", 9, 20269002, 95100), ("c5", 10, 20269102, 95200)]
    specs = only_topo == "all" ? all_specs : [s for s in all_specs if s[1] == only_topo]
    out = Dict{String,Any}("regime" => "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50")
    for (topo, M_gr, crn_T2, rseed) in specs
        prob, src_dir = load_problem_v2(topo)
        gprob = to_gpu_problem(prob)
        gws = GPUWorkspace(prob.D, prob.n)
        role_json = joinpath(src_dir, "atom_roles.json")
        out[topo] = Dict{String,Any}(
            "joint_global_16p_T2" => run_cmaes_global_16p(topo, prob, gprob, gws, 2.0, crn_T2),
            "long_sweeps_T6_T8"   => run_long_quasi_adiabatic(topo, prob, gprob, gws, role_json),
            "static_slope_T2"     => run_static_slope_v2(topo, prob, gprob, gws, 2.0, crn_T2),
            "random_30seed_T2"    => run_30seed_random_dist(topo, prob, gprob, gws, M_gr, rseed, crn_T2; n_seeds=30),
        )
        hip_free!(gprob.d_masks); hip_free!(gprob.d_rowptr); hip_free!(gprob.d_colval)
        hip_free!(gprob.d_Vd); hip_free!(gprob.d_Wd); hip_free!(gprob.d_Wd_int)
        hip_free!(gws.d_w0); hip_free!(gws.d_w1); hip_free!(gws.d_w2); hip_free!(gws.d_out); hip_free!(gws.d_buf)
        hip_free!(gws.d_l0); hip_free!(gws.d_l1); hip_free!(gws.d_l2); hip_free!(gws.d_l3); hip_free!(gws.d_damp_lut)
        hip_free!(gws.d_red1); hip_free!(gws.d_red2); hip_free!(gws.d_occ_blocks)
        GC.gc(false)
    end
    out["total_wall_min"] = round((time() - t0) / 60.0; digits=2)
    fname = only_topo == "all" ? "m3_strong_baselines_and_30seed.json" : "m3_strong_baselines_and_30seed_$(only_topo).json"
    out_json = joinpath(RESULTS_V2_DIR, fname)
    open(out_json, "w") do io; write(io, to_json(out)); end
    @printf("\n=== STAGE 3 COMPLETE -> %s (wall %.1f min) ===\n", out_json, (time()-t0)/60.0)
end

main()
