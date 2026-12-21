#!/usr/bin/env julia
# Multi-start (5 random initializations) for C5 T=2.0 us (gadget_role & parity_role)
# to escape the w=344 local trap from x0=0 AND document multi-init robustness (P1-6).
include(joinpath(@__DIR__, "common_80S.jl"))

function run_multistart_c5(mode::String, tag::String, n_starts::Int=5)
    in_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5"
    role_json = joinpath(in_dir, "atom_roles.json")
    prob = load_problem_80S(in_dir)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_to_ch, ch_names = build_channel_map_80S(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                 coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    T_max = 2.0
    sched = build_schedule_80S(prob, T_max, 0.025)
    K = sched.K
    nvars = M * K
    lambda_smooth = 0.01 / M
    all_psis_gpu = [hip_alloc(ComplexF64, prob.D) for _ in 1:(K * sched.q + 1)]
    d_phi = hip_alloc(ComplexF64, prob.D)
    d_chi = hip_alloc(ComplexF64, prob.D)
    d_gk = hip_alloc(Float64, prob.D)

    best_overall_w = -Inf
    best_overall_popt = -1.0
    best_overall_delta = zeros(Float64, prob.n, K)
    best_overall_maxd = 0.0
    start_logs = Dict{String,Any}[]

    println("\n=== Multi-Start ($n_starts seeds) for C5 $tag ($M ch, T=2.0 us) ===")
    for s_idx in 1:n_starts
        rng = MersenneTwister(20268500 + 100 * M + s_idx)
        x0 = s_idx == 1 ? zeros(Float64, nvars) : (2π * 0.8) .* randn(rng, nvars)
        max_u_MHz = 12.0
        lower = fill(-2π * max_u_MHz, nvars); upper = fill(+2π * max_u_MHz, nvars)
        bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))
        optimizer = L_BFGS_B(nvars, 10)
        best_cost = Inf; best_u = zeros(Float64, M, K)
        cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()
        t0 = time()
        function fg(x::Vector{Float64})
            if haskey(cache, x); v, g = cache[x]; return v, copy(g); end
            u_mat = reshape(copy(x), M, K)
            res = evaluate_fg_gpu(gprob, sched, u_mat, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)
            g_vec = vec(res.grad_u)
            if res.total_cost < best_cost; best_cost = res.total_cost; best_u .= u_mat; end
            cache[copy(x)] = (res.total_cost, copy(g_vec))
            return res.total_cost, g_vec
        end
        optimizer(fg, x0, bounds; m=10, factr=1e4, pgtol=1e-10, iprint=-1, maxiter=40, maxfun=65)
        best_delta = Matrix{Float64}(undef, M, K)
        @inbounds for s in 1:K, m in 1:M; best_delta[m, s] = sched.win[s] * best_u[m, s]; end
        delta_atom_rad = zeros(Float64, prob.n, K)
        for s in 1:K, a in 1:prob.n
            ch = atom_to_ch[a]
            delta_atom_rad[a, s] = ch > 0 ? best_delta[ch, s] : 0.0
        end
        sched_fine = build_schedule_80S(prob, T_max, 0.0125)
        rf = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_atom_rad, collect(1:prob.n), 0.0, 0.0, 0.0, 0, 1)
        @printf("  start %d/%d | fine_P_opt=%.4f | <W>=%.3f | wall=%.1fs\n",
                s_idx, n_starts, rf["P_emb_opt_joint"], rf["mean_emb_w_post"], time() - t0)
        flush(stdout)
        push!(start_logs, Dict("start"=>s_idx, "fine_P_opt"=>rf["P_emb_opt_joint"], "fine_mean_w"=>rf["mean_emb_w_post"]))
        if rf["mean_emb_w_post"] > best_overall_w
            best_overall_w = rf["mean_emb_w_post"]
            best_overall_popt = rf["P_emb_opt_joint"]
            best_overall_delta .= delta_atom_rad
            best_overall_maxd = maximum(abs.(best_delta)) / (2π)
        end
    end

    for v in all_psis_gpu; hip_free!(v); end
    hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk); GC.gc(false)

    # Save best waveform & re-run CRN-paired N_cond=256 MCWF + 4096 shots
    rname = "$(tag)_T2"
    pdir = joinpath(DATA_80S_ROOT, "pulses_c5", rname)
    csv_path = joinpath(pdir, "best_atom_detuning_MHz.csv")
    save_waveform_csv_80S(csv_path, prob, sched, best_overall_delta)
    sum_path = joinpath(pdir, "run_summary.json")
    open(sum_path, "w") do io
        write(io, to_json(Dict(
            "regime"=>"87Rb_80S1_2_a6.50um_d20MHz", "mode"=>mode, "n_channels"=>M,
            "T_max_us"=>T_max, "n_multistart"=>n_starts, "starts"=>start_logs,
            "max_abs_delta_MHz"=>round(best_overall_maxd; digits=6),
            "fine_grid_P_emb_opt"=>best_overall_popt, "fine_grid_mean_emb_w"=>best_overall_w,
        )))
    end
    mcwf_root = joinpath(DATA_80S_ROOT, "mcwf_main")
    mcwf_json = joinpath(mcwf_root, "c5_$(rname)_full_mcwf.json")
    shots_json = joinpath(mcwf_root, "c5_$(rname)_full_mcwf_shots.json")
    res = evaluate_open_system_gpu(
        gprob, prob, gws, sched, best_overall_delta, collect(1:prob.n),
        TAU_80S_US, FRAC_TO_G_80S, GAMMA_DEPH_80S, 256, 20268102;
        save_shots=4096, shots_out_path=shots_json,
    )
    res["topology"] = "c5"; res["run_name"] = rname; res["mode"] = mode
    res["regime"] = "87Rb_80S1_2_a6.50um_d20MHz_tau203.71us"; res["opt_emb_w"] = prob.opt_emb_w
    open(mcwf_json, "w") do io; write(io, to_json(res)); end
    @printf("  ==> [BEST C5 %s] fine_P_opt=%.4f | MCWF S=%.4f+-%.4f | P_j=%.4f+-%.4f | P_post=%.4f\n",
            rname, best_overall_popt, res["survival"], res["se_survival"],
            res["P_emb_opt_joint"], res["se_P_emb_opt_joint"], res["P_emb_opt_post"])
    flush(stdout)
end

run_multistart_c5("gadget_role", "gadget_role", 5)
run_multistart_c5("parity_role", "parity_role", 5)
