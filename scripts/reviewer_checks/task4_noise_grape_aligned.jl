#!/usr/bin/env julia
# =============================================================================
# scripts/reviewer_checks/task4_noise_grape_aligned.jl
#
# Task 4 (Reviewer Checks):
# Align Fig. 10(f) noise-aware (USE_EXACT_NOJUMP) GRAPE budget at T=2.0 us
# on K23 9-ch gadget_role with the exact main-table unitary budget:
#   iters = 40, maxfun = 65, dt_opt = 0.025, lambda_smooth = 0.01 / 9,
#   tau_opt = 150.0 us (gamma_opt = 1/150 us^-1).
#
# 1. Runs finite-difference gradient check (< 1e-6) for damped HIP adjoint.
# 2. Runs 40-iter L-BFGS-B non-Hermitian GRAPE on RX 9070 XT (HIP).
# 3. Evaluates BOTH the aligned noise-aware pulse AND the canonical main-table
#    unitary pulse (gadget_role_T2, 94.64%) under identical 3-channel Full MCWF
#    (N_cond = 160, tau = 150 us, f = 0.25, gamma_deph = 0.04 us^-1, dt = 0.025,
#    same seed = 20261220 + 100000*9) for a strictly paired comparison.
#
# Strictly read-only on existing data; writes only to results/reviewer_checks/.
# =============================================================================

using LinearAlgebra
using Printf
using Random
using Statistics
using LBFGSB

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GR_DIR = joinpath(REPO_ROOT, "gadget-reduction")
const OUT_DIR = joinpath(REPO_ROOT, "results", "reviewer_checks")
mkpath(OUT_DIR)

include(joinpath(GR_DIR, "hip_gpu", "planA_v2_grape_hip.jl"))

function evaluate_fg_noisy_hip(gprob::GPUProblem, sched::PulseSchedule,
                               u::Matrix{Float64}, atom_to_ch::Vector{Int},
                               lambda_smooth::Float64, gamma_opt::Float64,
                               gws::GPUWorkspace,
                               all_psis_gpu::Vector{HipBuf{ComplexF64}},
                               d_phi::HipBuf{ComplexF64},
                               d_chi::HipBuf{ComplexF64},
                               d_gk::HipBuf{Float64})
    M, K = size(u)
    q = sched.q
    dt = sched.dt
    half_dt = 0.5 * dt
    D32 = Int32(gprob.D)

    hip_upload!(gws.d_damp_lut, make_damp_lut_cpu(gamma_opt, dt))

    delta = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        delta[m, s] = sched.win[s] * u[m, s]
    end

    # Forward non-Hermitian damped pass
    hip_set_unit_state!(all_psis_gpu[1])
    for s in 1:K
        upload_luts!(gws, @view(delta[:, s]), atom_to_ch, gprob.n)
        for r in 1:q
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt
            hip_diag_half_damped_out!(
                d_phi, all_psis_gpu[idx], gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, half_dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, gws.d_damp_lut, D32
            )
            apply_exp_X_gpu!(gws.d_out, d_phi, alpha, gprob, gws)
            hip_diag_half_damped_out!(
                all_psis_gpu[idx + 1], gws.d_out, gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, half_dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, gws.d_damp_lut, D32
            )
        end
    end

    d_psi_T = all_psis_gpu[end]
    obs = calc_final_obs_gpu(d_psi_T, gprob, gws)
    norm2 = obs.norm2
    mean_w = obs.mean_w
    P_opt_post = obs.p_opt
    P_opt_joint = norm2 * P_opt_post
    energy_cost = -norm2 * mean_w

    hip_init_chi!(d_chi, d_psi_T, gprob.d_Wd_int, D32)

    smooth_cost = 0.0
    grad_delta = zeros(Float64, M, K)
    if lambda_smooth > 0.0 && K >= 2
        inv_2pi = 1.0 / (2π)
        inv_2pi2 = inv_2pi * inv_2pi
        for s in 1:(K - 1), m in 1:M
            diff_rad = delta[m, s + 1] - delta[m, s]
            diff_MHz = diff_rad * inv_2pi
            smooth_cost += lambda_smooth * diff_MHz * diff_MHz
            g_s = 2.0 * lambda_smooth * diff_rad * inv_2pi2
            grad_delta[m, s] -= g_s
            grad_delta[m, s + 1] += g_s
        end
    end

    # Backward damped adjoint pass
    for s in K:-1:1
        upload_luts!(gws, @view(delta[:, s]), atom_to_ch, gprob.n)
        for r in q:-1:1
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt

            hip_diag_half_damped_out!(
                d_phi, all_psis_gpu[idx], gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, half_dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, gws.d_damp_lut, D32
            )
            # Step 1: accumulate g_k and multiply chi by exp(+i half_dt E)
            hip_accum_gk_and_step_chi!(
                d_chi, d_gk, all_psis_gpu[idx + 1], gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, D32
            )
            # Step 2: multiply chi by real damping factor d_k (half_dt=0 => phase=1)
            hip_diag_half_damped!(
                d_chi, gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                0.0, 0.0, 0.0, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, gws.d_damp_lut, D32
            )
            reduce_gk_into_grad_delta!(grad_delta, s, d_gk, gprob, gws, atom_to_ch)

            apply_exp_X_gpu!(gws.d_out, d_chi, -alpha, gprob, gws)
            hip_copy_d2d!(d_chi, gws.d_out)

            hip_accum_gk_and_step_chi!(
                d_chi, d_gk, d_phi, gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, D32
            )
            hip_diag_half_damped!(
                d_chi, gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                0.0, 0.0, 0.0, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, gws.d_damp_lut, D32
            )
            reduce_gk_into_grad_delta!(grad_delta, s, d_gk, gprob, gws, atom_to_ch)
        end
    end

    grad_u = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        grad_u[m, s] = sched.win[s] * grad_delta[m, s]
    end
    total_cost = energy_cost + smooth_cost
    return (total_cost=total_cost, energy_cost=energy_cost, smooth_cost=smooth_cost,
            survival=norm2, mean_emb_w=mean_w, P_opt_joint=P_opt_joint, P_opt_post=P_opt_post,
            grad_u=grad_u, delta=delta)
end

function main()
    in_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    role_json = joinpath(in_dir, "atom_roles.json")
    unitary_csv = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape\gadget_role_T2\best_atom_detuning_MHz.csv"

    T_max = 2.0
    dt_opt = 0.025
    max_iters = 40
    max_fun = 65
    tau_opt = 150.0
    gamma_opt = 1.0 / tau_opt

    println("=== Task 4: Budget-Aligned Noise-Aware GRAPE (K23 gadget_role, T=2.0 us, iters=40) on $(hip_device_name()) ===")
    prob = load_problem(in_dir; a_um=5.2)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_to_ch, ch_names = build_channel_map_gpu(prob.n, prob.center_atoms, prob.emb_weights, "gadget_role";
                                                 coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    lambda_smooth = 0.01 / M
    sched = build_schedule(prob, T_max, dt_opt)
    K = sched.K
    nvars = M * K

    all_psis_gpu = [hip_alloc(ComplexF64, prob.D) for _ in 1:(K * sched.q + 1)]
    d_phi = hip_alloc(ComplexF64, prob.D)
    d_chi = hip_alloc(ComplexF64, prob.D)
    d_gk = hip_alloc(Float64, prob.D)

    # 1) Damped Adjoint Gradient Check
    println("\n--- [Step 1] Damped Non-Hermitian Adjoint Gradient Check ---")
    rng_gc = MersenneTwister(20261240)
    u_gc = 0.5 .* (2.0 .* rand(rng_gc, M, K) .- 1.0) .* (2π)
    res0 = evaluate_fg_noisy_hip(gprob, sched, u_gc, atom_to_ch, lambda_smooth, gamma_opt, gws, all_psis_gpu, d_phi, d_chi, d_gk)
    eps = 1e-5
    max_rel = 0.0
    for (m, s) in [(1, 8), (5, 20), (9, 34)]
        up = copy(u_gc); up[m, s] += eps
        um = copy(u_gc); um[m, s] -= eps
        rp = evaluate_fg_noisy_hip(gprob, sched, up, atom_to_ch, lambda_smooth, gamma_opt, gws, all_psis_gpu, d_phi, d_chi, d_gk)
        rm = evaluate_fg_noisy_hip(gprob, sched, um, atom_to_ch, lambda_smooth, gamma_opt, gws, all_psis_gpu, d_phi, d_chi, d_gk)
        fd = (rp.total_cost - rm.total_cost) / (2 * eps)
        ad = res0.grad_u[m, s]
        rel = abs(ad - fd) / max(1.0, abs(ad), abs(fd))
        max_rel = max(max_rel, rel)
        @printf("  [Noisy grad] (m=%d,s=%2d): ad=%+.8f, fd=%+.8f, rel=%.2e\n", m, s, ad, fd, rel)
    end
    @assert max_rel < 1e-6 "Noisy grad check FAILED: max_rel=$max_rel"
    @printf("PASSED damped grad check (max_rel=%.2e)\n", max_rel)
    flush(stdout)

    # 2) Full 40-iter L-BFGS-B Noise-Aware Optimization (exact same budget as main table)
    println("\n--- [Step 2] Running 40-iter Noise-Aware GRAPE (maxfun=65, tau_opt=150 us) ---")
    max_u_MHz = 12.0
    x0 = zeros(Float64, nvars)
    lower = fill(-2π * max_u_MHz, nvars)
    upper = fill(+2π * max_u_MHz, nvars)
    bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))
    optimizer = L_BFGS_B(nvars, 10)

    best_cost = Inf
    best_u = zeros(Float64, M, K)
    fg_count = 0
    t_start = time()
    cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()

    function fg(x::Vector{Float64})
        if haskey(cache, x)
            v, g = cache[x]
            return v, copy(g)
        end
        u_mat = reshape(copy(x), M, K)
        res = evaluate_fg_noisy_hip(gprob, sched, u_mat, atom_to_ch, lambda_smooth, gamma_opt, gws, all_psis_gpu, d_phi, d_chi, d_gk)
        g_vec = vec(res.grad_u)
        fg_count += 1
        cur_iter = Int(optimizer.isave[30])
        if res.total_cost < best_cost
            best_cost = res.total_cost
            best_u .= u_mat
        end
        if fg_count == 1 || fg_count % 5 == 0
            @printf("  FG %2d (iter %2d) | J=%.5f | S_nj=%.4f | P_opt_j=%.4f | <W>_post=%.3f | %.1fs\n",
                    fg_count, cur_iter, res.total_cost, res.survival, res.P_opt_joint, res.mean_emb_w, time() - t_start)
            flush(stdout)
        end
        cache[copy(x)] = (res.total_cost, copy(g_vec))
        return res.total_cost, g_vec
    end

    _val, _xopt = optimizer(fg, x0, bounds; m=10, factr=1e4, pgtol=1e-10,
                            iprint=-1, maxiter=max_iters, maxfun=max_fun)
    opt_wall = time() - t_start
    iters_done = Int(optimizer.isave[30])
    stop_reason = String(strip(String(copy(optimizer.task))))

    for v in all_psis_gpu; hip_free!(v); end
    hip_free!(d_phi); hip_free!(d_chi); hip_free!(d_gk)
    GC.gc(false)

    # Save aligned noise-aware waveform CSV inside results/reviewer_checks/
    best_delta = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        best_delta[m, s] = sched.win[s] * best_u[m, s]
    end
    max_abs_delta_MHz = maximum(abs.(best_delta)) / (2π)
    delta_noisy_rad = zeros(Float64, prob.n, K)
    for s in 1:K, a in 1:prob.n
        ch = atom_to_ch[a]
        delta_noisy_rad[a, s] = ch > 0 ? best_delta[ch, s] : 0.0
    end
    noisy_csv = joinpath(OUT_DIR, "task4_gadget_role_T2_noisy150_iter40.csv")
    open(noisy_csv, "w") do io
        println(io, "slice_idx,t_mid_us," * join(["atom_$(a - 1)_MHz" for a in 1:prob.n], ","))
        for s in 1:K
            db_MHz = sched.delta_base_slice[s] / (2π)
            vals = [@sprintf("%.8f", prob.w_tilde[a] * db_MHz + delta_noisy_rad[a, s] / (2π)) for a in 1:prob.n]
            @printf(io, "%d,%.6f,%s\n", s, sched.t_mid[s], join(vals, ","))
        end
    end

    # 3) Strictly paired evaluation: Fine-grid Unitary + Full 3-Channel MCWF (N_cond=160, identical seed)
    println("\n--- [Step 3] Strictly Paired Evaluation (Unitary fine-grid + Full MCWF N_cond=160) ---")
    atom_all = collect(1:prob.n)
    sched_fine = build_schedule(prob, T_max, 0.0125; slice_dt=0.05)
    sched_mcwf, delta_uni_rad, _, _ = load_atom_detuning_csv_gpu(unitary_csv, prob, 0.025)
    _, delta_noisy_loaded, _, _ = load_atom_detuning_csv_gpu(noisy_csv, prob, 0.025)

    uni_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_uni_rad, atom_all, 0.0, 0.0, 0.0, 0, 1)
    noi_fine = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_noisy_loaded, atom_all, 0.0, 0.0, 0.0, 0, 1)

    paired_seed = 20261220 + 900000
    uni_mcwf = evaluate_open_system_gpu(gprob, prob, gws, sched_mcwf, delta_uni_rad, atom_all,
                                        150.0, 0.25, 0.04, 160, paired_seed)
    noi_mcwf = evaluate_open_system_gpu(gprob, prob, gws, sched_mcwf, delta_noisy_loaded, atom_all,
                                        150.0, 0.25, 0.04, 160, paired_seed)

    @printf("  [Unitary-opt  iter40] fine_P_opt=%.4f | MCWF S=%.4f+-%.4f | P_joint=%.4f+-%.4f | P_post=%.4f | <Nr>=%.3f\n",
            uni_fine["P_emb_opt_joint"], uni_mcwf["survival"], uni_mcwf["se_survival"],
            uni_mcwf["P_emb_opt_joint"], uni_mcwf["se_P_emb_opt_joint"],
            uni_mcwf["P_emb_opt_post"], uni_mcwf["time_avg_Nr_nojump"])
    @printf("  [Noise-aware  iter40] fine_P_opt=%.4f | MCWF S=%.4f+-%.4f | P_joint=%.4f+-%.4f | P_post=%.4f | <Nr>=%.3f\n",
            noi_fine["P_emb_opt_joint"], noi_mcwf["survival"], noi_mcwf["se_survival"],
            noi_mcwf["P_emb_opt_joint"], noi_mcwf["se_P_emb_opt_joint"],
            noi_mcwf["P_emb_opt_post"], noi_mcwf["time_avg_Nr_nojump"])
    @printf("  [Paired Delta (Noisy - Unitary)] dS=%+.2f pp | dP_joint=%+.2f pp | dP_post=%+.2f pp | d<Nr>=%+.3f\n",
            (noi_mcwf["survival"] - uni_mcwf["survival"]) * 100,
            (noi_mcwf["P_emb_opt_joint"] - uni_mcwf["P_emb_opt_joint"]) * 100,
            (noi_mcwf["P_emb_opt_post"] - uni_mcwf["P_emb_opt_post"]) * 100,
            noi_mcwf["time_avg_Nr_nojump"] - uni_mcwf["time_avg_Nr_nojump"])

    out_payload = Dict(
        "device" => hip_device_name(),
        "budget" => Dict("T_max_us" => T_max, "dt_opt_us" => dt_opt, "max_iters" => max_iters,
                         "max_fun" => max_fun, "tau_opt_us" => tau_opt, "lambda_smooth" => lambda_smooth),
        "grad_check_max_rel" => max_rel,
        "noisy_opt" => Dict("iters_done" => iters_done, "fg_evals" => fg_count, "opt_wall_sec" => round(opt_wall; digits=2),
                            "stop_reason" => stop_reason, "best_cost" => best_cost,
                            "max_abs_delta_MHz" => round(max_abs_delta_MHz; digits=6),
                            "csv_path" => noisy_csv),
        "unitary_fine_P_opt" => uni_fine["P_emb_opt_joint"],
        "noisy_fine_P_opt" => noi_fine["P_emb_opt_joint"],
        "unitary_mcwf" => uni_mcwf,
        "noisy_mcwf" => noi_mcwf,
        "paired_delta_pp" => Dict(
            "dS_pp" => (noi_mcwf["survival"] - uni_mcwf["survival"]) * 100,
            "dP_joint_pp" => (noi_mcwf["P_emb_opt_joint"] - uni_mcwf["P_emb_opt_joint"]) * 100,
            "dP_post_pp" => (noi_mcwf["P_emb_opt_post"] - uni_mcwf["P_emb_opt_post"]) * 100,
            "dNr" => noi_mcwf["time_avg_Nr_nojump"] - uni_mcwf["time_avg_Nr_nojump"],
        ),
    )
    out_json = joinpath(OUT_DIR, "task4_noise_grape_aligned.json")
    open(out_json, "w") do io
        write(io, to_json(out_payload))
    end
    println("Saved Task 4 JSON: $out_json")
end

main()
