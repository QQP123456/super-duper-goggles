#!/usr/bin/env julia
# =============================================================================
# planA_v2_noise_grape_pilot.jl
#
# Controlled A/B Pilot: Noise-Aware Ancilla-Only GRAPE using USE_EXACT_NOJUMP
# non-Hermitian effective Hamiltonian:
#   H_eff(t) = H(t) - i * (gamma_opt / 2) * sum_i n_i,   gamma_opt = 1 / tau_opt
#
# Minimizes unnormalized joint expected embedded weight:
#   J = -<psi(T)|W_emb|psi(T)> + lambda_smooth * R(delta)
#     = -S(T) * E[W_emb | no-jump] + lambda_smooth * R(delta)
# where S(T) = ||psi(T)||^2 is the exact no-decay survival probability.
#
# Exact non-Hermitian adjoint:
#   Forward half-step:  D_k = diag(d_k * exp(-i * half_dt * E_k))
#   Backward half-step: D_k^dagger = diag(d_k * exp(+i * half_dt * E_k))
#   with d_k = exp(-0.25 * gamma_opt * dt * count_ones(mask_k)).
#   Both forward and backward damp cleanly (numerically stable), and
#   d(D_k)/d(delta_c) = +i * half_dt * n_c * D_k holds identically!
#
# Usage:
#   julia --threads=6 --project=@v1.12 planA_v2_noise_grape_pilot.jl --grad-check-noisy
#   julia --threads=6 --project=@v1.12 planA_v2_noise_grape_pilot.jl --run-opt \
#     --in-dir planA_v2_cyclic --role-json ... --mode gadget_role \
#     --t-max 2.0 --dt-opt 0.025 --iters 25 --maxfun 45 --tau-opt 150.0 --out-dir ...
# =============================================================================

using GRAPE
using LinearAlgebra
using Printf
using Random

if !("--skip-main" in ARGS)
    push!(ARGS, "--skip-main")
end
include(joinpath(@__DIR__, "planA_v2_ancilla_grape.jl"))

function _ng_has_flag(flag::String)
    return flag in ARGS
end

function _ng_arg_val(flag::String, default::String)
    for i in 1:(length(ARGS) - 1)
        if ARGS[i] == flag
            return ARGS[i + 1]
        end
    end
    return default
end

function make_damp_lut_ng(gamma_opt::Float64, dt::Float64)
    return [exp(-0.25 * gamma_opt * dt * Float64(nr)) for nr in 0:31]
end

function apply_diag_half_damped_out_ng!(dst::Vector{ComplexF64}, src::Vector{ComplexF64},
                                        masks::Vector{UInt32}, Vd::Vector{Float64}, Wd::Vector{Float64},
                                        delta_base::Float64, e_shift::Float64, half_dt::Float64,
                                        damp_lut::Vector{Float64}, ws::Workspace)
    D = length(src)
    nt = Threads.nthreads()
    l0 = ws.lut0; l1 = ws.lut1; l2 = ws.lut2; l3 = ws.lut3
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            m = masks[k]
            anc = l0[(m & 0xff) + 1] + l1[((m >> 8) & 0xff) + 1] +
                  l2[((m >> 16) & 0xff) + 1] + l3[((m >> 24) & 0xff) + 1]
            E = Vd[k] - delta_base * Wd[k] - anc - e_shift
            s, c = sincos(-half_dt * E)
            d = damp_lut[count_ones(m) + 1]
            dst[k] = src[k] * ComplexF64(d * c, d * s)
        end
    end
end

function accum_grad_and_step_chi_damped_ng!(chi::Vector{ComplexF64}, state::Vector{ComplexF64},
                                            masks::Vector{UInt32}, Vd::Vector{Float64}, Wd::Vector{Float64},
                                            delta_base::Float64, e_shift::Float64, dt::Float64,
                                            damp_lut::Vector{Float64}, ws::Workspace)
    D = length(chi)
    nt = Threads.nthreads()
    half_dt = 0.5 * dt
    l0 = ws.lut0; l1 = ws.lut1; l2 = ws.lut2; l3 = ws.lut3
    h0 = ws.h0; h1 = ws.h1; h2 = ws.h2; h3 = ws.h3
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        @inbounds for k in lo:hi
            m = masks[k]
            b0 = (m & 0xff) + 1
            b1 = ((m >> 8) & 0xff) + 1
            b2 = ((m >> 16) & 0xff) + 1
            b3 = ((m >> 24) & 0xff) + 1
            ck = chi[k]
            sk = state[k]
            gk = dt * (real(ck) * imag(sk) - imag(ck) * real(sk))
            h0[b0, tid] += gk
            h1[b1, tid] += gk
            h2[b2, tid] += gk
            h3[b3, tid] += gk
            anc = l0[b0] + l1[b1] + l2[b2] + l3[b3]
            E = Vd[k] - delta_base * Wd[k] - anc - e_shift
            s, c = sincos(half_dt * E)
            d = damp_lut[count_ones(m) + 1]
            chi[k] = ck * ComplexF64(d * c, d * s)
        end
    end
end

function evaluate_fg_noisy(prob::ProblemData, sched::PulseSchedule,
                           u::Matrix{Float64}, atom_to_ch::Vector{Int},
                           lambda_smooth::Float64, gamma_opt::Float64,
                           ws::Workspace,
                           all_psis::Vector{Vector{ComplexF64}},
                           phi_buf::Vector{ComplexF64})
    M, K = size(u)
    @assert K == sched.K
    delta = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        delta[m, s] = sched.win[s] * u[m, s]
    end

    D = prob.D
    q = sched.q
    dt = sched.dt
    half_dt = 0.5 * dt
    tmp = ws.out
    damp_lut = make_damp_lut_ng(gamma_opt, dt)

    fill!(all_psis[1], zero(ComplexF64))
    all_psis[1][1] = 1.0 + 0.0im

    for s in 1:K
        fill_luts!(ws, @view(delta[:, s]), atom_to_ch, prob.n)
        for r in 1:q
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt
            apply_diag_half_damped_out_ng!(phi_buf, all_psis[idx], prob.masks, prob.Vd, prob.Wd, db, es, half_dt, damp_lut, ws)
            apply_exp_X!(tmp, phi_buf, alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            apply_diag_half_damped_out_ng!(all_psis[idx + 1], tmp, prob.masks, prob.Vd, prob.Wd, db, es, half_dt, damp_lut, ws)
        end
    end

    psi = all_psis[end]
    Wd_int = prob.Wd_int
    chi = Vector{ComplexF64}(undef, D)
    nt = Threads.nthreads()
    partial_E = zeros(Float64, nt)
    partial_N = zeros(Float64, nt)
    Threads.@threads for tid in 1:nt
        lo = fld((tid - 1) * D, nt) + 1
        hi = fld(tid * D, nt)
        e_loc = 0.0
        n_loc = 0.0
        @inbounds for k in lo:hi
            pk = abs2(psi[k])
            wk = Float64(Wd_int[k])
            n_loc += pk
            e_loc -= wk * pk
            chi[k] = wk * psi[k]
        end
        partial_E[tid] = e_loc
        partial_N[tid] = n_loc
    end
    energy_cost = sum(partial_E)
    survival = sum(partial_N)
    P_opt_joint = sum(abs2(psi[k]) for k in prob.opt_indices)
    P_opt_post = survival > 0.0 ? P_opt_joint / survival : 0.0
    mean_w_post = survival > 0.0 ? -energy_cost / survival : 0.0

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

    # Backward adjoint pass
    for s in K:-1:1
        fill_luts!(ws, @view(delta[:, s]), atom_to_ch, prob.n)
        fill!(ws.h0, 0.0); fill!(ws.h1, 0.0); fill!(ws.h2, 0.0); fill!(ws.h3, 0.0)
        for r in q:-1:1
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt
            apply_diag_half_damped_out_ng!(phi_buf, all_psis[idx], prob.masks, prob.Vd, prob.Wd, db, es, half_dt, damp_lut, ws)
            accum_grad_and_step_chi_damped_ng!(chi, all_psis[idx + 1], prob.masks, prob.Vd, prob.Wd, db, es, dt, damp_lut, ws)
            apply_exp_X!(tmp, chi, -alpha, prob.lambda_max, prob.rowptr, prob.colval, ws)
            copyto!(chi, tmp)
            accum_grad_and_step_chi_damped_ng!(chi, phi_buf, prob.masks, prob.Vd, prob.Wd, db, es, dt, damp_lut, ws)
        end

        hists = (ws.h0, ws.h1, ws.h2, ws.h3)
        for atom in 1:prob.n
            ch = atom_to_ch[atom]
            ch == 0 && continue
            byte_idx = (atom - 1) >> 3
            bit = (atom - 1) & 7
            h = hists[byte_idx + 1]
            g_atom = 0.0
            for b in 0:255
                if ((b >> bit) & 1) == 1
                    @inbounds for tid in 1:nt
                        g_atom += h[b + 1, tid]
                    end
                end
            end
            grad_delta[ch, s] += g_atom
        end
    end

    grad_u = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        grad_u[m, s] = sched.win[s] * grad_delta[m, s]
    end
    total_cost = energy_cost + smooth_cost
    return (total_cost=total_cost, energy_cost=energy_cost, smooth_cost=smooth_cost,
            survival=survival, mean_emb_w=mean_w_post,
            P_opt_joint=P_opt_joint, P_opt_post=P_opt_post,
            grad_u=grad_u, delta=delta, psi=psi)
end

function build_toy_prob_ng(; a_um::Float64=5.2)
    n = 5
    coords = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    emb_weights = [10, 20, 15, 20, 12]
    center_atoms = [0, 2, 4]
    adj_mask = zeros(UInt32, n)
    for i in 1:(n - 1), j in (i + 1):n
        d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
        if d2 <= 2.25
            adj_mask[i] |= (UInt32(1) << (j - 1))
            adj_mask[j] |= (UInt32(1) << (i - 1))
        end
    end
    masks = enumerate_independent_sets(n, adj_mask)
    D = length(masks)
    rowptr, colval, max_deg = build_x_csr(n, adj_mask, masks)
    lambda_max = estimate_lambda_max(rowptr, colval, D, max_deg)
    Vd, Wd, Wd_int, w_tilde = compute_diagonals(n, coords, adj_mask, emb_weights, masks, a_um)
    mid_V = 0.5 * (minimum(Vd) + maximum(Vd))
    mid_W = 0.5 * (minimum(Wd) + maximum(Wd))
    opt_emb_w = maximum(Wd_int)
    opt_indices = findall(==(opt_emb_w), Wd_int)
    return ProblemData(n, 4, D, coords, emb_weights, w_tilde, center_atoms,
                       masks, rowptr, colval, lambda_max,
                       Vd, Wd, Wd_int, mid_V, mid_W, opt_emb_w, opt_indices)
end

function run_grad_check_noisy()
    println("=== Running --grad-check-noisy ===")
    # Test A: 5-atom toy problem with strong decay tau_opt = 10.0 us
    prob_toy = build_toy_prob_ng()
    sched_toy = build_schedule(prob_toy, 1.5, 0.01; slice_dt=0.05)
    atom_to_ch_toy = [0, 1, 0, 2, 0]
    M_toy, K_toy = 2, sched_toy.K
    rng = Random.Xoshiro(20261209)
    u_toy = (2.0 .* rand(rng, M_toy, K_toy) .- 1.0) .* (2π * 1.5)
    ws_toy = Workspace(prob_toy.D, Threads.nthreads())
    all_psis_toy = [Vector{ComplexF64}(undef, prob_toy.D) for _ in 1:(K_toy * sched_toy.q + 1)]
    phi_toy = Vector{ComplexF64}(undef, prob_toy.D)
    gamma_toy = 1.0 / 10.0
    base_toy = evaluate_fg_noisy(prob_toy, sched_toy, u_toy, atom_to_ch_toy, 0.005, gamma_toy, ws_toy, all_psis_toy, phi_toy)
    eps = 1e-5
    max_rel_toy = 0.0
    for (m, s) in [(1, 3), (1, 12), (1, 25), (2, 5), (2, 16), (2, 27)]
        up = copy(u_toy); up[m, s] += eps
        um = copy(u_toy); um[m, s] -= eps
        fp = evaluate_fg_noisy(prob_toy, sched_toy, up, atom_to_ch_toy, 0.005, gamma_toy, ws_toy, all_psis_toy, phi_toy).total_cost
        fm = evaluate_fg_noisy(prob_toy, sched_toy, um, atom_to_ch_toy, 0.005, gamma_toy, ws_toy, all_psis_toy, phi_toy).total_cost
        g_fd = (fp - fm) / (2 * eps)
        g_ad = base_toy.grad_u[m, s]
        rel = abs(g_ad - g_fd) / max(1.0, abs(g_fd))
        max_rel_toy = max(max_rel_toy, rel)
        @printf("  [Toy tau=10us] (m=%d,s=%2d): ad=%+.8f, fd=%+.8f, rel=%.2e\n", m, s, g_ad, g_fd, rel)
    end
    @assert max_rel_toy < 2e-5 "Toy noisy grad check failed: $max_rel_toy"
    @printf("PASSED Toy noisy grad check (S=%.4f, max_rel=%.2e)\n", base_toy.survival, max_rel_toy)

    # Test B: Real K23 gadget_role with tau_opt = 150.0 us
    in_dir = joinpath(@__DIR__, "planA_v2_cyclic")
    role_json = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic\atom_roles.json"
    prob = load_problem(in_dir; a_um=5.2)
    atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, "gadget_role";
                                             coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    sched = build_schedule(prob, 2.0, 0.025)
    K = sched.K
    u = (2.0 .* rand(rng, M, K) .- 1.0) .* (2π * 0.8)
    ws = Workspace(prob.D, Threads.nthreads())
    all_psis = [Vector{ComplexF64}(undef, prob.D) for _ in 1:(K * sched.q + 1)]
    phi_buf = Vector{ComplexF64}(undef, prob.D)
    gamma_k23 = 1.0 / 150.0
    lam = 0.01 / M
    base = evaluate_fg_noisy(prob, sched, u, atom_to_ch, lam, gamma_k23, ws, all_psis, phi_buf)
    max_rel = 0.0
    for (m, s) in [(1, 8), (3, 20), (6, 28), (9, 34)]
        up = copy(u); up[m, s] += eps
        um = copy(u); um[m, s] -= eps
        fp = evaluate_fg_noisy(prob, sched, up, atom_to_ch, lam, gamma_k23, ws, all_psis, phi_buf).total_cost
        fm = evaluate_fg_noisy(prob, sched, um, atom_to_ch, lam, gamma_k23, ws, all_psis, phi_buf).total_cost
        g_fd = (fp - fm) / (2 * eps)
        g_ad = base.grad_u[m, s]
        rel = abs(g_ad - g_fd) / max(1.0, abs(g_fd))
        max_rel = max(max_rel, rel)
        @printf("  [K23 gadget_role tau=150us] (m=%d,s=%2d): ad=%+.8f, fd=%+.8f, rel=%.2e\n", m, s, g_ad, g_fd, rel)
        flush(stdout)
    end
    @assert max_rel < 2e-5 "K23 noisy grad check failed: $max_rel"
    @printf("PASSED K23 noisy grad check (S=%.4f, max_rel=%.2e)\n", base.survival, max_rel)
end

function run_noisy_opt()
    in_dir = _ng_arg_val("--in-dir", joinpath(@__DIR__, "planA_v2_cyclic"))
    role_json = _ng_arg_val("--role-json", raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic\atom_roles.json")
    mode = _ng_arg_val("--mode", "gadget_role")
    T_max = parse(Float64, _ng_arg_val("--t-max", "2.0"))
    dt_opt = parse(Float64, _ng_arg_val("--dt-opt", "0.025"))
    max_iters = parse(Int, _ng_arg_val("--iters", "25"))
    max_fun = parse(Int, _ng_arg_val("--maxfun", "45"))
    tau_opt = parse(Float64, _ng_arg_val("--tau-opt", "150.0"))
    out_dir = _ng_arg_val("--out-dir", raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape\gadget_role_T2_noisy150")
    a_um = parse(Float64, _ng_arg_val("--a-um", "5.2"))

    mkpath(out_dir)
    rb_um = 8.2
    max_u_MHz = 12.0
    gamma_opt = tau_opt > 0.0 ? 1.0 / tau_opt : 0.0

    prob = load_problem(in_dir; a_um=a_um)
    atom_to_ch, ch_names = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                             coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    lambda_smooth = 0.01 / M
    sched = build_schedule(prob, T_max, dt_opt)
    K = sched.K
    nvars = M * K

    @printf("\n=== Noise-Aware Ancilla GRAPE [%s | tau_opt=%.1f us | T=%.1f us] ===\n", mode, tau_opt, T_max)
    @printf("  D=%d, n=%d, M=%d channels, K=%d slices, q=%d, dt=%.5f us, max_iters=%d, max_fun=%d\n",
            prob.D, prob.n, M, K, sched.q, sched.dt, max_iters, max_fun)
    flush(stdout)

    ws = Workspace(prob.D, Threads.nthreads())
    all_psis = [Vector{ComplexF64}(undef, prob.D) for _ in 1:(K * sched.q + 1)]
    phi_buf = Vector{ComplexF64}(undef, prob.D)

    x0 = zeros(Float64, nvars)
    lower = fill(-2π * max_u_MHz, nvars)
    upper = fill(+2π * max_u_MHz, nvars)
    bounds = vcat(reshape(fill(2.0, nvars), 1, :), reshape(lower, 1, :), reshape(upper, 1, :))
    optimizer = GRAPE.LBFGSB.L_BFGS_B(nvars, 10)

    history_rows = NamedTuple[]
    best_cost = Inf
    best_u = zeros(Float64, M, K)
    best_surv = 0.0
    best_pj = 0.0
    best_pp = 0.0
    t_start = time()
    hist_path = joinpath(out_dir, "optimization_history.csv")
    open(hist_path, "w") do io
        println(io, "fg_eval,iter,total_cost,energy_cost,smooth_cost,survival,mean_emb_w_post,P_opt_joint,P_opt_post,grad_norm,wall_sec")
    end

    cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()

    function fg(x::Vector{Float64})
        if haskey(cache, x)
            v, g = cache[x]
            return v, copy(g)
        end
        u_mat = reshape(copy(x), M, K)
        res = evaluate_fg_noisy(prob, sched, u_mat, atom_to_ch, lambda_smooth, gamma_opt, ws, all_psis, phi_buf)
        g_vec = vec(res.grad_u)
        wall = time() - t_start
        fg_idx = length(history_rows) + 1
        cur_iter = Int(optimizer.isave[30])
        gnorm = norm(g_vec)
        row = (fg_eval=fg_idx, iter=cur_iter, total_cost=res.total_cost,
               energy_cost=res.energy_cost, smooth_cost=res.smooth_cost,
               mean_emb_w=res.mean_emb_w, P_emb_opt=res.P_opt_joint,
               grad_norm=gnorm, norm_err=abs(sqrt(res.survival) - 1.0), wall_sec=wall)
        push!(history_rows, row)
        open(hist_path, "a") do io
            @printf(io, "%d,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.6e,%.2f\n",
                    fg_idx, cur_iter, res.total_cost, res.energy_cost, res.smooth_cost,
                    res.survival, res.mean_emb_w, res.P_opt_joint, res.P_opt_post, gnorm, wall)
        end
        @printf("  FG %2d (iter %2d) | J=%.5f | S=%.4f | P_j=%.6f | P_p=%.6f | <W>p=%.3f | |g|=%.3e | %.1fs\n",
                fg_idx, cur_iter, res.total_cost, res.survival, res.P_opt_joint, res.P_opt_post,
                res.mean_emb_w, gnorm, wall)
        flush(stdout)

        if res.total_cost < best_cost
            best_cost = res.total_cost
            best_u .= u_mat
            best_surv = res.survival
            best_pj = res.P_opt_joint
            best_pp = res.P_opt_post
            open(joinpath(out_dir, "best_u_checkpoint.csv"), "w") do io
                for m in 1:M
                    println(io, join([@sprintf("%.10f", best_u[m, s]) for s in 1:K], ","))
                end
            end
        end
        cache[copy(x)] = (res.total_cost, copy(g_vec))
        return res.total_cost, g_vec
    end

    _val, _xopt = optimizer(fg, x0, bounds; m=10, factr=1e4, pgtol=1e-10,
                            iprint=-1, maxiter=max_iters, maxfun=max_fun)
    opt_wall = time() - t_start
    stop_reason = String(strip(String(copy(optimizer.task))))
    iters_done = Int(optimizer.isave[30])

    # Write standard pulse CSVs + unitary fine-grid verification
    write_pulse_and_eval(prob, sched, best_u, atom_to_ch, ch_names, out_dir, mode,
                         history_rows, iters_done, stop_reason, opt_wall,
                         a_um, rb_um, lambda_smooth, max_u_MHz)

    meta = Dict{String,Any}(
        "tau_opt_us" => tau_opt,
        "gamma_opt_per_us" => gamma_opt,
        "opt_wall_sec" => round(opt_wall; digits=2),
        "best_total_cost" => best_cost,
        "best_opt_grid_survival" => best_surv,
        "best_opt_grid_P_opt_joint" => best_pj,
        "best_opt_grid_P_opt_post" => best_pp,
        "iters_done" => iters_done,
        "fg_evals" => length(history_rows),
        "stop_reason" => stop_reason,
    )
    open(joinpath(out_dir, "noisy_opt_meta.json"), "w") do io
        println(io, to_json(meta))
    end
end

if _ng_has_flag("--grad-check-noisy")
    run_grad_check_noisy()
elseif _ng_has_flag("--run-opt")
    run_noisy_opt()
else
    println("Specify --grad-check-noisy or --run-opt")
end
