#!/usr/bin/env julia
# =============================================================================
# cuda_gpu/planA_v2_grape_cuda.jl
#
# GPU-Accelerated (CUDA.jl + LBFGSB.jl) Locked-Center Ancilla GRAPE Optimizer.
# Kept strictly separate from CPU scripts in ../; reuses verified GPU primitives
# from ./planA_v2_mcwf_cuda.jl.
#
# Modes:
#   --grad-check-gpu  : Exact adjoint vs finite-difference check on GPU (<1e-6)
#   --run-opt         : Full L-BFGS-B optimization + fine-grid (dt=0.0125) GPU verify
#                       Writes best_atom_detuning_MHz.csv & run_summary.json
# =============================================================================

include(joinpath(@__DIR__, "planA_v2_mcwf_cuda.jl"))

using LBFGSB

# ---------- Channel Map (verbatim from CPU) ----------

function parse_json_string_array_gpu(json_path::AbstractString, key::AbstractString)
    txt = read(json_path, String)
    pat = Regex("\"" * key * "\"\\s*:\\s*\\[([^\\]]*)\\]")
    m = match(pat, txt)
    m === nothing && error("Could not find array key '$key' in $json_path")
    out = String[]
    for qm in eachmatch(r"\"([^\"]+)\"", m.captures[1])
        push!(out, qm.captures[1])
    end
    return out
end

function build_channel_map_gpu(n::Int, center_atoms::Vector{Int}, emb_weights::Vector{Int}, mode::String;
                               coords::Union{Nothing,Vector{Tuple{Float64,Float64}}}=nothing,
                               role_json::String="")
    cset = Set(center_atoms)
    atom_to_ch = zeros(Int, n)
    ch_names = String[]
    if mode == "grouped"
        anc_ws = [emb_weights[i] for i in 1:n if !((i - 1) in cset)]
        max_w = maximum(anc_ws); min_w = minimum(anc_ws)
        push!(ch_names, "anc_chain_w$(max_w)"); push!(ch_names, "anc_end_w$(min_w)")
        for i in 1:n
            (i - 1) in cset && continue
            atom_to_ch[i] = (emb_weights[i] == max_w) ? 1 : 2
        end
    elseif mode == "parity_role"
        @assert coords !== nothing && length(coords) == n
        adj = [Int[] for _ in 1:n]
        for i in 1:(n - 1), j in (i + 1):n
            d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
            if d2 <= 2.25
                push!(adj[i], j); push!(adj[j], i)
            end
        end
        d_cen = fill(-1, n)
        q = Int[]
        for c0 in center_atoms
            d_cen[c0 + 1] = 0; push!(q, c0 + 1)
        end
        head = 1
        while head <= length(q)
            u = q[head]; head += 1
            for v in adj[u]
                if d_cen[v] == -1
                    d_cen[v] = d_cen[u] + 1; push!(q, v)
                end
            end
        end
        min_anc_w = minimum(emb_weights[i] for i in 1:n if !((i - 1) in cset))
        labels = Vector{String}(undef, n)
        for i in 1:n
            if (i - 1) in cset
                labels[i] = "CENTER"
            else
                deg_i = length(adj[i])
                role = (emb_weights[i] == min_anc_w) ? "end" : (deg_i >= 3 ? "junc" : "chain")
                labels[i] = "anc_$(role)_p$(d_cen[i] % 2)"
            end
        end
        canon = ["anc_chain_p0", "anc_chain_p1", "anc_junc_p0", "anc_junc_p1", "anc_end_p0", "anc_end_p1"]
        present = Set(labels[i] for i in 1:n if !((i - 1) in cset))
        ch_names = [lbl for lbl in canon if lbl in present]
        ch_idx = Dict(lbl => k for (k, lbl) in enumerate(ch_names))
        for i in 1:n
            (i - 1) in cset && continue
            atom_to_ch[i] = ch_idx[labels[i]]
        end
    elseif mode == "gadget_role"
        @assert !isempty(role_json) && isfile(role_json) "Missing role_json: $role_json"
        labels = parse_json_string_array_gpu(role_json, "gadget_role_channels")
        @assert length(labels) == n
        ch_names = sort(unique(labels[i] for i in 1:n if !((i - 1) in cset)))
        ch_idx = Dict(lbl => k for (k, lbl) in enumerate(ch_names))
        for i in 1:n
            (i - 1) in cset && continue
            atom_to_ch[i] = ch_idx[labels[i]]
        end
    elseif mode == "per_ancilla"
        ch = 0
        for i in 1:n
            (i - 1) in cset && continue
            ch += 1
            atom_to_ch[i] = ch
            push!(ch_names, @sprintf("anc_a%02d_w%d", i - 1, emb_weights[i]))
        end
    else
        error("Unsupported GPU GRAPE mode: $mode")
    end
    return atom_to_ch, ch_names
end

# ---------- GPU Adjoint Kernels ----------

function apply_diag_half_unitary_out_kernel!(dst, src, masks, Vd, Wd,
                                             delta_base::Float64, e_shift::Float64,
                                             sgn_half_dt::Float64, l0, l1, l2, l3, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        m = masks[k]
        anc = l0[Int(m & UInt32(0xff)) + 1] +
              l1[Int((m >> 8) & UInt32(0xff)) + 1] +
              l2[Int((m >> 16) & UInt32(0xff)) + 1] +
              l3[Int((m >> 24) & UInt32(0xff)) + 1]
        E = Vd[k] - delta_base * Wd[k] - anc - e_shift
        s, c = CUDA.sincos(sgn_half_dt * E)
        dst[k] = src[k] * ComplexF64(c, s)
        k += stride
    end
    return nothing
end

function init_chi_kernel!(chi, psi, Wd_int, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    @inbounds while k <= D
        chi[k] = Float64(Wd_int[k]) * psi[k]
        k += stride
    end
    return nothing
end

function accum_gk_and_step_chi_kernel!(chi, d_gk, state, masks, Vd, Wd,
                                       delta_base::Float64, e_shift::Float64,
                                       dt::Float64, l0, l1, l2, l3, D::Int32)
    k = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    half_dt = 0.5 * dt
    @inbounds while k <= D
        m = masks[k]
        ck = chi[k]
        sk = state[k]
        d_gk[k] = dt * (real(ck) * imag(sk) - imag(ck) * real(sk))
        anc = l0[Int(m & UInt32(0xff)) + 1] +
              l1[Int((m >> 8) & UInt32(0xff)) + 1] +
              l2[Int((m >> 16) & UInt32(0xff)) + 1] +
              l3[Int((m >> 24) & UInt32(0xff)) + 1]
        E = Vd[k] - delta_base * Wd[k] - anc - e_shift
        s, c = CUDA.sincos(half_dt * E)
        chi[k] = ck * ComplexF64(c, s)
        k += stride
    end
    return nothing
end

# 2D-grid zero-atomic atom gradient reduction: grid = (nb_occ, n)
function reduce_atom_grad_kernel!(out_blocks, d_gk, masks, D::Int32)
    sh = CuStaticSharedArray(Float64, 256)
    tid = threadIdx().x
    atom_i = blockIdx().y
    bitmask = UInt32(1) << (atom_i - Int32(1))
    k = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = gridDim().x * blockDim().x
    acc = 0.0
    @inbounds while k <= D
        if (masks[k] & bitmask) != UInt32(0)
            acc += d_gk[k]
        end
        k += stride
    end
    @inbounds sh[tid] = acc
    sync_threads()
    off = Int32(128)
    while off > Int32(0)
        if tid <= off
            @inbounds sh[tid] += sh[tid + off]
        end
        sync_threads()
        off >>= 1
    end
    if tid == Int32(1)
        @inbounds out_blocks[blockIdx().x, atom_i] = sh[1]
    end
    return nothing
end

function reduce_gk_into_grad_delta!(grad_delta::Matrix{Float64}, s::Int,
                                    d_gk::CuVector{Float64}, gprob::GPUProblem,
                                    gws::GPUWorkspace, atom_to_ch::Vector{Int})
    @cuda threads=256 blocks=(gws.nblocks_occ, gprob.n) reduce_atom_grad_kernel!(
        gws.d_occ_blocks, d_gk, gprob.d_masks, Int32(gprob.D)
    )
    copyto!(gws.h_occ_blocks, gws.d_occ_blocks)
    @inbounds for a in 1:gprob.n
        ch = atom_to_ch[a]
        ch == 0 && continue
        g_a = 0.0
        for b in 1:gws.nblocks_occ
            g_a += gws.h_occ_blocks[b, a]
        end
        grad_delta[ch, s] += g_a
    end
    return nothing
end

# ---------- GPU Forward + Adjoint Evaluation ----------

function evaluate_fg_gpu(gprob::GPUProblem, sched::PulseSchedule,
                         u::Matrix{Float64}, atom_to_ch::Vector{Int},
                         lambda_smooth::Float64, gws::GPUWorkspace,
                         all_psis_gpu::AbstractVector{<:CuVector{ComplexF64}},
                         d_phi::CuVector{ComplexF64},
                         d_chi::CuVector{ComplexF64},
                         d_gk::CuVector{Float64})
    M, K = size(u)
    q = sched.q
    dt = sched.dt
    half_dt = 0.5 * dt
    D32 = Int32(gprob.D)
    threads = 256
    blocks = min(cld(gprob.D, threads), 4096)

    delta = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        delta[m, s] = sched.win[s] * u[m, s]
    end

    # Forward pass storing all K*q + 1 states in GPU VRAM
    fill!(all_psis_gpu[1], zero(ComplexF64))
    CUDA.@allowscalar all_psis_gpu[1][1] = 1.0 + 0.0im

    for s in 1:K
        upload_luts!(gws, @view(delta[:, s]), atom_to_ch, gprob.n)
        for r in 1:q
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt
            @cuda threads=threads blocks=blocks apply_diag_half_unitary_out_kernel!(
                d_phi, all_psis_gpu[idx], gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, -half_dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, D32
            )
            apply_exp_X_gpu!(gws.d_out, d_phi, alpha, gprob, gws)
            @cuda threads=threads blocks=blocks apply_diag_half_unitary_out_kernel!(
                all_psis_gpu[idx + 1], gws.d_out, gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, -half_dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, D32
            )
        end
    end

    d_psi_T = all_psis_gpu[end]
    obs = calc_final_obs_gpu(d_psi_T, gprob, gws)
    norm2 = obs.norm2
    mean_w = obs.mean_w
    P_opt = obs.p_opt
    energy_cost = -norm2 * mean_w

    @cuda threads=threads blocks=blocks init_chi_kernel!(d_chi, d_psi_T, gprob.d_Wd_int, D32)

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
        upload_luts!(gws, @view(delta[:, s]), atom_to_ch, gprob.n)
        for r in q:-1:1
            idx = (s - 1) * q + r
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            alpha = 0.5 * sched.omega_sub[r, s] * dt

            @cuda threads=threads blocks=blocks apply_diag_half_unitary_out_kernel!(
                d_phi, all_psis_gpu[idx], gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, -half_dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, D32
            )
            @cuda threads=threads blocks=blocks accum_gk_and_step_chi_kernel!(
                d_chi, d_gk, all_psis_gpu[idx + 1], gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, D32
            )
            reduce_gk_into_grad_delta!(grad_delta, s, d_gk, gprob, gws, atom_to_ch)

            apply_exp_X_gpu!(gws.d_out, d_chi, -alpha, gprob, gws)
            copyto!(d_chi, gws.d_out)

            @cuda threads=threads blocks=blocks accum_gk_and_step_chi_kernel!(
                d_chi, d_gk, d_phi, gprob.d_masks, gprob.d_Vd, gprob.d_Wd,
                db, es, dt, gws.d_l0, gws.d_l1, gws.d_l2, gws.d_l3, D32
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
            mean_emb_w=mean_w, P_emb_opt=P_opt, norm_err=abs(sqrt(norm2) - 1.0),
            grad_u=grad_u, delta=delta)
end

# ---------- GPU Gradient Verification ----------

function run_grad_check_gpu()
    in_dir = _cuda_arg_val("--in-dir", "planA_v2_cyclic")
    role_json = _cuda_arg_val("--role-json", "")
    mode = _cuda_arg_val("--mode", "gadget_role")
    println("=== Running --grad-check-gpu [$mode] on $(CUDA.name(CUDA.device())) ===")
    prob = load_problem(in_dir; a_um=5.2)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_to_ch, ch_names = build_channel_map_gpu(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                 coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    sched = build_schedule(prob, 2.0, 0.025)
    K = sched.K
    lambda_smooth = 0.01 / M

    all_psis_gpu = [CuVector{ComplexF64}(undef, prob.D) for _ in 1:(K * sched.q + 1)]
    d_phi = CuVector{ComplexF64}(undef, prob.D)
    d_chi = CuVector{ComplexF64}(undef, prob.D)
    d_gk = CuVector{Float64}(undef, prob.D)

    rng = MersenneTwister(20261215)
    u = 0.5 .* (2.0 .* rand(rng, M, K) .- 1.0) .* (2π)
    res0 = evaluate_fg_gpu(gprob, sched, u, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)

    eps = 1e-5
    max_rel = 0.0
    test_pts = [(1, 8), (min(3, M), 20), (min(6, M), 28), (M, 34)]
    for (m, s) in test_pts
        up = copy(u); up[m, s] += eps
        um = copy(u); um[m, s] -= eps
        rp = evaluate_fg_gpu(gprob, sched, up, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)
        rm = evaluate_fg_gpu(gprob, sched, um, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)
        fd = (rp.total_cost - rm.total_cost) / (2 * eps)
        ad = res0.grad_u[m, s]
        rel = abs(ad - fd) / max(1.0, abs(ad), abs(fd))
        max_rel = max(max_rel, rel)
        @printf("  [GPU grad] (m=%d,s=%2d): ad=%+.8f, fd=%+.8f, rel=%.2e\n", m, s, ad, fd, rel)
    end
    @assert max_rel < 1e-6 "GPU grad check FAILED: max_rel=$max_rel"
    @printf("PASSED GPU grad check (max_rel=%.2e)\n", max_rel)
end

# ---------- GPU L-BFGS-B Optimization ----------

function run_opt_gpu()
    in_dir = _cuda_arg_val("--in-dir", "planA_v2_cyclic")
    role_json = _cuda_arg_val("--role-json", "")
    mode = _cuda_arg_val("--mode", "gadget_role")
    T_max = parse(Float64, _cuda_arg_val("--t-max", "2.0"))
    dt_opt = parse(Float64, _cuda_arg_val("--dt-opt", "0.025"))
    max_iters = parse(Int, _cuda_arg_val("--iters", "40"))
    max_fun = parse(Int, _cuda_arg_val("--maxfun", "65"))
    out_dir = _cuda_arg_val("--out-dir", "gpu_opt_out")
    resume = _cuda_has_flag("--resume")

    if resume && isfile(joinpath(out_dir, "best_atom_detuning_MHz.csv")) && isfile(joinpath(out_dir, "run_summary.json"))
        println("[SKIP resume] GPU GRAPE already completed in $out_dir")
        return
    end
    mkpath(out_dir)

    println("=== GPU Ancilla GRAPE [$mode | T=$(T_max)us | iters=$max_iters] on $(CUDA.name(CUDA.device())) ===")
    prob = load_problem(in_dir; a_um=5.2)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    atom_to_ch, ch_names = build_channel_map_gpu(prob.n, prob.center_atoms, prob.emb_weights, mode;
                                                 coords=prob.coords, role_json=role_json)
    M = length(ch_names)
    lambda_smooth = 0.01 / M
    sched = build_schedule(prob, T_max, dt_opt)
    K = sched.K
    nvars = M * K
    @printf("  D=%d, n=%d, M=%d channels, K=%d, q=%d, dt=%.5f us, lambda_smooth=%.6f\n",
            prob.D, prob.n, M, K, sched.q, sched.dt, lambda_smooth)
    flush(stdout)

    all_psis_gpu = [CuVector{ComplexF64}(undef, prob.D) for _ in 1:(K * sched.q + 1)]
    d_phi = CuVector{ComplexF64}(undef, prob.D)
    d_chi = CuVector{ComplexF64}(undef, prob.D)
    d_gk = CuVector{Float64}(undef, prob.D)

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
    hist_path = joinpath(out_dir, "optimization_history.csv")
    open(hist_path, "w") do io
        println(io, "fg_eval,iter,total_cost,energy_cost,smooth_cost,mean_emb_w,P_emb_opt,grad_norm,norm_err,wall_sec")
    end
    cache = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()

    function fg(x::Vector{Float64})
        if haskey(cache, x)
            v, g = cache[x]
            return v, copy(g)
        end
        u_mat = reshape(copy(x), M, K)
        res = evaluate_fg_gpu(gprob, sched, u_mat, atom_to_ch, lambda_smooth, gws, all_psis_gpu, d_phi, d_chi, d_gk)
        g_vec = vec(res.grad_u)
        fg_count += 1
        wall = time() - t_start
        cur_iter = Int(optimizer.isave[30])
        gnorm = norm(g_vec)
        open(hist_path, "a") do io
            @printf(io, "%d,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.6e,%.3e,%.2f\n",
                    fg_count, cur_iter, res.total_cost, res.energy_cost, res.smooth_cost,
                    res.mean_emb_w, res.P_emb_opt, gnorm, res.norm_err, wall)
        end
        @printf("  step %d/%d | FG %2d (iter %2d) | J=%.5f | <W>=%.4f | P_opt=%.6f | |g|=%.3e | %.1fs\n",
                min(cur_iter + 1, max_iters), max_iters, fg_count, cur_iter,
                res.total_cost, res.mean_emb_w, res.P_emb_opt, gnorm, wall)
        flush(stdout)
        if res.total_cost < best_cost
            best_cost = res.total_cost
            best_u .= u_mat
        end
        cache[copy(x)] = (res.total_cost, copy(g_vec))
        return res.total_cost, g_vec
    end

    _val, _xopt = optimizer(fg, x0, bounds; m=10, factr=1e4, pgtol=1e-10,
                            iprint=-1, maxiter=max_iters, maxfun=max_fun)
    opt_wall = time() - t_start
    stop_reason = String(strip(String(copy(optimizer.task))))

    # Free forward/adjoint VRAM before fine-grid verify
    for v in all_psis_gpu; CUDA.unsafe_free!(v); end
    CUDA.unsafe_free!(d_phi); CUDA.unsafe_free!(d_chi); CUDA.unsafe_free!(d_gk)
    CUDA.reclaim()

    # Build best delta (rad) and write best_atom_detuning_MHz.csv
    best_delta = Matrix{Float64}(undef, M, K)
    @inbounds for s in 1:K, m in 1:M
        best_delta[m, s] = sched.win[s] * best_u[m, s]
    end
    max_abs_delta_MHz = maximum(abs.(best_delta)) / (2π)

    delta_atom_rad = zeros(Float64, prob.n, K)
    for s in 1:K, a in 1:prob.n
        ch = atom_to_ch[a]
        delta_atom_rad[a, s] = ch > 0 ? best_delta[ch, s] : 0.0
    end

    csv_path = joinpath(out_dir, "best_atom_detuning_MHz.csv")
    open(csv_path, "w") do io
        println(io, "slice_idx,t_mid_us," * join(["atom_$(a - 1)_MHz" for a in 1:prob.n], ","))
        for s in 1:K
            db_MHz = sched.delta_base_slice[s] / (2π)
            vals = [@sprintf("%.8f", prob.w_tilde[a] * db_MHz + delta_atom_rad[a, s] / (2π)) for a in 1:prob.n]
            @printf(io, "%d,%.6f,%s\n", s, sched.t_mid[s], join(vals, ","))
        end
    end

    # Fine-grid (dt=0.0125 us) unitary verification on GPU
    sched_fine = build_schedule(prob, T_max, 0.0125; slice_dt=0.05)
    fine_res = evaluate_open_system_gpu(gprob, prob, gws, sched_fine, delta_atom_rad, collect(1:prob.n),
                                        0.0, 0.0, 0.0, 0, 1)

    summary = Dict{String,Any}(
        "device" => CUDA.name(CUDA.device()),
        "mode" => mode,
        "n_channels" => M,
        "channel_names" => ch_names,
        "T_max_us" => T_max,
        "dt_opt_us" => sched.dt,
        "max_iters" => max_iters,
        "fg_evals" => fg_count,
        "opt_wall_sec" => round(opt_wall; digits=2),
        "stop_reason" => stop_reason,
        "best_total_cost" => best_cost,
        "max_abs_delta_MHz" => round(max_abs_delta_MHz; digits=6),
        "fine_grid_P_emb_opt" => fine_res["P_emb_opt_joint"],
        "fine_grid_mean_emb_w" => fine_res["mean_emb_w_post"],
    )
    open(joinpath(out_dir, "run_summary.json"), "w") do io
        write(io, to_json(summary))
    end
    @printf("=== DONE GPU GRAPE [%s | T=%.1fus] fine_P_opt=%.6f | <W>=%.4f | max|d|=%.3f MHz | wall=%.1fs ===\n",
            mode, T_max, fine_res["P_emb_opt_joint"], fine_res["mean_emb_w_post"], max_abs_delta_MHz, opt_wall)
    flush(stdout)
end

function grape_cuda_main()
    if _cuda_has_flag("--grad-check-gpu")
        run_grad_check_gpu()
    elseif _cuda_has_flag("--run-opt")
        run_opt_gpu()
    else
        println("Usage: julia planA_v2_grape_cuda.jl [--grad-check-gpu | --run-opt] ...")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    grape_cuda_main()
end
