#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m9_colab_N55_finish.jl
#
# Resumes & finishes the remaining stages of the 55-atom MPS-GRAPE benchmark
# (`ER_n7_m10_t145`: 7 centers + 48 ancillas, gap = 0.5131 MHz):
#   Stage 1: Independent fine-grid verification (chi=64, dt=0.005, v_cap=50 MHz)
#            of the saved 9-channel `gadget_role_9ch_best_pulse_MHz.csv`
#            (plus 4,096 shots + 55-atom Rydberg density vector `occ`).
#   Stage 2: 6-channel `parity_role_6ch` L-BFGS-B optimization (max_iters=12,
#            chi=32, dt=0.010, v_cap=35 MHz) + independent chi=64 verification
#            (plus 4,096 shots + 55-atom Rydberg density vector `occ`).
#
# Writes all outputs to local M9_OUT_DIR (/content/outputs), which the cloud
# wrapper syncs continuously to `gdrive:gadget_v2_exact_mps/N55_ER_n7_m10_t145`
# via headless `rclone copy`.
# =============================================================================

using Printf
using Statistics
using Random
using LinearAlgebra
using ITensors
using ITensorMPS
using LBFGSB

const _MPS_CORE_LOCAL = joinpath(@__DIR__, "mps_core_v2.jl")
include(isfile(_MPS_CORE_LOCAL) ? _MPS_CORE_LOCAL : joinpath(@__DIR__, "..", "..", "gadget-reduction", "mps_gpu", "mps_core_v2.jl"))
using .MPSGadgetV2

const CAND_DIR  = get(ENV, "M9_CAND_DIR",  "/content/m9_n55/cand")
const OUT_DIR   = get(ENV, "M9_OUT_DIR",   "/content/outputs")
const SAVED_9CH = get(ENV, "M9_SAVED_9CH", "/content/m9_n55/gadget_role_9ch_best_pulse_MHz.csv")
const MAX_ITERS_P6 = parse(Int, get(ENV, "M9_MAX_ITERS_P6", "12"))

function load_candidate(dir::String, role_key::String)
    coords = Tuple{Float64,Float64}[]
    w_int = Int[]
    open(joinpath(dir, "kernel_emb.coords.csv"), "r") do io
        readline(io)
        for line in eachline(io)
            isempty(strip(line)) && continue
            parts = split(strip(line), ',')
            push!(coords, (parse(Float64, parts[2]), parse(Float64, parts[3])))
            push!(w_int, parse(Int, parts[4]))
        end
    end
    txt = read(joinpath(dir, "atom_roles.json"), String)
    function parse_str_arr(key::String)
        m = match(Regex("\"$key\"\\s*:\\s*\\[([^\\]]+)\\]"), txt)
        m === nothing && error("Missing $key")
        return String[String(strip(replace(s, "\"" => ""))) for s in split(m.captures[1], ',')]
    end
    function parse_int_arr(key::String)
        m = match(Regex("\"$key\"\\s*:\\s*\\[([^\\]]+)\\]"), txt)
        m === nothing && error("Missing $key")
        return [parse(Int, strip(s)) for s in split(m.captures[1], ',')]
    end
    function parse_float(key::String)
        m = match(Regex("\"$key\"\\s*:\\s*([-+0-9.eE]+)"), txt)
        m === nothing && error("Missing $key")
        return parse(Float64, m.captures[1])
    end
    roles = parse_str_arr(role_key)
    c0 = parse_int_arr("center_atoms")
    opt_bits = parse_int_arr("opt_bits")
    E_gs = parse_float("E_gs_MHz")
    gap = parse_float("exact_gap_MHz")
    ch_names = sort(unique(filter(!=("CENTER"), roles)))
    ch_map = Dict(nm => i for (i, nm) in enumerate(ch_names))
    atom_to_ch = [r == "CENTER" ? 0 : ch_map[r] for r in roles]
    emb_opt_w = sum(w_int[i] for i in 1:length(w_int) if opt_bits[i] == 1)
    log_opt_bits = [opt_bits[c + 1] for c in c0]
    return (; coords, w_int, roles, c0, opt_bits, log_opt_bits,
            emb_opt_w, E_gs, gap, ch_names, atom_to_ch)
end

function load_pulse_csv_to_u_rad(csv_path::String, m)
    # Saved CSV has delta_eff(c, s) = u_MHz(c, s) * win[s]
    lines = readlines(csv_path)
    K = length(lines) - 1
    @assert K == m.K "Slice mismatch: CSV has $K vs model $(m.K)"
    u_rad = zeros(Float64, m.n_channels, m.K)
    for s in 1:K
        parts = split(strip(lines[s + 1]), ',')
        w_s = max(m.win[s], 1e-12)
        for c in 1:m.n_channels
            u_rad[c, s] = 2π * (parse(Float64, parts[c + 1]) / w_s)
        end
    end
    return u_rad
end

function eval_state_metrics(m, psi, cand; n_shots::Int=4096, seed::Int=20261221)
    n = m.n
    opt_state_ord = [cand.opt_bits[m.order[k]] == 1 ? "1" : "0" for k in 1:n]
    psi_opt = MPS(ComplexF64, m.sites, opt_state_ord)
    P_opt = abs2(inner(psi_opt, psi))
    occ_ord = expect(psi, "ProjDn")
    occ_orig = zeros(Float64, n)
    for k in 1:n
        occ_orig[m.order[k]] = real(occ_ord[k])
    end
    l1_err = mean(abs.(occ_orig .- Float64.(cand.opt_bits)))
    s = MPSGadgetV2.mps_sample_shots(m, psi, n_shots; rng=MersenneTwister(seed))
    emb_opt_hit = mean(s.feasible .& (s.weights .== cand.emb_opt_w))
    log_hit = 0; log_feas_hit = 0
    for k in 1:n_shots
        match_c = true
        for (idx_c, c0) in enumerate(cand.c0)
            if Int(s.shots_orig[c0 + 1, k]) != cand.log_opt_bits[idx_c]
                match_c = false; break
            end
        end
        if match_c
            log_hit += 1
            if s.feasible[k]; log_feas_hit += 1; end
        end
    end
    return (; P_opt, occ_orig, l1_err, feasible_rate=s.feasible_rate,
            best_feas_w=s.best_feasible_weight, emb_opt_shot_rate=emb_opt_hit,
            log_center_hit=log_hit / n_shots, log_center_feas_hit=log_feas_hit / n_shots)
end

function save_pulse_csv(path::String, m, u_rad::Matrix{Float64}, ch_names::Vector{String})
    u_MHz = u_rad ./ (2π)
    open(path, "w") do io
        println(io, "t_us," * join([nm * "_MHz" for nm in ch_names], ","))
        for s in 1:m.K
            vals = [@sprintf("%.6f", u_MHz[c, s] * m.win[s]) for c in 1:m.n_channels]
            println(io, @sprintf("%.4f,", m.t_mid[s]) * join(vals, ","))
        end
    end
end

function fmt_arr(v::Vector{Float64})
    return "[" * join([@sprintf("%.5f", x) for x in v], ", ") * "]"
end

function verify_saved_gadget_9ch()
    t0 = time()
    cand = load_candidate(CAND_DIR, "gadget_role_channels")
    n = length(cand.coords)
    @printf("\n============================================================\n")
    @printf("[Stage 1/2] Fine-Grid Verify of Saved gadget_role_9ch (N=%d, threads=%d)\n", n, Threads.nthreads())
    @printf("============================================================\n")
    flush(stdout)

    m_tr = MPSGadgetV2.build_mps_model_v2(
        cand.coords, cand.w_int, cand.atom_to_ch;
        ch_names=cand.ch_names, r_cut_grid=3.5, v_cap_MHz=35.0,
        T_max=2.0, slice_dt=0.05, dt_target=0.010, maxdim=32, cutoff=1e-8,
        use_rcm=true, warn_aliasing=false
    )
    m_fine = MPSGadgetV2.build_mps_model_v2(
        cand.coords, cand.w_int, cand.atom_to_ch;
        ch_names=cand.ch_names, r_cut_grid=3.5, v_cap_MHz=50.0,
        T_max=2.0, slice_dt=0.05, dt_target=0.005, maxdim=64, cutoff=1e-9,
        use_rcm=true, warn_aliasing=false
    )
    u_rad = load_pulse_csv_to_u_rad(SAVED_9CH, m_tr)
    max_d = maximum(abs.((u_rad ./ (2π)) .* reshape(m_tr.win, 1, :)))

    println("  -> Forward chi=32 (dt=0.010, v_cap=35 MHz)...")
    flush(stdout)
    r32 = MPSGadgetV2.mps_evolve_forward(m_tr, u_rad; backend=:cpu, progress=true)
    b32 = eval_state_metrics(m_tr, r32.psi, cand)
    @printf("  [gadget_role_9ch chi32] E=%+.4f MHz | P_opt=%.4f%% | feas=%.2f%% | log_W*=%.2f%% (feas %.2f%%) | L1=%.4f\n",
            r32.energy, 100*b32.P_opt, 100*b32.feasible_rate, 100*b32.log_center_hit, 100*b32.log_center_feas_hit, b32.l1_err)
    flush(stdout)

    println("  -> Forward chi=64 (dt=0.005, v_cap=50 MHz)...")
    flush(stdout)
    r64 = MPSGadgetV2.mps_evolve_forward(m_fine, u_rad; backend=:cpu, progress=true)
    psi64_al = MPS([replaceind(r64.psi[k], m_fine.sites[k] => m_tr.sites[k]) for k in 1:n])
    ov = abs2(inner(r32.psi, psi64_al))
    occ_diff = maximum(abs.(b32.occ_orig .- eval_state_metrics(m_fine, r64.psi, cand; n_shots=1).occ_orig))
    b64 = eval_state_metrics(m_fine, r64.psi, cand)
    @printf("  [gadget_role_9ch chi64] E=%+.4f MHz | ov=%.6f | max|dn|=%.3e | P_opt=%.4f%% | feas=%.2f%% | opt_shot=%.2f%% | log_W*=%.2f%% (feas %.2f%%) | L1=%.4f\n",
            r64.energy, ov, occ_diff, 100*b64.P_opt, 100*b64.feasible_rate, 100*b64.emb_opt_shot_rate,
            100*b64.log_center_hit, 100*b64.log_center_feas_hit, b64.l1_err)
    flush(stdout)

    out_json = joinpath(OUT_DIR, "gadget_role_9ch_result.json")
    open(out_json, "w") do io
        println(io, "{")
        @printf(io, "  \"mode\": \"gadget_role_9ch\", \"n_emb\": %d, \"n_channels\": %d, \"E_gs_MHz\": %.6f, \"exact_gap_MHz\": %.6f, \"max_abs_delta_MHz\": %.4f, \"verify_wall_min\": %.2f,\n",
                n, m_tr.n_channels, cand.E_gs, cand.gap, max_d, (time() - t0) / 60.0)
        @printf(io, "  \"chi32\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"opt_shot_rate\": %.6f, \"log_center_hit\": %.6f, \"log_center_feas_hit\": %.6f, \"l1_err\": %.5f, \"max_disc\": %.3e},\n",
                r32.energy, b32.P_opt, b32.feasible_rate, b32.best_feas_w, b32.emb_opt_shot_rate, b32.log_center_hit, b32.log_center_feas_hit, b32.l1_err, r32.max_discarded)
        @printf(io, "  \"chi64\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"opt_shot_rate\": %.6f, \"log_center_hit\": %.6f, \"log_center_feas_hit\": %.6f, \"l1_err\": %.5f, \"max_disc\": %.3e, \"overlap_vs_32\": %.6f, \"max_occ_diff\": %.4e, \"occ\": %s}\n",
                r64.energy, b64.P_opt, b64.feasible_rate, b64.best_feas_w, b64.emb_opt_shot_rate, b64.log_center_hit, b64.log_center_feas_hit, b64.l1_err, r64.max_discarded, ov, occ_diff, fmt_arr(b64.occ_orig))
        println(io, "}")
    end
    println("  Saved $out_json")
    flush(stdout)
end

function run_parity_6ch()
    t0 = time()
    cand = load_candidate(CAND_DIR, "parity_role_channels")
    n = length(cand.coords)
    @printf("\n============================================================\n")
    @printf("[Stage 2/2] parity_role_6ch Opt (max_iters=%d) + chi=64 Verify (N=%d)\n", MAX_ITERS_P6, n)
    @printf("============================================================\n")
    flush(stdout)

    m_tr = MPSGadgetV2.build_mps_model_v2(
        cand.coords, cand.w_int, cand.atom_to_ch;
        ch_names=cand.ch_names, r_cut_grid=3.5, v_cap_MHz=35.0,
        T_max=2.0, slice_dt=0.05, dt_target=0.010, maxdim=32, cutoff=1e-8,
        use_rcm=true, warn_aliasing=false
    )
    m_fine = MPSGadgetV2.build_mps_model_v2(
        cand.coords, cand.w_int, cand.atom_to_ch;
        ch_names=cand.ch_names, r_cut_grid=3.5, v_cap_MHz=50.0,
        T_max=2.0, slice_dt=0.05, dt_target=0.005, maxdim=64, cutoff=1e-9,
        use_rcm=true, warn_aliasing=false
    )

    nvar = m_tr.n_channels * m_tr.K
    rng = MersenneTwister(20261223)
    x0 = vec(2π .* (0.35 .* randn(rng, m_tr.n_channels, m_tr.K)))
    u_lim = 2π * 6.0
    bounds = Matrix{Float64}(undef, 3, nvar)
    bounds[1, :] .= 2.0; bounds[2, :] .= -u_lim; bounds[3, :] .= u_lim

    opt_state_ord = [cand.opt_bits[m_tr.order[k]] == 1 ? "1" : "0" for k in 1:n]
    psi_opt = MPS(ComplexF64, m_tr.sites, opt_state_ord)
    best_E = Inf; best_x = copy(x0); best_res = Ref{Any}(nothing)
    last_x = Vector{Float64}(); last_res = Ref{Any}(nothing); eval_count = Ref{Int}(0)

    pulse_csv = joinpath(OUT_DIR, "parity_role_6ch_best_pulse_MHz.csv")
    hist_csv  = joinpath(OUT_DIR, "parity_role_6ch_opt_history.csv")
    open(hist_csv, "w") do io
        println(io, "eval,energy_MHz,best_E_MHz,P_opt,grad_norm,chi,max_disc,elapsed_s")
    end

    function eval_cached(x::Vector{Float64})
        if length(last_x) == length(x) && last_x == x && last_res[] !== nothing
            return last_res[]
        end
        eval_count[] += 1
        u_mat = reshape(x, m_tr.n_channels, m_tr.K)
        res = MPSGadgetV2.mps_grape_grad(m_tr, u_mat; backend=:cpu, checkpoint_block=20, progress=false)
        last_x = copy(x); last_res[] = res
        p_opt = abs2(inner(psi_opt, res.psi))
        improved = false
        if res.energy < best_E
            best_E = res.energy; best_x .= x; best_res[] = res; improved = true
            save_pulse_csv(pulse_csv, m_tr, u_mat, cand.ch_names)
        end
        gn = norm(res.grad_u)
        @printf("[parity_role_6ch] eval=%02d  E=%+.4f MHz (best=%+.4f)  P_opt=%.4f%%  |g|=%.3e  chi=%d  disc=%.1e  (%.1fs)%s\n",
                eval_count[], res.energy, best_E, 100.0 * p_opt, gn,
                res.maxlinkdim, res.max_discarded, res.elapsed_s, improved ? "  *SAVED*" : "")
        flush(stdout)
        open(hist_csv, "a") do io
            @printf(io, "%d,%.6f,%.6f,%.8f,%.6e,%d,%.3e,%.2f\n",
                    eval_count[], res.energy, best_E, p_opt, gn, res.maxlinkdim, res.max_discarded, res.elapsed_s)
        end
        return res
    end

    f_obj(x::Vector{Float64}) = eval_cached(x).energy
    function g_obj!(g::Vector{Float64}, x::Vector{Float64})
        g .= vec(eval_cached(x).grad_u); return g
    end

    opt = L_BFGS_B(nvar, 10)
    opt(f_obj, g_obj!, x0, bounds; m=10, factr=1e7, pgtol=1e-6, iprint=-1,
        maxfun=MAX_ITERS_P6 + 4, maxiter=MAX_ITERS_P6)

    u_best = reshape(best_x, m_tr.n_channels, m_tr.K)
    max_d = maximum(abs.((u_best ./ (2π)) .* reshape(m_tr.win, 1, :)))
    b32 = eval_state_metrics(m_tr, best_res[].psi, cand)

    println("  -> Fine verify parity_role_6ch at chi=64 (dt=0.005, v_cap=50 MHz)...")
    flush(stdout)
    r64 = MPSGadgetV2.mps_evolve_forward(m_fine, u_best; backend=:cpu, progress=true)
    psi64_al = MPS([replaceind(r64.psi[k], m_fine.sites[k] => m_tr.sites[k]) for k in 1:n])
    ov = abs2(inner(best_res[].psi, psi64_al))
    b64 = eval_state_metrics(m_fine, r64.psi, cand)
    occ_diff = maximum(abs.(b32.occ_orig .- b64.occ_orig))
    @printf("  [parity_role_6ch chi64] E=%+.4f MHz | ov=%.6f | P_opt=%.4f%% | feas=%.2f%% | log_W*=%.2f%% | L1=%.4f\n",
            r64.energy, ov, 100*b64.P_opt, 100*b64.feasible_rate, 100*b64.log_center_hit, b64.l1_err)
    flush(stdout)

    out_json = joinpath(OUT_DIR, "parity_role_6ch_result.json")
    open(out_json, "w") do io
        println(io, "{")
        @printf(io, "  \"mode\": \"parity_role_6ch\", \"n_emb\": %d, \"n_channels\": %d, \"E_gs_MHz\": %.6f, \"exact_gap_MHz\": %.6f, \"evals\": %d, \"max_abs_delta_MHz\": %.4f, \"wall_min\": %.2f,\n",
                n, m_tr.n_channels, cand.E_gs, cand.gap, eval_count[], max_d, (time() - t0) / 60.0)
        @printf(io, "  \"chi32\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"opt_shot_rate\": %.6f, \"log_center_hit\": %.6f, \"log_center_feas_hit\": %.6f, \"l1_err\": %.5f, \"max_disc\": %.3e},\n",
                best_E, b32.P_opt, b32.feasible_rate, b32.best_feas_w, b32.emb_opt_shot_rate, b32.log_center_hit, b32.log_center_feas_hit, b32.l1_err, best_res[].max_discarded)
        @printf(io, "  \"chi64\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"opt_shot_rate\": %.6f, \"log_center_hit\": %.6f, \"log_center_feas_hit\": %.6f, \"l1_err\": %.5f, \"max_disc\": %.3e, \"overlap_vs_32\": %.6f, \"max_occ_diff\": %.4e, \"occ\": %s}\n",
                r64.energy, b64.P_opt, b64.feasible_rate, b64.best_feas_w, b64.emb_opt_shot_rate, b64.log_center_hit, b64.log_center_feas_hit, b64.l1_err, r64.max_discarded, ov, occ_diff, fmt_arr(b64.occ_orig))
        println(io, "}")
    end
    println("  Saved $out_json")
    flush(stdout)
end

function main()
    mkpath(OUT_DIR)
    verify_saved_gadget_9ch()
    if get(ENV, "M9_ONLY_STAGE1", "0") != "1"
        run_parity_6ch()
        open(joinpath(OUT_DIR, "DONE_FINISH.flag"), "w") do io
            println(io, "Finished at $(time())")
        end
        println("=== ALL N=55 REMAINING STAGES COMPLETE ===")
    else
        println("=== N=55 STAGE 1 (gadget_role_9ch chi=64 VERIFY) COMPLETE ===")
    end
end

main()
