#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m9_colab_N55_mps.jl
#
# Colab High-RAM CPU (8-core) production runner for the strictly verified
# 55-atom true non-UDG kernel (`ER_n7_m10_t145`: 7 centers + 48 ancillas,
# induced K_{2,3} witness, K4=0, exact r_cut=3.5a physical GS == exact MWIS,
# exact gap = 0.5131 MHz).
#
# Environment variables:
#   M9_CAND_DIR : path to candidate dir (kernel_emb.coords.csv, atom_roles.json)
#   M9_OUT_DIR  : path on Google Drive (writes live checkpoints, pulse CSVs, JSON)
#   M9_MODE     : "gadget_role" (9ch) | "parity_role" (6ch) | "both" (default: "both")
#   M9_MAX_ITERS: L-BFGS-B max iterations per mode (default: 20)
#   M9_VERIFY   : "1" to run independent chi=64, dt=0.005, v_cap=50 MHz verify (default: "1")
# =============================================================================

using Printf
using Statistics
using Random
using LinearAlgebra
using ITensors
using ITensorMPS
using LBFGSB

include(joinpath(@__DIR__, "mps_core_v2.jl"))
using .MPSGadgetV2

const CAND_DIR = get(ENV, "M9_CAND_DIR", "/content/m9_n55/cand")
const OUT_DIR  = get(ENV, "M9_OUT_DIR",  "/content/drive/MyDrive/gadget_v2_exact_mps/N55_ER_n7_m10_t145")
const RUN_MODE = get(ENV, "M9_MODE", "both")
const MAX_ITERS = parse(Int, get(ENV, "M9_MAX_ITERS", "20"))
const DO_VERIFY = get(ENV, "M9_VERIFY", "1") == "1"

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

function eval_state_metrics(m, psi, cand; n_shots::Int=4096, seed::Int=20261221)
    n = m.n
    opt_state_ord = [cand.opt_bits[m.order[k]] == 1 ? "1" : "0" for k in 1:n]
    psi_opt = MPS(ComplexF64, m.sites, opt_state_ord)
    P_opt = abs2(inner(psi_opt, psi))
    s = MPSGadgetV2.mps_sample_shots(m, psi, n_shots; rng=MersenneTwister(seed))
    emb_opt_hit = mean(s.feasible .& (s.weights .== cand.emb_opt_w))
    log_hit = 0
    log_feas_hit = 0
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
    return (; P_opt, feasible_rate=s.feasible_rate, best_feas_w=s.best_feasible_weight,
            emb_opt_shot_rate=emb_opt_hit, log_center_hit=log_hit / n_shots,
            log_center_feas_hit=log_feas_hit / n_shots, mean_E_shots=s.mean_energy_MHz)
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

# L-BFGS-B wrapper with live checkpointing directly to Google Drive on every improvement!
function optimize_with_drive_ckpt(m, cand, mode_name::String; u_max_MHz::Float64=6.0, max_iters::Int=20, seed::Int=20261221)
    nvar = m.n_channels * m.K
    rng = MersenneTwister(seed)
    x0 = vec(2π .* (0.35 .* randn(rng, m.n_channels, m.K)))
    u_lim = 2π * u_max_MHz

    bounds = Matrix{Float64}(undef, 3, nvar)
    bounds[1, :] .= 2.0
    bounds[2, :] .= -u_lim
    bounds[3, :] .= u_lim

    opt_state_ord = [cand.opt_bits[m.order[k]] == 1 ? "1" : "0" for k in 1:m.n]
    psi_opt = MPS(ComplexF64, m.sites, opt_state_ord)

    best_E = Inf
    best_x = copy(x0)
    best_res = Ref{Any}(nothing)
    last_x = Vector{Float64}()
    last_res = Ref{Any}(nothing)
    eval_count = Ref{Int}(0)

    pulse_csv = joinpath(OUT_DIR, "$(mode_name)_best_pulse_MHz.csv")
    hist_csv  = joinpath(OUT_DIR, "$(mode_name)_opt_history.csv")
    open(hist_csv, "w") do io
        println(io, "eval,energy_MHz,best_E_MHz,P_opt,grad_norm,chi,max_disc,elapsed_s")
    end

    function eval_cached(x::Vector{Float64})
        if length(last_x) == length(x) && last_x == x && last_res[] !== nothing
            return last_res[]
        end
        eval_count[] += 1
        u_mat = reshape(x, m.n_channels, m.K)
        res = MPSGadgetV2.mps_grape_grad(m, u_mat; backend=:cpu, checkpoint_block=20, progress=false)
        last_x = copy(x)
        last_res[] = res
        p_opt = abs2(inner(psi_opt, res.psi))
        improved = false
        if res.energy < best_E
            best_E = res.energy
            best_x .= x
            best_res[] = res
            improved = true
            save_pulse_csv(pulse_csv, m, u_mat, cand.ch_names)
        end
        gn = norm(res.grad_u)
        @printf("[%s] eval=%02d  E=%+.4f MHz (best=%+.4f)  P_opt=%.4f%%  |g|=%.3e  chi=%d  disc=%.1e  (%.1fs)%s\n",
                mode_name, eval_count[], res.energy, best_E, 100.0 * p_opt, gn,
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
        g .= vec(eval_cached(x).grad_u)
        return g
    end

    opt = L_BFGS_B(nvar, 10)
    opt(f_obj, g_obj!, x0, bounds; m=10, factr=1e7, pgtol=1e-6, iprint=-1,
        maxfun=max_iters * 2 + 4, maxiter=max_iters)
    return (; energy=best_E, u_best_rad=reshape(best_x, m.n_channels, m.K),
            final_res=best_res[], evals=eval_count[])
end

function run_one_mode(mode_name::String, role_key::String, do_baseline::Bool)
    t0 = time()
    cand = load_candidate(CAND_DIR, role_key)
    n = length(cand.coords)
    @printf("\n============================================================\n")
    @printf("MODE = %s (%d channels, N = %d, gap = %.4f MHz, threads = %d)\n",
            mode_name, length(cand.ch_names), n, cand.gap, Threads.nthreads())
    @printf("OUT_DIR = %s\n", OUT_DIR)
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

    if do_baseline
        u0 = zeros(Float64, m_tr.n_channels, m_tr.K)
        println("[Baseline] Forward at chi=32, dt=0.010, v_cap=35 MHz...")
        flush(stdout)
        r0_tr = MPSGadgetV2.mps_evolve_forward(m_tr, u0; backend=:cpu, progress=true)
        b0_tr = eval_state_metrics(m_tr, r0_tr.psi, cand)
        @printf("  Baseline(chi32): E=%+.4f MHz | P_opt=%.5f%% | feas=%.2f%% | log_W*=%.2f%%\n",
                r0_tr.energy, 100.0 * b0_tr.P_opt, 100.0 * b0_tr.feasible_rate, 100.0 * b0_tr.log_center_hit)
        flush(stdout)

        ov0 = NaN; occ0 = NaN; r0_fn = nothing; b0_fn = nothing
        if DO_VERIFY
            println("[Baseline] Fine verify at chi=64, dt=0.005, v_cap=50 MHz...")
            flush(stdout)
            r0_fn = MPSGadgetV2.mps_evolve_forward(m_fine, u0; backend=:cpu, progress=true)
            psi0_al = MPS([replaceind(r0_fn.psi[k], m_fine.sites[k] => m_tr.sites[k]) for k in 1:n])
            ov0 = abs2(inner(r0_tr.psi, psi0_al))
            occ0 = maximum(abs.(expect(r0_tr.psi, "ProjDn") .- expect(r0_fn.psi, "ProjDn")))
            b0_fn = eval_state_metrics(m_fine, r0_fn.psi, cand)
            @printf("  Baseline(chi64): E=%+.4f MHz | ov=%.6f | max|dn|=%.3e | P_opt=%.5f%% | feas=%.2f%% | log_W*=%.2f%%\n",
                    r0_fn.energy, ov0, occ0, 100.0 * b0_fn.P_opt, 100.0 * b0_fn.feasible_rate, 100.0 * b0_fn.log_center_hit)
            flush(stdout)
        end
        open(joinpath(OUT_DIR, "baseline_result.json"), "w") do io
            println(io, "{")
            @printf(io, "  \"E_gs_MHz\": %.6f, \"exact_gap_MHz\": %.6f, \"emb_opt_w\": %d,\n", cand.E_gs, cand.gap, cand.emb_opt_w)
            @printf(io, "  \"chi32\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"log_center_hit\": %.6f, \"max_disc\": %.3e}",
                    r0_tr.energy, b0_tr.P_opt, b0_tr.feasible_rate, b0_tr.best_feas_w, b0_tr.log_center_hit, r0_tr.max_discarded)
            if DO_VERIFY && r0_fn !== nothing
                @printf(io, ",\n  \"chi64\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"log_center_hit\": %.6f, \"max_disc\": %.3e, \"overlap_vs_32\": %.6f, \"max_occ_diff\": %.4e}\n",
                        r0_fn.energy, b0_fn.P_opt, b0_fn.feasible_rate, b0_fn.best_feas_w, b0_fn.log_center_hit, r0_fn.max_discarded, ov0, occ0)
            else
                println(io, "")
            end
            println(io, "}")
        end
    end

    # Optimize
    opt = optimize_with_drive_ckpt(m_tr, cand, mode_name; u_max_MHz=6.0, max_iters=MAX_ITERS)
    b_tr = eval_state_metrics(m_tr, opt.final_res.psi, cand)
    max_abs_delta = maximum(abs.((opt.u_best_rad ./ (2π)) .* reshape(m_tr.win, 1, :)))
    @printf("[%s] OPT(chi32): E=%+.4f MHz | P_opt=%.4f%% | feas=%.2f%% | opt_shot=%.2f%% | log_W*=%.2f%% (feas %.2f%%) | max|d|=%.3f MHz\n",
            mode_name, opt.energy, 100.0 * b_tr.P_opt, 100.0 * b_tr.feasible_rate,
            100.0 * b_tr.emb_opt_shot_rate, 100.0 * b_tr.log_center_hit, 100.0 * b_tr.log_center_feas_hit, max_abs_delta)
    flush(stdout)

    ovo = NaN; occo = NaN; ro_fn = nothing; bo_fn = nothing
    if DO_VERIFY
        println("[$mode_name] Fine verify at chi=64, dt=0.005, v_cap=50 MHz...")
        flush(stdout)
        ro_fn = MPSGadgetV2.mps_evolve_forward(m_fine, opt.u_best_rad; backend=:cpu, progress=true)
        psio_al = MPS([replaceind(ro_fn.psi[k], m_fine.sites[k] => m_tr.sites[k]) for k in 1:n])
        ovo = abs2(inner(opt.final_res.psi, psio_al))
        occo = maximum(abs.(expect(opt.final_res.psi, "ProjDn") .- expect(ro_fn.psi, "ProjDn")))
        bo_fn = eval_state_metrics(m_fine, ro_fn.psi, cand)
        @printf("[%s] OPT(chi64): E=%+.4f MHz | ov=%.6f | max|dn|=%.3e | P_opt=%.4f%% | feas=%.2f%% | opt_shot=%.2f%% | log_W*=%.2f%% (feas %.2f%%)\n",
                mode_name, ro_fn.energy, ovo, occo, 100.0 * bo_fn.P_opt, 100.0 * bo_fn.feasible_rate,
                100.0 * bo_fn.emb_opt_shot_rate, 100.0 * bo_fn.log_center_hit, 100.0 * bo_fn.log_center_feas_hit)
        flush(stdout)
    end

    wall_min = (time() - t0) / 60.0
    out_json = joinpath(OUT_DIR, "$(mode_name)_result.json")
    open(out_json, "w") do io
        println(io, "{")
        @printf(io, "  \"mode\": \"%s\", \"n_emb\": %d, \"n_channels\": %d, \"E_gs_MHz\": %.6f, \"exact_gap_MHz\": %.6f,\n",
                mode_name, n, m_tr.n_channels, cand.E_gs, cand.gap)
        @printf(io, "  \"wall_min\": %.2f, \"evals\": %d, \"max_abs_delta_MHz\": %.4f,\n",
                wall_min, opt.evals, max_abs_delta)
        @printf(io, "  \"chi32\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"opt_shot_rate\": %.6f, \"log_center_hit\": %.6f, \"log_center_feas_hit\": %.6f, \"max_disc\": %.3e}",
                opt.energy, b_tr.P_opt, b_tr.feasible_rate, b_tr.best_feas_w, b_tr.emb_opt_shot_rate, b_tr.log_center_hit, b_tr.log_center_feas_hit, opt.final_res.max_discarded)
        if DO_VERIFY && ro_fn !== nothing
            @printf(io, ",\n  \"chi64\": {\"E_MHz\": %.6f, \"P_opt\": %.8f, \"feasible_rate\": %.6f, \"best_feas_w\": %d, \"opt_shot_rate\": %.6f, \"log_center_hit\": %.6f, \"log_center_feas_hit\": %.6f, \"max_disc\": %.3e, \"overlap_vs_32\": %.6f, \"max_occ_diff\": %.4e}\n",
                    ro_fn.energy, bo_fn.P_opt, bo_fn.feasible_rate, bo_fn.best_feas_w, bo_fn.emb_opt_shot_rate, bo_fn.log_center_hit, bo_fn.log_center_feas_hit, ro_fn.max_discarded, ovo, occo)
        else
            println(io, "")
        end
        println(io, "}")
    end
    println("[$mode_name] Saved $out_json (elapsed $(round(wall_min, digits=2)) min)")
    flush(stdout)
end

function main()
    mkpath(OUT_DIR)
    if RUN_MODE == "gadget_role"
        run_one_mode("gadget_role_9ch", "gadget_role_channels", true)
    elseif RUN_MODE == "parity_role"
        run_one_mode("parity_role_6ch", "parity_role_channels", false)
    else
        run_one_mode("gadget_role_9ch", "gadget_role_channels", true)
        run_one_mode("parity_role_6ch", "parity_role_channels", false)
    end
    open(joinpath(OUT_DIR, "DONE.flag"), "w") do io
        println(io, "Completed at $(time())")
    end
    println("=== ALL DONE — results saved to $OUT_DIR ===")
end

main()
