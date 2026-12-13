#!/usr/bin/env julia
# =============================================================================
# scripts/reviewer_checks/task5_static_detuning_jitter.jl
#
# Task 5 (Reviewer Checks):
# Forward closed-system robustness test against static per-atom Gaussian
# detuning calibration errors delta_err_i ~ N(0, sigma_Delta^2), with
# sigma_Delta / 2pi in {0.05, 0.10, 0.20} MHz, 30 MC realizations each,
# using the existing K23 9-ch gadget_role T=2.0 us optimal pulse (no retraining).
# Runs on local RX 9070 XT via native HIP DLL (../gadget-reduction/hip_gpu/).
# =============================================================================

using Printf
using Random
using Statistics

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GR_DIR = joinpath(REPO_ROOT, "gadget-reduction")
const OUT_DIR = joinpath(REPO_ROOT, "results", "reviewer_checks")
mkpath(OUT_DIR)

include(joinpath(GR_DIR, "hip_gpu", "planA_v2_mcwf_hip.jl"))

function main()
    in_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    pulse_csv = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape\gadget_role_T2\best_atom_detuning_MHz.csv"
    @assert isfile(pulse_csv) "Missing pulse CSV: $pulse_csv"

    println("=== Task 5: Static Detuning Jitter Robustness on $(hip_device_name()) ===")
    prob = load_problem(in_dir; a_um=5.2)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    sched, delta_base_rad, T_max, slice_dt = load_atom_detuning_csv_gpu(pulse_csv, prob, 0.0125)
    atom_to_ch = collect(1:prob.n)

    # Zero-jitter reference
    ref_res = evaluate_open_system_gpu(gprob, prob, gws, sched, delta_base_rad, atom_to_ch, 0.0, 0.0, 0.0, 0, 1)
    p_ref = ref_res["P_emb_opt_joint"]
    w_ref = ref_res["mean_emb_w_post"]
    @printf("  [Ref sigma=0.00 MHz] P_emb_opt=%.6f | <W>=%.4f | wall=%.2fs\n", p_ref, w_ref, ref_res["total_wall_sec"])
    flush(stdout)

    sigmas_MHz = [0.05, 0.10, 0.20]
    n_mc = 30
    delta_pert = similar(delta_base_rad)
    results = Dict{String,Any}[]

    for (s_idx, sigma_MHz) in enumerate(sigmas_MHz)
        rng = MersenneTwister(20261250 + 1000 * s_idx)
        p_vals = Vector{Float64}(undef, n_mc)
        w_vals = Vector{Float64}(undef, n_mc)
        t0 = time()
        for k in 1:n_mc
            err_rad = (2π * sigma_MHz) .* randn(rng, prob.n)
            @inbounds for sl in 1:size(delta_base_rad, 2), a in 1:prob.n
                delta_pert[a, sl] = delta_base_rad[a, sl] + err_rad[a]
            end
            res = evaluate_open_system_gpu(gprob, prob, gws, sched, delta_pert, atom_to_ch, 0.0, 0.0, 0.0, 0, 1)
            p_vals[k] = res["P_emb_opt_joint"]
            w_vals[k] = res["mean_emb_w_post"]
        end
        wall = time() - t0
        m_p = mean(p_vals); s_p = std(p_vals); se_p = s_p / sqrt(n_mc)
        m_w = mean(w_vals); s_w = std(w_vals)
        @printf("  [sigma=%.2f MHz, n=%d] P_emb_opt=%.4f +- %.4f (SE=%.4f, min=%.4f, max=%.4f, retention=%.2f%%) | <W>=%.3f +- %.3f | wall=%.1fs\n",
                sigma_MHz, n_mc, m_p, s_p, se_p, minimum(p_vals), maximum(p_vals),
                100.0 * m_p / p_ref, m_w, s_w, wall)
        flush(stdout)
        push!(results, Dict(
            "sigma_MHz" => sigma_MHz,
            "n_realizations" => n_mc,
            "P_emb_opt_mean" => m_p,
            "P_emb_opt_std" => s_p,
            "P_emb_opt_se" => se_p,
            "P_emb_opt_min" => minimum(p_vals),
            "P_emb_opt_max" => maximum(p_vals),
            "retention_pct" => 100.0 * m_p / p_ref,
            "mean_w_mean" => m_w,
            "mean_w_std" => s_w,
            "samples_P_emb_opt" => p_vals,
            "wall_sec" => round(wall; digits=2),
        ))
    end

    payload = Dict(
        "device" => hip_device_name(),
        "pulse_csv" => pulse_csv,
        "T_max_us" => T_max,
        "dt_us" => 0.0125,
        "ref_sigma0_P_emb_opt" => p_ref,
        "ref_sigma0_mean_w" => w_ref,
        "jitter_levels" => results,
    )
    out_json = joinpath(OUT_DIR, "task5_static_detuning_jitter.json")
    open(out_json, "w") do io
        write(io, to_json(payload))
    end
    println("Saved Task 5 JSON: $out_json")
end

main()
