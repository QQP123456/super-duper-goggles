#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/p1_5_instantaneous_spectrum.jl
#
# P1-5: Instantaneous Low-Energy Spectrum & Minimal Spectral Gap (Landau-Zener
# mechanism analysis) for K23 (T=2.0 us, 80S1/2):
#   Compares linear baseline vs 9-ch gadget_role optimal pulse at 25 time slices:
#   - Lowest 5 eigenvalues E_0(t), E_1(t), E_2(t), E_3(t), E_4(t) (in MHz)
#   - Instantaneous spectral gaps Delta_10(t) = E_1 - E_0, Delta_20(t) = E_2 - E_0
#   - Instantaneous ground-state overlap |<phi_0(t) | psi(t)>|^2
#   - Cumulative low-5 manifold population sum_{m=0}^4 |<phi_m(t) | psi(t)>|^2
# =============================================================================

using LinearAlgebra
using Printf
using KrylovKit

include(joinpath(@__DIR__, "common_80S.jl"))

function compute_spectrum_trajectory(prob::ProblemData, gprob::GPUProblem, gws::GPUWorkspace,
                                     csv_path::String, label::String; n_sample_slices::Int=21)
    sched, delta_rad, T_max, _ = load_waveform_csv_80S(csv_path, prob, 0.025)
    K = sched.K
    q = sched.q
    D = prob.D
    atom_all = collect(1:prob.n)

    # Evolve state on GPU and snapshot at sampled slices
    sample_slices = unique(round.(Int, range(1, K; length=n_sample_slices)))
    sample_set = Set(sample_slices)
    snaps = Dict{Int,Vector{ComplexF64}}()

    d_psi = hip_alloc(ComplexF64, D)
    hip_set_unit_state!(d_psi)
    hip_upload!(gws.d_damp_lut, ones(Float64, 32))
    for s in 1:K
        upload_luts!(gws, @view(delta_rad[:, s]), atom_all, prob.n)
        for r in 1:q
            step_substep_damped_gpu!(d_psi, gprob, sched, s, r, gws)
        end
        if s in sample_set
            snaps[s] = hip_to_host(d_psi)
        end
    end
    hip_free!(d_psi)

    # Sparse matrix-free H(t) action on CPU (6 threads) for KrylovKit Lanczos
    rowptr = prob.rowptr
    colval = prob.colval
    masks = prob.masks
    Vd = prob.Vd
    Wd = prob.Wd
    lut = LUTBuf()
    diag_H = Vector{Float64}(undef, D)

    records = Dict{String,Any}[]
    v0_hint = ones(Float64, D) ./ sqrt(Float64(D))

    println("\n=== Instantaneous Spectrum [$label] ($T_max us, $(length(sample_slices)) slices) ===")
    for s in sample_slices
        t_us = sched.t_mid[s]
        om_half = 0.5 * sched.omega_slice[s]
        db = sched.delta_base_slice[s]
        fill_luts!(lut, @view(delta_rad[:, s]), atom_all, prob.n)
        l0, l1, l2, l3 = lut.lut0, lut.lut1, lut.lut2, lut.lut3
        Threads.@threads for k in 1:D
            m = masks[k]
            anc = l0[Int(m & UInt32(0xff)) + 1] +
                  l1[Int((m >> 8) & UInt32(0xff)) + 1] +
                  l2[Int((m >> 16) & UInt32(0xff)) + 1] +
                  l3[Int((m >> 24) & UInt32(0xff)) + 1]
            @inbounds diag_H[k] = Vd[k] - db * Wd[k] - anc
        end

        function H_mul(x::Vector{Float64})
            y = Vector{Float64}(undef, D)
            Threads.@threads for k in 1:D
                @inbounds begin
                    acc = diag_H[k] * x[k]
                    p1 = rowptr[k]
                    p2 = rowptr[k + 1] - 1
                    sx = 0.0
                    for p in p1:p2
                        sx += x[colval[p]]
                    end
                    y[k] = acc + om_half * sx
                end
            end
            return y
        end

        vals, vecs, info = eigsolve(H_mul, v0_hint, 5, :SR; ishermitian=true, tol=1e-7, maxiter=80, krylovdim=25)
        n_conv = min(5, length(vals))
        e_MHz = [real(vals[i]) / (2π) for i in 1:n_conv]
        v0_hint = vecs[1]

        psi_s = snaps[s]
        ov = [abs2(dot(vecs[i], psi_s)) for i in 1:n_conv]
        gap10 = n_conv >= 2 ? (e_MHz[2] - e_MHz[1]) : NaN
        gap20 = n_conv >= 3 ? (e_MHz[3] - e_MHz[1]) : NaN
        @printf("  t=%.3fus | gap10=%6.3f MHz | gap20=%6.3f MHz | |<phi0|psi>|^2=%.4f | low5=%.4f\n",
                t_us, gap10, gap20, ov[1], sum(ov))
        flush(stdout)
        push!(records, Dict(
            "slice" => s, "t_us" => t_us, "e_MHz" => e_MHz,
            "gap10_MHz" => gap10, "gap20_MHz" => gap20,
            "ov_gs" => ov[1], "ov_low5" => sum(ov), "ov_each" => ov,
        ))
    end
    min_gap = minimum(r["gap10_MHz"] for r in records)
    @printf("  ==> [%s] min_gap10 = %.4f MHz\n", label, min_gap)
    return Dict("label" => label, "min_gap10_MHz" => min_gap, "slices" => records)
end

function main()
    in_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    prob = load_problem_80S(in_dir)
    gprob = to_gpu_problem(prob)
    gws = GPUWorkspace(prob.D, prob.n)
    p_base = joinpath(DATA_80S_ROOT, "pulses_k23", "baseline_T2", "best_atom_detuning_MHz.csv")
    p_9ch  = joinpath(DATA_80S_ROOT, "pulses_k23", "gadget_role_T2", "best_atom_detuning_MHz.csv")

    r_base = compute_spectrum_trajectory(prob, gprob, gws, p_base, "K23_baseline_T2"; n_sample_slices=21)
    r_9ch  = compute_spectrum_trajectory(prob, gprob, gws, p_9ch,  "K23_gadget_role_T2"; n_sample_slices=21)

    out_json = joinpath(RESULTS_80S_DIR, "p1_5_instantaneous_spectrum.json")
    open(out_json, "w") do io; write(io, to_json(Dict("baseline_T2" => r_base, "gadget_role_T2" => r_9ch))); end
    println("Saved P1-5 JSON: $out_json")
end

main()
