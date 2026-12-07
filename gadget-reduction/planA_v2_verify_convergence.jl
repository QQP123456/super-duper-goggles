#!/usr/bin/env julia
# =============================================================================
# planA_v2_verify_convergence.jl
#
# Full-accuracy convergence and statevector trap audit (Audit #3 & #4):
#   Part A: Compute exact Strang-fine (dt_verify_us) trap_k4 and trap_k2
#           statevector probabilities for ALL 10 K_{2,3} regimes (2 baselines + 8 GRAPE).
#   Part B: Run 4x ultra-fine (dt = 0.5 * dt_verify_us) AND independent 4th-order
#           Yoshida symmetric Strang composition (dt = dt_opt_us) on representative
#           & worst-overlap runs across BOTH K_{2,3} and C_5 topologies, including
#           Tsit5 cross-check on K_{2,3} linear baselines.
# =============================================================================

push!(ARGS, "--skip-main")
include(joinpath(@__DIR__, "planA_v2_ancilla_grape.jl"))

const YOSHIDA_W1 = 1.0 / (2.0 - 2.0^(1.0 / 3.0))
const YOSHIDA_W0 = -2.0^(1.0 / 3.0) / (2.0 - 2.0^(1.0 / 3.0))

function load_pulse_csv(path::AbstractString)
    lines = readlines(path)
    header = split(strip(lines[1]), ',')
    K = length(lines) - 1
    M = length(header) - 5
    t_mids = Float64[]
    delta_mat = zeros(Float64, M, K)
    for (idx, ln) in enumerate(lines[2:end])
        toks = split(strip(ln), ',')
        push!(t_mids, parse(Float64, toks[2]))
        for m in 1:M
            delta_mat[m, idx] = 2π * parse(Float64, toks[5 + m])
        end
    end
    slice_dt = t_mids[2] - t_mids[1]
    T_max = round(K * slice_dt; digits=6)
    return delta_mat, T_max, slice_dt, M
end

function bitstring_to_mask(bs::AbstractString)
    m = UInt32(0)
    for (i, c) in enumerate(bs)
        if c == '1'
            m |= (UInt32(1) << (i - 1))
        end
    end
    return m
end

"""
4th-order Yoshida symmetric Strang-Chebyshev propagator over step dt:
  U_4(dt) = S_2(w1 * dt) * S_2(w0 * dt) * S_2(w1 * dt)
where S_2(tau) is 2nd-order Strang splitting with midpoint diagonal and off-diagonal Chebyshev.
"""
function forward_only_yoshida4(prob::ProblemData, sched::PulseSchedule,
                               delta_mat::Matrix{Float64}, atom_to_ch::Vector{Int}, ws::Workspace)
    psi = zeros(ComplexF64, prob.D)
    psi[1] = 1.0 + 0.0im
    tmp = ws.out
    ws_weights = (YOSHIDA_W1, YOSHIDA_W0, YOSHIDA_W1)
    for s in 1:sched.K
        fill_luts!(ws, @view(delta_mat[:, s]), atom_to_ch, prob.n)
        for r in 1:sched.q
            db = sched.delta_base_sub[r, s]
            es = sched.e_shift_sub[r, s]
            om = sched.omega_sub[r, s]
            for w in ws_weights
                sub_dt = w * sched.dt
                half_sub = 0.5 * sub_dt
                alpha_sub = 0.5 * om * sub_dt
                apply_diag_half!(psi, prob.masks, prob.Vd, prob.Wd, db, es, half_sub, ws; conj_phase=false)
                apply_exp_X!(tmp, psi, alpha_sub, prob.lambda_max, prob.rowptr, prob.colval, ws)
                apply_diag_half_out!(psi, tmp, prob.masks, prob.Vd, prob.Wd, db, es, half_sub, ws; conj_phase=false)
            end
        end
    end
    return psi
end

function forward_only_global_yoshida4(prob::ProblemData, sched::PulseSchedule,
                                      delta_mat::Matrix{Float64}, ws::Workspace)
    psi = zeros(ComplexF64, prob.D)
    psi[1] = 1.0 + 0.0im
    tmp = ws.out
    phi = similar(psi)
    ws_weights = (YOSHIDA_W1, YOSHIDA_W0, YOSHIDA_W1)
    for s in 1:sched.K
        d_om = delta_mat[1, s]
        d_db = delta_mat[2, s]
        for r in 1:sched.q
            db_eff = sched.delta_base_sub[r, s] + d_db
            es_eff = prob.mid_V - db_eff * prob.mid_W
            om_eff = sched.omega_sub[r, s] + d_om
            for w in ws_weights
                sub_dt = w * sched.dt
                half_sub = 0.5 * sub_dt
                alpha_sub = 0.5 * om_eff * sub_dt
                apply_diag_half_global!(phi, psi, prob.Vd, prob.Wd, db_eff, es_eff, half_sub; conj_phase=false)
                apply_exp_X!(tmp, phi, alpha_sub, prob.lambda_max, prob.rowptr, prob.colval, ws)
                apply_diag_half_global!(psi, tmp, prob.Vd, prob.Wd, db_eff, es_eff, half_sub; conj_phase=false)
            end
        end
    end
    return psi
end

function run_state(prob::ProblemData, mode::String, delta_mat::Matrix{Float64},
                   T_max::Float64, dt_target::Float64, slice_dt::Float64,
                   ws::Workspace; integrator::String="strang")
    sched = build_schedule(prob, T_max, dt_target; slice_dt=slice_dt)
    psi = if mode == "global_od"
        integrator == "yoshida4" ?
            forward_only_global_yoshida4(prob, sched, delta_mat, ws) :
            forward_only_global(prob, sched, delta_mat, ws)
    else
        eff_mode = (mode == "baseline" || mode == "baseline_linear") ? "grouped" : mode
        atom_to_ch, _ = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, eff_mode)
        d_in = (mode == "baseline" || mode == "baseline_linear") ? zeros(Float64, length(unique(filter(>(0), atom_to_ch))), sched.K) : delta_mat
        if integrator == "yoshida4"
            forward_only_yoshida4(prob, sched, d_in, atom_to_ch, ws)
        else
            forward_only(prob, sched, d_in, atom_to_ch, ws)
        end
    end
    norm2 = real(dot(psi, psi))
    norm_err = abs(sqrt(norm2) - 1.0)
    probs = abs2.(psi) ./ norm2
    P_opt = sum(probs[k] for k in prob.opt_indices)
    mean_w = dot(probs, Float64.(prob.Wd_int))
    return psi, probs, P_opt, mean_w, norm_err, sched.dt
end

function main()
    k23_in = joinpath(@__DIR__, "planA_v2_cyclic")
    k23_data = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape"
    c5_data = raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5"

    prob_k23 = load_problem(k23_in; a_um=5.2)
    ws_k23 = Workspace(prob_k23.D, Threads.nthreads())

    k4_mask = bitstring_to_mask("0010101000110011010100110010110")
    k2_mask = bitstring_to_mask("0011010100110011010100110001001")
    k4_idx = searchsortedfirst(prob_k23.masks, k4_mask)
    k2_idx = searchsortedfirst(prob_k23.masks, k2_mask)
    @assert prob_k23.masks[k4_idx] == k4_mask
    @assert prob_k23.masks[k2_idx] == k2_mask

    k23_runs = [
        ("baseline_T2", "baseline_linear", 0.025),
        ("baseline_T4", "baseline_linear", 0.025),
        ("grouped_T2", "grouped", 0.025),
        ("per_ancilla_T2", "per_ancilla", 0.025),
        ("grouped_T4", "grouped", 0.016666666666666666),
        ("per_ancilla_T4", "per_ancilla", 0.016666666666666666),
        ("global_T2", "global_od", 0.025),
        ("global_T4", "global_od", 0.016666666666666666),
        ("all31_T2", "all_atoms", 0.025),
        ("all31_T4", "all_atoms", 0.016666666666666666),
    ]
    k23_audit_set = Set(["baseline_T2", "baseline_T4", "grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4"])
    tsit5_ref = Dict("baseline_T2" => 0.11881657412351435, "baseline_T4" => 0.47496936158154934)

    println("=== Part A & B1: K23 Fine-Grid Trap Probabilities (All 10) + 4x/Yoshida4 Audit ===")
    k23_traps = Dict{String,Any}()
    k23_conv = Dict{String,Any}()
    for (rname, mode, dt_opt) in k23_runs
        dt_2x = 0.5 * dt_opt
        dt_4x = 0.25 * dt_opt
        dmat, tmax, sdt, _ = load_pulse_csv(joinpath(k23_data, rname, "best_pulse.csv"))
        psi_2x, probs_2x, P_2x, mw_2x, nerr_2x, act_dt2 = run_state(prob_k23, mode, dmat, tmax, dt_2x, sdt, ws_k23)
        p_k4 = probs_2x[k4_idx]
        p_k2 = probs_2x[k2_idx]
        k23_traps[rname] = Dict(
            "dt_verify_us" => act_dt2,
            "fine_P_emb_opt" => round(P_2x; digits=8),
            "fine_mean_emb_w" => round(mw_2x; digits=6),
            "trap_k4_fine_prob" => round(p_k4; digits=8),
            "trap_k2_fine_prob" => round(p_k2; digits=8),
        )
        @printf("  [K23 %-15s] dt=%.5f | P_opt=%.6f | k4_fine=%.6f | k2_fine=%.6f\n",
                rname, act_dt2, P_2x, p_k4, p_k2)

        if rname in k23_audit_set
            psi_4x, probs_4x, P_4x, mw_4x, nerr_4x, act_dt4 = run_state(prob_k23, mode, dmat, tmax, dt_4x, sdt, ws_k23)
            psi_y4, probs_y4, P_y4, mw_y4, nerr_y4, act_dty = run_state(prob_k23, mode, dmat, tmax, dt_opt, sdt, ws_k23; integrator="yoshida4")
            ov_2_4 = abs2(dot(psi_2x, psi_4x)) / (real(dot(psi_2x, psi_2x)) * real(dot(psi_4x, psi_4x)))
            ov_2_y = abs2(dot(psi_2x, psi_y4)) / (real(dot(psi_2x, psi_2x)) * real(dot(psi_y4, psi_y4)))
            ov_4_y = abs2(dot(psi_4x, psi_y4)) / (real(dot(psi_4x, psi_4x)) * real(dot(psi_y4, psi_y4)))
            mpd_2_4 = maximum(abs.(probs_2x .- probs_4x))
            mpd_4_y = maximum(abs.(probs_4x .- probs_y4))
            rec = Dict{String,Any}(
                "dt_opt_us" => dt_opt,
                "dt_2x_us" => act_dt2,
                "dt_4x_us" => act_dt4,
                "dt_yoshida4_us" => act_dty,
                "P_2x" => round(P_2x; digits=8),
                "P_4x" => round(P_4x; digits=8),
                "P_yoshida4" => round(P_y4; digits=8),
                "abs_dP_2x_vs_4x" => round(abs(P_2x - P_4x); digits=8),
                "abs_dP_2x_vs_y4" => round(abs(P_2x - P_y4); digits=8),
                "abs_dP_4x_vs_y4" => round(abs(P_4x - P_y4); digits=8),
                "overlap_2x_vs_4x" => round(ov_2_4; digits=8),
                "overlap_2x_vs_y4" => round(ov_2_y; digits=8),
                "overlap_4x_vs_y4" => round(ov_4_y; digits=8),
                "max_prob_diff_2x_vs_4x" => round(mpd_2_4; digits=8),
                "max_prob_diff_4x_vs_y4" => round(mpd_4_y; digits=8),
                "norm_err_4x" => nerr_4x,
                "norm_err_y4" => nerr_y4,
            )
            if haskey(tsit5_ref, rname)
                rec["tsit5_P_emb_opt"] = round(tsit5_ref[rname]; digits=8)
                rec["abs_dP_4x_vs_tsit5"] = round(abs(P_4x - tsit5_ref[rname]); digits=8)
                rec["abs_dP_y4_vs_tsit5"] = round(abs(P_y4 - tsit5_ref[rname]); digits=8)
            end
            k23_conv[rname] = rec
            @printf("    -> 4x P=%.6f (|dP|=%.2e, ov=%.6f) | Y4 P=%.6f (|dP_4x_Y4|=%.2e, ov_4x_Y4=%.6f)\n",
                    P_4x, abs(P_2x - P_4x), ov_2_4, P_y4, abs(P_4x - P_y4), ov_4_y)
        end
        flush(stdout)
    end

    println("\n=== Part B2: C5 4x/Yoshida4 Convergence Audit ===")
    prob_c5 = load_problem(c5_data; a_um=5.2)
    ws_c5 = Workspace(prob_c5.D, Threads.nthreads())
    c5_runs = [
        ("baseline_T2", "baseline_linear", 0.025),
        ("baseline_T4", "baseline_linear", 0.025),
        ("grouped_T2", "grouped", 0.025),
        ("per_ancilla_T2", "per_ancilla", 0.025),
        ("per_ancilla_T4", "per_ancilla", 0.016666666666666666),
    ]
    c5_conv = Dict{String,Any}()
    for (rname, mode, dt_opt) in c5_runs
        dt_2x = 0.5 * dt_opt
        dt_4x = 0.25 * dt_opt
        dmat, tmax, sdt, _ = load_pulse_csv(joinpath(c5_data, rname, "best_pulse.csv"))
        psi_2x, probs_2x, P_2x, _, _, act_dt2 = run_state(prob_c5, mode, dmat, tmax, dt_2x, sdt, ws_c5)
        psi_4x, probs_4x, P_4x, _, nerr_4x, act_dt4 = run_state(prob_c5, mode, dmat, tmax, dt_4x, sdt, ws_c5)
        psi_y4, probs_y4, P_y4, _, nerr_y4, act_dty = run_state(prob_c5, mode, dmat, tmax, dt_opt, sdt, ws_c5; integrator="yoshida4")
        ov_2_4 = abs2(dot(psi_2x, psi_4x)) / (real(dot(psi_2x, psi_2x)) * real(dot(psi_4x, psi_4x)))
        ov_2_y = abs2(dot(psi_2x, psi_y4)) / (real(dot(psi_2x, psi_2x)) * real(dot(psi_y4, psi_y4)))
        ov_4_y = abs2(dot(psi_4x, psi_y4)) / (real(dot(psi_4x, psi_4x)) * real(dot(psi_y4, psi_y4)))
        mpd_2_4 = maximum(abs.(probs_2x .- probs_4x))
        mpd_4_y = maximum(abs.(probs_4x .- probs_y4))
        c5_conv[rname] = Dict{String,Any}(
            "dt_opt_us" => dt_opt,
            "dt_2x_us" => act_dt2,
            "dt_4x_us" => act_dt4,
            "dt_yoshida4_us" => act_dty,
            "P_2x" => round(P_2x; digits=8),
            "P_4x" => round(P_4x; digits=8),
            "P_yoshida4" => round(P_y4; digits=8),
            "abs_dP_2x_vs_4x" => round(abs(P_2x - P_4x); digits=8),
            "abs_dP_2x_vs_y4" => round(abs(P_2x - P_y4); digits=8),
            "abs_dP_4x_vs_y4" => round(abs(P_4x - P_y4); digits=8),
            "overlap_2x_vs_4x" => round(ov_2_4; digits=8),
            "overlap_2x_vs_y4" => round(ov_2_y; digits=8),
            "overlap_4x_vs_y4" => round(ov_4_y; digits=8),
            "max_prob_diff_2x_vs_4x" => round(mpd_2_4; digits=8),
            "max_prob_diff_4x_vs_y4" => round(mpd_4_y; digits=8),
            "norm_err_4x" => nerr_4x,
            "norm_err_y4" => nerr_y4,
        )
        @printf("  [C5  %-15s] 2x P=%.6f -> 4x P=%.6f (|dP|=%.2e, ov=%.6f) | Y4 P=%.6f (|dP_4x_Y4|=%.2e, ov=%.6f)\n",
                rname, P_2x, P_4x, abs(P_2x - P_4x), ov_2_4, P_y4, abs(P_4x - P_y4), ov_4_y)
        flush(stdout)
    end

    out = Dict(
        "k23_fine_traps" => k23_traps,
        "k23_convergence" => k23_conv,
        "c5_convergence" => c5_conv,
    )
    out_repo = joinpath(@__DIR__, "planA_v2_convergence_audit.json")
    out_data = joinpath(k23_data, "convergence_audit.json")
    open(out_repo, "w") do io
        println(io, to_json(out))
    end
    open(out_data, "w") do io
        println(io, to_json(out))
    end
    println("\nSaved convergence audit to $out_repo and $out_data")
end

main()
