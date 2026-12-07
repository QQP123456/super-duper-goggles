#!/usr/bin/env julia
# =============================================================================
# planA_v2_multiweight_transfer.jl
#
# P0-2a: Statistical Zero-Shot Cross-Weight Transfer Benchmark on the 31-Atom
# Weighted K_{2,3} King's-Grid Gadget (D = 1,096,580):
#   - 8 diverse random-weight instances with unique Part-B optimum (00111, same as train)
#   - 8 diverse random-weight instances with unique Part-A optimum (11000, FLIPPED!)
# Evaluates (ZERO retraining!) saved er20_cyclic_nonudg pulses:
#   - T = 2.0 us: baseline, global_T2, grouped_T2 (2-ch locked), per_ancilla_T2 (26-ch locked), all31_T2 (31-ch unlocked)
#   - T = 4.0 us: baseline, global_T4, grouped_T4 (2-ch locked), all31_T4 (31-ch unlocked)
# =============================================================================

push!(ARGS, "--skip-main")
include(joinpath(@__DIR__, "planA_v2_ancilla_grape.jl"))

using Statistics
using Serialization

function load_pulse_csv_mat(path::AbstractString)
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

"""
reweight_problem(base, w_in) assumes the K_{2,3} Gadget Weight Template:
  All non-center ancilla weights are exact multiples (1*base_scale or 2*base_scale),
  while all 5 center atoms follow base-1 shifted weights w_scale + w_in[k].
"""
function reweight_problem(base::ProblemData, w_in::Vector{Int}; a_um::Float64=5.2)
    @assert length(w_in) == length(base.center_atoms) == 5
    base_max = maximum(base.emb_weights)
    @assert iseven(base_max)
    base_scale = base_max ÷ 2
    @assert all(base_scale < base.emb_weights[c + 1] < base_max for c in base.center_atoms) "reweight_problem requires base-1 shifted K23 center weights"
    w_scale = 2 * maximum(w_in)
    new_emb_w = copy(base.emb_weights)
    # Template from base (where ancillas are either 2*base_scale or 1*base_scale)
    for i in 1:base.n
        if !((i - 1) in Set(base.center_atoms))
            new_emb_w[i] = (base.emb_weights[i] == base_max) ? (2 * w_scale) : w_scale
        end
    end
    for (k, c_idx0) in enumerate(base.center_atoms)
        new_emb_w[c_idx0 + 1] = w_scale + w_in[k]
    end

    max_w = Float64(maximum(new_emb_w))
    w_tilde = Float64.(new_emb_w) ./ max_w
    D = base.D
    Wd = Vector{Float64}(undef, D)
    Wd_int = Vector{Int}(undef, D)
    masks = base.masks
    Threads.@threads for k in 1:D
        s = masks[k]
        wd = 0.0
        wint = 0
        tmp = s
        while tmp != 0
            i = trailing_zeros(tmp) + 1
            @inbounds wd += w_tilde[i]
            @inbounds wint += new_emb_w[i]
            tmp &= tmp - UInt32(1)
        end
        @inbounds Wd[k] = wd
        @inbounds Wd_int[k] = wint
    end
    mid_W = 0.5 * (minimum(Wd) + maximum(Wd))
    opt_emb_w = maximum(Wd_int)
    opt_indices = findall(==(opt_emb_w), Wd_int)

    # Physical 87Rb ground-state check at a=5.2 um, delta_end = 16.0 MHz
    delta_end = 2π * 16.0
    best_E = Inf; best_idx = 1; second_nonopt_E = Inf; best_opt_E = Inf
    Vd = base.Vd
    for k in 1:D
        E = Vd[k] - delta_end * Wd[k]
        if E < best_E
            best_E = E; best_idx = k
        end
        if Wd_int[k] == opt_emb_w
            E < best_opt_E && (best_opt_E = E)
        else
            E < second_nonopt_E && (second_nonopt_E = E)
        end
    end
    gs_is_opt = (Wd_int[best_idx] == opt_emb_w) && (length(opt_indices) == 1)
    gap_MHz = (second_nonopt_E - best_opt_E) / (2π)

    prob = ProblemData(base.n, base.m_emb, D, base.coords, new_emb_w, w_tilde, base.center_atoms,
                       masks, base.rowptr, base.colval, base.lambda_max,
                       Vd, Wd, Wd_int, base.mid_V, mid_W, opt_emb_w, opt_indices)
    return prob, gs_is_opt, gap_MHz
end

function generate_16_instances(base::ProblemData)
    rng = MersenneTwister(20261206)
    same_list = []
    flip_list = []
    seen = Set{Vector{Int}}()
    push!(seen, [5, 3, 4, 3, 4])  # exclude training instance itself

    while length(same_list) < 8 || length(flip_list) < 8
        w_in = [rand(rng, 1:7) for _ in 1:5]
        w_in in seen && continue
        wA = w_in[1] + w_in[2]
        wB = w_in[3] + w_in[4] + w_in[5]
        wA == wB && continue
        side = wB > wA ? "same_opt_00111" : "flipped_opt_11000"
        if side == "same_opt_00111" && length(same_list) >= 8
            continue
        elseif side == "flipped_opt_11000" && length(flip_list) >= 8
            continue
        end
        prob, gs_ok, gap_MHz = reweight_problem(base, w_in)
        if !gs_ok || gap_MHz < 0.10
            continue
        end
        # Verify exact gadget weight identity: opt_emb_w == max(wA, wB) + 24 * (2 * max(w_in))
        k_opt = max(wA, wB)
        expected_emb = k_opt + 24 * (2 * maximum(w_in))
        prob.opt_emb_w == expected_emb || continue

        push!(seen, w_in)
        ent = (w_in=w_in, side=side, k_opt=k_opt, k_gap=abs(wB - wA),
               gs_gap_MHz=round(gap_MHz; digits=4), prob=prob)
        if side == "same_opt_00111"
            push!(same_list, ent)
        else
            push!(flip_list, ent)
        end
    end
    return vcat(same_list, flip_list)
end

function eval_method(prob::ProblemData, method_name::String, mode::String,
                     delta_mat::Matrix{Float64}, T_max::Float64, slice_dt::Float64, ws::Workspace)
    # Evaluate on unified Strang fine grid (dt_target = 0.0125 us, matching main tables)
    sched = build_schedule(prob, T_max, 0.0125; slice_dt=slice_dt)
    psi = if mode == "baseline"
        atom_to_ch, _ = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, "grouped")
        forward_only(prob, sched, zeros(Float64, 2, sched.K), atom_to_ch, ws)
    elseif mode == "global_od"
        forward_only_global(prob, sched, delta_mat, ws)
    else
        atom_to_ch, _ = build_channel_map(prob.n, prob.center_atoms, prob.emb_weights, mode)
        forward_only(prob, sched, delta_mat, atom_to_ch, ws)
    end
    probs = abs2.(psi)
    probs ./= sum(probs)
    P_opt = sum(probs[k] for k in prob.opt_indices)
    mean_w = dot(probs, Float64.(prob.Wd_int))
    return P_opt, mean_w
end

function summarize_subset(vals::Vector{Float64}, base_vals::Vector{Float64})
    gains = vals .- base_vals
    ratios = vals ./ base_vals
    return Dict{String,Any}(
        "n" => length(vals),
        "mean_P_opt" => round(mean(vals); digits=6),
        "median_P_opt" => round(median(vals); digits=6),
        "min_P_opt" => round(minimum(vals); digits=6),
        "max_P_opt" => round(maximum(vals); digits=6),
        "mean_gain_pp" => round(100.0 * mean(gains); digits=3),
        "mean_ratio" => round(mean(ratios); digits=4),
        "win_vs_baseline" => count(>(0.0), gains),
    )
end

function main()
    in_dir = joinpath(@__DIR__, "planA_v2_cyclic")
    grape_data = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape"
    base = load_problem(in_dir; a_um=5.2)
    ws = Workspace(base.D, Threads.nthreads())

    instances = generate_16_instances(base)
    println("Generated $(length(instances)) verified 31-atom K_{2,3} instances (8 same_opt_00111 + 8 flipped_opt_11000):")
    for (idx, inst) in enumerate(instances)
        @printf("  #%2d | %-17s | w_in=%s | k_opt=%2d (gap=%d) | opt_emb=%3d | phys_gap=%.3f MHz\n",
                idx, inst.side, string(inst.w_in), inst.k_opt, inst.k_gap, inst.prob.opt_emb_w, inst.gs_gap_MHz)
    end
    flush(stdout)

    # Load saved pulses
    pulses_T2 = [
        ("baseline_T2", "baseline", zeros(2, 40), 2.0, 0.05),
        ("global_T2", "global_od", load_pulse_csv_mat(joinpath(grape_data, "global_T2", "best_pulse.csv"))[1:3]...),
        ("grouped_T2", "grouped", load_pulse_csv_mat(joinpath(grape_data, "grouped_T2", "best_pulse.csv"))[1:3]...),
        ("per_ancilla_T2", "per_ancilla", load_pulse_csv_mat(joinpath(grape_data, "per_ancilla_T2", "best_pulse.csv"))[1:3]...),
        ("all31_T2", "all_atoms", load_pulse_csv_mat(joinpath(grape_data, "all31_T2", "best_pulse.csv"))[1:3]...),
    ]
    pulses_T4 = [
        ("baseline_T4", "baseline", zeros(2, 80), 4.0, 0.05),
        ("global_T4", "global_od", load_pulse_csv_mat(joinpath(grape_data, "global_T4", "best_pulse.csv"))[1:3]...),
        ("grouped_T4", "grouped", load_pulse_csv_mat(joinpath(grape_data, "grouped_T4", "best_pulse.csv"))[1:3]...),
        ("per_ancilla_T4", "per_ancilla", load_pulse_csv_mat(joinpath(grape_data, "per_ancilla_T4", "best_pulse.csv"))[1:3]...),
        ("all31_T4", "all_atoms", load_pulse_csv_mat(joinpath(grape_data, "all31_T4", "best_pulse.csv"))[1:3]...),
    ]

    all_methods = vcat(pulses_T2, pulses_T4)
    ckpt_path = joinpath(@__DIR__, "planA_v2_multiweight_transfer.ckpt.jls")
    records_by_id = isfile(ckpt_path) ? deserialize(ckpt_path) : Dict{Int,Dict{String,Any}}()
    t0 = time()

    for (idx, inst) in enumerate(instances)
        if haskey(records_by_id, idx)
            @printf("[%2d/16] Resumed from checkpoint.\n", idx)
            continue
        end
        rec = Dict{String,Any}(
            "id" => idx,
            "side" => inst.side,
            "w_in" => inst.w_in,
            "k_opt" => inst.k_opt,
            "k_gap" => inst.k_gap,
            "opt_emb_w" => inst.prob.opt_emb_w,
            "gs_gap_MHz" => inst.gs_gap_MHz,
            "results" => Dict{String,Any}(),
        )
        for (mname, mode, dmat, tmax, sdt) in all_methods
            P_opt, mw = eval_method(inst.prob, mname, mode, dmat, tmax, sdt, ws)
            rec["results"][mname] = Dict("P_emb_opt" => round(P_opt; digits=6), "mean_emb_w" => round(mw; digits=4))
        end
        records_by_id[idx] = rec
        serialize(ckpt_path, records_by_id)
        @printf("[%2d/16 | %.1fs] %-17s w=%s | T2: base=%.3f glob=%.3f grp=%.3f anc26=%.3f all31=%.3f | T4: base=%.3f glob=%.3f grp=%.3f anc26=%.3f all31=%.3f\n",
                idx, time() - t0, inst.side, string(inst.w_in),
                rec["results"]["baseline_T2"]["P_emb_opt"],
                rec["results"]["global_T2"]["P_emb_opt"],
                rec["results"]["grouped_T2"]["P_emb_opt"],
                rec["results"]["per_ancilla_T2"]["P_emb_opt"],
                rec["results"]["all31_T2"]["P_emb_opt"],
                rec["results"]["baseline_T4"]["P_emb_opt"],
                rec["results"]["global_T4"]["P_emb_opt"],
                rec["results"]["grouped_T4"]["P_emb_opt"],
                rec["results"]["per_ancilla_T4"]["P_emb_opt"],
                rec["results"]["all31_T4"]["P_emb_opt"])
        flush(stdout)
    end
    records = [records_by_id[i] for i in 1:length(instances)]

    # Compute aggregate summaries
    agg = Dict{String,Any}()
    for (mname, _, _, tmax, _) in all_methods
        bname = tmax == 2.0 ? "baseline_T2" : "baseline_T4"
        all_v = Float64[r["results"][mname]["P_emb_opt"] for r in records]
        all_b = Float64[r["results"][bname]["P_emb_opt"] for r in records]
        same_v = Float64[r["results"][mname]["P_emb_opt"] for r in records if r["side"] == "same_opt_00111"]
        same_b = Float64[r["results"][bname]["P_emb_opt"] for r in records if r["side"] == "same_opt_00111"]
        flip_v = Float64[r["results"][mname]["P_emb_opt"] for r in records if r["side"] == "flipped_opt_11000"]
        flip_b = Float64[r["results"][bname]["P_emb_opt"] for r in records if r["side"] == "flipped_opt_11000"]
        agg[mname] = Dict(
            "all_16" => summarize_subset(all_v, all_b),
            "same_opt_00111" => summarize_subset(same_v, same_b),
            "flipped_opt_11000" => summarize_subset(flip_v, flip_b),
        )
    end

    out_json = joinpath(@__DIR__, "planA_v2_multiweight_transfer.json")
    out_csv = joinpath(@__DIR__, "planA_v2_multiweight_transfer.csv")
    open(out_json, "w") do io
        println(io, to_json(Dict("eval_dt_us" => 0.0125, "instances" => records, "summary" => agg)))
    end
    open(out_csv, "w") do io
        cols = ["id", "side", "w_in", "k_opt", "k_gap", "opt_emb_w", "gs_gap_MHz",
                "baseline_T2", "global_T2", "grouped_T2", "per_ancilla_T2", "all31_T2",
                "baseline_T4", "global_T4", "grouped_T4", "per_ancilla_T4", "all31_T4"]
        println(io, join(cols, ","))
        for r in records
            wstr = join(r["w_in"], "-")
            vals = [string(r["id"]), r["side"], wstr, string(r["k_opt"]), string(r["k_gap"]),
                    string(r["opt_emb_w"]), string(r["gs_gap_MHz"])]
            for c in cols[8:end]
                push!(vals, string(r["results"][c]["P_emb_opt"]))
            end
            println(io, join(vals, ","))
        end
    end
    isfile(ckpt_path) && rm(ckpt_path; force=true)
    println("\nSaved $out_json and $out_csv")
end

main()
