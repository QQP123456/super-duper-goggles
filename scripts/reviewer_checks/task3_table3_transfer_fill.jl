#!/usr/bin/env julia
# =============================================================================
# scripts/reviewer_checks/task3_table3_transfer_fill.jl
#
# Task 3 (Reviewer Checks):
# Fill the 4 missing blank blocks in Table III (16-instance K23 zero-shot
# cross-weight transfer, 8 same_partB + 8 flip_partA, T=2.0 & 4.0 us):
#   Part A (Closed-system unitary, dt=0.0125 us):
#     - parity_role (6ch): parity_role_T2, parity_role_T4
#     - gadget_role (9ch): gadget_role_T2, gadget_role_T4
#   Part B (Open-system 3-channel Full MCWF, dt=0.025 us, N_cond=64, matching
#           open_system_mcwf_transfer_summary.json):
#     - global  (2ch): global_T2,  global_T4
#     - grouped (2ch): grouped_T2, grouped_T4
#
# Runs on local RX 9070 XT via native HIP DLL with per-job JSON resume.
# Strictly read-only on existing data; writes only to results/reviewer_checks/.
# =============================================================================

using Printf
using Statistics

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GR_DIR = joinpath(REPO_ROOT, "gadget-reduction")
const OUT_DIR = joinpath(REPO_ROOT, "results", "reviewer_checks")
const RAW_DIR = joinpath(OUT_DIR, "task3_transfer_raw")
mkpath(RAW_DIR)

include(joinpath(GR_DIR, "hip_gpu", "planA_v2_mcwf_hip.jl"))

function summarize_group(vals::Vector{Float64})
    return Dict(
        "n" => length(vals),
        "mean" => mean(vals),
        "std" => length(vals) > 1 ? std(vals) : 0.0,
        "min" => minimum(vals),
        "max" => maximum(vals),
    )
end

function main()
    in_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    runs_root = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape"

    println("=== Task 3: Table III 16-Instance Zero-Shot Transfer Fill on $(hip_device_name()) ===")
    base_prob = load_problem(in_dir; a_um=5.2)
    instances = generate_16_k23_instances(base_prob)
    gws = GPUWorkspace(base_prob.D, base_prob.n)
    atom_to_ch = collect(1:base_prob.n)

    closed_runs = ["parity_role_T2", "parity_role_T4", "gadget_role_T2", "gadget_role_T4"]
    open_runs   = ["global_T2", "global_T4", "grouped_T2", "grouped_T4"]

    # Preload pulses
    pulses_closed = Dict{String,Any}()
    for rname in closed_runs
        csv_path = joinpath(runs_root, rname, "best_atom_detuning_MHz.csv")
        @assert isfile(csv_path) "Missing CSV: $csv_path"
        _, delta_rad, T_max, slice_dt = load_atom_detuning_csv_gpu(csv_path, base_prob, 0.0125)
        pulses_closed[rname] = (delta=delta_rad, T_max=T_max, slice_dt=slice_dt)
    end
    pulses_open = Dict{String,Any}()
    for rname in open_runs
        csv_path = joinpath(runs_root, rname, "best_atom_detuning_MHz.csv")
        @assert isfile(csv_path) "Missing CSV: $csv_path"
        _, delta_rad, T_max, slice_dt = load_atom_detuning_csv_gpu(csv_path, base_prob, 0.025)
        pulses_open[rname] = (delta=delta_rad, T_max=T_max, slice_dt=slice_dt)
    end

    closed_records = Dict{String,Any}[]
    open_records   = Dict{String,Any}[]

    t_all = time()
    for (inst_idx, inst) in enumerate(instances)
        prob_i = reweight_k23_problem(base_prob, inst.w_in)
        gprob_i = to_gpu_problem(prob_i)

        # --- Part A: Closed-system transfer (parity_role, gadget_role) ---
        for rname in closed_runs
            out_path = joinpath(RAW_DIR, "closed_$(inst.id)_$(rname).json")
            if isfile(out_path)
                # Parse cached P_emb_opt_joint
                txt = read(out_path, String)
                m = match(r"\"P_emb_opt_joint\"\s*:\s*([0-9eE.+\-]+)", txt)
                pj = parse(Float64, m.captures[1])
                push!(closed_records, Dict("instance_id"=>inst.id, "group"=>inst.group, "run_name"=>rname, "P_emb_opt_joint"=>pj))
                continue
            end
            pinfo = pulses_closed[rname]
            sched = build_schedule(prob_i, pinfo.T_max, 0.0125; slice_dt=pinfo.slice_dt)
            res = evaluate_open_system_gpu(gprob_i, prob_i, gws, sched, pinfo.delta, atom_to_ch,
                                           0.0, 0.0, 0.0, 0, 1)
            res["instance_id"] = inst.id
            res["group"] = inst.group
            res["w_in"] = inst.w_in
            res["run_name"] = rname
            res["opt_emb_w"] = prob_i.opt_emb_w
            open(out_path, "w") do io; write(io, to_json(res)); end
            push!(closed_records, Dict("instance_id"=>inst.id, "group"=>inst.group, "run_name"=>rname, "P_emb_opt_joint"=>res["P_emb_opt_joint"]))
        end
        @printf("  [Closed %2d/16] %s (%s) done (elapsed %.1fs)\n", inst_idx, inst.id, inst.group, time() - t_all)
        flush(stdout)

        # --- Part B: Open-system MCWF transfer (global, grouped, N_cond=64) ---
        for (p_idx, rname) in enumerate(open_runs)
            out_path = joinpath(RAW_DIR, "open_$(inst.id)_$(rname).json")
            if isfile(out_path)
                txt = read(out_path, String)
                mj = match(r"\"P_emb_opt_joint\"\s*:\s*([0-9eE.+\-]+)", txt)
                ms = match(r"\"survival\"\s*:\s*([0-9eE.+\-]+)", txt)
                mp = match(r"\"P_emb_opt_post\"\s*:\s*([0-9eE.+\-]+)", txt)
                push!(open_records, Dict(
                    "instance_id"=>inst.id, "group"=>inst.group, "run_name"=>rname,
                    "P_emb_opt_joint"=>parse(Float64, mj.captures[1]),
                    "survival"=>parse(Float64, ms.captures[1]),
                    "P_emb_opt_post"=>parse(Float64, mp.captures[1]),
                ))
                continue
            end
            pinfo = pulses_open[rname]
            sched = build_schedule(prob_i, pinfo.T_max, 0.025; slice_dt=pinfo.slice_dt)
            seed = 20261230 + 10000 * inst_idx + 100 * p_idx
            res = evaluate_open_system_gpu(gprob_i, prob_i, gws, sched, pinfo.delta, atom_to_ch,
                                           150.0, 0.25, 0.04, 64, seed)
            res["instance_id"] = inst.id
            res["group"] = inst.group
            res["w_in"] = inst.w_in
            res["run_name"] = rname
            res["opt_emb_w"] = prob_i.opt_emb_w
            open(out_path, "w") do io; write(io, to_json(res)); end
            @printf("  [Open %2d/16] %-7s | %-10s | S=%.4f | P_j=%.4f+-%.4f | wall=%.1fs\n",
                    inst_idx, inst.id, rname, res["survival"], res["P_emb_opt_joint"], res["se_P_emb_opt_joint"], res["total_wall_sec"])
            flush(stdout)
            push!(open_records, Dict(
                "instance_id"=>inst.id, "group"=>inst.group, "run_name"=>rname,
                "P_emb_opt_joint"=>res["P_emb_opt_joint"],
                "survival"=>res["survival"],
                "P_emb_opt_post"=>res["P_emb_opt_post"],
            ))
        end

        hip_free!(gprob_i.d_masks); hip_free!(gprob_i.d_rowptr)
        hip_free!(gprob_i.d_colval); hip_free!(gprob_i.d_Vd)
        hip_free!(gprob_i.d_Wd); hip_free!(gprob_i.d_Wd_int)
        GC.gc(false)
    end

    # Aggregate summaries
    closed_summary = Dict{String,Any}()
    for rname in closed_runs
        same_v = [r["P_emb_opt_joint"] for r in closed_records if r["run_name"] == rname && r["group"] == "same_partB"]
        flip_v = [r["P_emb_opt_joint"] for r in closed_records if r["run_name"] == rname && r["group"] == "flip_partA"]
        closed_summary[rname] = Dict("same_partB" => summarize_group(same_v), "flip_partA" => summarize_group(flip_v))
    end

    open_summary = Dict{String,Any}()
    for rname in open_runs
        same_j = [r["P_emb_opt_joint"] for r in open_records if r["run_name"] == rname && r["group"] == "same_partB"]
        flip_j = [r["P_emb_opt_joint"] for r in open_records if r["run_name"] == rname && r["group"] == "flip_partA"]
        same_s = [r["survival"] for r in open_records if r["run_name"] == rname && r["group"] == "same_partB"]
        open_summary[rname] = Dict(
            "same_partB_P_joint" => summarize_group(same_j),
            "flip_partA_P_joint" => summarize_group(flip_j),
            "same_partB_survival" => summarize_group(same_s),
        )
    end

    payload = Dict(
        "device" => hip_device_name(),
        "total_wall_sec" => round(time() - t_all; digits=1),
        "closed_filled" => closed_summary,
        "open_filled" => open_summary,
    )
    out_json = joinpath(OUT_DIR, "task3_table3_transfer_fill.json")
    open(out_json, "w") do io
        write(io, to_json(payload))
    end
    println("\n=== DONE Task 3! Saved $out_json (total wall $(round(time()-t_all; digits=1))s) ===")
end

main()
