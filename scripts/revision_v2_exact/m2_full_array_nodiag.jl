#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m2_full_array_nodiag.jl
#
# Stage 2 (DESTROYS Referee Point #9):
#   Direct FULL-ARRAY ZERO-DIAGONAL-TRUNCATION GPU Verification on RX 9070 XT!
#   Truncates ONLY strong nearest-neighbor d=a (V_NN = 134.9 MHz >> 16 MHz,
#   P_nn = 0.00%) while KEEPING EVERY SINGLE sqrt(2)*a DIAGONAL DOUBLE-EXCITATION
#   STATE EXPLICITLY IN THE HILBERT SPACE:
#     - Full 30-atom C5 : D_NN =  9,072,288 states (180.6M nnz)
#     - Full 31-atom K23: D_NN = 24,176,000 states (~411M nnz)
#   Propagates the FINAL optimal T=2.0 us waveforms (baseline, parity_role,
#   gadget_role, per_ancilla) with alias-free dt = 0.005 us (q=10, V_dg*dt=0.084 << 0.5)
#   and reports exact full-array P_opt^(no-diag-trunc) and collective P_diag_leak!
# =============================================================================

include(joinpath(@__DIR__, "common_v2_exact.jl"))

function enumerate_nn_only_is(coords::Vector{Tuple{Float64,Float64}})
    n = length(coords)
    adj_nn = zeros(UInt32, n)
    for i in 1:n, j in 1:n
        if i != j && hypot(coords[i][1]-coords[j][1], coords[i][2]-coords[j][2]) <= 1.05
            adj_nn[i] |= (UInt32(1) << (j - 1))
        end
    end
    masks = UInt32[]
    function dfs(idx::Int, cur::UInt32, forb::UInt32)
        if idx > n; push!(masks, cur); return; end
        dfs(idx + 1, cur, forb)
        bit = UInt32(1) << (idx - 1)
        if (forb & bit) == UInt32(0); dfs(idx + 1, cur | bit, forb | adj_nn[idx]); end
    end
    dfs(1, UInt32(0), UInt32(0))
    return masks, adj_nn
end

function verify_topo_full_nodiag(topo::String, runs::Vector{String})
    println("\n============================================================================")
    println("=== Stage 2 [$topo]: FULL-ARRAY ZERO-DIAGONAL-TRUNCATION GPU VERIFICATION ===")
    println("============================================================================")
    prob_king, _ = load_problem_v2(topo)
    n = prob_king.n
    king_opt_mask = UInt32(prob_king.masks[prob_king.opt_indices[1]])

    t0 = time()
    masks, adj_nn = enumerate_nn_only_is(prob_king.coords)
    D = length(masks)
    r2d = [hypot(prob_king.coords[i][1]-prob_king.coords[j][1], prob_king.coords[i][2]-prob_king.coords[j][2]) for i in 1:n, j in 1:n]
    V_rad = zeros(Float64, n, n); ts_rad = zeros(Float64, n); is_dg = falses(n, n)
    for i in 1:(n-1), j in (i+1):n
        v = 2π * C6_80S_MHz / ((A_EXACT_UM * r2d[i, j])^6)
        V_rad[i, j] = v; V_rad[j, i] = v
        if 1.05 < r2d[i, j] <= 1.55; is_dg[i, j] = true; is_dg[j, i] = true
        elseif r2d[i, j] > 1.55; ts_rad[i] += v; ts_rad[j] += v; end
    end
    w_tilde = prob_king.w_tilde
    emb_w = prob_king.emb_weights

    idx_map = Dict{UInt32,Int32}(); sizehint!(idx_map, D)
    @inbounds for k in 1:D; idx_map[masks[k]] = Int32(k); end
    deg = Vector{Int32}(undef, D)
    Vd = Vector{Float64}(undef, D)
    Wd = Vector{Float64}(undef, D)
    Wd_int = Vector{Int}(undef, D)
    has_dg = Vector{Bool}(undef, D)
    Threads.@threads for k in 1:D
        m = masks[k]; d = Int32(0); v = 0.0; td = 0.0; w = 0.0; wi = 0; dg = false
        for i in 1:n
            bit = UInt32(1) << (i - 1)
            if (m & bit) != UInt32(0)
                d += Int32(1); w += w_tilde[i]; td += ts_rad[i]; wi += emb_w[i]
                for j in (i+1):n
                    if ((m >> (j - 1)) & UInt32(1)) == UInt32(1)
                        v += V_rad[i, j]
                        if is_dg[i, j]; dg = true; end
                    end
                end
            elseif (m & adj_nn[i]) == UInt32(0)
                d += Int32(1)
            end
        end
        deg[k] = d; Vd[k] = v - C_TAIL_EXACT * td; Wd[k] = w; Wd_int[k] = wi; has_dg[k] = dg
    end
    rowptr = Vector{Int64}(undef, D + 1); rowptr[1] = 1
    @inbounds for k in 1:D; rowptr[k + 1] = rowptr[k] + Int64(deg[k]); end
    colval = Vector{Int32}(undef, rowptr[D + 1] - 1)
    Threads.@threads for k in 1:D
        m = masks[k]; p = rowptr[k]
        for i in 1:n
            bit = UInt32(1) << (i - 1)
            if (m & bit) != UInt32(0); colval[p] = idx_map[m ⊻ bit]; p += 1
            elseif (m & adj_nn[i]) == UInt32(0); colval[p] = idx_map[m | bit]; p += 1; end
        end
    end
    opt_idx = findfirst(==(king_opt_mask), masks)
    # Exact NN-only global ground state verification at t=0 and t=T
    db_end = 2π * DELTA_END_MHz; db_init = 2π * DELTA_START_MHz
    e1 = Inf; e2 = Inf; gs_idx = 1; init_e = Inf; init_idx = 1
    @inbounds for k in 1:D
        ei = Vd[k] - db_init * Wd[k]
        if ei < init_e; init_e = ei; init_idx = k; end
        ef = Vd[k] - db_end * Wd[k]
        if ef < e1
            e2 = e1; e1 = ef; gs_idx = k
        elseif ef < e2
            e2 = ef
        end
    end
    nn_init_ok = (masks[init_idx] == UInt32(0))
    nn_gs_ok = (gs_idx == opt_idx)
    nn_gs_has_diag = has_dg[gs_idx]
    nn_gap_MHz = (e2 - e1) / (2π)
    @printf("  [EXACT NN-ONLY GS CHECK D=%.2fM] init_zero=%s | gs_is_MWIS_opt=%s | gs_has_diag=%s | exact_gap=%.4f MHz\n",
            D/1e6, string(nn_init_ok), string(nn_gs_ok), string(nn_gs_has_diag), nn_gap_MHz)
    mid_V = 0.5 * (minimum(Vd) + maximum(Vd))
    mid_W = 0.5 * (minimum(Wd) + maximum(Wd))
    prob_nn = ProblemData(n, 0, D, prob_king.coords, emb_w, w_tilde, prob_king.center_atoms, masks,
                          rowptr, colval, Float64(n), Vd, Wd, Wd_int, mid_V, mid_W, Wd_int[opt_idx], [opt_idx])
    @printf("  Built FULL %d-atom NN-only space: D_NN=%d (%.2fM), nnz=%.2fM in %.1fs\n",
            n, D, D/1e6, length(colval)/1e6, time() - t0)
    flush(stdout)

    # Free host idx_map before GPU upload
    empty!(idx_map); GC.gc()

    gprob_nn = to_gpu_problem(prob_nn)
    gws_nn = GPUWorkspace(D, n)
    d_psi = hip_alloc(ComplexF64, D)
    hip_upload!(gws_nn.d_damp_lut, ones(Float64, 32))
    atom_all = collect(1:n)
    pulses_root = joinpath(DATA_V2_ROOT, "pulses_$(topo)")

    # Alias-free dt = 0.005 us (q = 10 per 0.05 us slice -> V_diag * dt = 0.084 cycles << 0.5!)
    dt_alias_free = 0.005
    rows = Dict{String,Any}[]
    for rname in runs
        csv_path = joinpath(pulses_root, rname, "best_atom_detuning_MHz.csv")
        sum_path = joinpath(pulses_root, rname, "run_summary.json")
        if !isfile(csv_path)
            println("  [SKIP] missing $csv_path")
            continue
        end
        sched_nn, delta_rad, T_max, _ = load_waveform_csv_v2(csv_path, prob_nn, dt_alias_free)
        t_ev = time()
        hip_set_unit_state!(d_psi)
        for s in 1:sched_nn.K
            upload_luts!(gws_nn, @view(delta_rad[:, s]), atom_all, n)
            for r in 1:sched_nn.q
                step_substep_damped_gpu!(d_psi, gprob_nn, sched_nn, s, r, gws_nn)
            end
        end
        hip_sync()
        h_psi = hip_to_host(d_psi)
        p_opt_full = abs2(h_psi[opt_idx])
        p_dg_tot = 0.0
        @inbounds for k in 1:D
            if has_dg[k]; p_dg_tot += abs2(h_psi[k]); end
        end
        # Also read King's-grid blockade P_opt from run_summary.json
        stxt = read(sum_path, String)
        m_f = match(r"\"fine_grid_P_emb_opt\"\s*:\s*([0-9.eE+-]+)", stxt)
        p_opt_king = m_f === nothing ? NaN : parse(Float64, m_f.captures[1])
        wall = time() - t_ev
        @printf("  [FULL-%dA D=%.2fM] %-18s | King_P_opt=%6.2f%% | NoDiag_P_opt=%6.2f%% (diff=%+5.2f pp) | P_diag_leak=%5.2f%% | %.1fs\n",
                n, D/1e6, rname, 100*p_opt_king, 100*p_opt_full, 100*(p_opt_full - p_opt_king), 100*p_dg_tot, wall)
        flush(stdout)
        push!(rows, Dict{String,Any}(
            "topology" => topo, "run_name" => rname, "n_atoms" => n, "D_king" => prob_king.D,
            "D_NN_no_diag_trunc" => D, "dt_us" => dt_alias_free,
            "nn_init_zero_ok" => nn_init_ok, "nn_gs_is_mwis_opt" => nn_gs_ok,
            "nn_gs_has_diag" => nn_gs_has_diag, "nn_exact_gap_MHz" => round(nn_gap_MHz; digits=4),
            "P_opt_king_blockade" => p_opt_king, "P_opt_full_no_diag_trunc" => p_opt_full,
            "diff_pp" => 100.0 * (p_opt_full - p_opt_king),
            "P_diag_leak_total_array" => p_dg_tot, "wall_sec" => round(wall; digits=2),
        ))
    end

    # Explicitly free large GPU buffers before next topology!
    hip_free!(d_psi)
    hip_free!(gprob_nn.d_masks); hip_free!(gprob_nn.d_rowptr); hip_free!(gprob_nn.d_colval)
    hip_free!(gprob_nn.d_Vd); hip_free!(gprob_nn.d_Wd); hip_free!(gprob_nn.d_Wd_int)
    hip_free!(gws_nn.d_w0); hip_free!(gws_nn.d_w1); hip_free!(gws_nn.d_w2)
    hip_free!(gws_nn.d_out); hip_free!(gws_nn.d_buf)
    hip_free!(gws_nn.d_l0); hip_free!(gws_nn.d_l1); hip_free!(gws_nn.d_l2); hip_free!(gws_nn.d_l3); hip_free!(gws_nn.d_damp_lut)
    hip_free!(gws_nn.d_red1); hip_free!(gws_nn.d_red2); hip_free!(gws_nn.d_occ_blocks)
    GC.gc()
    return rows
end

function main()
    t0 = time()
    all_rows = Dict{String,Any}[]
    append!(all_rows, verify_topo_full_nodiag("c5",  ["baseline_T2", "parity_role_T2", "gadget_role_T2", "per_ancilla_T2"]))
    append!(all_rows, verify_topo_full_nodiag("k23", ["baseline_T2", "parity_role_T2", "gadget_role_T2", "per_ancilla_T2"]))
    out_json = joinpath(RESULTS_V2_DIR, "m2_full_array_nodiag_verify.json")
    open(out_json, "w") do io
        write(io, to_json(Dict(
            "regime" => "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50",
            "total_wall_min" => round((time() - t0)/60.0; digits=2),
            "rows" => all_rows,
        )))
    end
    println("\nSaved:", out_json)
end

main()
