#!/usr/bin/env julia
# =============================================================================
# scripts/reviewer_checks/task1_k4_full_hilbert_leakage.jl
#
# Task 1 (Reviewer Checks - Highest Priority):
# Full 2^N (untruncated, no blockade projection) Hilbert-space verification of
# diagonal blockade leakage (d = sqrt(2)*a, V_diag/2pi ~ 5.45 MHz) in:
#   (A) Actual 8-atom Cross gadget extracted from K23 (atoms 13,17,18,19,21 +
#       adjacent copy-line atoms 11,16,23; 2^8 = 256 dim), using exact K23
#       normalized weights w_tilde and both linear ramp & loaded 9-ch optimal pulse.
#   (B) Canonical 8-atom 2x2 K4 crossing core (4 core atoms at (0,0),(1,0),(0,1),(1,1)
#       forming a true K4 with 2 diagonal sqrt(2)a edges + 4 adjacent copy-line atoms
#       at (-1,0),(2,0),(0,-1),(1,2); 2^8 = 256 dim).
#   (C) Parameter boundary scan over Delta_base_end in {6,8,10,12,16} MHz and
#       lattice spacing a in {4.5, 4.8, 5.0, 5.2} um to locate P_diag_leak < 1%.
#
# Strictly read-only on existing data; writes only to results/reviewer_checks/.
# =============================================================================

using LinearAlgebra
using Printf

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GR_DIR = joinpath(REPO_ROOT, "gadget-reduction")
const OUT_DIR = joinpath(REPO_ROOT, "results", "reviewer_checks")
mkpath(OUT_DIR)

# Include CPU problem loader helpers cleanly without triggering main
include(joinpath(GR_DIR, "hip_gpu", "planA_v2_mcwf_hip.jl"))

const C6_RAD = 2π * 862690.0  # rad/us * um^6

# ---------- Step 1: Audit actual Delta_core(T_max)/2pi in K23 and C5 ----------

function audit_core_detuning(name::String, data_dir::String, pulse_csv::String)
    prob = load_problem(data_dir; a_um=5.2)
    roles_txt = read(joinpath(data_dir, "atom_roles.json"), String)
    # Parse gadget_role_channels
    m = match(r"\"gadget_role_channels\"\s*:\s*\[([^\]]*)\]", roles_txt)
    roles = [qm.captures[1] for qm in eachmatch(r"\"([^\"]+)\"", m.captures[1])]

    delta_base_end_MHz = 16.0
    cross_atoms = [i for i in 1:prob.n if occursin("cross", roles[i])]
    # Also find all pairs with distance in (1.1, 1.5] (diagonal sqrt(2) pairs)
    diag_pairs = Tuple{Int,Int,Float64}[]
    for i in 1:(prob.n-1), j in (i+1):prob.n
        d = hypot(prob.coords[i][1] - prob.coords[j][1], prob.coords[i][2] - prob.coords[j][2])
        if 1.1 < d <= 1.55
            push!(diag_pairs, (i - 1, j - 1, d))
        end
    end

    # Read final slice detuning from pulse CSV if provided
    csv_final_MHz = Dict{Int,Float64}()
    if isfile(pulse_csv)
        lns = [strip(l) for l in readlines(pulse_csv) if !isempty(strip(l))]
        last_parts = split(lns[end], ',')
        for a in 1:prob.n
            csv_final_MHz[a - 1] = parse(Float64, last_parts[2 + a])
        end
    end

    @printf("\n[Audit %s] n=%d, max(emb_w)=%d, min(emb_w)=%d, n_diag_pairs=%d\n",
            name, prob.n, maximum(prob.emb_weights), minimum(prob.emb_weights), length(diag_pairs))
    max_core_MHz = 0.0
    rows = Dict{String,Any}[]
    for i in cross_atoms
        wt = prob.w_tilde[i]
        d_lin = wt * delta_base_end_MHz
        d_pulse = get(csv_final_MHz, i - 1, d_lin)
        max_core_MHz = max(max_core_MHz, d_lin, d_pulse)
        @printf("  atom %2d (role=%-12s, loc=(%.0f,%.0f), emb_w=%2d, w_tilde=%.3f): linear_end=%.3f MHz | pulse_end=%.3f MHz\n",
                i - 1, roles[i], prob.coords[i][1], prob.coords[i][2],
                prob.emb_weights[i], wt, d_lin, d_pulse)
        push!(rows, Dict(
            "atom_0based" => i - 1, "role" => roles[i],
            "emb_w" => prob.emb_weights[i], "w_tilde" => wt,
            "linear_end_MHz" => d_lin, "pulse_end_MHz" => d_pulse,
        ))
    end
    # Also check all atoms involved in diagonal pairs
    diag_atoms = sort(unique(vcat([p[1] for p in diag_pairs], [p[2] for p in diag_pairs])))
    max_diag_atom_MHz = maximum(prob.w_tilde[a + 1] * delta_base_end_MHz for a in diag_atoms)
    min_diag_atom_MHz = minimum(prob.w_tilde[a + 1] * delta_base_end_MHz for a in diag_atoms)
    @printf("  All diagonal-pair atoms (%d atoms): w_tilde*16 MHz in [%.3f, %.3f] MHz (V_diag/2pi = %.3f MHz)\n",
            length(diag_atoms), min_diag_atom_MHz, max_diag_atom_MHz, 862690.0 / (5.2 * sqrt(2))^6)
    return Dict(
        "name" => name, "n" => prob.n, "n_diag_pairs" => length(diag_pairs),
        "max_emb_w" => maximum(prob.emb_weights),
        "max_core_MHz" => max_core_MHz,
        "diag_atom_MHz_range" => [min_diag_atom_MHz, max_diag_atom_MHz],
        "cross_atoms" => rows,
    )
end

# ---------- Full 2^N Exact Evolution Engine (N=8 -> dim=256) ----------

struct SmallSystem
    n::Int
    dim::Int
    coords::Vector{Tuple{Float64,Float64}}
    w_tilde::Vector{Float64}
    Vd::Vector{Float64}
    Wd::Vector{Float64}
    nn_pairs::Vector{Tuple{Int,Int}}     # 0 < d <= 1.1
    diag_pairs::Vector{Tuple{Int,Int}}   # 1.1 < d <= 1.55
    is_blockade_mask::BitVector          # true iff no nn and no diag pair both 1
    has_nn_leak::BitVector
    has_diag_leak::BitVector
    X_full::Matrix{Float64}              # 256 x 256 sum_i sigma_i^x
    X_block::Matrix{Float64}             # projected onto blockade subspace
    P_block_idx::Vector{Int}             # indices of blockade basis states (1-based)
end

function build_small_system(coords::Vector{Tuple{Float64,Float64}},
                            w_tilde::Vector{Float64};
                            a_um::Float64=5.2)
    n = length(coords)
    dim = 1 << n
    nn_pairs = Tuple{Int,Int}[]
    diag_pairs = Tuple{Int,Int}[]
    Vmat = zeros(Float64, n, n)
    for i in 1:(n-1), j in (i+1):n
        d_grid = hypot(coords[i][1] - coords[j][1], coords[i][2] - coords[j][2])
        d_um = a_um * d_grid
        Vij = C6_RAD / (d_um^6)
        Vmat[i, j] = Vij
        Vmat[j, i] = Vij
        if d_grid <= 1.1
            push!(nn_pairs, (i, j))
        elseif d_grid <= 1.55
            push!(diag_pairs, (i, j))
        end
    end

    Vd = zeros(Float64, dim)
    Wd = zeros(Float64, dim)
    has_nn = falses(dim)
    has_diag = falses(dim)
    is_block = trues(dim)

    for s in 0:(dim-1)
        idx = s + 1
        w = 0.0
        v = 0.0
        for i in 1:n
            if ((s >> (i - 1)) & 1) == 1
                w += w_tilde[i]
                for j in (i+1):n
                    if ((s >> (j - 1)) & 1) == 1
                        v += Vmat[i, j]
                    end
                end
            end
        end
        Vd[idx] = v
        Wd[idx] = w
        for (i, j) in nn_pairs
            if (((s >> (i - 1)) & 1) == 1) && (((s >> (j - 1)) & 1) == 1)
                has_nn[idx] = true
                is_block[idx] = false
                break
            end
        end
        for (i, j) in diag_pairs
            if (((s >> (i - 1)) & 1) == 1) && (((s >> (j - 1)) & 1) == 1)
                has_diag[idx] = true
                is_block[idx] = false
                break
            end
        end
    end

    X_full = zeros(Float64, dim, dim)
    for s in 0:(dim-1)
        for i in 1:n
            s2 = s ⊻ (1 << (i - 1))
            X_full[s2 + 1, s + 1] = 1.0
        end
    end
    P_block_idx = findall(is_block)
    X_block = X_full[P_block_idx, P_block_idx]

    return SmallSystem(n, dim, coords, w_tilde, Vd, Wd, nn_pairs, diag_pairs,
                       is_block, has_nn, has_diag, X_full, X_block, P_block_idx)
end

# Exact trapezoidal omega & linear delta_base (matches build_schedule in main code)
function ramp_schedule_vals(t::Float64, T_max::Float64;
                            omega_max_MHz::Float64=3.5,
                            delta_start_MHz::Float64=-4.0,
                            delta_end_MHz::Float64=16.0,
                            t_ramp::Float64=0.25)
    t_eff_ramp = min(t_ramp, 0.25 * T_max)
    if t < t_eff_ramp
        om = omega_max_MHz * (t / t_eff_ramp)
    elseif t > T_max - t_eff_ramp
        om = omega_max_MHz * ((T_max - t) / t_eff_ramp)
    else
        om = omega_max_MHz
    end
    db = delta_start_MHz + (delta_end_MHz - delta_start_MHz) * (t / T_max)
    return 2π * om, 2π * db
end

function evolve_full_vs_blockade(sys::SmallSystem, T_max::Float64;
                                 dt::Float64=0.01,
                                 delta_end_MHz::Float64=16.0,
                                 extra_detuning_rad::Union{Nothing,Matrix{Float64}}=nothing,
                                 slice_dt::Float64=0.05)
    n_steps = Int(round(T_max / dt))

    psi_full = zeros(ComplexF64, sys.dim)
    psi_full[1] = 1.0 + 0.0im
    psi_blk = zeros(ComplexF64, length(sys.P_block_idx))
    psi_blk[1] = 1.0 + 0.0im

    n_blk = length(sys.P_block_idx)
    Vd_blk = sys.Vd[sys.P_block_idx]
    Wd_blk = sys.Wd[sys.P_block_idx]

    H_full = Matrix{Float64}(undef, sys.dim, sys.dim)
    H_blk  = Matrix{Float64}(undef, n_blk, n_blk)
    tmp_f  = Vector{ComplexF64}(undef, sys.dim)
    tmp_b  = Vector{ComplexF64}(undef, n_blk)

    for step in 1:n_steps
        t_mid = (step - 0.5) * dt
        om, db = ramp_schedule_vals(t_mid, T_max; delta_end_MHz=delta_end_MHz)
        half_om = 0.5 * om

        extra_E_full = zeros(Float64, sys.dim)
        if extra_detuning_rad !== nothing
            K = size(extra_detuning_rad, 2)
            sl = clamp(Int(floor(t_mid / slice_dt)) + 1, 1, K)
            @inbounds for s in 0:(sys.dim-1)
                e = 0.0
                for a in 1:sys.n
                    if ((s >> (a - 1)) & 1) == 1
                        e += extra_detuning_rad[a, sl]
                    end
                end
                extra_E_full[s + 1] = e
            end
        end
        extra_E_blk = extra_E_full[sys.P_block_idx]

        # Exact piecewise-constant propagator exp(-i H(t_mid) dt) with zero Trotter/aliasing error
        @. H_full = half_om * sys.X_full
        @inbounds for k in 1:sys.dim
            H_full[k, k] = sys.Vd[k] - db * sys.Wd[k] - extra_E_full[k]
        end
        ef = eigen(Symmetric(H_full))
        mul!(tmp_f, ef.vectors', psi_full)
        @inbounds for k in 1:sys.dim
            tmp_f[k] *= cis(-dt * ef.values[k])
        end
        mul!(psi_full, ef.vectors, tmp_f)

        @. H_blk = half_om * sys.X_block
        @inbounds for k in 1:n_blk
            H_blk[k, k] = Vd_blk[k] - db * Wd_blk[k] - extra_E_blk[k]
        end
        eb = eigen(Symmetric(H_blk))
        mul!(tmp_b, eb.vectors', psi_blk)
        @inbounds for k in 1:n_blk
            tmp_b[k] *= cis(-dt * eb.values[k])
        end
        mul!(psi_blk, eb.vectors, tmp_b)
    end

    probs_full = abs2.(psi_full)
    p_nn_leak = sum(probs_full[sys.has_nn_leak])
    p_diag_leak = sum(probs_full[sys.has_diag_leak])
    p_diag_only = sum(probs_full[sys.has_diag_leak .& .!sys.has_nn_leak])
    p_in_blockade = sum(probs_full[sys.is_blockade_mask])

    # State overlap |<psi_blk | P_blk psi_full>|^2 (both unnormalized & conditional)
    ov = zero(ComplexF64)
    @inbounds for (j, idx) in enumerate(sys.P_block_idx)
        ov += conj(psi_blk[j]) * psi_full[idx]
    end
    fidelity_overlap = abs2(ov)

    # Also check ground-state probability in blockade subspace (max Wd among blockade states)
    max_w_blk = maximum(Wd_blk)
    opt_blk_local = findall(w -> abs(w - max_w_blk) < 1e-9, Wd_blk)
    p_opt_full = sum(probs_full[sys.P_block_idx[opt_blk_local]])
    p_opt_blk = sum(abs2.(psi_blk[opt_blk_local]))

    return Dict{String,Any}(
        "T_max_us" => T_max,
        "delta_end_MHz" => delta_end_MHz,
        "p_diag_leak" => p_diag_leak,
        "p_diag_only_leak" => p_diag_only,
        "p_nn_leak" => p_nn_leak,
        "p_in_blockade" => p_in_blockade,
        "state_overlap_abs2" => fidelity_overlap,
        "p_opt_full" => p_opt_full,
        "p_opt_blockade" => p_opt_blk,
        "n_blockade_states" => n_blk,
    )
end

function extract_pulse_delta_extra(csv_path::String, prob::ProblemData, atom_indices_1based::Vector{Int})
    lns = [strip(l) for l in readlines(csv_path) if !isempty(strip(l))]
    K = length(lns) - 1
    t_mids = Vector{Float64}(undef, K)
    tot_MHz = Matrix{Float64}(undef, length(atom_indices_1based), K)
    for s in 1:K
        parts = split(lns[s + 1], ',')
        t_mids[s] = parse(Float64, parts[2])
        for (loc_i, a1) in enumerate(atom_indices_1based)
            tot_MHz[loc_i, s] = parse(Float64, parts[2 + a1])
        end
    end
    slice_dt = K >= 2 ? (t_mids[2] - t_mids[1]) : 0.05
    T_max = round(K * slice_dt; digits=4)
    extra_rad = Matrix{Float64}(undef, length(atom_indices_1based), K)
    for s in 1:K
        _, db_rad = ramp_schedule_vals(t_mids[s], T_max; delta_end_MHz=16.0)
        db_MHz = db_rad / (2π)
        for (loc_i, a1) in enumerate(atom_indices_1based)
            extra_rad[loc_i, s] = 2π * (tot_MHz[loc_i, s] - prob.w_tilde[a1] * db_MHz)
        end
    end
    return extra_rad, slice_dt
end

function main()
    k23_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    c5_dir  = raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5"
    k23_p2  = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape\gadget_role_T2\best_atom_detuning_MHz.csv"
    k23_p4  = raw"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape\gadget_role_T4\best_atom_detuning_MHz.csv"
    c5_p2   = raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5\gadget_role_T2\best_atom_detuning_MHz.csv"

    println("=== STEP 1: Audit actual Delta_core(T_max)/2pi in K23 & C5 ===")
    aud_k23 = audit_core_detuning("K23", k23_dir, k23_p2)
    aud_c5  = audit_core_detuning("C5",  c5_dir,  c5_p2)

    # --- STEP 2A: Real 8-atom Cross gadget extracted from K23 ---
    # Cross #2 atoms (0-based): 13(8,14), 17(7,15), 18(8,15), 19(9,15)[CENTER], 21(8,16)
    # + adjacent copy-line atoms: 11(8,13), 16(6,15), 23(8,17)
    prob_k23 = load_problem(k23_dir; a_um=5.2)
    k23_sub_0based = [13, 17, 18, 19, 21, 11, 16, 23]
    k23_sub_1based = k23_sub_0based .+ 1
    coords_A = [prob_k23.coords[i] for i in k23_sub_1based]
    wtilde_A = [prob_k23.w_tilde[i] for i in k23_sub_1based]

    # --- STEP 2B: Canonical 8-atom 2x2 K4 core + 4 adjacent copy-line atoms ---
    # 4 core atoms at (0,0),(1,0),(0,1),(1,1) (true K4: 4 nn edges + 2 sqrt(2) diag edges)
    # 4 copy-line neighbors at (-1,0),(2,0),(0,-1),(1,2)
    # Using K23 normalized weights: all ancilla core/chain atoms have w_tilde = 1.0 (base_w=2 -> emb_w=20/20=1.0)
    coords_B = [(0.0,0.0), (1.0,0.0), (0.0,1.0), (1.0,1.0),
                (-1.0,0.0), (2.0,0.0), (0.0,-1.0), (1.0,2.0)]
    wtilde_B = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    sys_A = build_small_system(coords_A, wtilde_A; a_um=5.2)
    sys_B = build_small_system(coords_B, wtilde_B; a_um=5.2)

    println("\n=== STEP 2: Full 2^8=256 Exact Evolution at a=5.20 um, Delta_end=16 MHz ===")
    extra_T2, sdt2 = extract_pulse_delta_extra(k23_p2, prob_k23, k23_sub_1based)
    extra_T4, sdt4 = extract_pulse_delta_extra(k23_p4, prob_k23, k23_sub_1based)

    main_tests = Dict{String,Any}[]
    for (label, sys, T, ext, sdt) in [
        ("K23_Cross8_linear_T2",    sys_A, 2.0, nothing,  0.05),
        ("K23_Cross8_linear_T4",    sys_A, 4.0, nothing,  0.05),
        ("K23_Cross8_9chPulse_T2",  sys_A, 2.0, extra_T2, sdt2),
        ("K23_Cross8_9chPulse_T4",  sys_A, 4.0, extra_T4, sdt4),
        ("Canon_K4_8atom_linear_T2", sys_B, 2.0, nothing, 0.05),
        ("Canon_K4_8atom_linear_T4", sys_B, 4.0, nothing, 0.05),
    ]
        r = evolve_full_vs_blockade(sys, T; dt=0.01, delta_end_MHz=16.0, extra_detuning_rad=ext, slice_dt=sdt)
        r["case"] = label
        r["a_um"] = 5.2
        r["V_diag_MHz"] = 862690.0 / (5.2 * sqrt(2))^6
        push!(main_tests, r)
        @printf("  %-26s | P_diag_leak=%6.2f%% (diag_only=%6.2f%%) | P_nn_leak=%5.3f%% | overlap=%.4f | P_opt(full/blk)=%.4f/%.4f\n",
                label, r["p_diag_leak"]*100, r["p_diag_only_leak"]*100, r["p_nn_leak"]*100,
                r["state_overlap_abs2"], r["p_opt_full"], r["p_opt_blockade"])
    end

    # --- STEP 3: Parameter boundary scan (Delta_end & lattice spacing a) ---
    println("\n=== STEP 3: Parameter Boundary Scan (Delta_base_end & lattice spacing a) ===")
    scan_delta = Dict{String,Any}[]
    for (sys_tag, coords, wt) in [("K23_Cross8", coords_A, wtilde_A), ("Canon_K4_8atom", coords_B, wtilde_B)]
        sys52 = build_small_system(coords, wt; a_um=5.2)
        for d_end in [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]
            r = evolve_full_vs_blockade(sys52, 2.0; dt=0.01, delta_end_MHz=d_end)
            r["system"] = sys_tag; r["a_um"] = 5.2; r["V_diag_MHz"] = 862690.0 / (5.2 * sqrt(2))^6
            push!(scan_delta, r)
            @printf("  [Delta scan] %-14s a=5.20um Delta_end=%4.1fMHz (T=2) | P_diag=%6.2f%% | P_nn=%5.3f%% | overlap=%.4f\n",
                    sys_tag, d_end, r["p_diag_leak"]*100, r["p_nn_leak"]*100, r["state_overlap_abs2"])
        end
    end

    scan_a = Dict{String,Any}[]
    for (sys_tag, coords, wt) in [("K23_Cross8", coords_A, wtilde_A), ("Canon_K4_8atom", coords_B, wtilde_B)]
        for a_um in [4.2, 4.5, 4.8, 5.0, 5.2]
            sys_cur = build_small_system(coords, wt; a_um=a_um)
            vdiag = 862690.0 / (a_um * sqrt(2))^6
            r = evolve_full_vs_blockade(sys_cur, 2.0; dt=0.01, delta_end_MHz=16.0)
            r["system"] = sys_tag; r["a_um"] = a_um; r["V_diag_MHz"] = vdiag
            push!(scan_a, r)
            @printf("  [a scan]     %-14s a=%.2fum (V_diag=%5.2fMHz) Delta_end=16MHz (T=2) | P_diag=%6.2f%% | P_nn=%5.3f%% | overlap=%.4f\n",
                    sys_tag, a_um, vdiag, r["p_diag_leak"]*100, r["p_nn_leak"]*100, r["state_overlap_abs2"])
        end
    end

    out_payload = Dict(
        "audit_k23" => aud_k23,
        "audit_c5" => aud_c5,
        "main_tests" => main_tests,
        "scan_delta_end_T2" => scan_delta,
        "scan_a_um_T2" => scan_a,
    )
    out_json = joinpath(OUT_DIR, "task1_k4_full_hilbert_leakage.json")
    open(out_json, "w") do io
        write(io, to_json(out_payload))
    end
    println("\nSaved Task 1 JSON: $out_json")
end

main()
