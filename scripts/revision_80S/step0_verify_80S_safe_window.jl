#!/usr/bin/env julia
# =============================================================================
# scripts/revision_80S/step0_verify_80S_safe_window.jl
#
# Step 0: Pre-verify 87Rb 80S1/2 (ARC: C6/2pi = 4161.714 GHz*um^6, tau_300K = 203.71 us)
# safe blockade window in the FULL untruncated 2^8 = 256 Hilbert space for both
# K23_Cross8 and Canon_K4_8atom, plus check K23 & C5 full-embedded ground states.
# =============================================================================

using LinearAlgebra
using Printf

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GR_DIR = joinpath(REPO_ROOT, "gadget-reduction")
const OUT_DIR = joinpath(REPO_ROOT, "results", "revision_80S")
mkpath(OUT_DIR)

include(joinpath(GR_DIR, "hip_gpu", "planA_v2_mcwf_hip.jl"))

const C6_80S_MHz = 4161714.2
const C6_80S_RAD = 2π * C6_80S_MHz

function eval_small_256(coords::Vector{Tuple{Float64,Float64}}, w_tilde::Vector{Float64},
                        a_um::Float64, delta_end_MHz::Float64, T_max::Float64; dt::Float64=0.01)
    n = length(coords)
    dim = 1 << n
    nn_pairs = Tuple{Int,Int}[]
    diag_pairs = Tuple{Int,Int}[]
    Vmat = zeros(Float64, n, n)
    for i in 1:(n-1), j in (i+1):n
        dg = hypot(coords[i][1] - coords[j][1], coords[i][2] - coords[j][2])
        Vij = C6_80S_RAD / ((a_um * dg)^6)
        Vmat[i, j] = Vij; Vmat[j, i] = Vij
        if dg <= 1.1; push!(nn_pairs, (i, j))
        elseif dg <= 1.55; push!(diag_pairs, (i, j)); end
    end
    Vd = zeros(Float64, dim); Wd = zeros(Float64, dim)
    has_nn = falses(dim); has_diag = falses(dim); is_blk = trues(dim)
    for s in 0:(dim-1)
        idx = s + 1; w = 0.0; v = 0.0
        for i in 1:n
            if ((s >> (i-1)) & 1) == 1
                w += w_tilde[i]
                for j in (i+1):n
                    if ((s >> (j-1)) & 1) == 1; v += Vmat[i, j]; end
                end
            end
        end
        Vd[idx] = v; Wd[idx] = w
        for (i,j) in nn_pairs
            if (((s>>(i-1))&1)==1) && (((s>>(j-1))&1)==1); has_nn[idx]=true; is_blk[idx]=false; break; end
        end
        for (i,j) in diag_pairs
            if (((s>>(i-1))&1)==1) && (((s>>(j-1))&1)==1); has_diag[idx]=true; is_blk[idx]=false; break; end
        end
    end
    X_full = zeros(Float64, dim, dim)
    for s in 0:(dim-1), i in 1:n
        X_full[(s ⊻ (1<<(i-1))) + 1, s + 1] = 1.0
    end
    blk_idx = findall(is_blk)
    n_blk = length(blk_idx)
    X_blk = X_full[blk_idx, blk_idx]
    Vd_blk = Vd[blk_idx]; Wd_blk = Wd[blk_idx]

    psi_f = zeros(ComplexF64, dim); psi_f[1] = 1.0
    psi_b = zeros(ComplexF64, n_blk); psi_b[1] = 1.0
    Hf = Matrix{Float64}(undef, dim, dim); Hb = Matrix{Float64}(undef, n_blk, n_blk)
    tf = Vector{ComplexF64}(undef, dim); tb = Vector{ComplexF64}(undef, n_blk)
    n_steps = Int(round(T_max / dt))
    t_ramp = min(0.25, 0.25 * T_max)
    for step in 1:n_steps
        t = (step - 0.5) * dt
        om = (t < t_ramp ? 3.5 * t / t_ramp : (t > T_max - t_ramp ? 3.5 * (T_max - t) / t_ramp : 3.5)) * 2π
        db = (-4.0 + (delta_end_MHz + 4.0) * (t / T_max)) * 2π
        @. Hf = 0.5 * om * X_full
        @inbounds for k in 1:dim; Hf[k,k] = Vd[k] - db * Wd[k]; end
        ef = eigen(Symmetric(Hf)); mul!(tf, ef.vectors', psi_f)
        @inbounds for k in 1:dim; tf[k] *= cis(-dt * ef.values[k]); end
        mul!(psi_f, ef.vectors, tf)

        @. Hb = 0.5 * om * X_blk
        @inbounds for k in 1:n_blk; Hb[k,k] = Vd_blk[k] - db * Wd_blk[k]; end
        eb = eigen(Symmetric(Hb)); mul!(tb, eb.vectors', psi_b)
        @inbounds for k in 1:n_blk; tb[k] *= cis(-dt * eb.values[k]); end
        mul!(psi_b, eb.vectors, tb)
    end
    pf = abs2.(psi_f)
    ov = abs2(sum(conj(psi_b[j]) * psi_f[blk_idx[j]] for j in 1:n_blk))
    return (p_diag=sum(pf[has_diag]), p_nn=sum(pf[has_nn]), overlap=ov)
end

function check_ground_state_unique(data_dir::String, a_um::Float64, delta_end_MHz::Float64)
    # Recompute Vd with 80S C6
    prob = load_problem(data_dir; a_um=a_um)
    scale = C6_80S_MHz / 862690.0
    db = 2π * delta_end_MHz
    best_E = Inf; best_k = 1
    second_E = Inf
    @inbounds for k in 1:prob.D
        E = prob.Vd[k] * scale - db * prob.Wd[k]
        if E < best_E
            second_E = best_E; best_E = E; best_k = k
        elseif E < second_E
            second_E = E
        end
    end
    ok = (prob.Wd_int[best_k] == prob.opt_emb_w)
    gap_MHz = (second_E - best_E) / (2π)
    return ok, gap_MHz
end

function main()
    k23_dir = raw"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"
    c5_dir  = raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5"
    prob_k23 = load_problem(k23_dir; a_um=5.5)
    k23_sub = [13, 17, 18, 19, 21, 11, 16, 23] .+ 1
    coords_A = [prob_k23.coords[i] for i in k23_sub]
    wtilde_A = [prob_k23.w_tilde[i] for i in k23_sub]
    coords_B = [(0.0,0.0),(1.0,0.0),(0.0,1.0),(1.0,1.0),(-1.0,0.0),(2.0,0.0),(0.0,-1.0),(1.0,2.0)]
    wtilde_B = ones(Float64, 8)

    println("=== Step 0: 87Rb 80S1/2 Safe Blockade Window Verification (C6/2pi = 4161.714 GHz*um^6) ===")
    for a_um in [5.40, 5.50, 5.60]
        v_diag = C6_80S_MHz / (a_um * sqrt(2))^6
        v_2a   = C6_80S_MHz / (2.0 * a_um)^6
        for d_end in [12.0, 14.0]
            rA = eval_small_256(coords_A, wtilde_A, a_um, d_end, 2.0)
            rB = eval_small_256(coords_B, wtilde_B, a_um, d_end, 2.0)
            ok_k23, gap_k23 = check_ground_state_unique(k23_dir, a_um, d_end)
            ok_c5,  gap_c5  = check_ground_state_unique(c5_dir,  a_um, d_end)
            @printf("  a=%.2fum (V_diag=%5.2f, V_2a=%4.2f) | d_end=%4.1fMHz | Cross8: diag=%4.2f%% ov=%.4f | K4: diag=%4.2f%% ov=%.4f | GS_ok(K23/C5)=%s(%.2fMHz)/%s(%.2fMHz)\n",
                    a_um, v_diag, v_2a, d_end,
                    rA.p_diag*100, rA.overlap, rB.p_diag*100, rB.overlap,
                    ok_k23 ? "OK" : "FAIL", gap_k23, ok_c5 ? "OK" : "FAIL", gap_c5)
        end
    end
end

main()
