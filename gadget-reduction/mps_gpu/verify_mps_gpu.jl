# =============================================================================
# gadget-reduction/mps_gpu/verify_mps_gpu.jl
#
# Automated Verification & Scaling Benchmark Suite for MPSGadgetV2:
#   Test 1: Exact 2^N Statevector Parity (N=10 King's-grid non-UDG gadget,
#           multi-channel local detuning) — CPU ITensorMPS vs Exact & HIP GPU vs Exact
#   Test 2: Exact Analytic Multi-Channel MPS-GRAPE Gradient vs Central Finite Diff
#           (both CPU and RX 9070 XT HIP GPU)
#   Test 3: Mini End-to-End Multi-Channel L-BFGS-B Optimization + Fixed-Pulse
#           Fine-Grid/Doubled-Chi Verification + Exact Bitstring Sampling
#   Test 4: 50-Atom King's-Grid Scaling Benchmark (5x10 array, 9 gadget channels,
#           r_cut = 3.5a, T = 2.0 us) — CPU vs RX 9070 XT HIP GPU (or Colab CUDA)
# =============================================================================

using LinearAlgebra
using Printf
using Random
using Statistics
using ITensors
using ITensorMPS

include(joinpath(@__DIR__, "mps_core_v2.jl"))
using .MPSGadgetV2

# ---------- Exact 2^N Statevector Reference Propagator (same fused Strang) ----------

function exact_sv_strang_evolve(m::MPSGadgetV2.MPSModelV2, u_ch_rad::Matrix{Float64})
    n = m.n
    D = 1 << n
    # Diagonal interaction energy V_diag[mask+1] (in MPS site order 1..n, bit i-1 = site i)
    V_diag = zeros(Float64, D)
    E_cost = zeros(Float64, D)
    inv2pi = 1.0 / (2π)
    for mask in 0:(D - 1)
        v_sum = 0.0
        lin = 0.0
        for i in 1:n
            if (mask >> (i - 1)) & 1 == 1
                lin -= (m.w_tilde_ord[i] * m.delta_end_rad + m.tail_rad_ord[i]) * inv2pi
                for j in (i + 1):n
                    if (mask >> (j - 1)) & 1 == 1 && m.V_ord[i, j] != 0.0
                        v_sum += m.V_ord[i, j]
                    end
                end
            end
        end
        V_diag[mask + 1] = v_sum
        E_cost[mask + 1] = lin + v_sum * inv2pi
    end

    ph_half = cis.(-0.5 * m.dt .* V_diag)
    ph_full = cis.(-m.dt .* V_diag)

    psi = zeros(ComplexF64, D)
    psi[1] = 1.0 + 0.0im
    psi .*= ph_half

    total_steps = m.K * m.q
    step_idx = 0
    for s in 1:m.K, r in 1:m.q
        step_idx += 1
        Us = MPSGadgetV2.build_step_unitaries(m, u_ch_rad, s, r; deriv=false)
        # Apply single-qubit unitaries U_i on bit i-1
        for i in 1:n
            U = Us[i]
            bit = 1 << (i - 1)
            step = bit << 1
            for base in 0:step:(D - 1)
                for off in 0:(bit - 1)
                    i0 = base + off + 1
                    i1 = i0 + bit
                    a = psi[i0]; b = psi[i1]
                    psi[i0] = U[1, 1] * a + U[1, 2] * b
                    psi[i1] = U[2, 1] * a + U[2, 2] * b
                end
            end
        end
        psi .*= (step_idx == total_steps ? ph_half : ph_full)
    end
    energy = sum(abs2(psi[k]) * E_cost[k] for k in 1:D)
    occ = zeros(Float64, n)
    for mask in 0:(D - 1)
        p = abs2(psi[mask + 1])
        for i in 1:n
            if (mask >> (i - 1)) & 1 == 1
                occ[i] += p
            end
        end
    end
    return (; psi, energy, occ, E_cost)
end

function mps_to_sv(psi::MPS)::Vector{ComplexF64}
    n = length(psi)
    sites = siteinds(psi)
    T = psi[1]
    for k in 2:n
        T = T * psi[k]
    end
    arr = Array{ComplexF64}(T, sites...)
    # Julia column-major: index (s1, s2, ..., sn) has bit i-1 = si - 1, exact match!
    return vec(arr)
end

# ---------- Build Test Geometries ----------

function make_mini_gadget_10()
    # 10-atom King's-grid cross+chain gadget (2 logical centers + 8 ancillas, 4 role channels)
    coords = [
        (0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0),
        (1.0, 1.0), (2.0, 1.0), (3.0, 1.0),
        (1.0, 2.0), (2.0, 2.0), (3.0, 2.0)
    ]
    w_int = [6, 10, 10, 7, 10, 10, 10, 10, 10, 5]
    # Centers at atoms 1 and 10 (locked = 0); 4 distinct ancilla channels (1..4)
    atom_to_ch = [0, 1, 2, 3, 2, 4, 3, 1, 4, 0]
    ch_names = ["chain_even", "chain_odd", "turn", "cross_core"]
    return coords, w_int, atom_to_ch, ch_names
end

function make_kings_grid_50()
    # 50-atom (5x10) King's-grid non-UDG gadget strip with 9 role channels
    coords = Tuple{Float64,Float64}[]
    w_int = Int[]
    atom_to_ch = Int[]
    rng = MersenneTwister(2026)
    for row in 0:4, col in 0:9
        push!(coords, (Float64(col), Float64(row)))
        is_center = (row == 0 && col == 0) || (row == 4 && col == 9) ||
                    (row == 0 && col == 9) || (row == 4 && col == 0) ||
                    (row == 2 && col == 4) || (row == 2 && col == 5)
        if is_center
            push!(w_int, rand(rng, 4:7))
            push!(atom_to_ch, 0)
        else
            push!(w_int, 10)
            push!(atom_to_ch, mod1(row + 2 * col, 9))
        end
    end
    ch_names = [@sprintf("gadget_role_%d", g) for g in 1:9]
    return coords, w_int, atom_to_ch, ch_names
end

# ---------- Main Test Runner ----------

function run_all()
    mode = lowercase(get(ENV, "MPS_VERIFY_MODE", "verify"))
    bench_chi = parse(Int, get(ENV, "MPS_BENCH_MAXDIM", "64"))
    has_hip = MPSGadgetV2.hip_mps_available()
    env_bk = lowercase(get(ENV, "MPS_BACKEND", "auto"))

    println("=========================================================================")
    println("  MPSGadgetV2 Verification & GPU Benchmark Suite")
    println("  Julia threads = $(Threads.nthreads()), HIP DLL available = $has_hip, MPS_BACKEND = $env_bk")
    if has_hip
        println("  HIP GPU Device: $(MPSGadgetV2.hip_mps_device_name())")
    end
    println("=========================================================================")

    if mode == "verify" || mode == "test3"
        coords10, w10, ch10, names10 = make_mini_gadget_10()
    end

    if mode == "verify"
        # ----- TEST 1: Exact 2^10 Statevector Parity -----
        println("\n[TEST 1] Exact 2^10 Statevector Parity (10-atom King's-grid, 4 local channels)")
        m10 = MPSGadgetV2.build_mps_model_v2(
            coords10, w10, ch10; ch_names=names10,
            T_max=0.6, slice_dt=0.05, dt_target=0.025,
            r_cut_grid=Inf, maxdim=64, cutoff=0.0, use_rcm=true, warn_aliasing=false
        )
        rng = MersenneTwister(12345)
        u10 = 2π * (2.0 .* randn(rng, m10.n_channels, m10.K))

        sv = exact_sv_strang_evolve(m10, u10)
        res_cpu = MPSGadgetV2.mps_evolve_forward(m10, u10; backend=:cpu)
        sv_cpu = mps_to_sv(res_cpu.psi)
        ov_cpu = abs2(dot(sv.psi, sv_cpu))
        occ_cpu = expect(res_cpu.psi, "ProjDn")
        @printf("  CPU ITensorMPS vs Exact 2^10: overlap=%.12f  |dE|=%.3e MHz  max|dn|=%.3e  (%.2fs)\n",
                ov_cpu, abs(res_cpu.energy - sv.energy), maximum(abs.(occ_cpu .- sv.occ)), res_cpu.elapsed_s)
        @assert ov_cpu > 0.99999999 "CPU MPS overlap failed!"
        @assert abs(res_cpu.energy - sv.energy) < 1e-7 "CPU MPS energy failed!"

        if has_hip && env_bk != "cuda"
            res_hip = MPSGadgetV2.mps_evolve_forward(m10, u10; backend=:hip)
            sv_hip = mps_to_sv(res_hip.psi)
            ov_hip = abs2(dot(sv.psi, sv_hip))
            ov_hc = abs2(inner(res_cpu.psi, res_hip.psi))
            occ_hip = expect(res_hip.psi, "ProjDn")
            @printf("  HIP RX 9070 XT vs Exact 2^10: overlap=%.12f  |dE|=%.3e MHz  max|dn|=%.3e  (%.2fs)\n",
                    ov_hip, abs(res_hip.energy - sv.energy), maximum(abs.(occ_hip .- sv.occ)), res_hip.elapsed_s)
            @printf("  HIP RX 9070 XT vs CPU MPS   : overlap=%.12f\n", ov_hc)
            @assert ov_hip > 0.99999999 "HIP MPS overlap failed!"
            @assert abs(res_hip.energy - sv.energy) < 1e-7 "HIP MPS energy failed!"
        elseif env_bk == "cuda"
            res_cu = MPSGadgetV2.mps_evolve_forward(m10, u10; backend=:cuda)
            sv_cu = mps_to_sv(res_cu.psi)
            ov_cu = abs2(dot(sv.psi, sv_cu))
            @printf("  CUDA GPU vs Exact 2^10      : overlap=%.12f  |dE|=%.3e MHz  (%.2fs)\n",
                    ov_cu, abs(res_cu.energy - sv.energy), res_cu.elapsed_s)
            @assert ov_cu > 0.99999999 "CUDA MPS overlap failed!"
        end

        # ----- TEST 2: Exact Analytic Multi-Channel MPS-GRAPE Gradient Check -----
        println("\n[TEST 2] Multi-Channel Analytic MPS-GRAPE Gradient vs Central Finite Difference")
        eps_fd = 1e-4
        test_bks = env_bk == "cuda" ? [:cuda] : (has_hip ? [:cpu, :hip] : [:cpu])
        for bk in test_bks
            g_res = MPSGadgetV2.mps_grape_grad(m10, u10; backend=bk, checkpoint_block=6)
            # Check 6 representative (channel, slice) coordinates
            coords_check = [(1, 2), (2, 4), (3, 6), (4, 8), (1, 10), (4, 3)]
            max_rel = 0.0
            for (ch, sl) in coords_check
                u_p = copy(u10); u_p[ch, sl] += eps_fd
                u_m = copy(u10); u_m[ch, sl] -= eps_fd
                ep = MPSGadgetV2.mps_evolve_forward(m10, u_p; backend=bk).energy
                em = MPSGadgetV2.mps_evolve_forward(m10, u_m; backend=bk).energy
                g_fd = (ep - em) / (2 * eps_fd)
                g_an = g_res.grad_u[ch, sl]
                rel = abs(g_an - g_fd) / max(abs(g_fd), 1e-6)
                max_rel = max(max_rel, rel)
            end
            @printf("  Backend=%-4s: max_rel_grad_err = %.3e  (t=%.2fs)\n",
                    uppercase(String(bk)), max_rel, g_res.elapsed_s)
            @assert max_rel < 1e-4 "Gradient mismatch on backend=$(bk)!"
        end

    end

    if mode == "verify" || mode == "test3"
        # ----- TEST 3: Alias-Free End-to-End Multi-Channel L-BFGS-B Opt + Sampling + Verify -----
        println("\n[TEST 3] Alias-Free Multi-Channel L-BFGS-B Optimization + Sampling + Fine-Grid Verify")
        opt_bk = env_bk == "cuda" ? :cuda : :cpu
        # Use alias-free dt = 0.005 us with NN v_cap_MHz = 50 MHz (V_cap * dt = 1.57 rad < pi; V_diag = 16.87 MHz exact!)
        m_opt = MPSGadgetV2.build_mps_model_v2(
            coords10, w10, ch10; ch_names=names10,
            T_max=0.40, slice_dt=0.05, dt_target=0.005,
            r_cut_grid=3.5, v_cap_MHz=50.0, maxdim=32, cutoff=1e-10, use_rcm=true
        )
        base_r = MPSGadgetV2.mps_evolve_forward(m_opt, zeros(m_opt.n_channels, m_opt.K); backend=opt_bk)
        base_s = MPSGadgetV2.mps_sample_shots(m_opt, base_r.psi, 1024)
        opt_r = MPSGadgetV2.mps_optimize_lbfgsb(m_opt; max_iters=5, backend=opt_bk, checkpoint_block=10, progress=true)
        opt_s = MPSGadgetV2.mps_sample_shots(m_opt, opt_r.final_res.psi, 1024)
        ver_r = MPSGadgetV2.mps_verify_pulse(m_opt, opt_r.u_best_rad; dt_factor=2, chi_factor=2, backend=opt_bk)
        @printf("  Baseline:  E=%+.4f MHz  feas=%.1f%%  best_W=%d (rate=%.1f%%)\n",
                base_r.energy, 100 * base_s.feasible_rate, base_s.best_feasible_weight, 100 * base_s.best_weight_rate)
        @printf("  Optimized: E=%+.4f MHz  feas=%.1f%%  best_W=%d (rate=%.1f%%)\n",
                opt_r.energy, 100 * opt_s.feasible_rate, opt_s.best_feasible_weight, 100 * opt_s.best_weight_rate)
        @printf("  Fixed-Pulse Verify (2x dt, 2x chi): consistent=%s  overlap=%.6f  |dE|=%.3e  max|dn|=%.3e\n",
                string(ver_r.consistent), ver_r.overlap, ver_r.energy_diff, ver_r.max_occ_diff)
        @assert opt_r.energy < base_r.energy "Optimization did not reduce energy!"
        @assert ver_r.consistent "Alias-free fine-grid verification failed!"
    end

    if mode != "test3"
    # ----- TEST 4: 50-Atom King's-Grid Scaling Benchmark -----
    println("\n[TEST 4] 50-Atom King's-Grid Scaling Benchmark (5x10 array, 9 gadget channels, r_cut=3.5a)")
    coords50, w50, ch50, names50 = make_kings_grid_50()
    # Short 10-step (0.20 us) timing benchmark for rapid comparison + full T=2.0 us extrapolation
    m50 = MPSGadgetV2.build_mps_model_v2(
        coords50, w50, ch50; ch_names=names50,
        T_max=0.20, slice_dt=0.05, dt_target=0.025,
        r_cut_grid=3.5, maxdim=bench_chi, cutoff=1e-7, use_rcm=true, warn_aliasing=false
    )
    avg_span = mean([st.far - st.center for st in m50.full_stars])
    max_span = maximum([st.far - st.center for st in m50.full_stars])
    @printf("  50-atom RCM Phase-Star stats: %d stars (avg span=%.1f, max span=%d vs naive 49)\n",
            length(m50.full_stars), avg_span, max_span)
    u50 = zeros(Float64, m50.n_channels, m50.K)

    if env_bk == "cuda"
        r50_cu = MPSGadgetV2.mps_evolve_forward(m50, u50; backend=:cuda, progress=true)
        s50 = MPSGadgetV2.mps_sample_shots(m50, r50_cu.psi, 512)
        @printf("  CUDA 50-atom (8 steps, chi=%d): %.2fs -> est T=2.0us (80 steps): %.1fs | max_disc=%.2e | feas=%.1f%%\n",
                r50_cu.maxlinkdim, r50_cu.elapsed_s, r50_cu.elapsed_s * 10, r50_cu.max_discarded, 100 * s50.feasible_rate)
    else
        r50_cpu = MPSGadgetV2.mps_evolve_forward(m50, u50; backend=:cpu, progress=false)
        @printf("  CPU  50-atom (8 steps, chi=%d): %.2fs -> est T=2.0us (80 steps): %.1fs | max_disc=%.2e\n",
                r50_cpu.maxlinkdim, r50_cpu.elapsed_s, r50_cpu.elapsed_s * 10, r50_cpu.max_discarded)
        if has_hip
            r50_hip = MPSGadgetV2.mps_evolve_forward(m50, u50; backend=:hip, progress=false)
            ov50 = abs2(inner(r50_cpu.psi, r50_hip.psi))
            s50 = MPSGadgetV2.mps_sample_shots(m50, r50_hip.psi, 512)
            @printf("  HIP  50-atom (8 steps, chi=%d): %.2fs -> est T=2.0us (80 steps): %.1fs | max_disc=%.2e | CPU-HIP overlap=%.8f | feas=%.1f%%\n",
                    r50_hip.maxlinkdim, r50_hip.elapsed_s, r50_hip.elapsed_s * 10,
                    r50_hip.max_discarded, ov50, 100 * s50.feasible_rate)
        end
    end
    end

    println("\nALL VERIFICATION TESTS PASSED!")
end

run_all()
