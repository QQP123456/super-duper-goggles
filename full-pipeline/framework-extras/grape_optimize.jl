# =============================================================================
#  grape_optimize.jl — weighted-MWIS target-free GRAPE for one kernel
#  ---------------------------------------------------------------------------
#  Reads a normalized geometry.tsv (kernel order, kernel weights, coordinates)
#  and writes pulse.csv + pulse_meta.txt + cost_diag.csv into --out-dir.
#
#  It does NOT call MPS/grape_full_export.jl (that function writes fixed paths
#  under D:/Desktop/DATA/MPSresult and would overwrite external data).  It
#  includes the external core read-only and reproduces the same interface:
#      H0 = Σ_{i<j} C6/r_ij^6 n_i n_j
#      HΩ_re = Σ σx/2, HΩ_im = Σ(-σy/2), HΔ = Σ n
#      J_T = Σ_s |ψ_s(T)|^2 E_s,  E_s = -Σ_i w_i s_i + λ Σ_edges s_u s_v
#
#  Control channels are GLOBAL: Ω_re(t), Ω_im(t), Δ(t).  The kernel weights
#  enter the optimization cost (weights_in_objective=true) but NOT the
#  propagation Hamiltonian (weights_in_evolution=false).
# =============================================================================

using GRAPE
using QuantumPropagators: propagate, hamiltonian, Cheby
using QuantumPropagators.Amplitudes: ShapedAmplitude
using QuantumPropagators.Shapes: flattop
using Interpolations, LinearAlgebra, Printf, CSV, DataFrames, Random
import Zygote

const HERE = @__DIR__
const MPS_CORE_DIR = get(ENV, "MPS_CORE_DIR", "D:/Desktop/code/张量优化/MPS")
if !@isdefined(SiteLayout)
    include(joinpath(MPS_CORE_DIR, "Getphase_MPS.jl"))
end
include(joinpath(HERE, "adapter_common.jl"))

const I2 = ComplexF64[1 0; 0 1]
const X_half = ComplexF64[0.0 0.5; 0.5 0.0]
const Y_half = ComplexF64[0.0 -0.5im; 0.5im 0.0]
const Z_half = ComplexF64[0.5 0.0; 0.0 -0.5]

"""Build Σσx/2, Σ(−σy/2), Σn directly (3 dense matrices, not 3N).

Bit convention: task_bitstring(k, N) has atom 1 as the leftmost (MSB) bit
of k-1, matching the MPS core and task_cost_diag.
"""
function summed_single_body(n::Int)
    d = 2^n
    Hx = zeros(ComplexF64, d, d)
    Hy = zeros(ComplexF64, d, d)
    Hn = zeros(ComplexF64, d, d)
    for k in 1:d
        s = task_bitstring(k, n)
        Hn[k, k] = count(==('1'), s)          # +Σ n_i
        for i in 1:n
            # atom i is the (n-i)-th bit of k-1, i.e. bit position n-i (0-based)
            flip = k - 1 ⊻ (1 << (n - i))
            k2 = flip + 1
            if s[i] == '0'
                Hx[k, k2] += 0.5
                Hy[k, k2] += 0.5im           # -Y_half[1,2] = +0.5im
            else
                Hx[k, k2] += 0.5
                Hy[k, k2] -= 0.5im
            end
        end
    end
    return Hx, Hy, Hn
end

function H_G(; ϵ_re, ϵ_im, ϵ_Δ, H0, HΩ_re, HΩ_im, HΔ, Ω_shape_func, Δ_shapefunc)
    if ϵ_re isa Number && ϵ_im isa Number && ϵ_Δ isa Number
        return hamiltonian(H0,
            (HΩ_re, ShapedAmplitude(t -> ϵ_re; shape = Ω_shape_func)),
            (HΩ_im, ShapedAmplitude(t -> ϵ_im; shape = Ω_shape_func)),
            (HΔ,     ShapedAmplitude(t -> ϵ_Δ;  shape = Δ_shapefunc)))
    else
        return hamiltonian(H0, (HΩ_re, ϵ_re), (HΩ_im, ϵ_im), (HΔ, ϵ_Δ))
    end
end

function J_T_energy(Ψ, trajectories)
    E = 0.0
    for (ψ, traj) in zip(Ψ, trajectories)
        E += real(sum(abs2.(ψ) .* traj.cost_diag))
    end
    return E / length(trajectories)
end

# Explicit co-state for J_T = (1/M) Σ <ψ|D|ψ>, same convention as the
# target-free fast example; avoids Zygote tracing the whole propagation.
function chi_energy(Ψ, trajectories; tau = nothing, τ = tau)
    M = length(trajectories)
    χ = Vector{eltype(Ψ)}(undef, length(Ψ))
    for (k, (ψ, traj)) in enumerate(zip(Ψ, trajectories))
        χ[k] = -(1.0 / M) .* (traj.cost_diag .* ψ)
    end
    return χ
end

function make_clamp_callback(; Ω_max, Ω_min, Δ_max, Δ_min)
    bounds = [(Ω_min, Ω_max), (-Ω_max, Ω_max), (Δ_min, Δ_max)]
    function clamp_callback(wrk, iter)
        N_T = length(wrk.tlist) - 1
        for (l, (lo, hi)) in enumerate(bounds)
            v = @view wrk.pulsevals[((l - 1) * N_T + 1):(l * N_T)]
            v .= clamp.(v, lo, hi)
        end
        return nothing
    end
    return clamp_callback
end

function main()
    args = ARGS
    geo_path = arg_value(args, "--geometry", nothing)
    out_dir = arg_value(args, "--out-dir", nothing)
    (geo_path === nothing || out_dir === nothing) &&
        error("usage: grape_optimize.jl --geometry G --out-dir D [--iters N] [--dt-opt dt] [--lambda L] [--seed S] [--max-n N]")
    iters = parse(Int, arg_value(args, "--iters", "5"))
    dt_opt = parse(Float64, arg_value(args, "--dt-opt", "0.05"))
    max_n = parse(Int, arg_value(args, "--max-n", "10"))
    seed = parse(Int, arg_value(args, "--seed", "1"))
    lam_arg = arg_value(args, "--lambda", nothing)

    g = read_geometry(geo_path)
    g.N <= max_n ||
        error("kernel N=$(g.N) exceeds dense-GRAPE limit $(max_n); use a smaller kernel or --max-n (11+ needs GBs of RAM)")
    dt_opt > 0 && dt_opt <= Float64(τ) || error("--dt-opt must be in (0, τ]")

    l, mean_orig, scale = build_layout(g)
    check_layout(l)
    mkpath(out_dir)
    Random.seed!(seed)

    N = g.N
    d = 2^N
    max_weight = maximum(g.weights)
    lambda = lam_arg === nothing ? Float64(max_weight + 1) : parse(Float64, lam_arg)
    lambda > max_weight ||
        error("lambda=$(lambda) must exceed max kernel weight $(max_weight)")

    cost_diag = cost_diag_weighted(N, g.weights, g.edges, lambda)
    emin = minimum(cost_diag)
    argmins = findall(x -> abs(x - emin) <= 1e-9, cost_diag)
    @printf("kernel: N=%d, edges=%d, rb=%.6f, r_target=%.6f, scale=%.6f\n",
            N, length(g.edges), g.rb, g.r_target, scale)
    @printf("weights: min=%d max=%d lambda=%.3f; task ground energy=%.6f (%d argmins)\n",
            minimum(g.weights), max_weight, lambda, emin, length(argmins))

    # --- dense operators (all-pair C6/r^6, same as MPS build_Hint) ----------
    dist = pair_distances(l)
    diag_h0 = zeros(Float64, d)
    for k in 1:d
        s = task_bitstring(k, N)
        e = 0.0
        for i in 1:N
            s[i] == '1' || continue
            for j in i+1:N
                s[j] == '1' || continue
                e += c6 / dist[(i, j)]^6
            end
        end
        diag_h0[k] = e
    end
    H0 = Diagonal{ComplexF64}(diag_h0)

    HΩ_re, HΩ_im, HΔ = summed_single_body(N)
    dH = real.(diag(HΔ))
    bitorder_max_diff = maximum(abs(dH[k] - count(==('1'), task_bitstring(k, N))) for k in 1:d)
    bitorder_max_diff <= 1e-10 ||
        error("bit-order check failed: HΔ diagonal vs task_bitstring differs by $(bitorder_max_diff)")

    # --- pulse ansatz -------------------------------------------------------
    Ω_shape = t -> flattop(t, T = Float64(τ), t_rise = 0.15)
    Δ_value = [-6, 6] .* 2π
    ϵ_Δ = maximum(abs.(Δ_value))
    Δ_shape = let
        itp = linear_interpolation(
            [0.0, 0.15, Float64(τ) - 0.15, Float64(τ)],
            [Δ_value[1] / ϵ_Δ, Δ_value[1] / ϵ_Δ,
             Δ_value[2] / ϵ_Δ, Δ_value[2] / ϵ_Δ],
            extrapolation_bc = Line())
        t -> itp(t)
    end

    d0 = 2^N
    Start_state = zeros(ComplexF64, d0)
    Start_state[1] = 1.0

    tlist_opt = collect(range(0.0, Float64(τ), step = dt_opt))
    tlist_fine = collect(range(0.0, Float64(τ), step = 0.01))
    H_guess = H_G(; ϵ_re = Ω0, ϵ_im = 0.0, ϵ_Δ = ϵ_Δ,
                  H0 = H0, HΩ_re = HΩ_re, HΩ_im = HΩ_im, HΔ = HΔ,
                  Ω_shape_func = Ω_shape, Δ_shapefunc = Δ_shape)

    traj = [GRAPE.Trajectory(initial_state = Start_state,
                             generator = H_guess,
                             cost_diag = cost_diag)]

    GRAPE.set_default_ad_framework(Zygote)
    print_cb = GRAPE.make_grape_print_iters()
    clamp_cb = make_clamp_callback(; Ω_max = 2π * 80, Ω_min = 0.0,
                                    Δ_min = Δ_value[1], Δ_max = Δ_value[2])
    callback = function (wrk, iter)
        clamp_cb(wrk, iter)
        print_cb(wrk, iter)
        return nothing
    end

    @printf("GRAPE: target-free weighted MWIS, %d iterations, dt_opt=%.4f ...\n", iters, dt_opt)
    t0 = time()
    res = GRAPE.optimize(traj, tlist_opt;
        prop_method = Cheby,
        J_T = J_T_energy,
        chi = chi_energy,
        iter_stop = iters,
        check_convergence = (r -> (r.J_T <= emin + 1e-6) && "task ground reached"),
        callback = callback,
        use_threads = false)
    secs = time() - t0
    @printf("GRAPE done in %.1f s; J_T=%.6f\n", secs, res.J_T)

    length(res.optimized_controls) == 3 ||
        error("GRAPE returned $(length(res.optimized_controls)) controls, expected 3")
    ϵ_re, ϵ_im, ϵ_Δopt = res.optimized_controls
    length(ϵ_re) == length(tlist_opt) ||
        error("control length $(length(ϵ_re)) != tlist_opt length $(length(tlist_opt))")
    Ωre = ϵ_re .* Ω_shape.(tlist_opt)
    Ωim = ϵ_im .* Ω_shape.(tlist_opt)
    Δopt = ϵ_Δopt .* Δ_shape.(tlist_opt)

    itp_re = linear_interpolation(tlist_opt, Ωre, extrapolation_bc = Line())
    itp_im = linear_interpolation(tlist_opt, Ωim, extrapolation_bc = Line())
    itp_d  = linear_interpolation(tlist_opt, Δopt, extrapolation_bc = Line())
    Ωre_f = itp_re.(tlist_fine)
    Ωim_f = itp_im.(tlist_fine)
    Δ_f   = itp_d.(tlist_fine)

    # --- dense consistency check on the exported fine pulse -----------------
    H_opt = H_G(; ϵ_re = Ωre_f, ϵ_im = Ωim_f, ϵ_Δ = Δ_f,
                H0 = H0, HΩ_re = HΩ_re, HΩ_im = HΩ_im, HΔ = HΔ,
                Ω_shape_func = (t -> 1.0), Δ_shapefunc = (t -> 1.0))
    Ψ = propagate(Start_state, H_opt, tlist_fine; method = Cheby, storage = true)
    ψT = Ψ[:, end]
    probs = abs2.(ψT)
    E1 = sum(probs .* cost_diag)
    best = argmax(probs)
    norm_err = abs(norm(ψT) - 1)

    CSV.write(joinpath(out_dir, "pulse.csv"),
              DataFrame(t = tlist_fine, omega_re = Ωre_f, omega_im = Ωim_f, delta = Δ_f))
    CSV.write(joinpath(out_dir, "cost_diag.csv"),
              DataFrame(index = collect(1:d),
                        bitstring = [task_bitstring(k, N) for k in 1:d],
                        cost = cost_diag))

    write_kv(joinpath(out_dir, "pulse_meta.txt"), [
        "solver" => "grape",
        "geometry_sha256" => sha256_hex(geo_path),
        "geometry_file" => basename(geo_path),
        "N" => N,
        "edges" => length(g.edges),
        "rb" => g.rb,
        "r_target" => g.r_target,
        "scale" => scale,
        "mean_edge_before" => mean_orig,
        "mean_edge_after" => mean_edge(l),
        "lambda" => lambda,
        "weights_in_objective" => "true",
        "weights_in_evolution" => "false",
        "control_channels" => "global_omega_re,global_omega_im,global_delta",
        "delta_convention" => "+n",
        "t_end" => Float64(τ),
        "dt_opt" => dt_opt,
        "dt_pulse" => 0.01,
        "iters" => iters,
        "optimizer_jt" => res.J_T,
        "optimizer_seconds" => secs,
        "cost_min" => emin,
        "cost_argmin_count" => length(argmins),
        "cost_argmin_examples" => join([task_bitstring(k, N) for k in argmins[1:min(5, length(argmins))]], ","),
        "dense_expected_task_cost" => E1,
        "dense_best_bitstring" => task_bitstring(best, N),
        "dense_best_probability" => probs[best],
        "dense_norm_error" => norm_err,
        "bitorder_max_diff_delta" => bitorder_max_diff,
        "pulse_rows" => length(tlist_fine),
        "optimality_proven" => "false",
    ])

    @printf("exported pulse: %s (%d rows)\n", joinpath(out_dir, "pulse.csv"), length(tlist_fine))
    @printf("dense check: E=%.6f (min %.6f), best=%s p=%.6f, norm_err=%.2e\n",
            E1, emin, task_bitstring(best, N), probs[best], norm_err)
end

main()
