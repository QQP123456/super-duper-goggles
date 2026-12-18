# =============================================================================
# gadget-reduction/mps_gpu/mps_core_v2.jl
#
# Modernized, v2_exact-native Multi-Channel Gadget-Role MPS Engine
# (migrated & upgraded from ARIS-lab/mwis-reduction/MPS-UDG-Framework).
#
# Key upgrades over legacy MPS-UDG-Framework:
#   1. Native v2_exact physics: 87Rb 80S_{1/2} (C6/2pi = 4161.714 GHz*um^6),
#      a = 5.60 um (strict diagonal blockade V_diag = 16.87 > Delta_end = 16 MHz),
#      time-independent Ising spin-centering static tail offset (c_tail = 1/2),
#      full-range weights w_i in [0, 1] directly in evolution Hamiltonian.
#   2. Multi-channel local detuning (weights_in_evolution = true):
#        Delta_i(t) = w_i * Delta_base(t) + Delta_i^{tail} + u_{g(i)}(t)
#      Supports baseline, global_delta, grouped, parity_role, gadget_role,
#      per_ancilla, all_atoms (with logical centers locked when g(i) == 0).
#      Single-site unitaries U_i have bond dimension 1 -> ZERO extra entanglement!
#   3. Localized finite-range Phase-Star MPOs (r_cut) + RCM bandwidth ordering
#      + Fused Strang splitting P(dt/2) -> [U_i(dt) -> P(dt)] -> U_i(dt) -> P(dt/2),
#      cutting Phase-Star applications by >2x and shrinking MPO span from N to
#      local King's-grid bandwidth!
#   4. Exact multi-channel analytic MPS-GRAPE adjoint gradient (O(N*chi^3) per
#      step via left/right environment sweep) + L-BFGS-B + sin^2 boundary window.
#   5. Three execution backends under one unified API:
#        :cpu  — Multi-threaded Julia ITensorMPS (reference)
#        :hip  — Native Windows AMD RX 9070 XT GPU (libmps_hip.dll, rocBLAS+rocSOLVER)
#        :cuda — NVIDIA GPU / Google Colab T4/L4/A100 (CUDA.jl + NDTensors.cu)
#   6. Exact bitstring shot sampling (mps_sample_shots) + independent fine-grid /
#      doubled-chi pulse convergence verifier (mps_verify_pulse).
# =============================================================================

module MPSGadgetV2

using LinearAlgebra
using Printf
using Random
using Statistics
using ITensors
using ITensorMPS
using LBFGSB

include(joinpath(@__DIR__, "mps_hip_runtime.jl"))

# Optional CUDA.jl detection (loaded dynamically when backend == :cuda)
const _CUDA_READY = Ref{Bool}(false)
const _CUDA_MOD = Ref{Any}(nothing)

function _ensure_cuda!()
    if _CUDA_READY[]
        return _CUDA_MOD[]
    end
    try
        @eval import CUDA
        _CUDA_MOD[] = Base.invokelatest(() -> CUDA)
        _CUDA_READY[] = true
        return _CUDA_MOD[]
    catch e
        error("CUDA backend requested, but CUDA.jl could not be loaded: $e")
    end
end

# ---------- Physical Constants (exact match to common_v2_exact.jl) ----------

const C6_80S_MHz = 4161714.2
const A_EXACT_UM = 5.60
const DELTA_START_MHz = -10.0
const DELTA_END_MHz = 16.0
const OMEGA_MAX_MHz = 3.5
const T_RAMP_US = 0.25
const C_TAIL_EXACT = 0.50

# ---------- Pulse Envelopes ----------

@inline function pulse_omega(t::Float64, T_max::Float64, t_ramp::Float64, omega_max::Float64)::Float64
    if t < t_ramp
        return omega_max * (t / t_ramp)
    elseif t > T_max - t_ramp
        return omega_max * ((T_max - t) / t_ramp)
    else
        return omega_max
    end
end

@inline function pulse_delta(t::Float64, T_max::Float64, t_ramp::Float64, delta_start::Float64, delta_end::Float64)::Float64
    if t <= t_ramp
        return delta_start
    elseif t >= T_max - t_ramp
        return delta_end
    else
        frac = (t - t_ramp) / (T_max - 2.0 * t_ramp)
        return delta_start + frac * (delta_end - delta_start)
    end
end

# ---------- RCM Bandwidth-Minimizing Site Ordering ----------

"""
Reverse Cuthill-McKee (RCM) ordering on the interaction graph (edges with r_ij <= r_cut_grid).
Minimizes the 1D MPS bandwidth of King's-grid / UDG geometries so localized Phase-Star
MPOs only span a narrow local window instead of the full array.
Returns `order::Vector{Int}` where `order[pos]` is the original 1-based atom index at MPS site `pos`.
"""
function rcm_site_order(coords::Vector{Tuple{Float64,Float64}}; r_cut_grid::Float64=1.55)::Vector{Int}
    n = length(coords)
    n <= 2 && return collect(1:n)
    adj = [Int[] for _ in 1:n]
    for i in 1:(n - 1), j in (i + 1):n
        r = hypot(coords[i][1] - coords[j][1], coords[i][2] - coords[j][2])
        if r <= r_cut_grid
            push!(adj[i], j)
            push!(adj[j], i)
        end
    end
    # Fallback to nearest-neighbor graph if r_cut_grid left isolated vertices
    for i in 1:n
        sort!(adj[i]; by=j -> (length(adj[j]), coords[j][1], coords[j][2]))
    end
    visited = falses(n)
    order = Int[]
    sizehint!(order, n)
    while length(order) < n
        rem = findall(!, visited)
        # Start each component from minimum-degree peripheral vertex
        start = rem[argmin([(length(adj[v]), coords[v][1], coords[v][2]) for v in rem])]
        comp = Int[]
        queue = Int[start]
        visited[start] = true
        head = 1
        while head <= length(queue)
            u = queue[head]; head += 1
            push!(comp, u)
            for v in adj[u]
                if !visited[v]
                    visited[v] = true
                    push!(queue, v)
                end
            end
        end
        append!(order, reverse(comp))
    end
    return order
end

# ---------- Localized Phase-Star Representation ----------

struct LocalPhaseStar
    center::Int                 # 1-based MPS site
    far::Int                    # 1-based MPS site (far > center)
    phases::Vector{ComplexF64}  # length (far - center): exp(-i * V_{center,k} * dt)
    mpo::MPO                    # bond-dim-2 ITensor MPO on sites[center:far]
end

function build_local_phase_star(
    sites::Vector{<:Index},
    V_ord::Matrix{Float64},
    center::Int,
    far::Int,
    dt::Float64
)::LocalPhaseStar
    span = far - center + 1
    phases = Vector{ComplexF64}(undef, far - center)
    bonds = [Index(2, "Link,star=$center,b=$k") for k in 1:(span - 1)]
    tensors = Vector{ITensor}(undef, span)
    for loc in 1:span
        k = center + loc - 1
        ident = op("Id", sites[k])
        proj1 = op("ProjDn", sites[k])
        if loc == 1
            tensors[loc] = (ident - proj1) * onehot(bonds[1] => 1) + proj1 * onehot(bonds[1] => 2)
        else
            ang = V_ord[center, k] * dt
            ph = ang == 0.0 ? (1.0 + 0.0im) : cis(-ang)
            phases[loc - 1] = ph
            rot = ident + (ph - 1.0) * proj1
            if loc < span
                tensors[loc] = ident * onehot(bonds[loc - 1] => 1, bonds[loc] => 1) +
                               rot * onehot(bonds[loc - 1] => 2, bonds[loc] => 2)
            else
                tensors[loc] = ident * onehot(bonds[loc - 1] => 1) +
                               rot * onehot(bonds[loc - 1] => 2)
            end
        end
    end
    return LocalPhaseStar(center, far, phases, MPO(tensors))
end

function build_phase_star_layer(
    sites::Vector{<:Index},
    V_ord::Matrix{Float64},
    dt::Float64;
    reverse_order::Bool=false
)::Vector{LocalPhaseStar}
    n = length(sites)
    stars = LocalPhaseStar[]
    for c in 1:(n - 1)
        far = 0
        for k in (c + 1):n
            if V_ord[c, k] != 0.0
                far = k
            end
        end
        if far > c
            push!(stars, build_local_phase_star(sites, V_ord, c, far, dt))
        end
    end
    return reverse_order ? reverse(stars) : stars
end

# ---------- Unified v2_exact MPS Model ----------

struct MPSModelV2
    n::Int
    coords_orig::Vector{Tuple{Float64,Float64}}
    order::Vector{Int}           # order[mps_pos] = orig_atom (1-based)
    inv_order::Vector{Int}       # inv_order[orig_atom] = mps_pos
    w_int_orig::Vector{Int}
    w_tilde_ord::Vector{Float64} # normalized [0,1] weights in MPS order
    tail_rad_ord::Vector{Float64}# static Ising spin-centering Delta_i^{tail} (rad/us) in MPS order
    atom_to_ch_ord::Vector{Int}  # 0 = locked center, 1..M = active control channel
    n_channels::Int
    ch_names::Vector{String}
    V_ord::Matrix{Float64}       # rad/us interaction matrix in MPS order (zeroed beyond r_cut)
    edges_ord::Vector{Tuple{Int,Int}} # King's-grid / UDG blockade edges (r <= 1.55) in MPS order

    # Physics & schedule
    a_um::Float64
    c6_MHz::Float64
    r_cut_grid::Float64          # cutoff in lattice units a (Inf = exact all-to-all)
    v_cap_MHz::Float64           # Inf = exact physical V_ij; finite = NN cap for fast Strang dt
    c_tail::Float64
    T_max::Float64
    slice_dt::Float64
    K::Int                       # number of control slices
    q::Int                       # Strang substeps per control slice
    dt::Float64                  # Strang step size = slice_dt / q
    t_mid::Vector{Float64}       # length K
    win::Vector{Float64}         # sin^2(pi * t_mid / T_max)
    omega_sub::Matrix{Float64}   # q x K (rad/us)
    delta_base_sub::Matrix{Float64} # q x K (rad/us)
    delta_end_rad::Float64

    # MPS compression & ITensor objects
    maxdim::Int
    cutoff::Float64
    sites::Vector{Index{Int64}}
    cost_mpo::MPO                # Terminal physical Hamiltonian H_cost(T_max) (or MWIS penalty MPO)
    half_stars::Vector{LocalPhaseStar}
    full_stars::Vector{LocalPhaseStar}
    inv_half_stars::Vector{LocalPhaseStar}
    inv_full_stars::Vector{LocalPhaseStar}
end

"""
Construct a v2_exact-native MPS model for any King's-grid / UDG Rydberg array.
"""
function build_mps_model_v2(
    coords::Vector{Tuple{Float64,Float64}},
    w_int::Vector{Int},
    atom_to_ch::Vector{Int};
    ch_names::Vector{String}=String[],
    a_um::Float64=A_EXACT_UM,
    c6_MHz::Float64=C6_80S_MHz,
    r_cut_grid::Float64=3.5,
    v_cap_MHz::Float64=Inf,
    c_tail::Float64=C_TAIL_EXACT,
    T_max::Float64=2.0,
    slice_dt::Float64=0.05,
    dt_target::Float64=0.002,
    omega_max_MHz::Float64=OMEGA_MAX_MHz,
    delta_start_MHz::Float64=DELTA_START_MHz,
    delta_end_MHz::Float64=DELTA_END_MHz,
    t_ramp::Float64=T_RAMP_US,
    maxdim::Int=64,
    cutoff::Float64=1e-9,
    use_rcm::Bool=true,
    cost_mode::Symbol=:physical_final,
    warn_aliasing::Bool=true
)::MPSModelV2
    n = length(coords)
    @assert length(w_int) == n && length(atom_to_ch) == n
    order = use_rcm ? rcm_site_order(coords; r_cut_grid=1.55) : collect(1:n)
    inv_order = Vector{Int}(undef, n)
    for (pos, orig) in enumerate(order)
        inv_order[orig] = pos
    end

    w_max = Float64(maximum(w_int))
    w_tilde_ord = [Float64(w_int[order[p]]) / w_max for p in 1:n]
    atom_to_ch_ord = [atom_to_ch[order[p]] for p in 1:n]
    n_channels = maximum(atom_to_ch_ord; init=0)
    if isempty(ch_names) && n_channels > 0
        ch_names = [@sprintf("ch_%02d", g) for g in 1:n_channels]
    end

    # Interaction matrix V_ord (rad/us) and time-independent Ising spin-centering tail offset
    V_ord = zeros(Float64, n, n)
    tail_rad_ord = zeros(Float64, n)
    edges_ord = Tuple{Int,Int}[]
    v_cap_rad = isfinite(v_cap_MHz) ? (2π * v_cap_MHz) : Inf
    for i in 1:(n - 1), j in (i + 1):n
        ci = coords[order[i]]
        cj = coords[order[j]]
        r = hypot(ci[1] - cj[1], ci[2] - cj[2])
        if r <= r_cut_grid
            v = min(2π * c6_MHz / ((a_um * r)^6), v_cap_rad)
            V_ord[i, j] = v
            V_ord[j, i] = v
            if r <= 1.55
                push!(edges_ord, (i, j))
            else
                tail_rad_ord[i] += c_tail * v
                tail_rad_ord[j] += c_tail * v
            end
        end
    end

    # Schedule (exact match to build_schedule_v2 in common_v2_exact.jl)
    K = Int(round(T_max / slice_dt))
    @assert abs(K * slice_dt - T_max) < 1e-9 "T_max must be an integer multiple of slice_dt"
    q = max(1, Int(round(slice_dt / dt_target)))
    dt = slice_dt / q
    max_v = maximum(V_ord; init=0.0)
    if warn_aliasing && max_v * dt > π
        dt_nyq = π / max_v
        @warn @sprintf(
            "Strang-splitting Nyquist aliasing risk: max(V)*dt = %.2f rad > pi (V_max/2pi = %.1f MHz, dt = %.4f us). Recommended dt <= %.4f us (or pass v_cap_MHz for fast prototyping).",
            max_v * dt, max_v / (2π), dt, 0.6 * dt_nyq
        )
    end
    omega_max = 2π * omega_max_MHz
    delta_start = 2π * delta_start_MHz
    delta_end = 2π * delta_end_MHz

    t_mid = [(s - 0.5) * slice_dt for s in 1:K]
    win = [sin(π * t / T_max)^2 for t in t_mid]
    omega_sub = Matrix{Float64}(undef, q, K)
    delta_base_sub = Matrix{Float64}(undef, q, K)
    for s in 1:K
        t0 = (s - 1) * slice_dt
        for r in 1:q
            t = t0 + (r - 0.5) * dt
            omega_sub[r, s] = pulse_omega(t, T_max, t_ramp, omega_max)
            delta_base_sub[r, s] = pulse_delta(t, T_max, t_ramp, delta_start, delta_end)
        end
    end

    sites = siteinds("Qubit", n)

    # Terminal cost MPO:
    #   :physical_final -> exact terminal diagonal Rydberg Hamiltonian H_final(T_max) in MHz:
    #       (1 / 2pi) * [ sum_{i<j} V_ij n_i n_j - sum_i (w_i * Delta_end + Delta_i^{tail}) n_i ]
    #   :mwis_penalty   -> clean MWIS objective: -sum_i w_i n_i + lambda * sum_{(i,j) in E} n_i n_j
    os = OpSum()
    if cost_mode === :physical_final
        inv2pi = 1.0 / (2π)
        for i in 1:n
            os += -(w_tilde_ord[i] * delta_end + tail_rad_ord[i]) * inv2pi, "ProjDn", i
        end
        for i in 1:(n - 1), j in (i + 1):n
            if V_ord[i, j] != 0.0
                os += V_ord[i, j] * inv2pi, "ProjDn", i, "ProjDn", j
            end
        end
    elseif cost_mode === :mwis_penalty
        lam = 2.0 * maximum(w_tilde_ord)
        for i in 1:n
            os += -w_tilde_ord[i], "ProjDn", i
        end
        for (i, j) in edges_ord
            os += lam, "ProjDn", i, "ProjDn", j
        end
    else
        error("Unknown cost_mode=$cost_mode; use :physical_final or :mwis_penalty")
    end
    cost_mpo = MPO(os, sites)

    # Build fused Strang Phase-Star layers
    half_stars = build_phase_star_layer(sites, V_ord, dt / 2; reverse_order=false)
    full_stars = build_phase_star_layer(sites, V_ord, dt; reverse_order=false)
    inv_half_stars = build_phase_star_layer(sites, V_ord, -dt / 2; reverse_order=true)
    inv_full_stars = build_phase_star_layer(sites, V_ord, -dt; reverse_order=true)

    return MPSModelV2(
        n, coords, order, inv_order, w_int, w_tilde_ord, tail_rad_ord,
        atom_to_ch_ord, n_channels, ch_names, V_ord, edges_ord,
        a_um, c6_MHz, r_cut_grid, v_cap_MHz, c_tail, T_max, slice_dt, K, q, dt,
        t_mid, win, omega_sub, delta_base_sub, delta_end,
        maxdim, cutoff, sites, cost_mpo,
        half_stars, full_stars, inv_half_stars, inv_full_stars
    )
end

# ---------- Single-Site Unitary & Analytic Frechet Derivative ----------

# h_i = (omega / 2) * sigma_x - delta_i * n_i
# U_i = exp(-i * dt * h_i)
# Exact closed-form 2x2 matrix exponential + exact Frechet derivative dU_i / d(delta_i)!
@inline function site_unitary_and_deriv(omega::Float64, delta::Float64, dt::Float64; deriv::Bool=false)
    # h = [0, om/2; om/2, -del] = (-del/2)*I + (om/2)*X + (del/2)*Z
    # A = -i * dt * h = i*(dt*del/2)*I - i*(dt/2)*(om*X + del*Z)
    half_om = 0.5 * omega
    half_del = 0.5 * delta
    r = hypot(half_om, half_del)
    phase = cis(half_del * dt)
    if r * dt < 1e-12
        c = 1.0 - 0.5 * (r * dt)^2
        s_over_r = dt * (1.0 - (r * dt)^2 / 6.0)
    else
        c = cos(r * dt)
        s_over_r = sin(r * dt) / r
    end
    u00 = phase * ComplexF64(c, -half_del * s_over_r)
    u11 = phase * ComplexF64(c,  half_del * s_over_r)
    u01 = phase * ComplexF64(0.0, -half_om * s_over_r)
    U = ComplexF64[u00 u01; u01 u11]
    deriv || return U
    # Exact 4x4 block exponential Frechet derivative for dA/d(delta) = +i*dt*n
    A = ComplexF64[0.0 (-im * dt * half_om); (-im * dt * half_om) (im * dt * delta)]
    B = ComplexF64[0.0 0.0; 0.0 (im * dt)]
    blk = zeros(ComplexF64, 4, 4)
    blk[1:2, 1:2] .= A
    blk[3:4, 3:4] .= A
    blk[1:2, 3:4] .= B
    dU = exp(blk)[1:2, 3:4]
    return U, dU
end

function build_step_unitaries(
    m::MPSModelV2, u_ch_rad::Matrix{Float64}, s::Int, r::Int;
    deriv::Bool=false
)
    om = m.omega_sub[r, s]
    db = m.delta_base_sub[r, s]
    w_s = m.win[s]
    n = m.n
    Us = Vector{Matrix{ComplexF64}}(undef, n)
    dUs = deriv ? Vector{Matrix{ComplexF64}}(undef, n) : Matrix{ComplexF64}[]
    for i in 1:n
        ch = m.atom_to_ch_ord[i]
        u_loc = ch > 0 ? (w_s * u_ch_rad[ch, s]) : 0.0
        del_i = m.w_tilde_ord[i] * db + m.tail_rad_ord[i] + u_loc
        if deriv
            U, dU = site_unitary_and_deriv(om, del_i, m.dt; deriv=true)
            Us[i] = U
            dUs[i] = dU
        else
            Us[i] = site_unitary_and_deriv(om, del_i, m.dt; deriv=false)
        end
    end
    return deriv ? (Us, dUs) : Us
end

function pack_unitaries_flat(Us::Vector{Matrix{ComplexF64}}; adjoint::Bool=false)::Vector{ComplexF64}
    n = length(Us)
    flat = Vector{ComplexF64}(undef, 4 * n)
    for k in 1:n
        U = Us[k]
        off = 4 * (k - 1)
        if adjoint
            flat[off + 1] = conj(U[1, 1])
            flat[off + 2] = conj(U[1, 2])
            flat[off + 3] = conj(U[2, 1])
            flat[off + 4] = conj(U[2, 2])
        else
            flat[off + 1] = U[1, 1]
            flat[off + 2] = U[2, 1]
            flat[off + 3] = U[1, 2]
            flat[off + 4] = U[2, 2]
        end
    end
    return flat
end

# ---------- Backend Helpers (CPU / CUDA via ITensorMPS) ----------

function _apply_local_unitaries_itensor(Us::Vector{Matrix{ComplexF64}}, psi::MPS, sites::Vector{<:Index};
                                        adjoint::Bool=false, to_dev=identity)::MPS
    n = length(sites)
    tensors = Vector{ITensor}(undef, n)
    for i in 1:n
        U = adjoint ? Matrix(Us[i]') : Us[i]
        gate = to_dev(ITensor(U, prime(sites[i]), dag(sites[i])))
        tensors[i] = noprime(gate * psi[i])
    end
    return MPS(tensors; ortho_lims=ITensorMPS.ortho_lims(psi))
end

function _apply_star_layer_itensor(
    stars::Vector{LocalPhaseStar}, psi::MPS;
    maxdim::Int, cutoff::Float64, to_dev=identity
)
    psi = copy(psi)
    max_disc = 0.0
    sum_disc = 0.0
    for st in stars
        c = st.center
        f = st.far
        orthogonalize!(psi, c)
        sub = MPS(psi[c:f]; ortho_lims=1:1)
        mpo_dev = to_dev(st.mpo)
        expanded = apply(mpo_dev, sub; alg="naive", truncate=false)
        errs = Float64[]
        truncate!(expanded; maxdim=maxdim, cutoff=cutoff,
                  callback=(; link, truncation_error) -> push!(errs, truncation_error))
        if !isempty(errs)
            max_disc = max(max_disc, maximum(errs))
            sum_disc += sum(errs)
        end
        psi[c:f] = expanded
    end
    return psi, max_disc, sum_disc
end

# Exact O(N * chi^3) per-site 2x2 transition matrices M_i[sp, s] = <chi | (|sp><s|)_i | psi>
function _local_transitions_itensor(chi::MPS, psi::MPS, sites::Vector{<:Index})::Vector{Matrix{ComplexF64}}
    n = length(sites)
    bra = [dag(prime(chi[i], "Link")) for i in 1:n]
    rights = Vector{ITensor}(undef, n + 1)
    rights[n + 1] = ITensor(1.0)
    for i in n:-1:1
        rights[i] = (rights[i + 1] * bra[i]) * psi[i]
    end
    left = ITensor(1.0)
    out = Vector{Matrix{ComplexF64}}(undef, n)
    for i in 1:n
        open = left * bra[i] * prime(psi[i], "Site") * rights[i + 1]
        # ITensor array with (sites[i], prime(sites[i])) has [s_bra, s_ket] = <chi | (|s_bra><s_ket|) | psi>
        out[i] = Array{ComplexF64}(open, sites[i], prime(sites[i]))
        left = (left * bra[i]) * psi[i]
    end
    return out
end

function resolve_backend(backend::Symbol; maxdim_hint::Int=64)::Symbol
    if backend === :auto
        env = lowercase(get(ENV, "MPS_BACKEND", "auto"))
        if env == "hip"
            return :hip
        elseif env == "cuda"
            return :cuda
        elseif env == "cpu"
            return :cpu
        else
            # Benchmark-informed auto routing on Windows RX 9070 XT:
            # For small chi <= 128, CPU LAPACK zgesdd avoids rocsolver_zgesvd launch overhead;
            # for large chi > 128 (or explicit MPS_BACKEND=hip), route to RX 9070 XT HIP.
            return (hip_mps_available() && maxdim_hint > 128) ? :hip : :cpu
        end
    end
    backend in (:cpu, :hip, :cuda) || error("Unknown backend=$backend; expected :auto, :cpu, :hip, or :cuda")
    return backend
end

# ---------- Forward Evolution (Fused Strang Splitting) ----------

"""
Forward fused-Strang MPS evolution under multi-channel controls `u_ch_rad` (M x K, rad/us).
Returns `(; energy, psi, maxlinkdim, max_discarded, sum_discarded, elapsed_s, backend)`.
`psi` is returned as a standard normalized `ITensorMPS.MPS` on host for easy sampling / verification.
"""
function mps_evolve_forward(
    m::MPSModelV2,
    u_ch_rad::Matrix{Float64};
    backend::Symbol=:auto,
    progress::Bool=false
)
    bk = resolve_backend(backend; maxdim_hint=m.maxdim)
    t0 = time()
    total_steps = m.K * m.q
    max_disc_all = 0.0
    sum_disc_all = 0.0
    peak_chi = 1

    if bk === :hip
        st = HipMPSState(m.n, m.maxdim)
        hip_mps_set_product_zero!(st)

        # Initial half-step P(dt/2)
        for star in m.half_stars
            md, sd = hip_mps_apply_phase_star!(st, star.center, star.far, star.phases;
                                               maxdim=m.maxdim, cutoff=m.cutoff)
            max_disc_all = max(max_disc_all, md); sum_disc_all += sd
        end

        step_idx = 0
        for s in 1:m.K, r in 1:m.q
            step_idx += 1
            Us = build_step_unitaries(m, u_ch_rad, s, r; deriv=false)
            hip_mps_apply_local_unitaries!(st, pack_unitaries_flat(Us))

            stars = (step_idx == total_steps) ? m.half_stars : m.full_stars
            for star in stars
                md, sd = hip_mps_apply_phase_star!(st, star.center, star.far, star.phases;
                                                   maxdim=m.maxdim, cutoff=m.cutoff)
                max_disc_all = max(max_disc_all, md); sum_disc_all += sd
            end
            hip_mps_normalize!(st)
            chi_now = hip_mps_maxlinkdim(st)
            peak_chi = max(peak_chi, chi_now)
            if progress && (step_idx == 1 || step_idx % 20 == 0 || step_idx == total_steps)
                @printf("[MPS-HIP] fwd %d/%d  chi=%d  max_disc=%.2e  t=%.2fs\n",
                        step_idx, total_steps, chi_now, max_disc_all, time() - t0)
                flush(stdout)
            end
        end
        hip_mps_sync()
        psi = hip_to_itensor_mps(st, m.sites)
        hip_mps_destroy!(st)
    else
        to_dev = bk === :cuda ? (x -> begin
            C = _ensure_cuda!()
            ITensors.NDTensors.cu(x)
        end) : identity
        to_host = bk === :cuda ? ITensors.NDTensors.cpu : identity

        psi = to_dev(MPS(ComplexF64, m.sites, "0"))
        psi, md, sd = _apply_star_layer_itensor(m.half_stars, psi; maxdim=m.maxdim, cutoff=m.cutoff, to_dev=to_dev)
        max_disc_all = max(max_disc_all, md); sum_disc_all += sd

        step_idx = 0
        for s in 1:m.K, r in 1:m.q
            step_idx += 1
            Us = build_step_unitaries(m, u_ch_rad, s, r; deriv=false)
            psi = _apply_local_unitaries_itensor(Us, psi, m.sites; to_dev=to_dev)
            stars = (step_idx == total_steps) ? m.half_stars : m.full_stars
            psi, md, sd = _apply_star_layer_itensor(stars, psi; maxdim=m.maxdim, cutoff=m.cutoff, to_dev=to_dev)
            max_disc_all = max(max_disc_all, md); sum_disc_all += sd
            psi /= norm(psi)
            chi_now = maxlinkdim(psi)
            peak_chi = max(peak_chi, chi_now)
            if progress && (step_idx == 1 || step_idx % 20 == 0 || step_idx == total_steps)
                @printf("[MPS-%s] fwd %d/%d  chi=%d  max_disc=%.2e  t=%.2fs\n",
                        uppercase(String(bk)), step_idx, total_steps, chi_now, max_disc_all, time() - t0)
                flush(stdout)
            end
        end
        psi = to_host(psi)
    end

    energy = real(inner(psi', m.cost_mpo, psi)) / real(inner(psi, psi))
    return (; energy, psi, maxlinkdim=peak_chi, max_discarded=max_disc_all,
            sum_discarded=sum_disc_all, elapsed_s=time() - t0, backend=bk)
end

# ---------- Multi-Channel Analytic MPS-GRAPE Adjoint Gradient ----------

"""
Evaluate energy and exact analytic multi-channel gradient `grad_u` (M x K) for
the fused-Strang MPS circuit (approximate when finite-chi SVD truncation is active).
Supports block checkpointing (`checkpoint_block`) to keep memory bounded on large N!
"""
function mps_grape_grad(
    m::MPSModelV2,
    u_ch_rad::Matrix{Float64};
    backend::Symbol=:auto,
    checkpoint_block::Int=20,
    progress::Bool=false
)
    bk = resolve_backend(backend; maxdim_hint=m.maxdim)
    t0 = time()
    total_steps = m.K * m.q
    max_disc_all = 0.0
    sum_disc_all = 0.0
    peak_chi = 1
    grad_u = zeros(Float64, m.n_channels, m.K)

    # Helper mapping flat step index 1..total_steps -> (slice s, substep r)
    step_sr(idx::Int) = (div(idx - 1, m.q) + 1, mod1(idx, m.q))

    if bk === :hip
        st = HipMPSState(m.n, m.maxdim)
        hip_mps_set_product_zero!(st)
        for star in m.half_stars
            md, sd = hip_mps_apply_phase_star!(st, star.center, star.far, star.phases;
                                               maxdim=m.maxdim, cutoff=m.cutoff)
            max_disc_all = max(max_disc_all, md); sum_disc_all += sd
        end
        checkpoints = Dict{Int,HipMPSState}()
        checkpoints[0] = hip_mps_clone(st)

        for idx in 1:total_steps
            s, r = step_sr(idx)
            Us = build_step_unitaries(m, u_ch_rad, s, r; deriv=false)
            hip_mps_apply_local_unitaries!(st, pack_unitaries_flat(Us))
            stars = (idx == total_steps) ? m.half_stars : m.full_stars
            for star in stars
                md, sd = hip_mps_apply_phase_star!(st, star.center, star.far, star.phases;
                                                   maxdim=m.maxdim, cutoff=m.cutoff)
                max_disc_all = max(max_disc_all, md); sum_disc_all += sd
            end
            hip_mps_normalize!(st)
            peak_chi = max(peak_chi, hip_mps_maxlinkdim(st))
            if idx % checkpoint_block == 0 || idx == total_steps
                checkpoints[idx] = hip_mps_clone(st)
            end
        end

        psi = hip_to_itensor_mps(st, m.sites)
        hip_mps_destroy!(st)
        nrm2 = real(inner(psi, psi))
        energy = real(inner(psi', m.cost_mpo, psi)) / nrm2

        # Terminal adjoint state |chi_T> = (H_cost - E) |psi_T> / <psi_T|psi_T>
        chi_it = apply(m.cost_mpo, psi; alg="zipup", maxdim=2 * m.maxdim, cutoff=m.cutoff / 10,
                       truncate_kwargs=(; maxdim=m.maxdim, cutoff=m.cutoff))
        chi_it = add(chi_it, -energy * psi; alg="directsum")
        truncate!(chi_it; maxdim=m.maxdim, cutoff=m.cutoff)
        chi_it /= nrm2
        chi_hip = itensor_to_hip_mps(chi_it; maxdim_hint=m.maxdim)

        ends = sort(collect(keys(checkpoints)))
        cum_inv_nrm = 1.0
        for b in length(ends):-1:2
            first_idx = ends[b - 1] + 1
            last_idx = ends[b]
            # Replay forward inside block to recover local states right after U_i
            replay = hip_mps_clone(checkpoints[first_idx - 1])
            local_states = Vector{HipMPSState}(undef, last_idx - first_idx + 1)
            step_norms = Vector{Float64}(undef, last_idx - first_idx + 1)
            for idx in first_idx:last_idx
                s, r = step_sr(idx)
                Us = build_step_unitaries(m, u_ch_rad, s, r; deriv=false)
                hip_mps_apply_local_unitaries!(replay, pack_unitaries_flat(Us))
                local_states[idx - first_idx + 1] = hip_mps_clone(replay)
                stars = (idx == total_steps) ? m.half_stars : m.full_stars
                for star in stars
                    hip_mps_apply_phase_star!(replay, star.center, star.far, star.phases;
                                              maxdim=m.maxdim, cutoff=m.cutoff)
                end
                step_norms[idx - first_idx + 1] = hip_mps_normalize!(replay)
            end
            hip_mps_destroy!(replay)

            # Backward pass across block
            for idx in last_idx:-1:first_idx
                j = idx - first_idx + 1
                s, r = step_sr(idx)
                cum_inv_nrm /= max(step_norms[j], 1e-15)
                inv_stars = (idx == total_steps) ? m.inv_half_stars : m.inv_full_stars
                for star in inv_stars
                    hip_mps_apply_phase_star!(chi_hip, star.center, star.far, star.phases;
                                              maxdim=m.maxdim, cutoff=m.cutoff)
                end
                Us, dUs = build_step_unitaries(m, u_ch_rad, s, r; deriv=true)
                Ms = hip_mps_local_transitions(chi_hip, local_states[j])
                w_s = m.win[s]
                for i in 1:m.n
                    ch = m.atom_to_ch_ord[i]
                    if ch > 0
                        D = dUs[i] * Us[i]'
                        g_i = 2.0 * real(sum(D .* Ms[i])) * cum_inv_nrm
                        grad_u[ch, s] += w_s * g_i
                    end
                end
                hip_mps_apply_local_unitaries!(chi_hip, pack_unitaries_flat(Us; adjoint=true))
                hip_mps_destroy!(local_states[j])
            end
            hip_mps_destroy!(checkpoints[last_idx])
        end
        hip_mps_destroy!(checkpoints[0])
        hip_mps_destroy!(chi_hip)
        hip_mps_sync()
    else
        to_dev = bk === :cuda ? (x -> begin
            _ensure_cuda!()
            ITensors.NDTensors.cu(x)
        end) : identity
        to_host = bk === :cuda ? ITensors.NDTensors.cpu : identity

        psi = to_dev(MPS(ComplexF64, m.sites, "0"))
        psi, md, sd = _apply_star_layer_itensor(m.half_stars, psi; maxdim=m.maxdim, cutoff=m.cutoff, to_dev=to_dev)
        max_disc_all = max(max_disc_all, md); sum_disc_all += sd

        checkpoints = Dict{Int,MPS}()
        checkpoints[0] = copy(psi)
        for idx in 1:total_steps
            s, r = step_sr(idx)
            Us = build_step_unitaries(m, u_ch_rad, s, r; deriv=false)
            psi = _apply_local_unitaries_itensor(Us, psi, m.sites; to_dev=to_dev)
            stars = (idx == total_steps) ? m.half_stars : m.full_stars
            psi, md, sd = _apply_star_layer_itensor(stars, psi; maxdim=m.maxdim, cutoff=m.cutoff, to_dev=to_dev)
            max_disc_all = max(max_disc_all, md); sum_disc_all += sd
            psi /= norm(psi)
            peak_chi = max(peak_chi, maxlinkdim(psi))
            if idx % checkpoint_block == 0 || idx == total_steps
                checkpoints[idx] = copy(psi)
            end
        end

        psi_host = to_host(psi)
        nrm2 = real(inner(psi_host, psi_host))
        energy = real(inner(psi_host', m.cost_mpo, psi_host)) / nrm2

        chi_host = apply(m.cost_mpo, psi_host; alg="zipup", maxdim=2 * m.maxdim, cutoff=m.cutoff / 10,
                         truncate_kwargs=(; maxdim=m.maxdim, cutoff=m.cutoff))
        chi_host = add(chi_host, -energy * psi_host; alg="directsum")
        truncate!(chi_host; maxdim=m.maxdim, cutoff=m.cutoff)
        chi_host /= nrm2
        chi = to_dev(chi_host)

        ends = sort(collect(keys(checkpoints)))
        for b in length(ends):-1:2
            first_idx = ends[b - 1] + 1
            last_idx = ends[b]
            replay = copy(checkpoints[first_idx - 1])
            local_states = Vector{MPS}(undef, last_idx - first_idx + 1)
            step_norms = Vector{Float64}(undef, last_idx - first_idx + 1)
            for idx in first_idx:last_idx
                s, r = step_sr(idx)
                Us = build_step_unitaries(m, u_ch_rad, s, r; deriv=false)
                replay = _apply_local_unitaries_itensor(Us, replay, m.sites; to_dev=to_dev)
                local_states[idx - first_idx + 1] = copy(replay)
                stars = (idx == total_steps) ? m.half_stars : m.full_stars
                replay, _, _ = _apply_star_layer_itensor(stars, replay; maxdim=m.maxdim, cutoff=m.cutoff, to_dev=to_dev)
                nrm = norm(replay)
                step_norms[idx - first_idx + 1] = nrm
                replay /= nrm
            end
            for idx in last_idx:-1:first_idx
                j = idx - first_idx + 1
                s, r = step_sr(idx)
                chi /= step_norms[j]
                inv_stars = (idx == total_steps) ? m.inv_half_stars : m.inv_full_stars
                chi, _, _ = _apply_star_layer_itensor(inv_stars, chi; maxdim=m.maxdim, cutoff=m.cutoff, to_dev=to_dev)
                Us, dUs = build_step_unitaries(m, u_ch_rad, s, r; deriv=true)
                Ms = _local_transitions_itensor(to_host(chi), to_host(local_states[j]), m.sites)
                w_s = m.win[s]
                for i in 1:m.n
                    ch = m.atom_to_ch_ord[i]
                    if ch > 0
                        D = dUs[i] * Us[i]'
                        grad_u[ch, s] += w_s * (2.0 * real(sum(D .* Ms[i])))
                    end
                end
                chi = _apply_local_unitaries_itensor(Us, chi, m.sites; adjoint=true, to_dev=to_dev)
            end
        end
        psi = psi_host
    end

    if progress
        @printf("[MPS-%s] grad done: E=%.6f MHz  |g|=%.3e  chi=%d  max_disc=%.2e  t=%.2fs\n",
                uppercase(String(bk)), energy, norm(grad_u), peak_chi, max_disc_all, time() - t0)
        flush(stdout)
    end
    return (; energy, grad_u, psi, maxlinkdim=peak_chi, max_discarded=max_disc_all,
            sum_discarded=sum_disc_all, elapsed_s=time() - t0, backend=bk)
end

# ---------- L-BFGS-B Multi-Channel Pulse Optimizer ----------

"""
Optimize multi-channel local detuning controls `u_ch_rad` (M x K, rad/us) using
L-BFGS-B with exact analytic MPS-GRAPE gradients and box bounds [-u_max_MHz, +u_max_MHz].
"""
function mps_optimize_lbfgsb(
    m::MPSModelV2;
    u_init_rad::Union{Nothing,Matrix{Float64}}=nothing,
    u_max_MHz::Float64=6.0,
    max_iters::Int=20,
    backend::Symbol=:auto,
    checkpoint_block::Int=20,
    progress::Bool=true
)
    @assert m.n_channels > 0 "No active control channels (n_channels == 0); run mps_evolve_forward instead."
    nvar = m.n_channels * m.K
    x0 = u_init_rad === nothing ? zeros(Float64, nvar) : vec(copy(u_init_rad))
    u_lim = 2π * u_max_MHz

    bounds = Matrix{Float64}(undef, 3, nvar)
    bounds[1, :] .= 2.0      # both lower and upper bounds
    bounds[2, :] .= -u_lim
    bounds[3, :] .= u_lim

    best_E = Inf
    best_x = copy(x0)
    best_res = Ref{Any}(nothing)
    last_x = Vector{Float64}()
    last_res = Ref{Any}(nothing)
    eval_count = Ref{Int}(0)
    history = NamedTuple[]

    function eval_cached(x::Vector{Float64})
        if length(last_x) == length(x) && last_x == x && last_res[] !== nothing
            return last_res[]
        end
        eval_count[] += 1
        u_mat = reshape(x, m.n_channels, m.K)
        res = mps_grape_grad(m, u_mat; backend=backend, checkpoint_block=checkpoint_block, progress=false)
        last_x = copy(x)
        last_res[] = res
        if res.energy < best_E
            best_E = res.energy
            best_x .= x
            best_res[] = res
        end
        gn = norm(res.grad_u)
        push!(history, (eval=eval_count[], energy=res.energy, grad_norm=gn,
                        maxlinkdim=res.maxlinkdim, max_discarded=res.max_discarded,
                        elapsed_s=res.elapsed_s))
        if progress
            @printf("[MPS-LBFGSB] eval=%02d  E=%+.6f MHz  best=%+.6f  |g|=%.3e  chi=%d  disc=%.1e  (%.2fs)\n",
                    eval_count[], res.energy, best_E, gn, res.maxlinkdim, res.max_discarded, res.elapsed_s)
            flush(stdout)
        end
        return res
    end

    f_obj(x::Vector{Float64}) = eval_cached(x).energy
    function g_obj!(g::Vector{Float64}, x::Vector{Float64})
        res = eval_cached(x)
        g .= vec(res.grad_u)
        return g
    end

    opt = L_BFGS_B(nvar, 10)
    f_ret, x_ret = opt(f_obj, g_obj!, x0, bounds; m=10, factr=1e7, pgtol=1e-6, iprint=-1, maxfun=max_iters * 3, maxiter=max_iters)
    u_best = reshape(best_x, m.n_channels, m.K)
    return (; energy=best_E, u_best_rad=u_best, final_res=best_res[], history, evals=eval_count[])
end

# ---------- Exact Conditional Bitstring Sampling & MWIS Diagnostics ----------

"""
Sample `n_shots` exact computational bitstrings from an ITensorMPS state `psi`,
unpermuted back to original atom indices `1..n` (0 = |g>, 1 = |r>).
Also computes MWIS feasibility and exact physical/MWIS weights per shot.
"""
function mps_sample_shots(
    m::MPSModelV2,
    psi::MPS,
    n_shots::Int;
    rng::AbstractRNG=MersenneTwister(42)
)
    psi_c = orthogonalize(psi, 1)
    n = m.n
    shots_orig = Matrix{Int8}(undef, n, n_shots)
    feasible = falses(n_shots)
    weights = Vector{Int}(undef, n_shots)
    energies_MHz = Vector{Float64}(undef, n_shots)
    inv2pi = 1.0 / (2π)

    for s in 1:n_shots
        raw = ITensorMPS.sample(rng, psi_c) # returns 1 (|0>) or 2 (|1>) in MPS order
        bits_ord = [raw[k] - 1 for k in 1:n]
        for k in 1:n
            shots_orig[m.order[k], s] = Int8(bits_ord[k])
        end
        ok = true
        for (u, v) in m.edges_ord
            if bits_ord[u] == 1 && bits_ord[v] == 1
                ok = false
                break
            end
        end
        feasible[s] = ok
        w = 0
        e = 0.0
        for i in 1:n
            if bits_ord[i] == 1
                w += m.w_int_orig[m.order[i]]
                e -= (m.w_tilde_ord[i] * m.delta_end_rad + m.tail_rad_ord[i]) * inv2pi
                for j in (i + 1):n
                    if bits_ord[j] == 1 && m.V_ord[i, j] != 0.0
                        e += m.V_ord[i, j] * inv2pi
                    end
                end
            end
        end
        weights[s] = w
        energies_MHz[s] = e
    end

    feas_idx = findall(feasible)
    best_feas_w = isempty(feas_idx) ? 0 : maximum(weights[feas_idx])
    return (;
        shots_orig,
        feasible,
        feasible_rate=mean(feasible),
        weights,
        energies_MHz,
        mean_energy_MHz=mean(energies_MHz),
        best_feasible_weight=best_feas_w,
        best_weight_rate=isempty(feas_idx) ? 0.0 : mean(feasible .& (weights .== best_feas_w))
    )
end

# ---------- Independent Fixed-Pulse Convergence Verification ----------

"""
Independent fixed-pulse accuracy check (refines dt by `dt_factor`, increases `maxdim`
by `chi_factor`, tightens `cutoff` by 10x). Reports state fidelity overlap |<psi1|psi2>|^2,
energy discrepancy, and max local Rydberg occupation discrepancy.
"""
function mps_verify_pulse(
    m::MPSModelV2,
    u_ch_rad::Matrix{Float64};
    dt_factor::Int=2,
    chi_factor::Int=2,
    backend::Symbol=:auto
)
    r_coarse = mps_evolve_forward(m, u_ch_rad; backend=backend, progress=false)
    m_fine = build_mps_model_v2(
        m.coords_orig, m.w_int_orig,
        [m.atom_to_ch_ord[m.inv_order[i]] for i in 1:m.n];
        ch_names=m.ch_names,
        a_um=m.a_um, c6_MHz=m.c6_MHz, r_cut_grid=m.r_cut_grid, v_cap_MHz=m.v_cap_MHz, c_tail=m.c_tail,
        T_max=m.T_max, slice_dt=m.slice_dt, dt_target=m.dt / dt_factor,
        maxdim=m.maxdim * chi_factor, cutoff=m.cutoff / 10.0,
        use_rcm=(m.order != collect(1:m.n)), warn_aliasing=false
    )
    # Re-index fine sites to match coarse sites for direct inner product
    r_fine = mps_evolve_forward(m_fine, u_ch_rad; backend=backend, progress=false)
    psi_fine_aligned = MPS([replaceind(r_fine.psi[k], m_fine.sites[k] => m.sites[k]) for k in 1:m.n])
    overlap = abs2(inner(r_coarse.psi, psi_fine_aligned))
    occ_c = expect(r_coarse.psi, "ProjDn")
    occ_f = expect(r_fine.psi, "ProjDn")
    max_occ_diff = maximum(abs.(occ_c .- occ_f))
    energy_diff = abs(r_coarse.energy - r_fine.energy)
    consistent = (overlap >= 0.99) && (max_occ_diff <= 0.01)
    return (;
        consistent,
        overlap,
        energy_coarse=r_coarse.energy,
        energy_fine=r_fine.energy,
        energy_diff,
        max_occ_diff,
        chi_coarse=r_coarse.maxlinkdim,
        chi_fine=r_fine.maxlinkdim,
        disc_coarse=r_coarse.max_discarded,
        disc_fine=r_fine.max_discarded
    )
end

end # module MPSGadgetV2
