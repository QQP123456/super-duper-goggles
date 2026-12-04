# Tensor-network GRAPE: Strang gates, MPS forward/adjoint, MPO terminal cost.
# No Hilbert-space vectors or 2^N x 2^N operators in this module.
using ITensors, ITensorMPS, LinearAlgebra
include(joinpath(@__DIR__,"mps_phase_mpo.jl"))
const RYDBERG_C6 = 5517711.009961534

# The largest exact Schmidt rank is 2^floor(N/2). Compare exponents before
# shifting, so the same budget selection also works for very large graphs.
function bond_settings(n::Int, budget::Int, cutoff::Float64)
    n > 0 && budget > 0 && 0 <= cutoff < 1 || throw(ArgumentError("invalid MPS bond settings"))
    exponent = fld(n, 2)
    exact = exponent <= (8sizeof(budget) - leading_zeros(budget) - 1)
    return (cap=exact ? 1 << exponent : budget, cutoff=exact ? 0.0 : cutoff,
            phase_backend=exact ? :qr : :svd, exact=exact)
end

struct MPSGrapeModel
    sites::Vector{Index{Int64}}
    initial::MPS
    cost::MPO
    half_stars::Vector{PhaseStar}
    inverse_half_stars::Vector{PhaseStar}
    dt::Float64
    maxdim::Int
    cutoff::Float64
    progress::Bool
    phase_policy::Union{Nothing,PhaseAccuracy}
end

function mps_grape_model(positions, weights, edges, lambda; dt, c6, maxdim=64, cutoff=1e-10, progress=false, adaptive_maxdim=nothing)
    n = length(weights)
    sites = siteinds("Qubit", n)
    os = OpSum()
    for i in 1:n
        os += -Float64(weights[i]), "ProjDn", i
    end
    for (i,j) in edges
        os += lambda, "ProjDn", i, "ProjDn", j
    end
    gates=phase_star_mpos(positions,sites,dt/2,c6)
    inverse=reverse(phase_star_mpos(positions,sites,-dt/2,c6))
    return MPSGrapeModel(sites, MPS(ComplexF64, sites, "0"), MPO(os, sites),
                         gates, inverse, dt, maxdim, cutoff, progress,
                         adaptive_maxdim===nothing ? nothing : PhaseAccuracy(adaptive_maxdim))
end

const MPS_GRAPE_CONTROLS = (ComplexF64[0 .5; .5 0],
                            ComplexF64[0 .5im; -.5im 0],
                            ComplexF64[0 0; 0 1])

# Frechet derivative of the 2x2 exponential, via a 4x4 block exponential.
# This is analytic differentiation of each gate, not finite-difference GRAPE.
function local_unitary(control, dt; derivatives=false)
    A = -1im*dt*sum(control[k]*MPS_GRAPE_CONTROLS[k] for k in 1:3)
    U = exp(A)
    derivatives || return U
    derivs = Matrix{ComplexF64}[]
    for B in MPS_GRAPE_CONTROLS
        block = zeros(ComplexF64,4,4)
        block[1:2,1:2] = A
        block[3:4,3:4] = A
        block[1:2,3:4] = -1im*dt*B
        push!(derivs, exp(block)[1:2,3:4])
    end
    return U, derivs
end

