# Tensor-network GRAPE: Strang gates, MPS forward/adjoint, MPO terminal cost.
# No Hilbert-space vectors or 2^N x 2^N operators in this module.
using ITensors, ITensorMPS, LinearAlgebra
include(joinpath(@__DIR__,"mps_phase_mpo.jl"))
include(joinpath(@__DIR__,"mps_svd_ad.jl"))

struct MPSGrapeModel
    sites::Vector{Index{Int64}}
    initial::MPS
    cost::MPO
    controls::Vector{MPO}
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
    controls = MPO[]
    for name in ("Sx", "Sy", "ProjDn")
        cs = OpSum()
        for i in 1:n
            cs += 1.0, name, i
        end
        push!(controls,MPO(cs,sites))
    end
    return MPSGrapeModel(sites, MPS(ComplexF64, sites, "0"), MPO(os, sites), controls,
                         gates, inverse, dt, maxdim, cutoff, progress,
                         adaptive_maxdim===nothing ? nothing : PhaseAccuracy(adaptive_maxdim))
end

gate_apply(gates::Vector, psi, m) = apply(gates, psi; maxdim=m.maxdim, cutoff=m.cutoff,
    move_sites_back_between_gates=false)
gate_apply(gate::ITensor, psi, m) = apply(gate, psi; maxdim=m.maxdim, cutoff=m.cutoff)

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

local_gate(mat, s) = ITensor(mat, prime(s), dag(s))

"""Node controls interpolate linearly; Strang evolution uses interval midpoints.

The adjoint is exact for the untruncated split circuit. With finite bond
truncation it is an approximate gradient (SVD truncation is not differentiated).
"""
function mps_grape_evaluate(m, controls; gradient=true, progress=m.progress, accuracy=nothing,
                            gradient_backend=:legacy,checkpoint_block=1,replay_workers=1,canonical_qr=false)
    if gradient_backend===:svd
        result=MPSSVDAD.evaluate(m,controls;gradient,block=checkpoint_block,progress,replay_workers,canonical_qr)
        accuracy!==nothing && (accuracy[]=result.stats)
        return gradient ? (result.value,result.gradient,result.state) : (result.value,result.state)
    end
    gradient_backend===:legacy || throw(ArgumentError("gradient_backend must be :svd or :legacy"))
    steps = size(controls,1)-1
    psi = copy(m.initial)
    local_states = MPS[]
    norms = Float64[]
    started = time()
    accuracy_rows=NamedTuple[]
    for k in 1:steps
        phase_started=time()
        left_stats=Ref{Any}();right_stats=Ref{Any}()
        psi = apply_phase_stars(m.half_stars,psi;maxdim=m.maxdim,cutoff=m.cutoff,policy=m.phase_policy,stats=left_stats)
        half_seconds=time()-phase_started
        U = local_unitary((controls[k,:]+controls[k+1,:])/2, m.dt)
        psi = apply_local_unitary(U,psi,m.sites)
        gradient && push!(local_states, psi)
        psi = apply_phase_stars(m.half_stars,psi;maxdim=m.maxdim,cutoff=m.cutoff,policy=m.phase_policy,stats=right_stats)
        nrm = norm(psi)
        push!(norms,nrm)
        psi /= nrm
        push!(accuracy_rows,(step=k,retained_norm=nrm,maxlinkdim=maxlinkdim(psi),
            max_discarded_weight=max(left_stats[].max_discarded_weight,right_stats[].max_discarded_weight),
            sum_discarded_weight=left_stats[].sum_discarded_weight+right_stats[].sum_discarded_weight,
            capped_stars=left_stats[].capped_stars+right_stats[].capped_stars,
            retries=left_stats[].retries+right_stats[].retries,
            measured=left_stats[].measured && right_stats[].measured))
        if progress
            println("MPS-GRAPE forward $k/$steps elapsed=$(round(time()-started,digits=1))s step_seconds=$(round(time()-phase_started,digits=2)) first_half_seconds=$(round(half_seconds,digits=2)) maxlinkdim=$(maxlinkdim(psi)) retained_norm=$nrm")
            if m.phase_policy!==nothing
                row=accuracy_rows[end]
                println("  truncation max_discarded=$(row.max_discarded_weight) sum_discarded=$(row.sum_discarded_weight) capped_stars=$(row.capped_stars) retries=$(row.retries)")
            end
            flush(stdout)
        end
    end
    value = real(inner(psi', m.cost, psi)) / real(inner(psi,psi))
    accuracy!==nothing && (accuracy[]=accuracy_rows)
    gradient || return value, psi
    adjoint_dim=m.phase_policy===nothing ? m.maxdim : m.phase_policy.cap
    chi = apply(m.cost, psi; alg="zipup", maxdim=2adjoint_dim, cutoff=m.cutoff/10,
        truncate_kwargs=(;maxdim=adjoint_dim,cutoff=m.cutoff))
    chi = add(chi,-value*psi;alg="directsum")
    truncate!(chi;maxdim=adjoint_dim,cutoff=m.cutoff)
    grad = zeros(size(controls))
    for k in steps:-1:1
        chi /= norms[k]
        chi = apply_phase_stars(m.inverse_half_stars,chi;maxdim=m.maxdim,cutoff=m.cutoff,policy=m.phase_policy)
        U, derivatives = local_unitary((controls[k,:]+controls[k+1,:])/2, m.dt; derivatives=true)
        overlaps = [inner(chi',op,local_states[k]) for op in m.controls]
        identity_overlap = inner(chi,local_states[k])
        for channel in 1:3
            D = derivatives[channel] * U'
            # D=a I+b Sx+c Sy+d n. Sum all local responses in four
            # tensor-network contractions, rather than 3N whole-MPS overlaps.
            v = 2real(length(m.sites)*D[1,1]*identity_overlap +
                (D[1,2]+D[2,1])*overlaps[1] +
                1im*(D[1,2]-D[2,1])*overlaps[2] +
                (D[2,2]-D[1,1])*overlaps[3])
            grad[k,channel] += v/2
            grad[k+1,channel] += v/2
        end
        chi = apply_local_unitary(U',chi,m.sites)
        chi = apply_phase_stars(m.inverse_half_stars,chi;maxdim=m.maxdim,cutoff=m.cutoff,policy=m.phase_policy)
        if progress
            println("MPS-GRAPE backward $k/$steps elapsed=$(round(time()-started,digits=1))s")
            flush(stdout)
        end
    end
    return value, grad, psi
end

"""Projected gradient descent with Armijo backtracking, retaining best controls."""
function parallel_grape_candidates(m,x,grad,value;workers=20)
    base=2.0/max(maximum(abs,grad),1e-12)
    lower=reshape([0.,-80*2pi,-6*2pi],1,:)
    upper=reshape([80*2pi,80*2pi,6*2pi],1,:)
    # Four useful descent families, each at five trust-region scales.
    # Candidate evaluations share only the immutable model, not MPS workspaces.
    specifications=[(mask,scale) for mask in ((1.,1.,1.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
        for scale in (4.,2.,1.,.5,.25)]
    results=Vector{Any}(undef,length(specifications))
    @sync for worker in 1:min(workers,length(specifications))
        Threads.@spawn begin
            for j in worker:workers:length(specifications)
                mask,scale=specifications[j]
                candidate=clamp.(x-base*scale*grad.*reshape(collect(mask),1,:),lower,upper)
                started=time()
                m.progress && println("MPS-GRAPE candidate $j/20 started thread=$(Threads.threadid())")
                flush(stdout)
                candidate_accuracy=Ref{Any}()
                cost,psi=mps_grape_evaluate(m,candidate;gradient=false,progress=false,accuracy=candidate_accuracy)
                m.progress && println("MPS-GRAPE candidate $j/20 done cost=$cost seconds=$(round(time()-started,digits=1))")
                flush(stdout)
                accepted=cost<value && cost<=value+1e-4*sum(grad.*(candidate-x))
                results[j]=(;candidate,cost,psi,accepted,step=base*scale,accuracy=candidate_accuracy[])
            end
        end
    end
    eligible=findall(r->r.accepted,results)
    isempty(eligible) && return nothing
    return results[eligible[argmin([results[j].cost for j in eligible])]]
end

function optimize_mps_grape(m, controls; iters=5, workers=1, callback=(args...)->nothing,line_search_trials=8)
    x = copy(controls)
    lower = [0.0, -80*2pi, -6*2pi]
    upper = [80*2pi, 80*2pi, 6*2pi]
    accuracy=Ref{Any}()
    value, grad, psi = mps_grape_evaluate(m,x;accuracy)
    initial = value
    history = [(iteration=0, cost=value, gradient_norm=norm(grad), step=0.0)]
    callback(history[end])
    for iter in 1:iters
        if workers>1
            GC.gc()
            m.progress && println("MPS-GRAPE parallel line search: 20 candidates, workers=$workers, Julia threads=$(Threads.nthreads())")
            flush(stdout)
            best=parallel_grape_candidates(m,x,grad,value;workers)
            best===nothing && break
            x,value,psi=best.candidate,best.cost,best.psi
            accuracy[]=best.accuracy
            if iter<iters
                value,grad,psi=mps_grape_evaluate(m,x;accuracy)
            end
            push!(history,(iteration=iter,cost=value,gradient_norm=norm(grad),step=best.step))
            callback(history[end])
            continue
        end
        step = 2.0 / max(maximum(abs,grad),1e-12)
        accepted = false
        for trial in 1:line_search_trials
            candidate = clamp.(x-step*grad, reshape(lower,1,:), reshape(upper,1,:))
            candidate_accuracy=Ref{Any}()
            cost, candidate_psi = mps_grape_evaluate(m,candidate; gradient=false,accuracy=candidate_accuracy)
            if cost <= value + 1e-4*sum(grad .* (candidate-x)) && cost < value
                x, value, psi = candidate, cost, candidate_psi
                accuracy[]=candidate_accuracy[]
                accepted = true
                break
            end
            step /= 2
        end
        accepted || break
        if iter < iters
            value, grad, psi = mps_grape_evaluate(m,x;accuracy)
        end
        push!(history,(iteration=iter,cost=value,gradient_norm=norm(grad),step=step))
        callback(history[end])
    end
    return (; controls=x, initial_cost=initial, cost=value, psi, history,accuracy=accuracy[])
end
