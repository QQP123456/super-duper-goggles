# Fused MPS evolution and adjoint with an exact or truncated bond budget.
module MPSEvolution
using LinearAlgebra
const CB=parentmodule(@__MODULE__)
function local_transition_sum(chi,psi,sites)
    T=CB.ITensors
    n=length(sites)
    bra=[T.dag(T.prime(chi[i],"Link")) for i in 1:n]
    rights=Vector{T.ITensor}(undef,n+1);rights[n+1]=T.ITensor(1.)
    for i in n:-1:1
        # Contract the right environment first: avoid the four-link bra*ket tensor.
        temporary=rights[i+1]*bra[i]
        rights[i]=temporary*psi[i]
    end
    left=T.ITensor(1.);result=zeros(ComplexF64,2,2)
    for i in 1:n
        open=left*bra[i]*T.prime(psi[i],"Site")*rights[i+1]
        result .+= T.array(open,sites[i],T.prime(sites[i]))
        left=left*bra[i]*psi[i]
    end
    result
end
# No rank projection: exact QR/LQ gauge sweeps use the current bond bound.
function exact_qr_phase_stars(stars,state;maxdim,cutoff,policy,stats=nothing)
    cutoff==0. || error("exact QR requires zero cutoff")
    psi=copy(state)
    for star in stars
        i=star.center
        CB.orthogonalize!(psi,i)
        suffix=CB.MPS(psi[i:end];ortho_lims=1:1)
        expanded=CB.apply(star.mpo,suffix;alg="naive",truncate=false)
        CB.orthogonalize!(expanded,length(expanded))
        CB.orthogonalize!(expanded,1)
        psi[i:end]=expanded
        CB.maxlinkdim(psi)<=policy.cap || error("QR gauge sweeps exceeded the configured exact bond bound")
    end
    stats!==nothing && (stats[]=(;max_discarded_weight=0.,sum_discarded_weight=0.,capped_stars=0,retries=0,
        measured=true,scope="exact_qr_no_projection"))
    psi
end

function evaluate(model,controls;full_stars,inverse_full_stars,block=32,gradient=true,diagnostics=Dict{String,Any}(),check=()->nothing,
        progress=(x)->nothing,on_forward=(args...)->nothing,phase_backend=:svd)
    phase_backend in (:svd,:qr) || throw(ArgumentError("phase_backend must be :svd or :qr"))
    cap=model.phase_policy.cap
    phase_backend===:qr && !CB.bond_settings(length(model.sites),cap,model.cutoff).exact &&
        error("QR evolution requires enough bond capacity for the graph")
    block>=1 || throw(ArgumentError("checkpoint block must be positive"))
    diagnostics["max_discarded"]=0.;diagnostics["maxlinkdim"]=0;diagnostics["capped"]=0
    function record(discard,dim,capped=0)
        diagnostics["max_discarded"]=max(diagnostics["max_discarded"],discard)
        diagnostics["maxlinkdim"]=max(diagnostics["maxlinkdim"],dim)
        diagnostics["capped"]+=capped
        isfinite(discard) && dim<=cap || error("invalid MPS truncation statistics")
        if phase_backend===:qr && (discard>1e-12 || capped!=0)
            error("full-capacity numerical exactness check failed")
        end
    end
    function checked_phase(stars,state;stats=nothing,kwargs...)
        ref=Ref{Any}();apply_phase=phase_backend===:qr ? exact_qr_phase_stars : CB.apply_phase_stars
        result=apply_phase(stars,state;stats=ref,kwargs...)
        record(ref[].max_discarded_weight,CB.maxlinkdim(result),ref[].capped_stars)
        stats!==nothing && (stats[]=ref[])
        result
    end
    function compress_costate!(state)
        errors=Float64[]
        CB.truncate!(state;maxdim=cap,cutoff=model.cutoff,
            callback=(;link,truncation_error)->push!(errors,truncation_error))
        record(maximum(errors;init=0.),CB.maxlinkdim(state))
        state
    end
    steps=size(controls,1)-1
    psi=checked_phase(model.half_stars,copy(model.initial);maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy)
    checkpoints=Dict{Int,CB.MPS}()
    gradient && (checkpoints[0]=deepcopy(psi))
    accuracy=NamedTuple[];started=time()
    for k in 1:steps
        check();right=Ref{Any}()
        U=CB.local_unitary((controls[k,:]+controls[k+1,:])/2,model.dt)
        psi=CB.apply_local_unitary(U,psi,model.sites)
        psi=checked_phase(k==steps ? model.half_stars : full_stars,psi;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy,stats=right)
        nrm=norm(psi);psi/=nrm
        push!(accuracy,(step=k,retained_norm=nrm,maxlinkdim=CB.maxlinkdim(psi),
            max_discarded_weight=right[].max_discarded_weight,
            sum_discarded_weight=right[].sum_discarded_weight,
            capped_stars=right[].capped_stars,retries=right[].retries))
        gradient && (k%block==0 || k==steps) && (checkpoints[k]=deepcopy(psi))
        (k==1 || k%10==0 || k==steps) && progress((phase="forward",step=k,steps,elapsed=time()-started,chi=CB.maxlinkdim(psi)))
    end
    diagnostics["checkpoint_count"]=length(checkpoints)
    value=real(CB.inner(psi',model.cost,psi))/real(CB.inner(psi,psi))
    # Persist the completed-forward candidate before an expensive/incomplete backward.
    on_forward(value,psi,accuracy,time()-started)
    gradient || return value,nothing,psi,accuracy
    # With a finite cap this adjoint does not differentiate the SVD projection.
    check()
    chi=CB.apply(model.cost,psi;alg="naive",truncate=false)
    compress_costate!(chi)
    chi=CB.add(chi,-value*psi;alg="directsum")
    compress_costate!(chi)
    gradient=zeros(size(controls));ends=sort(collect(keys(checkpoints)))
    for b in length(ends):-1:2
        first=ends[b-1]+1;last=ends[b]
        localstates=CB.MPS[];norms=Float64[];replay=copy(checkpoints[first-1])
        for k in first:last
            check()
            U=CB.local_unitary((controls[k,:]+controls[k+1,:])/2,model.dt)
            replay=CB.apply_local_unitary(U,replay,model.sites);push!(localstates,replay)
            replay=checked_phase(k==steps ? model.half_stars : full_stars,replay;
                maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy)
            nrm=norm(replay);push!(norms,nrm);replay/=nrm
        end
        for k in last:-1:first
            check();j=k-first+1;chi/=norms[j]
            chi=checked_phase(k==steps ? model.inverse_half_stars : inverse_full_stars,chi;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy)
            U,derivatives=CB.local_unitary((controls[k,:]+controls[k+1,:])/2,model.dt;derivatives=true)
            transition=local_transition_sum(chi,localstates[j],model.sites)
            for channel in 1:3
                D=derivatives[channel]*U'
                v=2real(sum(D .* transition))
                gradient[k,channel]+=v/2;gradient[k+1,channel]+=v/2
            end
            chi=CB.apply_local_unitary(U',chi,model.sites)
        end
        progress((phase="backward",step=first,steps,elapsed=time()-started,chi=CB.maxlinkdim(chi)))
        delete!(checkpoints,last)
    end
    value,gradient,psi,accuracy
end

end
