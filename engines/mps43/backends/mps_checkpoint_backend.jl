# Experimental bounded-memory adapter; production propagation/gradient formulas reused.
include(joinpath(@__DIR__,"recovery_mps_backend.jl"))
const CB=RecoveryMPSBackend
using LinearAlgebra,Random

function checkpoint_evaluate(model,controls;block=11,check=()->nothing,
        progress=(x)->nothing,on_forward=(args...)->nothing)
    steps=size(controls,1)-1
    checkpoints=Dict(0=>deepcopy(model.initial));psi=copy(model.initial)
    accuracy=NamedTuple[];started=time()
    for k in 1:steps
        check();left=Ref{Any}();right=Ref{Any}()
        psi=CB.apply_phase_stars(model.half_stars,psi;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy,stats=left)
        U=CB.local_unitary((controls[k,:]+controls[k+1,:])/2,model.dt)
        psi=CB.apply_local_unitary(U,psi,model.sites)
        psi=CB.apply_phase_stars(model.half_stars,psi;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy,stats=right)
        nrm=norm(psi);psi/=nrm
        push!(accuracy,(step=k,retained_norm=nrm,maxlinkdim=CB.maxlinkdim(psi),
            max_discarded_weight=max(left[].max_discarded_weight,right[].max_discarded_weight),
            sum_discarded_weight=left[].sum_discarded_weight+right[].sum_discarded_weight,
            capped_stars=left[].capped_stars+right[].capped_stars,retries=left[].retries+right[].retries))
        (k%block==0 || k==steps) && (checkpoints[k]=deepcopy(psi))
        (k==1 || k%10==0 || k==steps) && progress((phase="forward",step=k,steps,elapsed=time()-started,chi=CB.maxlinkdim(psi)))
    end
    value=real(CB.inner(psi',model.cost,psi))/real(CB.inner(psi,psi))
    # Persist the completed-forward candidate before an expensive/incomplete backward.
    on_forward(value,psi,accuracy,time()-started)
    check();adjoint_dim=model.phase_policy===nothing ? model.maxdim : model.phase_policy.cap
    chi=CB.apply(model.cost,psi;alg="zipup",maxdim=2adjoint_dim,cutoff=model.cutoff/10,
        truncate_kwargs=(;maxdim=adjoint_dim,cutoff=model.cutoff))
    chi=CB.add(chi,-value*psi;alg="directsum")
    CB.truncate!(chi;maxdim=adjoint_dim,cutoff=model.cutoff)
    gradient=zeros(size(controls));ends=sort(collect(keys(checkpoints)))
    for b in length(ends):-1:2
        first=ends[b-1]+1;last=ends[b]
        localstates=CB.MPS[];norms=Float64[];replay=copy(checkpoints[first-1])
        for k in first:last
            check()
            replay=CB.apply_phase_stars(model.half_stars,replay;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy)
            U=CB.local_unitary((controls[k,:]+controls[k+1,:])/2,model.dt)
            replay=CB.apply_local_unitary(U,replay,model.sites);push!(localstates,replay)
            replay=CB.apply_phase_stars(model.half_stars,replay;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy)
            nrm=norm(replay);push!(norms,nrm);replay/=nrm
        end
        for k in last:-1:first
            check();j=k-first+1;chi/=norms[j]
            chi=CB.apply_phase_stars(model.inverse_half_stars,chi;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy)
            U,derivatives=CB.local_unitary((controls[k,:]+controls[k+1,:])/2,model.dt;derivatives=true)
            overlaps=[CB.inner(chi',op,localstates[j]) for op in model.controls]
            identity_overlap=CB.inner(chi,localstates[j])
            for channel in 1:3
                D=derivatives[channel]*U'
                v=2real(length(model.sites)*D[1,1]*identity_overlap+
                    (D[1,2]+D[2,1])*overlaps[1]+1im*(D[1,2]-D[2,1])*overlaps[2]+(D[2,2]-D[1,1])*overlaps[3])
                gradient[k,channel]+=v/2;gradient[k+1,channel]+=v/2
            end
            chi=CB.apply_local_unitary(U',chi,model.sites)
            chi=CB.apply_phase_stars(model.inverse_half_stars,chi;maxdim=model.maxdim,cutoff=model.cutoff,policy=model.phase_policy)
        end
        progress((phase="backward",step=first,steps,elapsed=time()-started,chi=CB.maxlinkdim(chi)))
        delete!(checkpoints,last)
    end
    value,gradient,psi,accuracy
end

function bitstring_probability(state,bits)
    a=CB.ITensor(1.)
    for i in eachindex(bits)
        a*=state[i]*CB.onehot(CB.siteind(state,i)=>bits[i]+1)
    end
    abs2(CB.scalar(a))/real(CB.inner(state,state))
end

function sample_candidates(state,order,weights,edges;shots=2048,seed=20261110,
        check=()->nothing,on_sample=(args...)->nothing,stop_requested=()->false)
    psi=deepcopy(state);CB.orthogonalize!(psi,1);psi/=norm(psi)
    rng=MersenneTwister(seed);counts=Dict{String,Int}();samples=NamedTuple[]
    for shot in 1:shots
        stop_requested() && break
        check();rcm=CB.sample(rng,psi).-1
        original=zeros(Int,length(order));original[order]=rcm
        key=join(original);counts[key]=get(counts,key,0)+1
        independent=all(original[i]*original[j]==0 for (i,j) in edges)
        weight=dot(weights,original)
        push!(samples,(shot,bitstring=key,independent,weight))
        shot%128==0 && on_sample(samples)
    end
    candidates=NamedTuple[]
    for (key,count) in counts
        bits=Int.(collect(key).- '0')
        all(bits[i]*bits[j]==0 for (i,j) in edges) || continue
        push!(candidates,(bitstring=key,weight=dot(weights,bits),count,frequency=count/length(samples),
            raw_probability=bitstring_probability(psi,bits[order])))
    end
    sort!(candidates;by=r->(-r.weight,-r.count,r.bitstring))
    samples,candidates[1:min(10,length(candidates))]
end
