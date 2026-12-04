"""Finite-MPS reverse mode through the actual SVD compression, with block replay.

Uses matrix-layer pullbacks vendored from MIT-licensed MatrixAlgebraKit. No
Hilbert-space vector/operator is formed. The derivative is for the selected
rank branch; it is not a derivative through discrete rank changes.
"""
module MPSSVDAD
using ITensors, ITensorMPS, LinearAlgebra, Serialization

module SVDPullbacks
using LinearAlgebra
const MatrixAlgebraKit = @__MODULE__
diagview(A::Diagonal) = A.diag
diagview(A::AbstractMatrix) = view(A, diagind(A))
zero!(A) = fill!(A, zero(eltype(A)))
inv_safe(x, atol) = abs(x) <= atol ? zero(x) : inv(x)
default_pullback_rank_atol(S) = 32eps(Float64)*max(maximum(abs,S;init=0.),1.)
default_pullback_gauge_atol(args...) = 1e-7
function project_antihermitian!(A)
    A .= (A .- A') ./ 2
    A
end
include("vendor/MatrixAlgebraKit/pullbacks.jl")
include("vendor/MatrixAlgebraKit/svd.jl")
uppertriangularind(A) = [i+(j-1)*size(A,1) for j in 2:size(A,2) for i in 1:min(j-1,size(A,1))]
lowertriangularind(A) = [j+(i-1)*size(A,1) for j in 2:size(A,2) for i in 1:min(j-1,size(A,1))]
include("vendor/MatrixAlgebraKit/qr.jl")
end

mutable struct Tape
    values::Vector{ITensor}
    bars::Vector{Union{Nothing,ITensor}}
    backwards::Vector{Function}
    active::BitVector
    recording::Bool
    svds::Int
    svd_fallbacks::Int
    discarded::Float64
    discarded_sum::Float64
    min_gap::Float64
    capped::Int
    retries::Int
    retained_norm::Float64
    canonical_qr::Bool
    compression_trace::Union{Nothing,Vector{NamedTuple}}
    fixed_ranks::Union{Nothing,Dict{NTuple{5,Int},Int}}
    context::NTuple{5,Int}
    split_pullback::Union{Nothing,Function}
    canonical_norm::Bool
    star_checkpoint::Bool
end
Tape(recording=true;canonical_qr=false,compression_trace=nothing,fixed_ranks=nothing,split_pullback=nothing,canonical_norm=false,star_checkpoint=false) = Tape(ITensor[],Union{Nothing,ITensor}[],Function[],BitVector(),recording,0,0,0.,0.,Inf,0,0,1.,canonical_qr,compression_trace,fixed_ranks,(0,0,0,0,0),split_pullback,canonical_norm,star_checkpoint)
# Diagnostic branch contract. Fix ranks, never singular vectors or projectors.
rank_plan(trace)=Dict(row.key=>row.rank for row in trace)

"""Modest nested parallelism; launch Julia with --threads=4 for two FD tasks."""
function configure_parallel!(;blas_threads=2)
    1<=blas_threads<=Sys.CPU_THREADS || throw(ArgumentError("invalid BLAS thread count"))
    BLAS.set_num_threads(blas_threads)
    (;julia_threads=Threads.nthreads(),blas_threads=BLAS.get_num_threads(),
      independent_workers=min(2,Threads.nthreads()))
end
function leaf!(t,A;active=true)
    push!(t.values,A);push!(t.bars,nothing);push!(t.active,active);length(t.values)
end
# A non-recording tape owns no VJP closures: only the current MPS must survive.
function compact_forward!(t,state)
    t.recording && return
    tensors=[t.values[id] for id in state]
    empty!(t.values);empty!(t.bars);empty!(t.active)
    state .= [leaf!(t,A) for A in tensors]
end
function accumulate!(t,i,A)
    t.bars[i] = t.bars[i] === nothing ? A : t.bars[i]+A
end
function multiply!(t,a,b)
    z=leaf!(t,t.values[a]*t.values[b];active=t.active[a]||t.active[b])
    t.recording && push!(t.backwards,()->begin
        g=t.bars[z];g===nothing && return
        t.active[a] && accumulate!(t,a,g*dag(t.values[b]))
        t.active[b] && accumulate!(t,b,dag(t.values[a])*g)
    end)
    z
end
function relabel!(t,a,old,new; conjugate=false)
    A=conjugate ? dag(t.values[a]) : t.values[a]
    z=leaf!(t,replaceinds(A,old=>new);active=t.active[a])
    t.recording && push!(t.backwards,()->begin
        g=t.bars[z];g===nothing && return
        g=replaceinds(g,new=>old)
        accumulate!(t,a,conjugate ? dag(g) : g)
    end)
    z
end

"""Split with full compact spectrum kept for VJP, including discarded directions."""
function split!(t,a,left; side=:left,maxdim=typemax(Int),cutoff=0.)
    A=t.values[a];li=collect(left);ri=collect(setdiff(inds(A),li))
    dl=prod(dim,li;init=1);dr=prod(dim,ri;init=1)
    matrix=reshape(array(A,li...,ri...),dl,dr)
    if t.canonical_qr && maxdim==typemax(Int) && cutoff==0.
        qr_result=qr_split!(t,a,matrix,li,ri,side)
        qr_result!==nothing && return qr_result
    end
    F=try
        svd(matrix;full=false)
    catch error
        error isa LinearAlgebra.LAPACKException && all(isfinite,matrix) || rethrow()
        # GESDD can fail on a finite, nearly rank-deficient matrix. GESVD is
        # a mature alternative for the same SVD, not a changed cutoff or rank.
        if haskey(ENV,"MPS_SVD_FAILURE_DIR")
            directory=ENV["MPS_SVD_FAILURE_DIR"];mkpath(directory)
            serialize(tempname(directory)*".jls",(;matrix,context=t.context,side,maxdim,cutoff))
        end
        result=svd(matrix;full=false,alg=LinearAlgebra.QRIteration())
        t.svd_fallbacks+=1
        @warn "SVD divide-and-conquer did not converge; QR iteration succeeded" context=t.context dimensions=size(matrix)
        result
    end
    s=F.S;p=length(s)
    r=p;total=sum(abs2,s);tail=0.
    while r>1 && tail+abs2(s[r])<=cutoff*total
        tail+=abs2(s[r]);r-=1
    end
    r=min(r,maxdim)
    compressing=maxdim!=typemax(Int)
    if compressing && t.fixed_ranks!==nothing
        r=t.fixed_ranks[t.context]
        1<=r<=min(p,maxdim) || error("fixed compression rank incompatible with local dimensions")
    end
    discarded=sum(abs2,@view s[r+1:end])/max(total,eps(Float64))
    if compressing && t.compression_trace!==nothing
        push!(t.compression_trace,(key=t.context,rank=r,capacity=p,ceiling=maxdim,
            retained=s[r],next=r<p ? s[r+1] : 0.,scale=maximum(s;init=0.),discarded))
    end
    t.svds+=1;t.discarded=max(t.discarded,discarded);t.discarded_sum+=discarded
    if r<p
        t.min_gap=min(t.min_gap,(s[r]-s[r+1])/max(s[1],eps(Float64)))
    end
    link=Index(r,"Link,svd_ad")
    U=F.U[:,1:r];V=F.Vt[1:r,:];S=Diagonal(s[1:r])
    L=side===:left ? U : U*S
    R=side===:left ? S*V : V
    l=leaf!(t,itensor(reshape(L,dim.(li)...,r),li...,link))
    z=leaf!(t,itensor(reshape(R,r,dim.(ri)...),link,ri...))
    if t.recording
        push!(t.backwards,()->begin
            gl=t.bars[l];gr=t.bars[z]
            gl===nothing && gr===nothing && return
            dL=gl===nothing ? zero(L) : reshape(array(gl,li...,link),dl,r)
            dR=gr===nothing ? zero(R) : reshape(array(gr,link,ri...),r,dr)
            if side===:left
                dU=dL;dS=Diagonal(real.(diag(dR*V')));dV=S*dR
            else
                dU=dL*S;dS=Diagonal(real.(diag(U'*dL)));dV=dR
            end
            dA=zeros(ComplexF64,dl,dr)
            if t.split_pullback!==nothing && compressing && r<p
                # Experimental seam: the forward/rank policy is unchanged.
                # A custom pullback must obey the same real-inner-product VJP.
                t.split_pullback(dA,matrix,F,side,dL,dR,r)
            else
                SVDPullbacks.svd_pullback!(dA,matrix,(F.U,Diagonal(s),F.Vt),(dU,dS,dV),1:r)
            end
            accumulate!(t,a,itensor(reshape(dA,dim.(li)...,dim.(ri)...),li...,ri...))
        end)
    end
    l,z
end

# Exact gauge movement only. True compression always uses the full-spectrum SVD
# above. Rank-deficient QR falls back to that SVD, never inverts a singular R.
function qr_split!(t,a,matrix,li,ri,side)
    B=side===:left ? matrix : Matrix(matrix')
    F=qr(B);p=min(size(B)...);Q=Matrix(F.Q)[:,1:p];R=Matrix(F.R)
    tol=eps(max(norm(R,Inf),eps(Float64)))^.75
    minimum(abs,diag(R))>tol || return nothing
    for k in 1:p
        phase=R[k,k]/abs(R[k,k]);Q[:,k].*=phase;R[k,:].*=conj(phase)
    end
    L,V=side===:left ? (Q,R) : (Matrix(R'),Matrix(Q'))
    link=Index(p,"Link,qr_ad")
    l=leaf!(t,itensor(reshape(L,dim.(li)...,p),li...,link))
    z=leaf!(t,itensor(reshape(V,p,dim.(ri)...),link,ri...))
    if t.recording
        push!(t.backwards,()->begin
            gl=t.bars[l];gr=t.bars[z];gl===nothing && gr===nothing && return
            dL=gl===nothing ? zero(L) : reshape(array(gl,li...,link),size(L))
            dV=gr===nothing ? zero(V) : reshape(array(gr,link,ri...),size(V))
            dQ,dR=side===:left ? (dL,dV) : (Matrix(dV'),Matrix(dL'))
            dB=zeros(ComplexF64,size(B))
            SVDPullbacks.qr_pullback!(dB,B,(Q,R),(dQ,dR);rank_atol=tol)
            dA=side===:left ? dB : Matrix(dB')
            accumulate!(t,a,itensor(reshape(dA,dim.(li)...,dim.(ri)...),li...,ri...))
        end)
    end
    l,z
end

function move_center!(t,state,center,target)
    while center<target
        left=setdiff(inds(t.values[state[center]]),inds(t.values[state[center+1]]))
        l,r=split!(t,state[center],left;side=:left)
        state[center]=l;state[center+1]=multiply!(t,r,state[center+1]);center+=1
    end
    while center>target
        left=intersect(inds(t.values[state[center]]),inds(t.values[state[center-1]]))
        l,r=split!(t,state[center],left;side=:right)
        state[center]=r;state[center-1]=multiply!(t,state[center-1],l);center-=1
    end
    center
end
function phases_eager!(t,state,center,stars,maxdim,cap,cutoff)
    n=length(state)
    for star in stars
        i=star.center
        step,phase,_,_,_=t.context
        attempt=0
        center=move_center!(t,state,center,i)
        current_dim=maximum((prod(dim,commoninds(t.values[state[j]],t.values[state[j+1]]);init=1)
                             for j in i:n-1);init=1)
        ceiling=min(cap,max(maxdim,current_dim))
        for j in i:n
            opnode=leaf!(t,star.mpo[j-i+1];active=false)
            z=multiply!(t,opnode,state[j])
            old=[s for s in inds(t.values[z]) if hastags(s,"Site") && plev(s)==1]
            state[j]=relabel!(t,z,old,noprime.(old))
        end
        # Exactly canonicalize the expanded suffix, then compress right-to-left,
        # the same sweep direction as ITensorMPS.truncate!.
        center=move_center!(t,state,i,n)
        expanded=copy(state)
        while true
            attempt+=1
            nv=length(t.values);nb=length(t.backwards)
            previous=(t.discarded,t.discarded_sum,t.min_gap)
            t.discarded=0.;t.discarded_sum=0.;t.min_gap=Inf
            state.=expanded
            for j in n:-1:i+1
                left=intersect(inds(t.values[state[j]]),inds(t.values[state[j-1]]))
                t.context=(step,phase,i,attempt,j)
                l,r=split!(t,state[j],left;side=:right,maxdim=ceiling,cutoff)
                state[j]=r;state[j-1]=multiply!(t,state[j-1],l)
            end
            local_worst=t.discarded
            if t.fixed_ranks===nothing ? (local_worst<=max(cutoff*1.01,1e-14) || ceiling>=cap) : !haskey(t.fixed_ranks,(step,phase,i,attempt+1,n))
                t.discarded=max(t.discarded,previous[1])
                t.discarded_sum+=previous[2];t.min_gap=min(t.min_gap,previous[3])
                t.capped+=local_worst>max(cutoff*1.01,1e-14)
                break
            end
            # Retry/rank selection is discrete; differentiate the selected branch.
            resize!(t.values,nv);resize!(t.bars,nv);resize!(t.active,nv);resize!(t.backwards,nb)
            t.discarded,t.discarded_sum,t.min_gap=previous
            ceiling=min(cap,2ceiling);t.retries+=1
        end
        center=i
    end
    center
end

"""Checkpoint inside a phase layer: retain star-boundary states, replay one VJP.

Forward gates, SVD/rank/retry choices are exactly the eager implementation.
This trades one extra star replay for avoiding a whole layer's simultaneous
factorization tapes. It does not change the compression derivative or cure its
conditioning. Inputs/outputs are immutable tensor-data references; replay tapes
live only inside the corresponding backward closure.
"""
function phases!(t,state,center,stars,maxdim,cap,cutoff)
    (!t.recording || !t.star_checkpoint) &&
        return phases_eager!(t,state,center,stars,maxdim,cap,cutoff)
    for star in stars
        input_ids=copy(state);input_state=[t.values[id] for id in input_ids]
        center_in=center;context_in=t.context
        f=Tape(false;canonical_qr=t.canonical_qr,compression_trace=t.compression_trace,
            fixed_ranks=t.fixed_ranks,canonical_norm=t.canonical_norm)
        f.context=context_in;ids=[leaf!(f,A) for A in input_state]
        center=phases_eager!(f,ids,center_in,(star,),maxdim,cap,cutoff)
        output_state=[f.values[id] for id in ids]
        state .= [leaf!(t,A) for A in output_state]
        t.svds+=f.svds;t.svd_fallbacks+=f.svd_fallbacks
        t.discarded=max(t.discarded,f.discarded);t.discarded_sum+=f.discarded_sum
        t.min_gap=min(t.min_gap,f.min_gap);t.capped+=f.capped;t.retries+=f.retries
        t.context=f.context
        let input_ids=input_ids,input_state=input_state,output_ids=copy(state),output_state=output_state,
            center_in=center_in,context_in=context_in,star=star
            push!(t.backwards,()->begin
                all(id->t.bars[id]===nothing,output_ids) && return
                replay=Tape(;canonical_qr=t.canonical_qr,fixed_ranks=t.fixed_ranks,
                    split_pullback=t.split_pullback,canonical_norm=t.canonical_norm)
                replay.context=context_in;inputs=[leaf!(replay,A) for A in input_state];outputs=copy(inputs)
                phases_eager!(replay,outputs,center_in,(star,),maxdim,cap,cutoff)
                oldlinks=Index[];newlinks=Index[]
                for j in 1:length(outputs)-1
                    append!(oldlinks,commoninds(output_state[j],output_state[j+1]))
                    append!(newlinks,commoninds(replay.values[outputs[j]],replay.values[outputs[j+1]]))
                end
                for j in eachindex(outputs)
                    bar=t.bars[output_ids[j]]
                    bar!==nothing && accumulate!(replay,outputs[j],replaceinds(bar,oldlinks=>newlinks))
                end
                reverse!(replay)
                for j in eachindex(inputs)
                    bar=replay.bars[inputs[j]]
                    bar!==nothing && accumulate!(t,input_ids[j],bar)
                end
            end)
        end
    end
    center
end
function expectation!(t,state,mpo=nothing)
    env=leaf!(t,ITensor(1.);active=false)
    for (j,a) in enumerate(state)
        A=t.values[a];old=collect(inds(A))
        new=mpo===nothing ? [hastags(s,"Link") ? prime(s) : s for s in old] : prime.(old)
        bra=relabel!(t,a,old,new;conjugate=true)
        env=multiply!(t,env,a)
        mpo!==nothing && (env=multiply!(t,env,leaf!(t,mpo[j];active=false)))
        env=multiply!(t,env,bra)
    end
    env
end
function normalize!(t,state,center)
    # phases!/move_center! maintain a mixed-canonical MPS. In that gauge the
    # norm is the Frobenius norm of its center (as in ITensorMPS.norm).
    # Opt-in until whole-trajectory qualification; network norm stays default.
    if t.canonical_norm
        a=state[center];indices=collect(inds(t.values[a]))
        bra=relabel!(t,a,indices,indices;conjugate=true)
        n2=multiply!(t,a,bra)
    else
        n2=expectation!(t,state)
    end
    value=real(scalar(t.values[n2]))
    scale=leaf!(t,ITensor(inv(sqrt(value))))
    t.recording && push!(t.backwards,()->begin
        g=t.bars[scale];g===nothing && return
        accumulate!(t,n2,ITensor(-.5value^(-1.5)*real(scalar(g))))
    end)
    state[center]=multiply!(t,state[center],scale)
    value
end
function reverse!(t)
    for back in Iterators.reverse(t.backwards);back();end
end

function steps!(t,state,center,m,controls,range,gradient)
    cap=m.phase_policy===nothing ? m.maxdim : m.phase_policy.cap
    for k in range
        t.context=(k,1,0,0,0)
        center=phases!(t,state,center,m.half_stars,m.maxdim,cap,m.cutoff)
        control=(controls[k,:]+controls[k+1,:])/2
        if t.recording
            U,derivatives=parentmodule(typeof(m)).local_unitary(control,m.dt;derivatives=true)
        else
            U=parentmodule(typeof(m)).local_unitary(control,m.dt);derivatives=nothing
        end
        for j in eachindex(state)
            gate=leaf!(t,itensor(U,prime(m.sites[j]),dag(m.sites[j])))
            if t.recording
                let gate=gate,j=j,k=k,derivatives=derivatives
                    push!(t.backwards,()->begin
                        g=t.bars[gate];g===nothing && return
                        G=Array(g,prime(m.sites[j]),dag(m.sites[j]))
                        for c in 1:3
                            v=real(dot(G,derivatives[c]))/2
                            gradient[k,c]+=v;gradient[k+1,c]+=v
                        end
                    end)
                end
            end
            z=multiply!(t,gate,state[j])
            state[j]=relabel!(t,z,[prime(m.sites[j])],[m.sites[j]])
        end
        t.context=(k,2,0,0,0)
        center=phases!(t,state,center,m.half_stars,m.maxdim,cap,m.cutoff)
        t.retained_norm=sqrt(normalize!(t,state,center))
        compact_forward!(t,state)
    end
    center
end

"""Checkpointed gradient of this SVD-compressed MPS forward (not inverse gates).

Block replay bounds the SVD tape; block=1 keeps only a single interval's tape.
Rank/retry decisions are recomputed deterministically with the same initial
ceiling/expansion policy. Derivatives are for the selected discrete branch.
"""
function evaluate(m,controls;gradient=true,block=1,progress=false,forward_callback=nothing,replay_workers=1,canonical_qr=false,compression_trace=nothing,fixed_ranks=nothing,replay_diagnostics=nothing,split_pullback=nothing,canonical_norm=false,star_checkpoint=false)
    replay_diagnostics!==nothing && compression_trace===nothing && (compression_trace=NamedTuple[])
    block>=1 || throw(ArgumentError("checkpoint block must be positive"))
    ranges=[a:min(a+block-1,size(controls,1)-1) for a in 1:block:size(controls,1)-1]
    state=deepcopy(collect(m.initial));center=1
    checkpoints=Union{Nothing,Tuple{Vector{ITensor},Int}}[];stats=NamedTuple[]
    for range in ranges
        gradient && push!(checkpoints,(copy(state),center))
        t=Tape(false;canonical_qr,compression_trace,fixed_ranks,split_pullback,canonical_norm,star_checkpoint);ids=[leaf!(t,A) for A in state]
        center=steps!(t,ids,center,m,controls,range,nothing)
        state=[t.values[id] for id in ids]
        push!(stats,(step=last(range),first_step=first(range),retained_norm=t.retained_norm,
            maxlinkdim=maxlinkdim(MPS(state)),max_discarded_weight=t.discarded,
            sum_discarded_weight=t.discarded_sum,capped_stars=t.capped,retries=t.retries,
            svds=t.svds,svd_fallbacks=t.svd_fallbacks,min_gap=t.min_gap))
        progress && (println("SVD-AD forward $(last(range))/$(size(controls,1)-1)");flush(stdout))
    end
    terminal=Tape(gradient);ids=[leaf!(terminal,A) for A in state]
    energy=expectation!(terminal,ids,m.cost);n2=expectation!(terminal,ids)
    den=real(scalar(terminal.values[n2]));value=real(scalar(terminal.values[energy]))/den
    result=MPS(state)
    forward_callback!==nothing && forward_callback((;value,state=result,stats))
    gradient || return (;value,state=result,stats)
    resources=(checkpoint_count=length(checkpoints),checkpoint_bytes_proxy=Base.summarysize(checkpoints),
               sampled_tape_bytes_proxy=0,tape_sample_scope="first reverse block only; object proxy, not RSS")
    accumulate!(terminal,energy,ITensor(1/den))
    accumulate!(terminal,n2,ITensor(-value/den));reverse!(terminal)
    bars=[terminal.bars[id] for id in ids];g=zeros(size(controls))
    # Checkpoint replays do not depend on incoming cotangents. Prefetch a bounded
    # number in parallel; reverse execution and gradient accumulation stay serial.
    function prepare_frame(b)
        local input_state,center,t,input,ids,replay_trace
        replay_trace=replay_diagnostics===nothing ? nothing : NamedTuple[]
        input_state,center=checkpoints[b];t=Tape(;canonical_qr,fixed_ranks,compression_trace=replay_trace,split_pullback,canonical_norm,star_checkpoint);input=[leaf!(t,A) for A in input_state];ids=copy(input)
        steps!(t,ids,center,m,controls,ranges[b],g)
        (;t,input,ids,replay_trace)
    end
    replay_workers>=1 || throw(ArgumentError("replay_workers must be positive"))
    pending=Dict{Int,Task}()
    depth=min(replay_workers,length(ranges),Threads.nthreads())
    if depth>1
        for b in length(ranges):-1:max(1,length(ranges)-depth+1)
            pending[b]=Threads.@spawn prepare_frame($b)
        end
    end
    forward_ranks=replay_diagnostics===nothing ? nothing : rank_plan(compression_trace)
    old_output=state
    for b in reverse(eachindex(ranges))
        # Every replay creates fresh ITensor link identities. Carry cotangents
        # across checkpoint boundaries by their left/right bond, not raw IDs.
        frame=depth>1 ? fetch(pop!(pending,b)) : prepare_frame(b)
        t,input,ids=frame.t,frame.input,frame.ids
        next=b-depth
        if b==length(ranges)
            resources=merge(resources,(sampled_tape_bytes_proxy=Base.summarysize(t),))
        end
        oldlinks=Index[];newlinks=Index[]
        for j in 1:length(ids)-1
            append!(oldlinks,commoninds(old_output[j],old_output[j+1]))
            append!(newlinks,commoninds(t.values[ids[j]],t.values[ids[j+1]]))
        end
        if replay_diagnostics!==nothing
            tensor_error=maximum(norm(replaceinds(t.values[ids[j]],newlinks=>oldlinks)-old_output[j])/max(norm(old_output[j]),1e-30) for j in eachindex(ids))
            rank_mismatches=count(row->get(forward_ranks,row.key,-1)!=row.rank,frame.replay_trace)
            push!(replay_diagnostics,(first_step=first(ranges[b]),tensor_error,rank_mismatches,
                max_boundary_cotangent=maximum(norm(bar) for bar in bars if bar!==nothing)))
        end
        for j in eachindex(ids)
            bars[j]!==nothing && accumulate!(t,ids[j],replaceinds(bars[j],oldlinks=>newlinks))
        end
        reverse!(t);bars=[t.bars[id] for id in input]
        old_output=checkpoints[b][1]
        checkpoints[b]=nothing
        # Release this large tape before scheduling another prefetch.
        frame=nothing;t=nothing;input=nothing;ids=nothing
        if depth>1 && next>=1
            pending[next]=Threads.@spawn prepare_frame($next)
        end
        progress && (println("SVD-AD backward $(first(ranges[b]))");flush(stdout))
    end
    (;value,gradient=g,state=result,stats,resources)
end
end
