"""Readout only: samples and exact bitstring contractions, no propagation/gradient."""
module SavedMPSReadout
using ITensors,ITensorMPS,LinearAlgebra,Random,CSV,DataFrames,Serialization,TOML
export readout,probability
function probability(state,bits)
    length(bits)==length(state) || throw(DimensionMismatch("bits/state"))
    all(b->b in (0,1),bits) || throw(ArgumentError("binary bits required"))
    a=ITensor(1.)
    for i in eachindex(bits);a*=state[i]*onehot(siteind(state,i)=>bits[i]+1);end
    abs2(scalar(a))/real(inner(state,state))
end
function wilson(k,n)
    n==0 && return (NaN,NaN)
    z=1.959963984540054;p=k/n;d=1+z*z/n
    center=(p+z*z/(2n))/d;half=z*sqrt(p*(1-p)/n+z*z/(4n*n))/d
    center-half,center+half
end
function readout(state,order,weights,edges,out;shots=4096,seed=20261116,seconds=600.,state_id="saved_mps")
    mkpath(out);n=length(state)
    sort(collect(order))==collect(1:n) || error("order must be a permutation")
    length(weights)==n || throw(DimensionMismatch("weights/state"))
    abs(norm(state)-1)<=1e-8 || error("invalid saved norm")
    psi=deepcopy(state);orthogonalize!(psi,1);normalize!(psi)
    rng=MersenneTwister(seed);counts=Dict{String,Int}();samples=NamedTuple[];deadline=time()+seconds
    function save()
        CSV.write(joinpath(out,"samples.csv.writing"),DataFrame(samples))
        mv(joinpath(out,"samples.csv.writing"),joinpath(out,"samples.csv");force=true)
    end
    for shot in 1:shots
        time()>=deadline && break
        bits=zeros(Int,n);bits[order]=sample(rng,psi).-1
        key=join(bits);counts[key]=get(counts,key,0)+1
        independent=all(bits[i]*bits[j]==0 for (i,j) in edges)
        push!(samples,(;shot,bitstring=key,independent,weight=dot(weights,bits),state_id))
        shot%256==0 && save()
    end
    !isempty(samples) && save()
    observed=NamedTuple[]
    for (key,count) in counts
        bits=Int.(collect(key).-'0')
        push!(observed,(;bitstring=key,count,frequency=count/length(samples),weight=dot(weights,bits),
            independent=all(bits[i]*bits[j]==0 for (i,j) in edges),state_id))
    end
    raw=sort(observed;by=x->(-x.count,x.bitstring));raw=raw[1:min(10,end)]
    legal=sort(filter(x->x.independent,observed);by=x->(-x.weight,-x.count,x.bitstring));legal=legal[1:min(10,end)]
    probabilities=Dict{String,Float64}()
    for row in vcat(raw,legal)
        get!(probabilities,row.bitstring) do
            probability(psi,Int.(collect(row.bitstring).-'0')[order])
        end
    end
    raw=[merge(row,(raw_probability=probabilities[row.bitstring],)) for row in raw]
    legal=[merge(row,(raw_probability=probabilities[row.bitstring],)) for row in legal]
    !isempty(raw) && CSV.write(joinpath(out,"raw_observed_top10.csv"),DataFrame(raw))
    if !isempty(legal)
        CSV.write(joinpath(out,"top10_kernel_candidates.csv"),DataFrame(legal))
        write(joinpath(out,"kernel_solution.txt"),join(collect(legal[1].bitstring),"\n")*"\n")
    end
    k=count(x->x.independent,samples);lo,hi=wilson(k,length(samples))
    summary=Dict("state_id"=>state_id,"shots"=>length(samples),"requested_shots"=>shots,"feasible_samples"=>k,
        "feasible_frequency"=>isempty(samples) ? NaN : k/length(samples),"wilson95_low"=>lo,"wilson95_high"=>hi,
        "unique_observed"=>length(counts),"displayed_legal"=>length(legal),"seed"=>seed,
        "scope"=>"observed candidates only; direct probabilities belong to this approximate MPS; no classical repair")
    open(joinpath(out,"summary.toml"),"w") do io;TOML.print(io,summary);end
    (;summary,raw,legal)
end
end
if abspath(PROGRAM_FILE)==@__FILE__
    using Serialization
    saved=deserialize(ARGS[1]);out=ARGS[2]
    SavedMPSReadout.readout(saved.r.state,saved.order,saved.weights,saved.edges,out;state_id=abspath(ARGS[1]))
end
