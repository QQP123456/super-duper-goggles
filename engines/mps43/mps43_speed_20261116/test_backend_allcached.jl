using LinearAlgebra,Serialization,CSV,DataFrames,ITensors,ITensorMPS
include("../smooth_mps_backend_v4_20261116.jl")
include("smooth_backend_allcached.jl")
BLAS.set_num_threads(1);out=ARGS[1];mkpath(out)
reg=deserialize(joinpath(@__DIR__,"../../reports/smooth-backend-wiring-20261116/registered.jls"))
physical=reg.R*(reg.S.*reg.X)
results=Any[];traces=Any[]
for backend in (SmoothMPSBackendV4,SmoothMPSBackendAllCached)
    model=backend.build_model(reg.positions,reg.weights,reg.edges,reg.lambda;dt=reg.dt,c6=reg.c6,maxdim=reg.maxdim,cap=reg.cap,cutoff=reg.cutoff)
    trace=NamedTuple[];replay=NamedTuple[]
    r=backend.evaluate(model,physical;gradient=true,block=reg.block,replay_workers=1,
        canonical_qr=true,star_checkpoint=true,compression_trace=trace,replay_diagnostics=replay)
    @assert all(x->x.rank_checks>0&&x.rank_mismatches==0&&x.tensor_error<=1e-10,replay)
    push!(results,r);push!(traces,trace)
end
old,new=results;state=deepcopy(old.state)
for i in 1:length(state);state[i]=replaceinds(state[i],siteind(state,i)=>siteind(new.state,i));end
fidelity=abs2(inner(state,new.state))/real(inner(state,state)*inner(new.state,new.state))
row=(cost_difference=new.value-old.value,gradient_maxabs=maximum(abs,new.gradient-old.gradient),
    gradient_relative=norm(new.gradient-old.gradient)/max(norm(old.gradient),1e-15),fidelity,
    trace_equal=traces[1]==traces[2],capped=sum(x.capped_stars for x in new.stats))
CSV.write(joinpath(out,"result.csv"),DataFrame([row]));serialize(joinpath(out,"both.jls"),(;old,new))
@assert abs(row.cost_difference)<=1e-12 && row.gradient_relative<=1e-10 && row.trace_equal && abs(fidelity-1)<=1e-12
println(row)

println("CACHE_STATS ",SmoothMPSBackendAllCached.SmoothADAllCached.FactorCache.stats())
@assert SmoothMPSBackendAllCached.SmoothADAllCached.FactorCache.stats().hits>0
