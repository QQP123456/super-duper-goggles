# Real saved43 high-rank two-interval kernels, not a new full optimization.
using LinearAlgebra,Serialization,ITensors,ITensorMPS,CSV,DataFrames
include("../smooth_mps_backend_v4_20261116.jl")
include("smooth_backend_allcached.jl")
BLAS.set_num_threads(1);out=ARGS[1];mkpath(out)
archive="D:/Desktop/DATA/GRAPE/43atoms/failed-20261116/mps43-smooth-optimization-20261116/train"
cfg=deserialize(joinpath(archive,"config.jls"));saved=deserialize(joinpath(archive,"best_candidate.jls"))
controls=repeat(saved.physical151[76:76,:],3,1)
backends=(SmoothMPSBackendV4,SmoothMPSBackendAllCached);models=Any[]
for backend in backends
    model=backend.build_model(cfg.positions,cfg.weights,cfg.edges,cfg.lambda;dt=cfg.dt,c6=cfg.c6,maxdim=32,cap=32,cutoff=1e-6)
    state=deepcopy(saved.r.state)
    for i in 1:43;state[i]=replaceinds(state[i],siteind(state,i)=>model.sites[i]);end
    orthogonalize!(state,1);normalize!(state)
    for i in 1:43;model.initial[i]=state[i];end
    push!(models,model)
end
function evaluate(j)
    trace=NamedTuple[];replay=NamedTuple[]
    r=backends[j].evaluate(models[j],controls;gradient=true,block=1,replay_workers=2,canonical_qr=true,star_checkpoint=true,
        compression_trace=trace,replay_diagnostics=replay)
    @assert all(z->z.rank_checks>0 && z.rank_mismatches==0 && z.tensor_error<=1e-10,replay)
    r
end
rows=NamedTuple[];reference=Ref{Any}(nothing)
for rep in 0:3
    for j in (isodd(rep) ? (2,1) : (1,2))
        GC.gc();t=@timed evaluate(j);r=t.value
        reference[]===nothing && (reference[]=r)
        relative=norm(r.gradient-reference[].gradient)/max(norm(reference[].gradient),1e-15)
        @assert abs(r.value-reference[].value)<=1e-9 && relative<=1e-7
        hits=SmoothMPSBackendAllCached.SmoothADAllCached.FactorCache.stats()
        push!(rows,(rep,method=j==1 ? "v4" : "exact_parts_cache",seconds=t.time,allocated_bytes=t.bytes,gc_seconds=t.gctime,
            cost=r.value,gradient_relative=relative,cache_hits=hits.hits,cache_misses=hits.misses,
            gc_threads=isdefined(Threads,:ngcthreads) ? Threads.ngcthreads() : -1))
        CSV.write(joinpath(out,"result.csv"),DataFrame(rows));println(last(rows));flush(stdout)
    end
end
