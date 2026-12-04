# Eight FG calls on a saved high-rank43 state / two intervals, not fullT3.
using LinearAlgebra,Serialization,ITensors,ITensorMPS,CSV,DataFrames
module Reference
include("../mps43_speed_20261116/smooth_backend_merged.jl")
end
include("backend_budget.jl")
BLAS.set_num_threads(1);out=ARGS[1];mkpath(out)
for shape in ((4,2),(8,10),(64,64))
    scratch=SpectralBackend.SS.SpectralWorkspace.Scratch(shape...)
    @assert sum(sizeof(getfield(scratch,i)) for i in 1:fieldcount(typeof(scratch))) ==
        SpectralBackend.SS.SpectralWorkspace.payload_bytes(shape...)
end
archive="D:/Desktop/DATA/GRAPE/43atoms/failed-20261116/mps43-smooth-optimization-20261116/train"
cfg=deserialize(joinpath(archive,"config.jls"));saved=deserialize(joinpath(archive,"best_candidate.jls"))
controls=repeat(saved.physical151[76:76,:],3,1)
backends=(Reference.SmoothMPSBackendMerged,SpectralBackend);models=Any[]
for backend in backends
    model=backend.build_model(cfg.positions,cfg.weights,cfg.edges,cfg.lambda;
        dt=cfg.dt,c6=cfg.c6,maxdim=32,cap=32,cutoff=1e-6)
    state=deepcopy(saved.r.state)
    for i in eachindex(state)
        state[i]=replaceinds(state[i],siteind(state,i)=>model.sites[i])
    end
    orthogonalize!(state,1);normalize!(state)
    for i in eachindex(state);model.initial[i]=state[i];end
    push!(models,model)
end
function evaluate(j)
    trace=NamedTuple[];replay=NamedTuple[]
    r=backends[j].evaluate(models[j],controls;gradient=true,block=1,replay_workers=2,
        canonical_qr=true,star_checkpoint=true,compression_trace=trace,replay_diagnostics=replay)
    @assert all(z->z.rank_checks>0 && z.rank_mismatches==0 && z.tensor_error<=1e-10,replay)
    (;r,trace)
end
rows=NamedTuple[];reference=Ref{Any}(nothing)
for rep in 0:3
    for j in (isodd(rep) ? (2,1) : (1,2))
        GC.gc();t=@timed evaluate(j);r=t.value.r;trace=t.value.trace
        reference[]===nothing && (reference[]=t.value)
        old=reference[].r;relative=norm(r.gradient-old.gradient)/max(norm(old.gradient),1e-15)
        @assert abs(r.value-old.value)<=1e-9 && relative<=1e-7 && trace==reference[].trace && r.stats==old.stats
        counter=SpectralBackend.workspace_stats()
        push!(rows,(rep,method=j==1 ? "merged" : "workspace",seconds=t.time,
            allocated_bytes=t.bytes,gc_seconds=t.gctime,cost=r.value,gradient_relative=relative,
            gradient_maxabs=maximum(abs,r.gradient-old.gradient),trace_equal=trace==reference[].trace,
            workspace_hits=counter.hits,workspace_misses=counter.misses,evictions=counter.evictions,
            shapes=counter.shapes,workspace_bytes_proxy=counter.bytes_proxy,
            workspace_payload_bytes=counter.bytes_payload,uncached_workspaces=counter.uncached))
        CSV.write(joinpath(out,"result.csv"),DataFrame(rows));println(last(rows));flush(stdout)
    end
end
