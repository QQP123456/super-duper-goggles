using LinearAlgebra,Serialization,CSV,DataFrames,ITensors,ITensorMPS,SHA,TOML
include("smooth_backend_ready.jl")
const SB=SmoothMPSBackendReady;const OUT=ARGS[1];mkpath(OUT)
const ARCHIVE="D:/Desktop/DATA/GRAPE/43atoms/failed-20261116/mps43-smooth-optimization-20261116/train"
atomic(p,x)=(serialize(p*".writing",x);mv(p*".writing",p;force=true))
BLAS.set_num_threads(1);cfg=deserialize(joinpath(ARCHIVE,"config.jls"));saved=deserialize(joinpath(ARCHIVE,"best_candidate.jls"))
@assert saved.id==29 && cfg.dt==.02 && cfg.cap==32 && cfg.cutoff==1e-6
identity=SB.source_identity();atomic(joinpath(OUT,"identity.jls"),identity)
timer=time();model=SB.build_model(cfg.positions,cfg.weights,cfg.edges,cfg.lambda;dt=cfg.dt,c6=cfg.c6,maxdim=cfg.maxdim,cap=cfg.cap,cutoff=cfg.cutoff)
model_seconds=time()-timer
trace=NamedTuple[];replay=NamedTuple[];fg_started=time()
t=@timed SB.evaluate(model,saved.physical151;gradient=true,block=cfg.block,replay_workers=cfg.replay_workers,
    canonical_qr=true,star_checkpoint=true,compression_trace=trace,replay_diagnostics=replay,progress=true,
    forward_callback=f->begin
        atomic(joinpath(OUT,"forward.jls"),f)
        open(joinpath(OUT,"forward_time.toml"),"w") do io;TOML.print(io,Dict("seconds_to_forward_callback"=>time()-fg_started));end
    end)
r=t.value;atomic(joinpath(OUT,"FG.jls"),r)
old=deepcopy(saved.r.state)
for i in eachindex(old);old[i]=replaceinds(old[i],siteind(old,i)=>siteind(r.state,i));end
fid=abs2(inner(old,r.state))/real(inner(old,old)*inner(r.state,r.state))
relative=norm(r.gradient-saved.r.gradient)/max(norm(saved.r.gradient),1e-15)
row=(cost=r.value,cost_difference=r.value-saved.r.value,gradient_relative=relative,
    gradient_maxabs=maximum(abs,r.gradient-saved.r.gradient),fidelity=fid,
    model_seconds,fg_seconds=t.time,allocated_bytes=t.bytes,gc_seconds=t.gctime,
    capped=sum(x.capped_stars for x in r.stats),max_discard=maximum(x.max_discarded_weight for x in r.stats),
    stats_equal=r.stats==saved.r.stats,replay_checks=sum(x.rank_checks for x in replay),
    rank_mismatches=sum(x.rank_mismatches for x in replay),max_tensor_error=maximum(x.tensor_error for x in replay),
    source_unchanged=identity==SB.source_identity(),
    factor_cache_hits=SB.SmoothADReady.FactorCache.stats().hits,factor_cache_misses=SB.SmoothADReady.FactorCache.stats().misses,
    factor_cache_stores=SB.SmoothADReady.FactorCache.stats().stores)
CSV.write(joinpath(OUT,"result.csv"),DataFrame([row]));CSV.write(joinpath(OUT,"replay.csv"),DataFrame(replay))
@assert abs(row.cost_difference)<=1e-9 && relative<=1e-7 && abs(fid-1)<=1e-9 && row.rank_mismatches==0 && row.max_tensor_error<=1e-10
println(row);flush(stdout)
