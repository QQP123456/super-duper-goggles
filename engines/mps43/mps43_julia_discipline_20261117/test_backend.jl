using LinearAlgebra,Serialization,CSV,DataFrames,ITensors,ITensorMPS
include("backend.jl")
const SB=LanguageBackend
BLAS.set_num_threads(1);out=ARGS[1];mkpath(out)
reg=deserialize(joinpath(@__DIR__,"../../reports/smooth-backend-wiring-20261116/registered.jls"))
old=deserialize("D:/Desktop/DATA/GRAPE/performance-archive-20261116/mps43-merge-20261116/n4/FG.jls")
physical=reg.R*(reg.S.*reg.X)
model=SB.build_model(reg.positions,reg.weights,reg.edges,reg.lambda;
    dt=reg.dt,c6=reg.c6,maxdim=reg.maxdim,cap=reg.cap,cutoff=reg.cutoff)
identity=SB.source_identity();trace=NamedTuple[];replay=NamedTuple[]
r=SB.evaluate(model,physical;gradient=true,block=reg.block,replay_workers=1,
    canonical_qr=true,star_checkpoint=true,compression_trace=trace,replay_diagnostics=replay)
state=deepcopy(old.state)
for i in eachindex(state)
    state[i]=replaceinds(state[i],siteind(state,i)=>siteind(r.state,i))
end
fidelity=abs2(inner(state,r.state))/real(inner(state,state)*inner(r.state,r.state))
counter=SB.workspace_stats()
row=(cost_difference=r.value-old.value,gradient_maxabs=maximum(abs,r.gradient-old.gradient),
    gradient_relative=norm(r.gradient-old.gradient)/max(norm(old.gradient),1e-15),
    fidelity,stats_equal=r.stats==old.stats,workspace_hits=counter.hits,workspace_misses=counter.misses,
    shapes=counter.shapes,replay_checks=sum(x.rank_checks for x in replay),
    rank_mismatches=sum(x.rank_mismatches for x in replay),
    max_tensor_error=maximum(x.tensor_error for x in replay),source_unchanged=identity==SB.source_identity())
CSV.write(joinpath(out,"result.csv"),DataFrame([row]));serialize(joinpath(out,"FG.jls"),r)
@assert row.cost_difference==0 && row.gradient_relative<=1e-10 && abs(fidelity-1)<=1e-12 && row.stats_equal
@assert row.workspace_hits>0 && row.workspace_misses>0 && row.shapes<=8
@assert row.replay_checks>0 && row.rank_mismatches==0 && row.max_tensor_error<=1e-10 && row.source_unchanged
println(row)

include("audit_reflection.jl")
audit_reflection(out,LanguageBackend)
