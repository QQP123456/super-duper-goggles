using LinearAlgebra,Serialization,CSV,DataFrames,TOML,SHA,Profile,ITensors,ITensorMPS
const ROOT=normpath(joinpath(@__DIR__,"../.."));const OUT=ARGS[1];mkpath(OUT)
include(joinpath(ROOT,"exp/smooth_mps_backend_v4_20261116.jl"))
const SB=SmoothMPSBackendV4
const ARCHIVE="D:/Desktop/DATA/GRAPE/43atoms/failed-20261116/mps43-smooth-optimization-20261116/train"
atomic(p,x)=(serialize(p*".writing",x);mv(p*".writing",p;force=true))
BLAS.set_num_threads(1)
cfg=deserialize(joinpath(ARCHIVE,"config.jls"));saved=deserialize(joinpath(ARCHIVE,"best_candidate.jls"))
@assert saved.identity==SB.source_identity()==cfg.identity && saved.hashes==cfg.hashes
@assert saved.id==29 && cfg.cap==32 && cfg.cutoff==1e-6 && cfg.dt==.02
identity=SB.source_identity();atomic(joinpath(OUT,"identity.jls"),identity)
# Replace only the isolated module method; capture actual forward and reverse
# matrices at step75. Numeric operation order is unaltered.
text=read(joinpath(ROOT,"exp/smooth_spectral_compression_v4_20261116.jl"),String)
start=findfirst("function split_smooth!",text);@assert start!==nothing
# Avoid brittle trailing-line slicing: extract before the final module end exactly.
method=text[first(start):first(findlast("\nend",text))-1]
marker="            dR=gr===nothing ? zero(R) : reshape(array(gr,link,ri...),size(R))"
@assert length(findall(marker,method))==1
method=replace(method,marker=>marker*"\n            capture_case(A,side,cap,cutoff,dL,dR,t.context)")
instrument="""
const CAPTURE_LOCK=ReentrantLock()
const CAPTURED=Set{Tuple{Symbol,Int,Int}}()
const CAPTURE_OUT=$(repr(OUT))
function capture_case(A,side,cap,cutoff,dL,dR,context)
    (context[1]==1 && length(A)>=4096) || return
    key=(side,size(A,1),size(A,2))
    lock(CAPTURE_LOCK) do
        (length(CAPTURED)>=6 || key in CAPTURED) && return
        push!(CAPTURED,key)
        Main.Serialization.serialize(joinpath(CAPTURE_OUT,"local_case_"*string(length(CAPTURED))*".jls"),(;A=copy(A),side,cap,cutoff,dL=copy(dL),dR=copy(dR),context))
    end
    nothing
end
"""*method
write(joinpath(OUT,"instrumented_spectral_method.jl"),instrument)
Base.include_string(SB.SmoothSpectralV4,instrument,joinpath(ROOT,"exp/smooth_spectral_compression_v4_20261116.jl"))
if get(ENV,"SPEED_CAPTURE_CHECK","0")=="1"
    SB.SmoothSpectralV4.capture_case(zeros(ComplexF64,2,2),:right,1,1e-6,zeros(ComplexF64,2,1),zeros(ComplexF64,1,2),(75,2,1,1,2))
    @assert isfile(joinpath(OUT,"local_case_1.jls"))
    println("CAPTURE_SCOPE_PASS; zero FG/forward");exit()
end
timer=time();model=SB.build_model(cfg.positions,cfg.weights,cfg.edges,cfg.lambda;dt=cfg.dt,c6=cfg.c6,maxdim=cfg.maxdim,cap=cfg.cap,cutoff=cfg.cutoff)
model_seconds=time()-timer
state=deepcopy(saved.r.state)
for i in 1:43;state[i]=replaceinds(state[i],siteind(state,i)=>model.sites[i]);end
orthogonalize!(state,1);normalize!(state)
for i in 1:43;model.initial[i]=state[i];end
controls=repeat(saved.physical151[76:76,:],3,1)
trace=NamedTuple[];replay=NamedTuple[]
println("HIGH_RANK_LOCAL_CAPTURE: savedstate two intervals, not ground-toT3 or optimization");flush(stdout)
timed=@timed SB.evaluate(model,controls;gradient=true,block=1,replay_workers=1,canonical_qr=true,star_checkpoint=true,
    compression_trace=trace,replay_diagnostics=replay,progress=true)
r=timed.value;atomic(joinpath(OUT,"FG.jls"),r)
row=(cost=r.value,cost_finite=isfinite(r.value),gradient_finite=all(isfinite,r.gradient),
    model_seconds,fg_seconds=timed.time,allocated_bytes=timed.bytes,gc_seconds=timed.gctime,
    replay_checks=sum(x.rank_checks for x in replay),rank_mismatches=sum(x.rank_mismatches for x in replay),
    max_tensor_error=maximum(x.tensor_error for x in replay),captured_cases=length(SB.SmoothSpectralV4.CAPTURED),
    source_unchanged=identity==SB.source_identity())
CSV.write(joinpath(OUT,"result.csv"),DataFrame([row]));CSV.write(joinpath(OUT,"replay.csv"),DataFrame(replay))
@assert row.cost_finite && row.gradient_finite && row.rank_mismatches==0 && row.captured_cases>0
println(row);flush(stdout)
