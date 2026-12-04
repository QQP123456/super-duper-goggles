using LinearAlgebra,Serialization,Statistics,CSV,DataFrames,TOML,SHA
include("../mps43_speed_20261116/smooth_backend_merged.jl")
include("spectral_workspace_budget.jl")
const B=SmoothMPSBackendMerged
const SS=B.CompactBackend.BASE.SmoothSpectralParts
BLAS.set_num_threads(1)
out=ARGS[1];mkpath(out)
archive="D:/Desktop/DATA/GRAPE/performance-archive-20261116/mps43-speed-20261116"
paths=vcat(sort(filter(p->startswith(basename(p),"local_case_")&&endswith(p,".jls"),readdir(joinpath(archive,"profile02");join=true))),
    [joinpath(archive,"capture-large01/local_case_1.jls")])
project=Base.active_project();manifest=Base.project_file_manifest_path(project)
open(joinpath(out,"environment.toml"),"w") do io
    TOML.print(io,Dict("julia_version"=>string(VERSION),"threads"=>Threads.nthreads(),"blas_threads"=>BLAS.get_num_threads(),
        "files"=>Dict(p=>bytes2hex(sha256(read(p))) for p in (project,manifest) if p!==nothing&&isfile(p))))
end
function args_for(c)
    F=svd(c.A);parts=SS.compression_parts(c.A,F,c.side,c.cap,c.cutoff)
    Z=c.side===:right ? c.dL*parts.Q' : parts.Q*c.dR
    (F,Z,parts.g,parts.gs,parts.gt,parts.dt,parts.tau)
end
function batch(f,args,n)
    value=nothing
    for _ in 1:n;value=f(args...);end
    value
end
raw=NamedTuple[];summary=NamedTuple[];ownership=NamedTuple[]
for (case,path) in enumerate(paths)
    c=deserialize(path);args=args_for(c)
    F,Z,g,gs,gt,dt,tau=args
    snapshots=map(copy,(F.U,F.S,F.Vt,Z,g,gs,gt,dt))
    baseline=SS.spectral_pullback(args...);candidate=SpectralWorkspace.pullback(args...)
    relative=norm(candidate-baseline)/max(norm(baseline),1e-30)
    absolute=maximum(abs,candidate-baseline)
    @assert relative<=1e-10
    # Returned results must remain owned after the next call reuses scratch.
    preserved=copy(candidate)
    SpectralWorkspace.pullback(F,2Z,g,gs,gt,dt,tau)
    @assert candidate==preserved
    @assert all(a==b for (a,b) in zip(snapshots,(F.U,F.S,F.Vt,Z,g,gs,gt,dt)))
    workers=[Threads.@spawn begin
        value=SpectralWorkspace.pullback(args...)
        (value,objectid(SpectralWorkspace.pool()),SpectralWorkspace.pool().owner===current_task())
    end for _ in 1:2]
    values=fetch.(workers)
    @assert values[1][2]!=values[2][2] && all(v->v[3],values)
    @assert all(v->norm(v[1]-baseline)/max(norm(baseline),1e-30)<=1e-10,values)
    push!(ownership,(;case,input_unchanged=true,output_owned=true,task_isolated=true))
    times=[Float64[],Float64[]];alloc=[Float64[],Float64[]]
    for rep in 1:9
        for method in (isodd(rep) ? (1,2) : (2,1))
            f=method==1 ? SS.spectral_pullback : SpectralWorkspace.pullback
            t=@timed batch(f,args,32)
            push!(times[method],t.time/32);push!(alloc[method],t.bytes/32)
            push!(raw,(;case,rep,method=method==1 ? "baseline" : "workspace",batch=32,
                seconds=t.time,allocated_bytes=t.bytes,gc_seconds=t.gctime,relative,absolute))
        end
    end
    push!(summary,(;case,path,sha256=bytes2hex(sha256(read(path))),rows=size(Z,1),cols=size(Z,2),
        relative,absolute,baseline_median=median(times[1]),workspace_median=median(times[2]),
        baseline_bytes=median(alloc[1]),workspace_bytes=median(alloc[2]),
        paired_wins=count(times[2].<times[1]),gain=median(times[1])/median(times[2])))
    CSV.write(joinpath(out,"summary.csv"),DataFrame(summary));println(last(summary));flush(stdout)
end
for n in 1:10;SpectralWorkspace.workspace(n,n+1);end
# Force one eviction without any propagation or large-Hilbert representation.
SpectralWorkspace.workspace(1024,512)
SpectralWorkspace.workspace(1024,513)
@assert SpectralWorkspace.stats().bytes_payload<=SpectralWorkspace.MAX_PAYLOAD_BYTES
@assert SpectralWorkspace.stats().evictions>0
CSV.write(joinpath(out,"raw.csv"),DataFrame(raw))
CSV.write(joinpath(out,"ownership.csv"),DataFrame(ownership))
open(joinpath(out,"workspace.toml"),"w") do io
    TOML.print(io,Dict(string(k)=>v for (k,v) in pairs(SpectralWorkspace.stats())))
end
@assert length(summary)==7 && length(raw)==126
println("LOCAL_BUDGET_WORKSPACE_PASS; 7realcases/4032timedkernels; input/output/task/cache guards passed")
