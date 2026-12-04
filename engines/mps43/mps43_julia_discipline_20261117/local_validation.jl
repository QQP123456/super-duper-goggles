using LinearAlgebra,Serialization,Statistics,CSV,DataFrames,InteractiveUtils,TOML
module Reference
include("../mps43_spectral_workspace_20261116/backend.jl")
end
include("backend.jl")
const B=Reference.SpectralBackend.BASE.CompactBackend.BASE
const C=LanguageBackend.BASE.CompactBackend.BASE
const BS=B.SmoothSpectralParts
const CS=C.SmoothSpectralParts
BLAS.set_num_threads(1);out=ARGS[1];mkpath(out)
archive="D:/Desktop/DATA/GRAPE/performance-archive-20261116/mps43-speed-20261116"
paths=vcat(sort(filter(p->startswith(basename(p),"local_case_")&&endswith(p,".jls"),readdir(joinpath(archive,"profile02");join=true))),[joinpath(archive,"capture-large01/local_case_1.jls")])
baseline_factor(A)=B.SmoothADPrepared.FactorCache.factor(()->svd(A),A)
candidate_factor(A)=C.SmoothADPrepared.FactorCache.factor(()->svd(A),A)
function exercise_cache(cache,ss,c)
    entries=isdefined(cache,:items) ? cache.items(ss.Parts) : Any[]
    first=cache.with_cache(:write,entries) do
        F=cache.factor(()->svd(c.A),c.A)
        parts=cache.memo(()->ss.compression_parts(c.A,F,c.side,c.cap,c.cutoff),ss.Parts,(:smooth,c.side,c.cap,c.cutoff),c.A)
        (;F,parts)
    end
    second=cache.with_cache(:read,entries) do
        F=cache.factor(()->error("SVD cache miss"),c.A)
        parts=cache.memo(()->error("parts cache miss"),ss.Parts,(:smooth,c.side,c.cap,c.cutoff),c.A)
        (;F,parts)
    end
    @assert first.F===second.F && first.parts===second.parts && all(isnothing,entries)
    (;entry_eltype=string(eltype(entries)),cache=cache.stats())
end
function batch(f,args,n)
    value=nothing
    for _ in 1:n;value=f(args...);end
    value
end
rows=NamedTuple[];raw=NamedTuple[]
for (case,path) in enumerate(paths)
    c=deserialize(path);A=copy(c.A);F=svd(A);args=(A,F,c.side,c.cap,c.cutoff)
    old=BS.compression_parts(args...);new=CS.compression_parts(args...)
    @assert isequal(old,new) && A==c.A
    preserved=deepcopy(new)
    CS.spectrum(F.S, max(1,c.cap÷2), c.cutoff)
    @assert isequal(preserved,new)
    oldcache=exercise_cache(B.SmoothADPrepared.FactorCache,BS,c)
    newcache=exercise_cache(C.SmoothADPrepared.FactorCache,CS,c)
    @assert newcache.entry_eltype!="Any"
    # Explicit warmup of each batch specialization is outside timed pairs.
    batch(BS.compression_parts,args,2);batch(CS.compression_parts,args,2)
    times=[Float64[],Float64[]];bytes=[Float64[],Float64[]]
    for rep in 1:9
        for method in (isodd(rep) ? (1,2) : (2,1))
            fn=method==1 ? BS.compression_parts : CS.compression_parts
            t=@timed batch(fn,args,32)
            push!(times[method],t.time/32);push!(bytes[method],t.bytes/32)
            push!(raw,(;case,rep,method=method==1 ? "selected" : "typed_workspace",seconds=t.time,bytes=t.bytes,gc=t.gctime))
        end
    end
    push!(rows,(;case,rows=size(A,1),cols=size(A,2),bitwise_equal=true,output_owned=true,
        old_median=median(times[1]),new_median=median(times[2]),old_bytes=median(bytes[1]),new_bytes=median(bytes[2]),wins=count(times[2].<times[1])))
    CSV.write(joinpath(out,"summary.csv"),DataFrame(rows));println(last(rows));flush(stdout)
end
workers=[Threads.@spawn begin
    CS.spectrum([3.,2.,1.],2,1e-6)
    pool=task_local_storage()[CS.SPECTRUM_KEY]
    (;id=objectid(pool),owned=pool.owner===current_task())
end for _ in 1:2]
values=fetch.(workers);@assert values[1].id!=values[2].id && all(v->v.owned,values)
CSV.write(joinpath(out,"raw.csv"),DataFrame(raw))
open(joinpath(out,"inference.txt"),"w") do io
    for fn in (baseline_factor,candidate_factor)
        println(io,"FUNCTION ",fn," return_types=",Base.return_types(fn,Tuple{Matrix{ComplexF64}}))
        code_warntype(io,fn,Tuple{Matrix{ComplexF64}};debuginfo=:source)
    end
    println(io,"SPECTRUM return_types=",Base.return_types(CS.spectrum,Tuple{Vector{Float64},Int,Float64}))
end
println("JULIA_LANGUAGE_LOCAL_PASS;7realcases;4032timedcalls;exact parts/cache/ownership/task checks")
