using LinearAlgebra,Serialization,CSV,DataFrames,Statistics,ITensors,ITensorMPS
include("../smooth_mps_backend_v4_20261116.jl")
include("smooth_spectral_fast.jl")
include("smooth_spectral_factorized.jl")
include("smooth_spectral_parallel.jl")
const AD=SmoothMPSBackendV4.SmoothADV4
BLAS.set_num_threads(1);out=ARGS[1];mkpath(out);input=ARGS[2]
cases=sort(filter(p->startswith(basename(p),"local_case_")&&endswith(p,".jls"),readdir(input;join=true)))
isempty(cases) && error("no real local cases; do not substitute synthetic data")
function evaluate(fun,c)
    li=Index(size(c.A,1));ri=Index(size(c.A,2));t=AD.Tape()
    a=AD.leaf!(t,itensor(c.A,li,ri));F=svd(c.A)
    l,r=fun(t,a,c.A,F,[li],[ri],c.side,c.cap,c.cutoff)
    link=only(commoninds(t.values[l],t.values[r]))
    AD.accumulate!(t,l,itensor(c.dL,li,link));AD.accumulate!(t,r,itensor(c.dR,link,ri));AD.reverse!(t)
    array(t.bars[a],li,ri)
end
rows=NamedTuple[]
methods=[("v4",SmoothMPSBackendV4.SmoothSpectralV4.split_smooth!),
         ("cap_shortcut",SmoothSpectralFast.split_smooth!),
         ("factorized",SmoothSpectralFactorized.split_smooth!),
         ("local_parallel",SmoothSpectralParallel.split_smooth!)]
for path in cases
    c=deserialize(path);old=evaluate(methods[1][2],c)
    for (label,fun) in methods
        new=evaluate(fun,c);relative=norm(new-old)/max(norm(old),1e-15)
        @assert relative<=1e-10
        times=Float64[];bytes=Float64[]
        for rep in 1:3
            t=@timed evaluate(fun,c);push!(times,t.time);push!(bytes,t.bytes)
        end
        push!(rows,(case=basename(path),method=label,dimensions=string(size(c.A)),side=string(c.side),relative,
            median_seconds=median(times),min_seconds=minimum(times),max_seconds=maximum(times),allocated_bytes=median(bytes)))
    end
end
CSV.write(joinpath(out,"result.csv"),DataFrame(rows));println(rows)
