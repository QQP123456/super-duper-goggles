using LinearAlgebra,Random,CSV,DataFrames
include("../smooth_spectral_compression_v4_20261116.jl")
include("smooth_spectral_fast.jl")
BLAS.set_num_threads(1);Random.seed!(20261116)
rows=NamedTuple[]
for n in (8,32,64,128),cap in (2,16,32),cutoff in (0.,1e-12,1e-6,.01)
    cap>=n && continue
    for shape in (:flat,:decay,:zero)
        s=shape===:flat ? sort(rand(n);rev=true) : shape===:decay ? exp.(-collect(range(0.,14.;length=n))) : zeros(n)
        old=SmoothSpectralV4.spectrum(s,cap,cutoff);new=SmoothSpectralFast.spectrum(s,cap,cutoff)
        err=maximum(maximum(abs,old[k].-new[k];init=0.) for k in 1:4)
        @assert err==0 && old[5]==new[5]
        push!(rows,(;n,cap,cutoff,shape=string(shape),maxabs=err))
    end
end
mkpath(ARGS[1]);CSV.write(joinpath(ARGS[1],"spectrum_equality.csv"),DataFrame(rows))
println("PASS spectrum bitwise: ",length(rows)," cases; unchanged derivative and tau")
