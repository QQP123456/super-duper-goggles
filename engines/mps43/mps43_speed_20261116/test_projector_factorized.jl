using LinearAlgebra,Random,CSV,DataFrames
include("../smooth_spectral_compression_v4_20261116.jl")
include("factorized_projector.jl")
Random.seed!(20261116);BLAS.set_num_threads(1);out=ARGS[1];mkpath(out);rows=NamedTuple[]
for dims in ((7,5),(5,8),(64,128),(128,64),(64,64)),side in (:left,:right)
    A=randn(ComplexF64,dims...);F=svd(A);p=length(F.S)
    for r in unique([2,min(32,p),p])
        W=side===:right ? F.V : F.U;dY=randn(ComplexF64,size(W,1),r)
        pivots=randperm(size(W,1))[1:r]
        Delta=zeros(ComplexF64,size(W,1),size(W,1));Delta[:,pivots].+=dY;Delta=(Delta+Delta')/2
        old=SmoothSpectralV4.chart_projector_pullback(A,F,r,Delta,side)
        new=FactorizedProjector.pullback(A,F,r,dY,pivots,side)
        err=norm(new-old)/max(norm(old),1.)
        @assert err<=1e-10
        push!(rows,(;dimensions=string(dims),side=string(side),r,relative_or_absolute=err))
    end
end
CSV.write(joinpath(out,"result.csv"),DataFrame(rows));println("PASS ",length(rows)," full/thin/projected cases max=",maximum(x.relative_or_absolute for x in rows))
