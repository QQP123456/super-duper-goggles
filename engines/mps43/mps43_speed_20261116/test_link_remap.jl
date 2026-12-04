using ITensors,Random,CSV,DataFrames
include("link_remap.jl")
Random.seed!(20261116);out=ARGS[1];mkpath(out)
old=[Index(3,"old,$i") for i in 1:42];new=[Index(3,"new,$i") for i in 1:42];mapping=Dict(zip(old,new));rows=NamedTuple[]
for i in 1:43
    indices=Index[Index(2,"site,$i")]
    i>1 && push!(indices,old[i-1]);i<43 && push!(indices,old[i])
    A=random_itensor(ComplexF64,indices...)
    reference=replaceinds(A,old=>new);result=LinkRemap.apply(A,mapping)
    @assert inds(result)==inds(reference) && norm(result-reference)==0
    @assert norm(LinkRemap.apply(result,Dict(zip(new,old)))-A)==0
    @assert LinkRemap.apply(A,Dict{Index,Index}())===A
    push!(rows,(site=i,replaced_links=length(indices)-1,exact=true))
end
CSV.write(joinpath(out,"result.csv"),DataFrame(rows));println("PASS43site index maps + inverse + empty; zero propagation")
