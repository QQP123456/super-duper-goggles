module LinkRemap
using ITensors
# Replace only the 0-2 relevant link indices of one site tensor, rather than
# passing all42 MPS bonds through replaceinds for every tensor/pullback.
function apply(A,mapping)
    pairs=Pair{Index,Index}[]
    for index in inds(A)
        replacement=get(mapping,index,index)
        replacement==index || push!(pairs,index=>replacement)
    end
    isempty(pairs) ? A : replaceinds(A,pairs...)
end
end
