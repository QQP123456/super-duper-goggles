# Task-local, per-star exact factorization reuse; never cross pulse/FG/state.
module FactorCache
using LinearAlgebra,Base.Threads
const KEY=gensym(:star_factor_cache)
const HITS=Atomic{Int}(0);const MISSES=Atomic{Int}(0);const STORES=Atomic{Int}(0)
const SVDType=SVD{ComplexF64,Float64,Matrix{ComplexF64},Vector{Float64}}
function with_cache(f,mode,items)
    old=get(task_local_storage(),KEY,nothing)
    task_local_storage(KEY,(;mode,items,index=Ref(0)))
    try;f();finally;task_local_storage(KEY,old);end
end
function factor(f,A)
    cache=get(task_local_storage(),KEY,nothing)
    (cache===nothing || eltype(A)!==ComplexF64) && return f()
    if cache.mode===:write
        F=f();push!(cache.items,(matrix=copy(A),factor=F,kind=:svd));atomic_add!(STORES,1)
        return F
    end
    cache.index[]+=1;i=cache.index[]
    if i<=length(cache.items)
        entry=cache.items[i]
        if entry.kind===:svd && size(A)==size(entry.matrix) && A==entry.matrix
            atomic_add!(HITS,1)
            return entry.factor::SVDType
        end
    end
    atomic_add!(MISSES,1);f()
end
function memo(f,::Type{T},kind,A) where T
    cache=get(task_local_storage(),KEY,nothing)
    cache===nothing && return f()::T
    if cache.mode===:write
        value=f()::T;push!(cache.items,(matrix=copy(A),kind,value));atomic_add!(STORES,1);return value
    end
    cache.index[]+=1;i=cache.index[]
    if i<=length(cache.items)
        entry=cache.items[i]
        if entry.kind==kind && size(A)==size(entry.matrix) && A==entry.matrix
            atomic_add!(HITS,1);return entry.value::T
        end
    end
    atomic_add!(MISSES,1);f()::T
end
stats()=(hits=HITS[],misses=MISSES[],stores=STORES[])
end
