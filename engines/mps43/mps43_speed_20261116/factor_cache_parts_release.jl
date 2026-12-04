"""Concrete per-star entries. Only completed replay entries are released."""
module FactorCache
using LinearAlgebra,Base.Threads
const KEY=gensym(:typed_star_factor_cache)
const HITS=Atomic{Int}(0);const MISSES=Atomic{Int}(0);const STORES=Atomic{Int}(0)
const MatrixC=Matrix{ComplexF64}
const SVDType=SVD{ComplexF64,Float64,MatrixC,Vector{Float64}}
struct SVDEntry
    matrix::MatrixC
    factor::SVDType
end
struct MemoEntry{P}
    matrix::MatrixC
    kind::Tuple{Symbol,Symbol,Int,Float64}
    value::P
end
mutable struct Frame{E}
    mode::Symbol
    items::Vector{E}
    index::Int
    owner::Task
end
items(::Type{P}) where P = Vector{Union{Nothing,SVDEntry,MemoEntry{P}}}()
function with_cache(f::F,mode,items::Vector{E}) where {F,E}
    old=get(task_local_storage(),KEY,nothing)
    task_local_storage(KEY,Frame{E}(mode,items,0,current_task()))
    try;f();finally;task_local_storage(KEY,old);end
end
function factor(f::F,A) where F
    cache=get(task_local_storage(),KEY,nothing)
    (cache===nothing || eltype(A)!==ComplexF64) && return f()
    cached_factor(cache,f,A)::SVDType
end
function cached_factor(cache::Frame,f::F,A) where F
    if cache.mode===:write
        result=f();push!(cache.items,SVDEntry(copy(A),result));atomic_add!(STORES,1)
        return result
    end
    cache.index+=1;i=cache.index
    if i<=length(cache.items)
        entry=cache.items[i]
        if entry isa SVDEntry && size(A)==size(entry.matrix) && A==entry.matrix
            atomic_add!(HITS,1);cache.items[i]=nothing;return entry.factor
        end
    end
    atomic_add!(MISSES,1);f()
end
function memo(f::F,::Type{P},kind,A) where {F,P}
    cache=get(task_local_storage(),KEY,nothing)
    cache===nothing && return f()::P
    cached_memo(cache,f,P,kind,A)::P
end
function cached_memo(cache::Frame,f::F,::Type{P},kind,A) where {F,P}
    if cache.mode===:write
        value=f()::P;push!(cache.items,MemoEntry(copy(A),kind,value));atomic_add!(STORES,1);return value
    end
    cache.index+=1;i=cache.index
    if i<=length(cache.items)
        entry=cache.items[i]
        if entry isa MemoEntry{P} && entry.kind==kind && size(A)==size(entry.matrix) && A==entry.matrix
            atomic_add!(HITS,1);cache.items[i]=nothing;return entry.value
        end
    end
    atomic_add!(MISSES,1);f()::P
end
stats()=(hits=HITS[],misses=MISSES[],stores=STORES[])
end
