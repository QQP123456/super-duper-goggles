# Same numerical kernel as v1; replace only the measured shape-thrashing policy.
include("spectral_workspace.jl")
@eval SpectralWorkspace begin
    const MAX_PAYLOAD_BYTES=32*1024^2
    mutable struct BudgetPool
        owner::Task
        entries::Dict{Tuple{Int,Int},Scratch}
        order::Vector{Tuple{Int,Int}}
        bytes_payload::Int
        hits::Int
        misses::Int
        evictions::Int
        uncached::Int
    end
    function pool()
        storage=task_local_storage();value=get(storage,KEY,nothing)
        if value===nothing || value.owner!==current_task()
            value=BudgetPool(current_task(),Dict{Tuple{Int,Int},Scratch}(),Tuple{Int,Int}[],0,0,0,0,0)
            storage[KEY]=value
        end
        value::BudgetPool
    end
    function payload_bytes(m,n)
        p=min(m,n)
        16*(p*n+2p*p+m*p+(m>p ? m*p : 0)+(n>p ? p*n : 0))+16p
    end
    function workspace(m,n)
        cache=pool();key=(m,n)
        if haskey(cache.entries,key)
            cache.hits+=1;return cache.entries[key]
        end
        cache.misses+=1;bytes=payload_bytes(m,n)
        if bytes>MAX_PAYLOAD_BYTES
            cache.uncached+=1;return Scratch(m,n)
        end
        # FIFO only on misses: no linear recency scan in every small VJP.
        while cache.bytes_payload+bytes>MAX_PAYLOAD_BYTES
            victim=popfirst!(cache.order);delete!(cache.entries,victim)
            cache.bytes_payload-=payload_bytes(victim...);cache.evictions+=1
        end
        value=Scratch(m,n);cache.entries[key]=value;push!(cache.order,key)
        cache.bytes_payload+=bytes;value
    end
    function stats()
        cache=pool()
        (;hits=cache.hits,misses=cache.misses,evictions=cache.evictions,uncached=cache.uncached,
          shapes=length(cache.entries),bytes_payload=cache.bytes_payload,
          max_payload_bytes=MAX_PAYLOAD_BYTES,bytes_proxy=Base.summarysize(cache.entries))
    end
end
