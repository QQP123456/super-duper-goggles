#!/usr/bin/env julia
# Scout larger 6-8 vertex non-UDG kernel graphs with UnitDiskMapping (weighted)
# targeting n_emb in [34, 46] and blockade subspace D in [500_000, 3_000_000]
# (4x - 12x larger than K23/C5!), finding BOTH:
#   - Topology 3 (large, WITH Turn/BranchFix gadgets)
#   - Topology 4 (large, WITHOUT Turn/BranchFix gadgets, or distinct gadget mix)
using Graphs, UnitDiskMapping, Printf, Random

function count_is_bounded(adj::Vector{Vector{Int}}, limit::Int)
    n = length(adj)
    # Bron-Kerbosch / branch-and-bound exact count with cap
    adj_mask = zeros(UInt64, n)
    for i in 1:n, j in adj[i]
        adj_mask[i] |= (UInt64(1) << (j - 1))
    end
    cnt = Ref(0)
    function dfs(idx::Int, forbid::UInt64)
        cnt[] > limit && return
        if idx > n
            cnt[] += 1
            return
        end
        # Exclude idx
        dfs(idx + 1, forbid)
        # Include idx if not forbidden
        if ((forbid >> (idx - 1)) & UInt64(1)) == 0
            dfs(idx + 1, forbid | adj_mask[idx])
        end
    end
    dfs(1, UInt64(0))
    return cnt[]
end

function inspect_candidate(name::String, n_in::Int, edges::Vector{Tuple{Int,Int}}, weights::Vector{Int})
    g = SimpleGraph(n_in)
    for (u, v) in edges; add_edge!(g, u, v); end
    res = map_graph(g; vertex_order=MinhThiTrick(), ruleset=UnitDiskMapping.crossing_ruleset_weighted)
    locs = [nd.loc for nd in res.grid_graph.nodes]
    n_emb = length(locs)
    if n_emb < 30 || n_emb > 52
        return nothing
    end
    adj = [Int[] for _ in 1:n_emb]
    for i in 1:(n_emb-1), j in (i+1):n_emb
        if hypot(locs[i][1]-locs[j][1], locs[i][2]-locs[j][2]) <= 1.55
            push!(adj[i], j); push!(adj[j], i)
        end
    end
    D = count_is_bounded(adj, 4_000_000)
    fams = Set{String}()
    for (gd, _, _) in res.mapping_history
        s = string(typeof(gd))
        for nm in ["Cross{false}", "Cross{true}", "TCon", "Turn", "WTurn", "BranchFix", "Branch", "TrivialTurn", "EndTurn"]
            if occursin(nm, s); push!(fams, nm); end
        end
    end
    @printf("  %-14s | n_in=%d m_in=%d -> n_emb=%2d, D=%9d%s | gadgets=%s\n",
            name, n_in, length(edges), n_emb, D, D > 4_000_000 ? "+" : "", join(sort(collect(fams)), ","))
    return (name=name, n_emb=n_emb, D=D, fams=fams)
end

println("=== Scouting 5-6 vertex non-UDG topologies targeting n_emb=32..46, D=0.4M..3.2M ===")
rng = MersenneTwister(20261281)
for (n_in, m_in, n_tr) in [(5, 7, 15), (5, 8, 15), (6, 6, 25), (6, 7, 30), (6, 9, 15), (6, 10, 15)]
    for trial in 1:n_tr
        g = erdos_renyi(n_in, m_in; rng=rng)
        is_connected(g) || continue
        es = [(src(e), dst(e)) for e in edges(g)]
        ws = [rand(rng, 2:7) for _ in 1:n_in]
        try
            r = inspect_candidate("ER$(n_in)m$(m_in)_t$(trial)", n_in, es, ws)
            if r !== nothing && r.n_emb >= 34 && r.D >= 400_000 && r.D <= 3_200_000
                println("    >>> HIT! edges=", es)
            end
        catch e
        end
    end
end
