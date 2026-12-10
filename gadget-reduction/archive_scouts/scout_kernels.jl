using UnitDiskMapping
using Graphs
using Printf

# Exact independent set counter (blockade subspace dimension D) with 10s timeout
function count_mis_space(g::SimpleGraph, deadline::Float64)
    n = nv(g)
    adj = [Set{Int}(neighbors(g, v)) for v in 1:n]
    verts = collect(1:n)
    return _count_is(verts, adj, deadline)
end

function _connected_components(verts::Vector{Int}, adj::Vector{Set{Int}})
    vset = Set(verts)
    visited = Set{Int}()
    comps = Vector{Vector{Int}}()
    for v in verts
        v in visited && continue
        comp = Int[]
        stack = [v]
        push!(visited, v)
        while !isempty(stack)
            u = pop!(stack)
            push!(comp, u)
            for w in adj[u]
                if (w in vset) && !(w in visited)
                    push!(visited, w)
                    push!(stack, w)
                end
            end
        end
        push!(comps, comp)
    end
    return comps
end

function _count_is(verts::Vector{Int}, adj::Vector{Set{Int}}, deadline::Float64)::BigInt
    time() > deadline && error("TIMEOUT")
    isempty(verts) && return BigInt(1)
    length(verts) == 1 && return BigInt(2)

    comps = _connected_components(verts, adj)
    if length(comps) > 1
        prod = BigInt(1)
        for c in comps
            prod *= _count_is(c, adj, deadline)
        end
        return prod
    end

    # Single connected component of size >= 2
    vset = Set(verts)
    # Check for degree 1 vertex
    best_v = verts[1]
    best_deg = -1
    deg1_v = 0
    for v in verts
        d = count(w -> w in vset, adj[v])
        if d == 1 && deg1_v == 0
            deg1_v = v
        end
        if d > best_deg
            best_deg = d
            best_v = v
        end
    end

    if deg1_v != 0
        # v has unique neighbor u in vset
        u = first(w for w in adj[deg1_v] if w in vset)
        rem_no_uv = [x for x in verts if x != deg1_v && x != u]
        nu_set = Set(w for w in adj[u] if w in vset)
        push!(nu_set, u)
        rem_no_nu = [x for x in verts if !(x in nu_set)]
        return 2 * _count_is(rem_no_uv, adj, deadline) + _count_is(rem_no_nu, adj, deadline)
    end

    # Branch on max-degree vertex best_v: exclude best_v OR include best_v
    rem_excl = [x for x in verts if x != best_v]
    nv_set = Set(w for w in adj[best_v] if w in vset)
    push!(nv_set, best_v)
    rem_incl = [x for x in verts if !(x in nv_set)]
    return _count_is(rem_excl, adj, deadline) + _count_is(rem_incl, adj, deadline)
end

function make_graph(n::Int, edges::Vector{Tuple{Int,Int}})
    g = SimpleGraph(n)
    for (u, v) in edges
        add_edge!(g, u + 1, v + 1) # 0-based -> 1-based
    end
    return g
end

function run_one(name::String, n::Int, edges::Vector{Tuple{Int,Int}})
    g = make_graph(n, edges)
    for (mode_name, mode_obj) in [("Unweighted", nothing), ("Weighted", Weighted())]
        t0 = time()
        res = mode_obj === nothing ?
            UnitDiskMapping.map_graph(g; vertex_order=MinhThiTrick()) :
            UnitDiskMapping.map_graph(mode_obj, g; vertex_order=MinhThiTrick())
        gg = res.grid_graph
        g_emb, _ = UnitDiskMapping.graph_and_weights(gg)
        n_emb = nv(g_emb)
        m_emb = ne(g_emb)
        gsz = gg.size
        t_map = time() - t0

        dim_str = ""
        t_dim0 = time()
        try
            d = count_mis_space(g_emb, time() + 10.0)
            dim_str = string(d)
        catch e
            dim_str = "TIMEOUT(>10s)"
        end
        t_dim = time() - t_dim0
        @printf("%-15s %-10s n=%2d m=%2d -> n_emb=%3d m_emb=%3d grid=(%2d,%2d) D=%-12s (map=%.2fs, dim=%.2fs)\n",
                name, mode_name, n, ne(g), n_emb, m_emb, gsz[1], gsz[2], dim_str, t_map, t_dim)
        flush(stdout)
    end
end

candidates = [
    ("k23", 5, [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4)]),
    ("k33", 6, [(0,3),(0,4),(0,5),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5)]),
    ("k33_minus_e", 6, [(0,3),(0,4),(0,5),(1,3),(1,4),(1,5),(2,3),(2,4)]),
    ("k16", 7, [(0,1),(0,2),(0,3),(0,4),(0,5),(0,6)]),
    ("7v_m11_irred", 7, [(0,1),(0,2),(0,3),(1,2),(1,4),(2,5),(2,6),(3,4),(3,5),(4,6),(5,6)]),
    ("7v_m12_irred", 7, [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4),(0,5),(2,5),(4,5),(2,6),(3,6),(5,6)]),
    ("7v_m12_nok23", 7, [(0,1),(0,2),(0,3),(1,4),(1,5),(2,4),(2,6),(3,5),(3,6),(4,5),(4,6),(5,6)]),
    ("7v_m13_irred", 7, [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4),(1,5),(2,5),(4,5),(0,6),(2,6),(3,6),(5,6)]),
    ("8v_k23_ext", 8, [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4),(0,5),(2,5),(4,5),(2,6),(3,6),(5,6),(1,7),(3,7),(5,7)]),
    ("8v_k33_ext2", 8, [(0,3),(0,4),(0,5),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(0,6),(1,6),(3,6),(1,7),(2,7),(4,7),(6,7)]),
    ("petersen", 10, [(0,1),(1,2),(2,3),(3,4),(4,0),(5,7),(7,9),(9,6),(6,8),(8,5),(0,5),(1,6),(2,7),(3,8),(4,9)]),
]

for (name, n, edges) in candidates
    run_one(name, n, edges)
end
