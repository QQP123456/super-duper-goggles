using UnitDiskMapping
using Graphs
using Printf

function permute_iter(n::Int)
    # Generate all permutations of 1:n
    res = Vector{Vector{Int}}()
    a = collect(1:n)
    function gen(k)
        if k == 1
            push!(res, copy(a))
            return
        end
        for i in 1:k
            gen(k - 1)
            if isodd(k)
                a[1], a[k] = a[k], a[1]
            else
                a[i], a[k] = a[k], a[i]
            end
        end
    end
    gen(n)
    return res
end

function best_order(name::String, n::Int, edges::Vector{Tuple{Int,Int}}, mode_obj)
    g = SimpleGraph(n)
    for (u, v) in edges
        add_edge!(g, u + 1, v + 1)
    end
    best_n = 10^9
    best_m = 10^9
    best_ord = Int[]
    perms = n <= 6 ? permute_iter(n) : [vcat([1], collect(2:n)), vcat(collect(2:n), [1]), collect(1:n)]
    for ord in perms
        res = mode_obj === nothing ?
            UnitDiskMapping.map_graph(g; vertex_order=ord) :
            UnitDiskMapping.map_graph(mode_obj, g; vertex_order=ord)
        gg = res.grid_graph
        g_emb, _ = UnitDiskMapping.graph_and_weights(gg)
        ne_v = nv(g_emb)
        if ne_v < best_n || (ne_v == best_n && ne(g_emb) < best_m)
            best_n = ne_v
            best_m = ne(g_emb)
            best_ord = ord
        end
    end
    @printf("%-12s %-10s best n_emb=%3d m_emb=%3d order=%s\n",
            name, mode_obj === nothing ? "Unweighted" : "Weighted", best_n, best_m, string(best_ord))
end

best_order("k23", 5, [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4)], nothing)
best_order("k23", 5, [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4)], Weighted())
best_order("k33_minus_e", 6, [(0,3),(0,4),(0,5),(1,3),(1,4),(1,5),(2,3),(2,4)], Weighted())
best_order("k33", 6, [(0,3),(0,4),(0,5),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5)], Weighted())
