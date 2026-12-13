using UnitDiskMapping, Graphs, Random, Printf, Serialization

const DATA_80S_ROOT = raw"D:\Desktop\DATA\gadget-runs\runs_80S_safe"
const C6_80S_MHz = 4161714.2
const A_80S_UM = 6.50
const D_END_MHz = 20.0

function count_is_cap(n::Int, adj_mask::Vector{UInt64}, limit::Int)
    cnt = Ref(0)
    function dfs(idx::Int, cur::UInt64)
        cnt[] > limit && return
        if idx > n; cnt[] += 1; return; end
        dfs(idx + 1, cur)
        if (cur & adj_mask[idx]) == 0
            dfs(idx + 1, cur | (UInt64(1) << (idx - 1)))
        end
    end
    dfs(1, UInt64(0))
    return cnt[]
end

function check_gs_80S(n::Int, locs, adj_mask::Vector{UInt64}, emb_w::Vector{Int})
    max_w = Float64(maximum(emb_w))
    w_tilde = Float64.(emb_w) ./ max_w
    V_pair = zeros(Float64, n, n)
    for i in 1:(n-1), j in (i+1):n
        if ((adj_mask[i] >> (j - 1)) & UInt64(1)) == 0
            dx = (locs[i][1] - locs[j][1]) * A_80S_UM
            dy = (locs[i][2] - locs[j][2]) * A_80S_UM
            r2 = dx*dx + dy*dy
            V_pair[i, j] = C6_80S_MHz / (r2 * r2 * r2)
        end
    end
    opt_w = Ref(-1); n_opt = Ref(0); best_E = Ref(Inf); second_E = Ref(Inf); best_w_E = Ref(-1)
    function dfs(idx::Int, cur::UInt64, w::Int, wt_sum::Float64, v_sum::Float64)
        if idx > n
            if w > opt_w[]; opt_w[] = w; n_opt[] = 1
            elseif w == opt_w[]; n_opt[] += 1; end
            E = v_sum - D_END_MHz * wt_sum
            if E < best_E[]; second_E[] = best_E[]; best_E[] = E; best_w_E[] = w
            elseif E < second_E[]; second_E[] = E; end
            return
        end
        dfs(idx + 1, cur, w, wt_sum, v_sum)
        if (cur & adj_mask[idx]) == 0
            dv = 0.0; tmp = cur
            while tmp != 0
                i = trailing_zeros(tmp) + 1
                @inbounds dv += V_pair[i, idx]
                tmp &= tmp - UInt64(1)
            end
            dfs(idx + 1, cur | (UInt64(1) << (idx - 1)), w + emb_w[idx], wt_sum + w_tilde[idx], v_sum + dv)
        end
    end
    dfs(1, UInt64(0), 0, 0.0, 0.0)
    return (best_w_E[] == opt_w[]) && (n_opt[] == 1), second_E[] - best_E[], opt_w[]
end

function export_topo(out_dir::String, res, locs, emb_w, center_atoms_0, n_in, edges, in_w)
    mkpath(out_dir)
    n_emb = length(locs)
    open(joinpath(out_dir, "kernel_emb.coords.csv"), "w") do io
        println(io, "id,x,y,weight")
        for i in 1:n_emb
            @printf(io, "%d,%.1f,%.1f,%d\n", i - 1, Float64(locs[i][1]), Float64(locs[i][2]), emb_w[i])
        end
    end
    c_str = "[" * join(string.(center_atoms_0), ", ") * "]"
    w_str = "[" * join(string.(in_w), ", ") * "]"
    open(joinpath(out_dir, "kernel_emb.json"), "w") do io
        println(io, "{\"center_atoms\": $c_str, \"in_weights\": $w_str, \"n_emb\": $n_emb, \"n_in\": $n_in, \"rb\": 1.5, \"vertex_order\": \"MinhThiTrick\"}")
    end
    serialize(joinpath(out_dir, "kernel_emb.mapping.jls"), res)
    println("  >>> EXPORTED: $out_dir (n_emb=$n_emb)")
end

# Notice: K23/C5 used DanglingLeg post-pruning! Check all 5-vertex connected graphs (only 21 non-isomorphic!)
# AND 6-vertex graphs with n_emb in 26..37 and D in 300k..3.5M!
function run_find()
    rng = MersenneTwister(20261333)
    best_turn = nothing
    best_noturn = nothing
    seen_sigs = Set{Tuple{Int,Int,Int}}()

    for (n_in, m_in, n_tr) in [(5, 5, 40), (5, 6, 80), (5, 7, 60), (6, 5, 40), (6, 6, 60)]
        for t in 1:n_tr
            g = erdos_renyi(n_in, m_in; rng=rng)
            is_connected(g) || continue
            res = map_graph(Weighted(), g; vertex_order=MinhThiTrick())
            nodes = res.grid_graph.nodes
            n_emb = length(nodes)
            (n_emb < 28 || n_emb > 37) && continue
            locs = [(Float64(nd.loc[1]), Float64(nd.loc[2])) for nd in nodes]
            adj = zeros(UInt64, n_emb)
            m_emb = 0
            for i in 1:(n_emb-1), j in (i+1):n_emb
                if hypot(locs[i][1]-locs[j][1], locs[i][2]-locs[j][2]) <= 1.55
                    adj[i] |= UInt64(1) << (j-1); adj[j] |= UInt64(1) << (i-1); m_emb += 1
                end
            end
            D = count_is_cap(n_emb, adj, 3_500_000)
            (D < 300_000 || D > 3_500_000) && continue
            sig = (n_emb, m_emb, D)
            sig in seen_sigs && continue
            push!(seen_sigs, sig)

            in_w = [rand(rng, 2:6) for _ in 1:n_in]
            max_w = maximum(in_w)
            raw_w = map_weights(res, Float64.(in_w) ./ (2.0 * max_w))
            emb_w = round.(Int, raw_w .* (2 * max_w))
            gs_ok, gap, opt_w = check_gs_80S(n_emb, locs, adj, emb_w)
            fams = Set{String}()
            for (gd, _, _) in res.mapping_history
                s = string(typeof(gd))
                for fnm in ["Cross{false}", "Cross{true}", "TCon", "Turn", "WTurn", "BranchFix", "Branch", "TrivialTurn", "EndTurn"]
                    if occursin(fnm, s); push!(fams, fnm); end
                end
            end
            has_turn = any(x -> x in fams, ["Turn", "WTurn", "BranchFix"])
            @printf("  [CAND] N%dM%d_t%2d | n_emb=%2d m_emb=%2d D=%9d (%.2fM, VRAM=%.2fGB) | gs=%-5s gap=%4.2f | turn=%-5s | %s\n",
                    n_in, m_in, t, n_emb, m_emb, D, D/1e6, 81*D*16/1e9, string(gs_ok), gap, string(has_turn), join(sort(collect(fams)), ","))
            flush(stdout)
            if gs_ok && gap >= 0.15
                centers = UnitDiskMapping.trace_centers(res)
                site_idx = Dict(nd.loc => i for (i, nd) in enumerate(nodes))
                c0 = [site_idx[c] - 1 for c in centers]
                es = [(src(e), dst(e)) for e in edges(g)]
                item = (res=res, locs=locs, emb_w=emb_w, c0=c0, n_in=n_in, es=es, in_w=in_w, n_emb=n_emb, D=D, gap=gap)
                if has_turn && (best_turn === nothing || D > best_turn.D)
                    best_turn = item
                elseif !has_turn && (best_noturn === nothing || D > best_noturn.D)
                    best_noturn = item
                end
            end
        end
    end
    if best_turn !== nothing
        export_topo(joinpath(DATA_80S_ROOT, "topo3_large_turn"), best_turn.res, best_turn.locs,
                    best_turn.emb_w, best_turn.c0, best_turn.n_in, best_turn.es, best_turn.in_w)
    end
    if best_noturn !== nothing
        export_topo(joinpath(DATA_80S_ROOT, "topo4_large_noturn"), best_noturn.res, best_noturn.locs,
                    best_noturn.emb_w, best_noturn.c0, best_noturn.n_in, best_noturn.es, best_noturn.in_w)
    end
end
run_find()
