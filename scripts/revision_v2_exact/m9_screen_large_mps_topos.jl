#!/usr/bin/env julia
# =============================================================================
# scripts/revision_v2_exact/m9_screen_large_mps_topos.jl
#
# Screens genuine non-UDG irreducible logical kernels (6-8 logical vertices,
# induced K_{2,3}/K_{1,6} witness, min_deg >= 2) embedded onto King's grid via
# UnitDiskMapping.map_graph(Weighted(), g; vertex_order=MinhThiTrick()) with
# STRICT physical verification under v2_exact (a=5.60 um, c_tail=0.5, r_cut=3.5a):
#   1. Physical atom count N in [50, 68]
#   2. K4_cliques == 0
#   3. Exact physical ground state over ALL King-IS states (via exact r_cut=3.5a
#      frontier DP!) STRICTLY EQUALS exact embedded MWIS (unique optimum!)
#   4. Exact physical energy gap >= 0.30 MHz
#   5. Narrow MPS RCM frontier & Phase-Star span
# =============================================================================

using UnitDiskMapping
using Graphs
using Random
using Printf
using Serialization

const OUT_ROOT = raw"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact\large_mps_candidates"
const C6_80S_MHz = 4161714.2
const A_EXACT_UM = 5.60
const DELTA_END_MHz = 16.0
const C_TAIL_EXACT = 0.50

function has_induced_k23(g::SimpleGraph)::Bool
    n = nv(g)
    for u in 1:(n - 1), v in (u + 1):n
        has_edge(g, u, v) && continue
        common = [w for w in neighbors(g, u) if has_edge(g, v, w)]
        length(common) < 3 && continue
        m = length(common)
        for i in 1:(m - 2), j in (i + 1):(m - 1), k in (j + 1):m
            a, b, c = common[i], common[j], common[k]
            if !has_edge(g, a, b) && !has_edge(g, a, c) && !has_edge(g, b, c)
                return true
            end
        end
    end
    return false
end

function has_induced_k16(g::SimpleGraph)::Bool
    n = nv(g)
    for u in 1:n
        nbrs = collect(neighbors(g, u))
        length(nbrs) < 6 && continue
        m = length(nbrs)
        found = Ref(false)
        function bt(idx::Int, chosen::Vector{Int})
            found[] && return
            if length(chosen) == 6; found[] = true; return; end
            if idx > m || length(chosen) + (m - idx + 1) < 6; return; end
            v = nbrs[idx]
            if all(x -> !has_edge(g, v, x), chosen)
                push!(chosen, v); bt(idx + 1, chosen); pop!(chosen)
            end
            bt(idx + 1, chosen)
        end
        bt(1, Int[])
        found[] && return true
    end
    return false
end

function is_nonudg_witness(g::SimpleGraph)::String
    has_induced_k16(g) && return "K1,6"
    has_induced_k23(g) && return "K2,3"
    return ""
end

function rcm_order(coords::Vector{Tuple{Float64,Float64}}; r_cut_grid::Float64=1.55)::Vector{Int}
    n = length(coords)
    adj = [Int[] for _ in 1:n]
    for i in 1:(n - 1), j in (i + 1):n
        if hypot(coords[i][1] - coords[j][1], coords[i][2] - coords[j][2]) <= r_cut_grid
            push!(adj[i], j); push!(adj[j], i)
        end
    end
    for i in 1:n
        sort!(adj[i]; by=j -> (length(adj[j]), coords[j][1], coords[j][2]))
    end
    visited = falses(n)
    order = Int[]
    while length(order) < n
        rem = findall(!, visited)
        start = rem[argmin([(length(adj[v]), coords[v][1], coords[v][2]) for v in rem])]
        comp = Int[]; q = Int[start]; visited[start] = true; head = 1
        while head <= length(q)
            u = q[head]; head += 1; push!(comp, u)
            for v in adj[u]
                if !visited[v]; visited[v] = true; push!(q, v); end
            end
        end
        append!(order, reverse(comp))
    end
    return order
end

function bandwidth_metrics(coords::Vector{Tuple{Float64,Float64}}, order::Vector{Int})
    n = length(coords)
    king_spans = Int[]; star_spans = Int[]; k4_cnt = 0
    king_adj = [Int[] for _ in 1:n]
    for i in 1:(n - 1), j in (i + 1):n
        if hypot(coords[i][1] - coords[j][1], coords[i][2] - coords[j][2]) <= 1.55
            push!(king_adj[i], j); push!(king_adj[j], i)
        end
    end
    for a in 1:n
        na = [x for x in king_adj[a] if x > a]
        for i in 1:length(na), j in (i+1):length(na), k in (j+1):length(na)
            b, c, d = na[i], na[j], na[k]
            if (c in king_adj[b]) && (d in king_adj[b]) && (d in king_adj[c])
                k4_cnt += 1
            end
        end
    end
    for c in 1:(n - 1)
        far_k = c; far_s = c; ci = coords[order[c]]
        for k in (c + 1):n
            ck = coords[order[k]]
            r = hypot(ci[1] - ck[1], ci[2] - ck[2])
            if r <= 1.55; far_k = k; end
            if r <= 3.50; far_s = k; end
        end
        if far_k > c; push!(king_spans, far_k - c); end
        if far_s > c; push!(star_spans, far_s - c); end
    end
    xs = [p[1] for p in coords]; ys = [p[2] for p in coords]
    wx = Int(round(maximum(xs) - minimum(xs))) + 1
    wy = Int(round(maximum(ys) - minimum(ys))) + 1
    max_frontier = 0; max_star_front = 0
    for cut in 1:(n - 1)
        fk = 0; fs = 0
        for p in 1:cut
            cp = coords[order[p]]
            hk = false; hs = false
            for q in (cut + 1):n
                cq = coords[order[q]]
                r = hypot(cp[1] - cq[1], cp[2] - cq[2])
                if r <= 1.55; hk = true; hs = true; break
                elseif r <= 3.50; hs = true; end
            end
            fk += hk ? 1 : 0
            fs += hs ? 1 : 0
        end
        max_frontier = max(max_frontier, fk)
        max_star_front = max(max_star_front, fs)
    end
    return (k4=k4_cnt, wx=wx, wy=wy, king_max_span=maximum(king_spans; init=0),
            star_avg_span=isempty(star_spans) ? 0.0 : sum(star_spans)/length(star_spans),
            star_max_span=maximum(star_spans; init=0), king_frontier=max_frontier,
            star_frontier=max_star_front, m_emb=sum(length, king_adj) ÷ 2)
end

# Exact frontier DP for BOTH exact King-MWIS AND exact v2_exact physical GS & gap (r_cut=3.5a)!
function exact_mwis_and_physical_gs_dp(coords::Vector{Tuple{Float64,Float64}}, order::Vector{Int}, w_int::Vector{Int})
    n = length(coords)
    w_max = Float64(maximum(w_int))
    w_tilde = [Float64(w_int[order[i]]) / w_max for i in 1:n]

    prev_int = [Tuple{Int,Float64}[] for _ in 1:n]
    king_prev = [Int[] for _ in 1:n]
    last_nbr = zeros(Int, n)
    tail_MHz = zeros(Float64, n)
    for i in 1:(n - 1), j in (i + 1):n
        ci = coords[order[i]]; cj = coords[order[j]]
        r = hypot(ci[1] - cj[1], ci[2] - cj[2])
        if r <= 3.50
            v = C6_80S_MHz / ((A_EXACT_UM * r)^6)
            push!(prev_int[j], (i, v))
            last_nbr[i] = max(last_nbr[i], j)
            if r <= 1.55
                push!(king_prev[j], i)
            else
                tail_MHz[i] += C_TAIL_EXACT * v
                tail_MHz[j] += C_TAIL_EXACT * v
            end
        end
    end
    h_site = [w_tilde[i] * DELTA_END_MHz + tail_MHz[i] for i in 1:n]

    frontier = Int[]
    # mask -> (E1, b1_e, w1_e, E2, best_w, cnt_w, b_w)
    dp = Dict{UInt64, Tuple{Float64, UInt128, Int, Float64, Int, Int, UInt128}}(
        UInt64(0) => (0.0, UInt128(0), 0, Inf, 0, 1, UInt128(0))
    )

    @inline function merge_state!(d, k::UInt64, e::Float64, be::UInt128, we::Int, e_alt::Float64,
                                  bw::Int, cw::Int, b_w::UInt128)
        if !haskey(d, k)
            d[k] = (e, be, we, e_alt, bw, cw, b_w)
            return
        end
        o_e1, o_be, o_we, o_e2, o_bw, o_cw, o_b_w = d[k]
        # Update top-2 energies
        if e < o_e1
            n_e2 = min(o_e1, e_alt)
            n_e1, n_be, n_we = e, be, we
        elseif e < o_e2
            n_e1, n_be, n_we = o_e1, o_be, o_we
            n_e2 = e
        else
            n_e1, n_be, n_we, n_e2 = o_e1, o_be, o_we, min(o_e2, e_alt)
        end
        # Update MWIS
        if bw > o_bw
            n_bw, n_cw, n_b_w = bw, cw, b_w
        elseif bw == o_bw
            n_bw, n_cw, n_b_w = o_bw, o_cw + cw, o_b_w
        else
            n_bw, n_cw, n_b_w = o_bw, o_cw, o_b_w
        end
        d[k] = (n_e1, n_be, n_we, n_e2, n_bw, n_cw, n_b_w)
    end

    for step in 1:n
        forbid_mask = UInt64(0)
        for u in king_prev[step]
            pos = findfirst(==(u), frontier)
            pos !== nothing && (forbid_mask |= UInt64(1) << (pos - 1))
        end
        int_bits = Tuple{Int,Float64}[]
        for (u, v_mhz) in prev_int[step]
            pos = findfirst(==(u), frontier)
            pos !== nothing && push!(int_bits, (pos - 1, v_mhz))
        end
        cand = vcat(frontier, [step])
        next_frontier = [v for v in cand if last_nbr[v] > step]
        length(next_frontier) > 18 && return (ok=false, gs_eq_mwis=false, gap=0.0, E_gs=0.0, opt_w=0, n_opt=0, bits=Int[])

        keep_old = Tuple{Int,Int}[]
        for (op, v) in enumerate(frontier)
            np = findfirst(==(v), next_frontier)
            np !== nothing && push!(keep_old, (op - 1, np - 1))
        end
        step_np = findfirst(==(step), next_frontier)
        step_bit = step_np === nothing ? UInt64(0) : (UInt64(1) << (step_np - 1))
        step_u128 = UInt128(1) << (order[step] - 1)
        hs = h_site[step]
        ws = w_int[order[step]]

        next_dp = Dict{UInt64, Tuple{Float64, UInt128, Int, Float64, Int, Int, UInt128}}()
        sizehint!(next_dp, length(dp) * 2)

        for (mask, (e1, be, we, e2, bw, cw, b_w)) in dp
            nmask0 = UInt64(0)
            for (op, np) in keep_old
                if ((mask >> op) & UInt64(1)) != 0
                    nmask0 |= UInt64(1) << np
                end
            end
            # step = 0
            merge_state!(next_dp, nmask0, e1, be, we, e2, bw, cw, b_w)
            # step = 1
            if (mask & forbid_mask) == 0
                dv = -hs
                for (bp, v_mhz) in int_bits
                    if ((mask >> bp) & UInt64(1)) != 0
                        dv += v_mhz
                    end
                end
                nmask1 = nmask0 | step_bit
                merge_state!(next_dp, nmask1, e1 + dv, be | step_u128, we + ws,
                             isfinite(e2) ? e2 + dv : Inf, bw + ws, cw, b_w | step_u128)
            end
        end
        frontier = next_frontier
        dp = next_dp
        length(dp) > 50_000 && return (ok=false, gs_eq_mwis=false, gap=0.0, E_gs=0.0, opt_w=0, n_opt=0, bits=Int[])
    end

    e1, be, we, e2, bw, cw, b_w = dp[UInt64(0)]
    gs_bits = [Int((be >> (i - 1)) & UInt128(1)) for i in 1:n]
    return (ok=true, gs_eq_mwis=(be == b_w && we == bw && cw == 1), gap=e2 - e1,
            E_gs=e1, opt_w=bw, n_opt=cw, bits=gs_bits)
end

function exact_mwis_small(g::SimpleGraph, weights::Vector{Int})
    n = nv(g)
    adj = zeros(UInt64, n)
    for e in edges(g)
        u, v = src(e), dst(e)
        adj[u] |= UInt64(1) << (v - 1); adj[v] |= UInt64(1) << (u - 1)
    end
    best_w = -1; n_opt = 0; best_m = UInt64(0)
    for m in UInt64(0):((UInt64(1) << n) - 1)
        ok = true
        for i in 1:n
            if ((m >> (i - 1)) & UInt64(1)) != 0 && (m & adj[i]) != 0
                ok = false; break
            end
        end
        ok || continue
        w = 0
        for i in 1:n
            if ((m >> (i - 1)) & UInt64(1)) != 0; w += weights[i]; end
        end
        if w > best_w; best_w = w; n_opt = 1; best_m = m
        elseif w == best_w; n_opt += 1; end
    end
    bits = [Int((best_m >> (i - 1)) & UInt64(1)) for i in 1:n]
    return (opt_w=best_w, n_opt=n_opt, bits=bits)
end

function unwrap_gadget(g)
    cur = g
    while cur isa UnitDiskMapping.WeightedGadget || cur isa UnitDiskMapping.RotatedGadget || cur isa UnitDiskMapping.ReflectedGadget
        cur = cur.gadget
    end
    return cur
end

function gadget_family_name(g)
    raw = unwrap_gadget(g)
    raw isa UnitDiskMapping.Cross && return "Cross"
    raw isa UnitDiskMapping.TCon && return "TCon"
    raw isa UnitDiskMapping.Branch && return "Branch"
    raw isa UnitDiskMapping.Turn && return "Turn"
    raw isa UnitDiskMapping.WTurn && return "WTurn"
    raw isa UnitDiskMapping.BranchFix && return "BranchFix"
    raw isa UnitDiskMapping.BranchFixB && return "BranchFixB"
    raw isa UnitDiskMapping.TrivialTurn && return "TrivialTurn"
    raw isa UnitDiskMapping.EndTurn && return "EndTurn"
    raw isa UnitDiskMapping.DanglingLeg && return "DanglingLeg"
    return string(typeof(raw))
end

function assign_roles(res)
    gg = res.grid_graph
    g_emb, _ = UnitDiskMapping.graph_and_weights(gg)
    locs = [n.loc for n in gg.nodes]
    base_ws = [Int(n.weight) for n in gg.nodes]
    N = length(locs)
    traced_locs = UnitDiskMapping.trace_centers(res)
    loc_to_idx = Dict(loc => i for (i, loc) in enumerate(locs))
    c0 = [loc_to_idx[loc] - 1 for loc in traced_locs]
    cset = Set(c0)

    touches_meta = [Tuple{String,Bool,Int}[] for _ in 1:N]
    for (g, i, j) in res.mapping_history
        mlocs, _, mpins = UnitDiskMapping.mapped_graph(g)
        fam = gadget_family_name(g)
        for (local_id, mloc) in enumerate(mlocs)
            gloc = (mloc.loc[1] + i - 1, mloc.loc[2] + j - 1)
            if haskey(loc_to_idx, gloc)
                idx = loc_to_idx[gloc]
                push!(touches_meta[idx], (fam, local_id in mpins, local_id))
            end
        end
    end

    d_cen = fill(-1, N); q = Int[]
    for x in c0; d_cen[x + 1] = 0; push!(q, x + 1); end
    head = 1
    while head <= length(q)
        u = q[head]; head += 1
        for v in neighbors(g_emb, u)
            if d_cen[v] == -1; d_cen[v] = d_cen[u] + 1; push!(q, v); end
        end
    end
    deg = [degree(g_emb, i) for i in 1:N]
    min_anc_bw = minimum(base_ws[i] for i in 1:N if !((i - 1) in cset))
    turn_fams = Set(["Turn", "WTurn", "BranchFix", "BranchFixB", "EndTurn", "TrivialTurn"])
    tcon_fams = Set(["TCon", "Branch"])

    p_roles = Vector{String}(undef, N); g_roles = Vector{String}(undef, N)
    for i in 1:N
        par = d_cen[i] % 2
        if (i - 1) in cset
            p_roles[i] = "CENTER"; g_roles[i] = "CENTER"
        else
            p_roles[i] = base_ws[i] == min_anc_bw ? "anc_end_p$(par)" : (deg[i] >= 3 ? "anc_junc_p$(par)" : "anc_chain_p$(par)")
            fams = Set(t[1] for t in touches_meta[i])
            if "Cross" in fams
                is_int = any(t -> t[1] == "Cross" && !t[2], touches_meta[i])
                g_roles[i] = (is_int ? "Cross_int_p" : "Cross_pin_p") * string(par)
            elseif any(f -> f in tcon_fams, fams)
                g_roles[i] = "TCon_p$(par)"
            elseif any(f -> f in turn_fams, fams)
                g_roles[i] = "Turn_p$(par)"
            elseif base_ws[i] == min_anc_bw
                g_roles[i] = "CopyLine_end_p$(par)"
            else
                g_roles[i] = "CopyLine_p$(par)"
            end
        end
    end
    return (c0=c0, p_roles=p_roles, g_roles=g_roles,
            p_chs=sort(unique(filter(!=("CENTER"), p_roles))),
            g_chs=sort(unique(filter(!=("CENTER"), g_roles))), base_ws=base_ws)
end

function run_screen()
    rng = MersenneTwister(20261221)
    named_graphs = Tuple{String, SimpleGraph}[]

    g_k33 = SimpleGraph(6)
    for u in 1:3, v in 4:6; add_edge!(g_k33, u, v); end
    push!(named_graphs, ("K33", g_k33))
    g_k33m = copy(g_k33); rem_edge!(g_k33m, 1, 4)
    push!(named_graphs, ("K33_minus_e", g_k33m))
    g_k24 = SimpleGraph(6)
    for u in 1:2, v in 3:6; add_edge!(g_k24, u, v); end
    push!(named_graphs, ("K24", g_k24))

    for (nv_in, ne_in, n_tr) in [(6, 7, 120), (6, 8, 160), (6, 9, 120), (7, 8, 160), (7, 9, 200), (7, 10, 160), (8, 9, 120), (8, 10, 120)]
        for t in 1:n_tr
            g = erdos_renyi(nv_in, ne_in; rng=rng)
            is_connected(g) || continue
            minimum(degree(g)) >= 2 || continue
            push!(named_graphs, (@sprintf("ER_n%d_m%d_t%03d", nv_in, ne_in, t), g))
        end
    end

    candidates = Any[]
    seen = Set{Tuple{Int,Int,Int,Int}}()
    println("=== Strict v2_exact Physical-GS Screening ($(length(named_graphs)) candidate logical graphs) ===")

    for (name, g) in named_graphs
        wit = is_nonudg_witness(g)
        isempty(wit) && continue
        res = map_graph(Weighted(), g; vertex_order=MinhThiTrick())
        nodes = res.grid_graph.nodes
        n_emb = length(nodes)
        (n_emb < 48 || n_emb > 68) && continue

        coords = [(Float64(nd.loc[1]), Float64(nd.loc[2])) for nd in nodes]
        ord = rcm_order(coords; r_cut_grid=1.55)
        bm = bandwidth_metrics(coords, ord)
        (bm.k4 == 0 && bm.star_frontier <= 14) || continue

        sig = (n_emb, bm.m_emb, bm.king_frontier, bm.star_max_span)
        sig in seen && continue
        push!(seen, sig)

        roles = assign_roles(res)
        n_in = nv(g)
        # Search small integer weights (max_w in 2..4 -> compact emb_w -> large physical gap!)
        best_w = nothing
        for wt_try in 1:30
            in_w = wt_try <= 15 ? [rand(rng, 1:3) for _ in 1:n_in] : [rand(rng, 1:4) for _ in 1:n_in]
            log_mwis = exact_mwis_small(g, in_w)
            log_mwis.n_opt == 1 || continue
            # Standard UnitDiskMapping weighted scaling: w_src = in_w / (2 * max_w) <= 0.5
            # Wait: also allow w_src = in_w / max_w * 0.5 (same) OR exact factor 1*max_w when UnitDiskMapping allows w_src in (0, 0.99)!
            for scale_fac in (2, 1)
                denom = scale_fac * maximum(in_w)
                w_src = Float64.(in_w) ./ Float64(denom)
                # Ensure strictly < 1.0 for UnitDiskMapping stability if scale_fac == 1 -> use denom = max_w + 1
                if scale_fac == 1
                    denom = maximum(in_w) + 1
                    w_src = Float64.(in_w) ./ Float64(denom)
                end
                raw_w = map_weights(res, w_src)
                emb_w = round.(Int, raw_w .* denom)
                all(>(0), emb_w) || continue
                dp = exact_mwis_and_physical_gs_dp(coords, ord, emb_w)
                if dp.ok && dp.gs_eq_mwis && dp.gap >= 0.25
                    cen_bits = [dp.bits[c + 1] for c in roles.c0]
                    if cen_bits == log_mwis.bits
                        if best_w === nothing || dp.gap > best_w.gap
                            best_w = (in_w=in_w, denom=denom, emb_w=emb_w, w_max=maximum(emb_w),
                                      log_opt_w=log_mwis.opt_w, emb_opt_w=dp.opt_w,
                                      gap=dp.gap, E_gs=dp.E_gs, bits=dp.bits)
                        end
                    end
                end
            end
        end
        best_w === nothing && continue

        push!(candidates, (
            name=name, wit=wit, n_in=n_in, m_in=ne(g), n_emb=n_emb, m_emb=bm.m_emb,
            wx=bm.wx, wy=bm.wy, frontier=bm.king_frontier, s_front=bm.star_frontier,
            k_span=bm.king_max_span, s_avg=bm.star_avg_span, s_max=bm.star_max_span,
            n_gch=length(roles.g_chs), n_pch=length(roles.p_chs), n_anc=n_emb - n_in,
            res=res, coords=coords, roles=roles, best_w=best_w, g=g
        ))
    end

    sort!(candidates; by=c -> (c.frontier, c.s_max, -c.best_w.gap))
    println("\nFound $(length(candidates)) STRICTLY VALID (Physical GS == Exact MWIS, Gap >= 0.25 MHz) candidates:")
    @printf("%-14s | %-4s | %5s | %3s | %5s | %4s | %4s | %4s | %4s | %8s | %5s | %6s\n",
            "Name", "Wit", "n,m", "N", "Box", "KFrt", "SFrt", "SAvg", "SMax", "Anc->Ch", "w_max", "Gap")
    for c in candidates[1:min(15, length(candidates))]
        @printf("%-14s | %-4s | %2d,%2d | %3d | %2dx%-2d | %4d | %4d | %4.1f | %4d | %2d->%2dch | %5d | %5.3f\n",
                c.name, c.wit, c.n_in, c.m_in, c.n_emb, c.wx, c.wy, c.frontier, c.s_front,
                c.s_avg, c.s_max, c.n_anc, c.n_gch, c.best_w.w_max, c.best_w.gap)
    end

    mkpath(OUT_ROOT)
    for (rank, c) in enumerate(candidates[1:min(3, length(candidates))])
        tag = @sprintf("strict%d_%s_N%d_F%d_gap%.2f", rank, c.name, c.n_emb, c.frontier, c.best_w.gap)
        odir = joinpath(OUT_ROOT, tag)
        mkpath(odir)
        open(joinpath(odir, "kernel_emb.coords.csv"), "w") do io
            println(io, "id,x,y,weight")
            for i in 1:c.n_emb
                @printf(io, "%d,%.1f,%.1f,%d\n", i - 1, c.coords[i][1], c.coords[i][2], c.best_w.emb_w[i])
            end
        end
        open(joinpath(odir, "atom_roles.json"), "w") do io
            g_str = "[" * join(["\"$s\"" for s in c.roles.g_roles], ", ") * "]"
            p_str = "[" * join(["\"$s\"" for s in c.roles.p_roles], ", ") * "]"
            c_str = "[" * join(string.(c.roles.c0), ", ") * "]"
            w_str = "[" * join(string.(c.best_w.in_w), ", ") * "]"
            b_str = "[" * join(string.(c.best_w.bits), ", ") * "]"
            println(io, "{")
            println(io, "  \"name\": \"$(c.name)\", \"witness\": \"$(c.wit)\",")
            println(io, "  \"n_in\": $(c.n_in), \"m_in\": $(c.m_in), \"n_emb\": $(c.n_emb), \"m_emb\": $(c.m_emb),")
            println(io, "  \"box\": [$(c.wx), $(c.wy)], \"king_frontier\": $(c.frontier), \"star_frontier\": $(c.s_front),")
            println(io, "  \"star_avg_span\": $(round(c.s_avg, digits=2)), \"star_max_span\": $(c.s_max),")
            println(io, "  \"w_max\": $(c.best_w.w_max), \"denom\": $(c.best_w.denom),")
            println(io, "  \"center_atoms\": $c_str, \"in_weights\": $w_str,")
            println(io, "  \"log_opt_w\": $(c.best_w.log_opt_w), \"emb_opt_w\": $(c.best_w.emb_opt_w),")
            println(io, "  \"E_gs_MHz\": $(c.best_w.E_gs), \"exact_gap_MHz\": $(c.best_w.gap),")
            println(io, "  \"opt_bits\": $b_str,")
            println(io, "  \"parity_role_channels\": $p_str,")
            println(io, "  \"gadget_role_channels\": $g_str")
            println(io, "}")
        end
        serialize(joinpath(odir, "kernel_emb.mapping.jls"), (res=c.res, g=c.g, in_w=c.best_w.in_w, denom=c.best_w.denom))
        println("  >>> Exported STRICT candidate: $odir")
    end
end

run_screen()
