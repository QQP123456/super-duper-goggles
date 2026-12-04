#!/usr/bin/env julia
# =============================================================================
# embed_to_grid.jl
# Reference: gadget/UDMapping.jl, UDMapping_NO_CHECK.jl, UDMapping_density_ratios.jl
#
# Embeds test graphs (true grid UDGs, diamond baseline, and true non-UDGs) onto
# a 2D integer King's grid using UnitDiskMapping.jl (both unweighted and weighted
# gadget modes), and exports files directly compatible with:
#   D:\Desktop\code\全流程测试\src\classical\bridge.py  (and workflow.py)
# =============================================================================

using UnitDiskMapping
using Graphs
using Random
using Serialization
using LinearAlgebra
using Printf

# ---------- Helpers ----------

function json_escape(s::AbstractString)
    s = replace(s, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
    return "\"" * s * "\""
end

function to_json(x)
    if x === nothing
        return "null"
    elseif x isa Bool
        return x ? "true" : "false"
    elseif x isa Integer
        return string(x)
    elseif x isa AbstractFloat
        return isfinite(x) ? string(x) : "null"
    elseif x isa AbstractString
        return json_escape(x)
    elseif x isa AbstractVector || x isa Tuple
        return "[" * join([to_json(v) for v in x], ", ") * "]"
    elseif x isa AbstractDict
        pairs_str = [json_escape(string(k)) * ": " * to_json(v) for (k, v) in sort(collect(x); by=p -> string(p[1]))]
        return "{" * join(pairs_str, ", ") * "}"
    else
        return json_escape(string(x))
    end
end

# Trace original-vertex representative atom locations for unweighted mappings
# (adapted from gadget/UDMapping_NO_CHECK.jl)
function trace_unweighted_centers(r)
    centers = map(l -> UnitDiskMapping.center_location(l; padding=r.padding) .+ (0, 1), r.lines)
    for (gadget, i, j) in r.mapping_history
        m, n = size(gadget)
        weighted_gadget = UnitDiskMapping.weighted(gadget)
        for (k, center) in enumerate(centers)
            offset = center .- (i - 1, j - 1)
            if 1 <= offset[1] <= m && 1 <= offset[2] <= n
                centers[k] = UnitDiskMapping.move_center(weighted_gadget, center, offset)
            end
        end
    end
    return centers[sortperm(getfield.(r.lines, :vertex))]
end

# Exact branch-and-bound / exhaustive MIS for small original graphs (n <= 24)
function exact_mis_small(g::SimpleGraph, weights::Vector{Int})
    n = nv(g)
    n > 26 && return (known=false, opt_weight=-1, opt_size=-1, best_bits=Int[])
    adj_mask = zeros(UInt64, n)
    for e in edges(g)
        u, v = src(e), dst(e)
        adj_mask[u] |= UInt64(1) << (v - 1)
        adj_mask[v] |= UInt64(1) << (u - 1)
    end
    # Suffix weight upper bound
    suffix = zeros(Int, n + 1)
    for i in n:-1:1
        suffix[i] = suffix[i + 1] + max(0, weights[i])
    end
    best_w = Ref(-1)
    best_mask = Ref(UInt64(0))
    function dfs(idx::Int, cur_w::Int, cur_mask::UInt64, forbidden::UInt64)
        if cur_w + suffix[idx] <= best_w[]
            return
        end
        if idx > n
            if cur_w > best_w[]
                best_w[] = cur_w
                best_mask[] = cur_mask
            end
            return
        end
        bit = UInt64(1) << (idx - 1)
        if (forbidden & bit) == 0
            dfs(idx + 1, cur_w + weights[idx], cur_mask | bit, forbidden | adj_mask[idx])
        end
        dfs(idx + 1, cur_w, cur_mask, forbidden)
    end
    dfs(1, 0, UInt64(0), UInt64(0))
    bits = [Int((best_mask[] >> (i - 1)) & UInt64(1)) for i in 1:n]
    return (known=true, opt_weight=best_w[], opt_size=sum(bits), best_bits=bits)
end

# Write METIS (fmt=10, 1-based), coords.tsv (0-based), and json (rb)
function write_pipeline_inputs(prefix::AbstractString, g::SimpleGraph, coords::Vector{Tuple{Float64,Float64}},
                               weights::Vector{Int}, rb::Float64, extra_meta::Dict{String,Any})
    n = nv(g)
    m = ne(g)
    @assert length(coords) == n
    @assert length(weights) == n
    @assert all(w -> w > 0, weights)

    # 1. Weighted METIS (fmt 10)
    open(prefix * ".metis", "w") do io
        println(io, "$n $m 10")
        for i in 1:n
            nbrs = sort(neighbors(g, i))
            if isempty(nbrs)
                println(io, weights[i])
            else
                println(io, weights[i], " ", join(nbrs, " "))
            end
        end
    end

    # 2. Coords TSV (0-based idx, compatible with 全流程测试/src/classical/bridge.py)
    open(prefix * ".coords.tsv", "w") do io
        println(io, "idx\tx\ty\tweight")
        for i in 1:n
            x, y = coords[i]
            println(io, "$(i - 1)\t$(x)\t$(y)\t$(weights[i])")
        end
    end

    # 3. JSON metadata with rb
    meta = copy(extra_meta)
    meta["rb"] = rb
    open(prefix * ".json", "w") do io
        println(io, to_json(meta))
    end
end

# ---------- Test graph generators ----------

function make_grid_udg(L::Int, rho::Float64, Rb::Float64; seed::Int=42)
    rng = MersenneTwister(seed)
    allsites = [(Float64(x), Float64(y)) for x in 1:L for y in 1:L]
    nsites = round(Int, rho * L^2)
    occupied = rho >= 1.0 ? allsites : sort(allsites[randperm(rng, L^2)[1:nsites]])
    n = length(occupied)
    g = SimpleGraph(n)
    for i in 1:(n - 1), j in (i + 1):n
        d2 = (occupied[i][1] - occupied[j][1])^2 + (occupied[i][2] - occupied[j][2])^2
        d2 <= Rb^2 + 1e-9 && add_edge!(g, i, j)
    end
    return g, occupied
end

function make_k16()
    g = SimpleGraph(7)
    for i in 2:7
        add_edge!(g, 1, i)
    end
    return g
end

function make_k33()
    g = SimpleGraph(6)
    for u in 1:3, v in 4:6
        add_edge!(g, u, v)
    end
    return g
end

function make_er_nonudg(n::Int, m::Int; seed::Int=100)
    rng = MersenneTwister(seed)
    # Generate connected ER graph with n vertices and m edges
    for attempt in 1:200
        g = erdos_renyi(n, m; rng=rng)
        if is_connected(g)
            return g
        end
    end
    return erdos_renyi(n, m; rng=rng)
end

# ---------- Export one graph (both unweighted and weighted gadget + optional native UDG) ----------

function export_instance(out_root::AbstractString, name::String, family::String, g::SimpleGraph;
                         native_coords::Union{Nothing,Vector{Tuple{Float64,Float64}}}=nothing,
                         native_rb::Float64=NaN,
                         source_weights::Union{Nothing,Vector{Int}}=nothing,
                         modes::Vector{String}=["unweighted", "weighted"])
    n_orig = nv(g)
    m_orig = ne(g)
    w_orig = source_weights === nothing ? ones(Int, n_orig) : source_weights
    exact_orig = exact_mis_small(g, w_orig)

    orig_edges = [[src(e) - 1, dst(e) - 1] for e in edges(g)]
    order = n_orig <= 25 ? MinhThiTrick() : Greedy()
    order_name = n_orig <= 25 ? "MinhThiTrick" : "Greedy"

    records = Dict{String,Any}[]

    # Optional native UDG export (for direct comparison against gadget route!)
    if native_coords !== nothing && isfinite(native_rb)
        dir = joinpath(out_root, "$(name)__native")
        mkpath(dir)
        prefix = joinpath(dir, "$(name)__native")
        meta = Dict{String,Any}(
            "name" => name,
            "mode" => "native",
            "family" => family,
            "n_orig" => n_orig,
            "m_orig" => m_orig,
            "n_emb" => n_orig,
            "m_emb" => m_orig,
            "orig_edges" => orig_edges,
            "orig_weights" => w_orig,
            "exact_orig_known" => exact_orig.known,
            "exact_orig_opt_weight" => exact_orig.opt_weight,
            "exact_orig_opt_size" => exact_orig.opt_size,
            "exact_orig_best_bits" => exact_orig.best_bits,
            "vertex_order" => "native",
        )
        write_pipeline_inputs(prefix, g, native_coords, w_orig, native_rb, meta)
        push!(records, Dict{String,Any}(
            "id" => "$(name)__native",
            "name" => name,
            "family" => family,
            "mode" => "native",
            "dir" => dir,
            "prefix" => prefix,
            "n_orig" => n_orig,
            "m_orig" => m_orig,
            "n_emb" => n_orig,
            "m_emb" => m_orig,
            "rb" => native_rb,
            "exact_orig_opt_weight" => exact_orig.opt_weight,
        ))
    end

    for mode in modes
        dir = joinpath(out_root, "$(name)__$(mode)")
        mkpath(dir)
        prefix = joinpath(dir, "$(name)__$(mode)")

        t0 = time()
        if mode == "unweighted"
            res = map_graph(g; vertex_order=order)
            gg = res.grid_graph
            g_emb = SimpleGraph(gg)
            nodes = gg.nodes
            n_emb = length(nodes)
            m_emb = ne(g_emb)
            coords = [(Float64(nd.loc[1]), Float64(nd.loc[2])) for nd in nodes]
            emb_weights = ones(Int, n_emb)
            # Trace original vertex representative sites
            centers = trace_unweighted_centers(res)
            site_index = Dict(nd.loc => i for (i, nd) in enumerate(nodes))
            center_atoms = [site_index[c] - 1 for c in centers]  # 0-based
            weight_scale = 1
            mis_overhead = Int(res.mis_overhead)
            expected_emb_opt = exact_orig.known ? (exact_orig.opt_size + mis_overhead) : -1
        elseif mode == "weighted"
            res = map_graph(Weighted(), g; vertex_order=order)
            gg = res.grid_graph
            g_emb, _ = UnitDiskMapping.graph_and_weights(gg)
            nodes = gg.nodes
            n_emb = length(nodes)
            m_emb = ne(g_emb)
            coords = [(Float64(nd.loc[1]), Float64(nd.loc[2])) for nd in nodes]
            # Normalize source weights to <= 0.5 per UnitDiskMapping weighted contract:
            # For unit source weights, use 0.5 (so ×2 gives integer 1); for general integer
            # weights, normalize by 2*max_w and scale mapped weights to exact integers!
            max_w = maximum(w_orig)
            # In UnitDiskMapping Weighted(), map_weights(res, w_src) requires 0 < w_src[v] <= 1 (best <= 0.5).
            # Multiply all mapped weights by weight_scale = 2 * max_w so all weights are exact integers!
            w_src = Float64.(w_orig) ./ (2.0 * max_w)
            raw_w = map_weights(res, w_src)
            weight_scale = 2 * max_w
            scaled_w = raw_w .* weight_scale
            @assert all(v -> abs(v - round(v)) < 1e-9 && round(Int, v) > 0, scaled_w) "Non-integer or non-positive scaled weights!"
            emb_weights = round.(Int, scaled_w)

            centers = UnitDiskMapping.trace_centers(res)
            site_index = Dict(nd.loc => i for (i, nd) in enumerate(nodes))
            center_atoms = [site_index[c] - 1 for c in centers]  # 0-based, already sorted by 1:n_orig
            mis_overhead = Int(res.mis_overhead)
            # Exact embedded optimum (in scaled integer units):
            # raw_opt = mis_overhead + sum(w_src[v] for v in opt) = mis_overhead + opt_weight / (2*max_w)
            # scaled_opt = mis_overhead * (2*max_w) + opt_weight
            expected_emb_opt = exact_orig.known ? (mis_overhead * weight_scale + exact_orig.opt_weight) : -1
        else
            error("Unknown mode: $mode")
        end
        t_map = time() - t0

        rb = Float64(gg.radius)  # 1.5 for King's grid (sqrt(2) < 1.5 < 2)
        grid_rows, grid_cols = gg.size

        # Sanity check: verify King's UDG radius induces exact same edge set!
        expected_edges = 0
        for i in 1:(n_emb - 1), j in (i + 1):n_emb
            d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
            in_udg = d2 <= rb^2 + 1e-9
            in_graph = has_edge(g_emb, i, j)
            @assert in_udg == in_graph "UDG mismatch at ($i,$j) for $name ($mode)"
            in_udg && (expected_edges += 1)
        end
        @assert expected_edges == m_emb

        meta = Dict{String,Any}(
            "name" => name,
            "mode" => mode,
            "family" => family,
            "n_orig" => n_orig,
            "m_orig" => m_orig,
            "n_emb" => n_emb,
            "m_emb" => m_emb,
            "n_ancilla" => n_emb - n_orig,
            "grid_rows" => grid_rows,
            "grid_cols" => grid_cols,
            "vertex_order" => order_name,
            "mis_overhead" => mis_overhead,
            "weight_scale" => weight_scale,
            "center_atoms" => center_atoms,
            "orig_edges" => orig_edges,
            "orig_weights" => w_orig,
            "native_coords" => native_coords === nothing ? nothing : [[p[1], p[2]] for p in native_coords],
            "native_rb" => isfinite(native_rb) ? native_rb : nothing,
            "exact_orig_known" => exact_orig.known,
            "exact_orig_opt_weight" => exact_orig.opt_weight,
            "exact_orig_opt_size" => exact_orig.opt_size,
            "exact_orig_best_bits" => exact_orig.best_bits,
            "expected_emb_opt_weight" => expected_emb_opt,
            "t_map_sec" => round(t_map; digits=4),
        )
        write_pipeline_inputs(prefix, g_emb, coords, emb_weights, rb, meta)
        serialize(prefix * ".mapping.jls", (
            res=res,
            g_orig=g,
            g_emb=g_emb,
            mode=mode,
            orig_weights=w_orig,
            emb_weights=emb_weights,
            weight_scale=weight_scale,
            mis_overhead=mis_overhead,
            center_atoms=center_atoms,
            exact_orig=exact_orig,
            expected_emb_opt=expected_emb_opt,
        ))

        @printf("%-22s [%-10s] orig=(%2d,%3d) -> emb=(%4d,%5d) ratio=%5.2fx grid=%dx%d t=%.2fs\n",
                name, mode, n_orig, m_orig, n_emb, m_emb, n_emb / n_orig, grid_rows, grid_cols, t_map)

        push!(records, Dict{String,Any}(
            "id" => "$(name)__$(mode)",
            "name" => name,
            "family" => family,
            "mode" => mode,
            "dir" => dir,
            "prefix" => prefix,
            "n_orig" => n_orig,
            "m_orig" => m_orig,
            "n_emb" => n_emb,
            "m_emb" => m_emb,
            "rb" => rb,
            "mis_overhead" => mis_overhead,
            "weight_scale" => weight_scale,
            "exact_orig_opt_weight" => exact_orig.opt_weight,
            "expected_emb_opt_weight" => expected_emb_opt,
        ))
    end
    return records
end

function main()
    out_root = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "instances")
    mkpath(out_root)
    all_records = Dict{String,Any}[]

    println("=== Exporting test suite to: $out_root ===")

    # 1. Baseline from gadget folder: diamond (4v, 5e) — actually a UDG
    g_diam = smallgraph(:diamond)
    diam_coords = [(0.0, 0.65), (-0.3, 0.0), (0.3, 0.0), (0.0, -0.65)]
    append!(all_records, export_instance(out_root, "diamond", "baseline_udg", g_diam;
                                         native_coords=diam_coords, native_rb=1.0))

    # 2. True Grid UDGs (placed cleanly on integer 2D grids)
    # 2a. 3x3 King's grid UDG (9v, 20e) — compact, great for visual + MPS full pipeline!
    g_3x3, c_3x3 = make_grid_udg(3, 1.0, sqrt(2.0); seed=1)
    append!(all_records, export_instance(out_root, "grid_udg_3x3_rb142", "grid_udg", g_3x3;
                                         native_coords=c_3x3, native_rb=1.5))

    # 2b. 4x4 Grid UDG with Rb=sqrt(2), rho=0.75 (12v) — random-hole grid UDG!
    g_4x4, c_4x4 = make_grid_udg(4, 0.75, sqrt(2.0); seed=11)
    append!(all_records, export_instance(out_root, "grid_udg_4x4_r75_rb142", "grid_udg", g_4x4;
                                         native_coords=c_4x4, native_rb=1.5))

    # 2c. 4x4 Grid UDG with Rb=2.0, rho=0.75 (12v) — denser grid UDG!
    g_4x4_r2, c_4x4_r2 = make_grid_udg(4, 0.75, 2.0; seed=11)
    append!(all_records, export_instance(out_root, "grid_udg_4x4_r75_rb2", "grid_udg", g_4x4_r2;
                                         native_coords=c_4x4_r2, native_rb=2.1))

    # 2d. 5x5 Grid UDG with Rb=2.0, rho=0.8 (20v)
    g_5x5, c_5x5 = make_grid_udg(5, 0.8, 2.0; seed=21)
    append!(all_records, export_instance(out_root, "grid_udg_5x5_r80_rb2", "grid_udg", g_5x5;
                                         native_coords=c_5x5, native_rb=2.1))

    # 2e. 6x6 Grid UDG with Rb=2.0, rho=0.75 (27v)
    g_6x6, c_6x6 = make_grid_udg(6, 0.75, 2.0; seed=31)
    append!(all_records, export_instance(out_root, "grid_udg_6x6_r75_rb2", "grid_udg", g_6x6;
                                         native_coords=c_6x6, native_rb=2.1))

    # 2f. 4x4 Grid UDG with non-uniform weights (MWIS test!)
    rng_w = MersenneTwister(77)
    w_4x4 = rand(rng_w, 1:5, nv(g_4x4))
    append!(all_records, export_instance(out_root, "grid_udg_4x4_weighted", "grid_udg_weighted", g_4x4;
                                         native_coords=c_4x4, native_rb=1.5,
                                         source_weights=w_4x4, modes=["weighted"]))

    # 3. True Non-UDGs (embedded onto King's integer grid via UnitDiskMapping.jl!)
    # 3a. K_{1,6} (minimal non-UDG witness, 7v, 6e)
    append!(all_records, export_instance(out_root, "nonudg_k16", "non_udg", make_k16()))

    # 3b. K_{3,3} (minimal non-planar non-UDG, 6v, 9e)
    append!(all_records, export_instance(out_root, "nonudg_k33", "non_udg", make_k33()))

    # 3c. Petersen graph (classic 3-regular non-UDG, 10v, 15e)
    append!(all_records, export_instance(out_root, "nonudg_petersen", "non_udg", smallgraph(:petersen)))

    # 3d. Random ER non-UDG N=12, m=24
    append!(all_records, export_instance(out_root, "nonudg_er_n12", "non_udg", make_er_nonudg(12, 24; seed=101)))

    # 3e. Random ER non-UDG N=18, m=45
    append!(all_records, export_instance(out_root, "nonudg_er_n18", "non_udg", make_er_nonudg(18, 45; seed=102)))

    # 3f. Random ER non-UDG N=25, m=75
    append!(all_records, export_instance(out_root, "nonudg_er_n25", "non_udg", make_er_nonudg(25, 75; seed=103)))

    manifest_path = joinpath(out_root, "manifest.json")
    open(manifest_path, "w") do io
        println(io, to_json(all_records))
    end
    println("Wrote manifest ($(length(all_records)) entries) to: $manifest_path")
end

main()
