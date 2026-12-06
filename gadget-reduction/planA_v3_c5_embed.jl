#!/usr/bin/env julia
# =============================================================================
# planA_v3_c5_embed.jl
#
# Embeds both orig_graph.metis (direct Route 0, MinhThiTrick) and kernel_graph.metis
# (Route 2 C_5 kernel, vertex_order=[1,4,5,3,2] -> 30 atoms / 35 edges, D=1,192,038)
# into Weighted King's-grid gadgets via UnitDiskMapping.jl, saves .mapping.jls +
# metadata to DATA_DIR, and copies compact files to REPO_DIR.
# =============================================================================

using UnitDiskMapping
using Graphs
using Serialization
using Printf

const HERE = @__DIR__
const DATA_DIR = raw"D:\Desktop\DATA\gadget-runs\planA_v3_c5"
const REPO_DIR = joinpath(HERE, "planA_v3_c5")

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

function read_metis_graph(path::AbstractString)
    lines = String[]
    for raw_ln in eachline(path)
        s = strip(raw_ln)
        if startswith(s, "%") || startswith(s, "#") || (isempty(s) && isempty(lines))
            continue
        end
        push!(lines, s)
    end
    head = split(lines[1])
    n = parse(Int, head[1])
    fmt = length(head) >= 3 ? parse(Int, head[3]) : 0
    read_nw = fmt in (10, 11)
    weights = ones(Int, n)
    g = SimpleGraph(n)
    for i in 1:n
        toks = split(lines[i + 1])
        pos = 1
        if read_nw
            weights[i] = parse(Int, toks[1])
            pos = 2
        end
        while pos <= length(toks)
            nbr = parse(Int, toks[pos])
            pos += 1
            add_edge!(g, i, nbr)
        end
    end
    return g, weights
end

function embed_case(in_metis::AbstractString, out_prefix::AbstractString, order, order_name::String)
    g, w_in = read_metis_graph(in_metis)
    n_in = nv(g); m_in = ne(g)
    t0 = time()
    res = UnitDiskMapping.map_graph(Weighted(), g; vertex_order=order)
    gg = res.grid_graph
    g_emb, _ = UnitDiskMapping.graph_and_weights(gg)
    nodes = gg.nodes
    n_emb = length(nodes); m_emb = ne(g_emb)
    coords = [(Float64(nd.loc[1]), Float64(nd.loc[2])) for nd in nodes]

    max_w = maximum(w_in)
    w_src = Float64.(w_in) ./ (2.0 * max_w)
    raw_w = UnitDiskMapping.map_weights(res, w_src)
    weight_scale = 2 * max_w
    scaled_w = raw_w .* weight_scale
    @assert all(v -> abs(v - round(v)) < 1e-5 && round(Int, v) > 0, scaled_w)
    emb_weights = round.(Int, scaled_w)
    t_map_sec = round(time() - t0; digits=4)

    rb = Float64(gg.radius)
    @assert abs(rb - 1.5) < 1e-9
    rb2 = rb^2 + 1e-9
    for i in 1:(n_emb - 1), j in (i + 1):n_emb
        d2 = (coords[i][1] - coords[j][1])^2 + (coords[i][2] - coords[j][2])^2
        @assert (d2 <= rb2) == has_edge(g_emb, i, j)
    end

    centers = UnitDiskMapping.trace_centers(res)
    site_index = Dict(nd.loc => i for (i, nd) in enumerate(nodes))
    center_atoms = [site_index[c] - 1 for c in centers]
    mis_overhead = Int(res.mis_overhead)
    grid_rows, grid_cols = gg.size

    # Write METIS
    open(out_prefix * ".metis", "w") do io
        println(io, "$n_emb $m_emb 10")
        for i in 1:n_emb
            nbrs = sort(neighbors(g_emb, i))
            println(io, isempty(nbrs) ? string(emb_weights[i]) : "$(emb_weights[i]) " * join(nbrs, " "))
        end
    end
    # Write coords TSV
    open(out_prefix * ".coords.tsv", "w") do io
        println(io, "idx\tx\ty\tweight")
        for i in 1:n_emb
            println(io, "$(i - 1)\t$(coords[i][1])\t$(coords[i][2])\t$(emb_weights[i])")
        end
    end

    summary = Dict{String,Any}(
        "n_in" => n_in, "m_in" => m_in,
        "n_emb" => n_emb, "m_emb" => m_emb,
        "grid_rows" => grid_rows, "grid_cols" => grid_cols,
        "weight_scale" => weight_scale,
        "emb_min_w" => minimum(emb_weights), "emb_max_w" => maximum(emb_weights),
        "emb_weight_ratio" => round(maximum(emb_weights) / minimum(emb_weights); digits=4),
        "mis_overhead" => mis_overhead,
        "t_map_sec" => t_map_sec,
        "vertex_order" => order_name,
        "udg_verified" => true, "rb" => rb,
    )
    meta = copy(summary)
    meta["in_weights"] = w_in
    meta["center_atoms"] = center_atoms
    meta["in_metis"] = abspath(in_metis)
    open(out_prefix * ".json", "w") do io
        println(io, to_json(meta))
    end
    serialize(out_prefix * ".mapping.jls", (
        res=res, g_in=g, g_emb=g_emb,
        in_weights=w_in, emb_weights=emb_weights,
        weight_scale=weight_scale, mis_overhead=mis_overhead,
        center_atoms=center_atoms,
    ))
    return summary, coords, emb_weights, center_atoms, weight_scale
end

function main()
    mkpath(DATA_DIR); mkpath(REPO_DIR)
    s0, _, _, _, _ = embed_case(joinpath(DATA_DIR, "orig_graph.metis"),
                                joinpath(DATA_DIR, "orig_emb"),
                                MinhThiTrick(), "MinhThiTrick")
    s2, coords, emb_w, centers, _ = embed_case(joinpath(DATA_DIR, "kernel_graph.metis"),
                                               joinpath(DATA_DIR, "kernel_emb"),
                                               [1, 4, 5, 3, 2], "canonical_c5_14532")

    a_um = 5.2
    max_w = Float64(maximum(emb_w))
    cset = Set(centers)
    for d in (DATA_DIR, REPO_DIR)
        open(joinpath(d, "emb_coords.csv"), "w") do io
            println(io, "idx,grid_x,grid_y,pos_x_um,pos_y_um,emb_weight,w_tilde,is_center")
            for i in 1:length(coords)
                @printf(io, "%d,%.1f,%.1f,%.3f,%.3f,%d,%.6f,%s\n",
                        i - 1, coords[i][1], coords[i][2],
                        coords[i][1] * a_um, coords[i][2] * a_um,
                        emb_w[i], emb_w[i] / max_w, ((i - 1) in cset ? "true" : "false"))
            end
        end
    end

    emb_summary = Dict{String,Any}(
        "route0_direct" => s0,
        "route2_kernel" => s2,
        "atom_saving_pct" => round(100.0 * (1.0 - s2["n_emb"] / s0["n_emb"]); digits=2),
    )
    for d in (DATA_DIR, REPO_DIR)
        open(joinpath(d, "embed_summary.json"), "w") do io
            println(io, to_json(emb_summary))
        end
    end
    for fn in ("kernel_emb.metis", "kernel_emb.coords.tsv", "kernel_emb.json")
        cp(joinpath(DATA_DIR, fn), joinpath(REPO_DIR, fn); force=true)
    end
    println(to_json(emb_summary))
end

main()
