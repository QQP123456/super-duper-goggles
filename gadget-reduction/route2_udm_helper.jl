#!/usr/bin/env julia
# =============================================================================
# route2_udm_helper.jl
#
# UnitDiskMapping.jl Weighted King's-Grid Gadget helper for Route 2:
#   "Unrestricted Reduce First -> Weighted King's-Grid Gadget -> Solve -> Double-Lift"
#
# Commands:
#   embed <in.metis> <out_prefix> [max_exact_n]
#   decode <mapping.jls> <emb_sol.txt> <out_ksol.txt> <out_report.json>
#   --batch-embed <jobs.tsv> [summary.json]
#       TSV columns: id \t in_metis \t out_prefix [\t max_exact_n]
#   --batch-decode <jobs.tsv> [summary.json]
#       TSV columns: id \t mapping_jls \t emb_sol_txt \t out_ksol_txt \t out_report_json
# =============================================================================

using UnitDiskMapping
using Graphs
using Serialization
using Printf

# ---------- JSON serialization (zero external dependencies) ----------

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

# ---------- METIS & Solution I/O ----------

function read_metis_graph(path::AbstractString)
    lines = String[]
    for raw_ln in eachline(path)
        s = strip(raw_ln)
        if startswith(s, "%") || startswith(s, "#") || (isempty(s) && isempty(lines))
            continue
        end
        push!(lines, s)
    end
    isempty(lines) && error("Empty METIS file: $path")

    head = split(lines[1])
    length(head) >= 2 || error("Invalid METIS header in $path: $(lines[1])")
    n = parse(Int, head[1])
    m_decl = parse(Int, head[2])
    fmt = length(head) >= 3 ? parse(Int, head[3]) : 0
    read_nw = fmt in (10, 11)
    read_ew = fmt in (1, 11)

    length(lines) - 1 == n || error("METIS header n=$n does not match $(length(lines) - 1) vertex lines in $path")

    weights = ones(Int, n)
    g = SimpleGraph(n)

    for i in 1:n
        toks = split(lines[i + 1])
        pos = 1
        if read_nw
            isempty(toks) && error("Missing vertex weight on vertex $i in $path")
            weights[i] = parse(Int, toks[1])
            pos = 2
        end
        while pos <= length(toks)
            nbr = parse(Int, toks[pos])
            pos += 1
            if read_ew
                pos <= length(toks) || error("Missing edge weight on vertex $i in $path")
                pos += 1
            end
            1 <= nbr <= n || error("Neighbor $nbr out of range 1..$n on vertex $i")
            nbr == i && error("Self-loop on vertex $i in $path")
            add_edge!(g, i, nbr)
        end
    end

    ne(g) == m_decl || @warn "METIS declared m=$m_decl but parsed ne=$(ne(g)) in $path"
    all(>(0), weights) || error("All vertex weights must be positive in $path, got min=$(minimum(weights))")
    return g, weights
end

function write_pipeline_inputs(prefix::AbstractString, g::SimpleGraph,
                               coords::Vector{Tuple{Float64,Float64}},
                               weights::Vector{Int}, rb::Float64,
                               meta::Dict{String,Any})
    n = nv(g)
    m = ne(g)
    @assert length(coords) == n
    @assert length(weights) == n
    @assert all(>(0), weights)

    mkpath(dirname(abspath(prefix)))

    # 1. Weighted METIS (fmt=10, 1-based)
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

    # 3. JSON metadata
    meta_out = copy(meta)
    meta_out["rb"] = rb
    open(prefix * ".json", "w") do io
        println(io, to_json(meta_out))
    end
end

function read_solution_vec(path::AbstractString)
    bits = Int[]
    for raw_ln in eachline(path)
        s = strip(raw_ln)
        (isempty(s) || startswith(s, "#") || startswith(s, "%")) && continue
        for tok in split(s)
            v = parse(Int, tok)
            (v == 0 || v == 1) || error("Expected 0/1 bit in $path, got $v")
            push!(bits, v)
        end
    end
    return bits
end

function count_conflicts(g::SimpleGraph, bits::Vector{Int})
    conflicts = 0
    for e in edges(g)
        if bits[src(e)] == 1 && bits[dst(e)] == 1
            conflicts += 1
        end
    end
    return conflicts
end

# ---------- Core Embed & Decode ----------

function embed_one(in_metis::AbstractString, out_prefix::AbstractString, max_exact_n::Int=22)
    g, w_in = read_metis_graph(in_metis)
    n_in = nv(g)
    m_in = ne(g)
    n_in > 0 || error("Cannot embed empty graph (n_in=0): $in_metis")

    order = n_in <= max_exact_n ? MinhThiTrick() : Greedy()
    order_name = n_in <= max_exact_n ? "MinhThiTrick" : "Greedy"

    t0 = time()
    res = UnitDiskMapping.map_graph(Weighted(), g; vertex_order=order)
    gg = res.grid_graph
    g_emb, _ = UnitDiskMapping.graph_and_weights(gg)
    nodes = gg.nodes
    n_emb = length(nodes)
    m_emb = ne(g_emb)
    coords = [(Float64(nd.loc[1]), Float64(nd.loc[2])) for nd in nodes]

    max_w = maximum(w_in)
    w_src = Float64.(w_in) ./ (2.0 * max_w)
    raw_w = UnitDiskMapping.map_weights(res, w_src)
    weight_scale = 2 * max_w
    scaled_w = raw_w .* weight_scale
    @assert all(v -> abs(v - round(v)) < 1e-5 && round(Int, v) > 0, scaled_w) "Non-integer or non-positive scaled weights!"
    emb_weights = round.(Int, scaled_w)

    t_map_sec = round(time() - t0; digits=4)

    rb = Float64(gg.radius)
    @assert abs(rb - 1.5) < 1e-9 "Expected King's UDG radius rb=1.5, got $rb"
    grid_rows, grid_cols = gg.size

    # Verify King's UDG radius rb=1.5 reproduces the exact edge set of g_emb
    expected_edges = 0
    rb2 = rb^2 + 1e-9
    for i in 1:(n_emb - 1)
        xi, yi = coords[i]
        for j in (i + 1):n_emb
            d2 = (xi - coords[j][1])^2 + (yi - coords[j][2])^2
            in_udg = d2 <= rb2
            in_graph = has_edge(g_emb, i, j)
            @assert in_udg == in_graph "UDG radius verification failed at ($i, $j) for $in_metis"
            in_udg && (expected_edges += 1)
        end
    end
    @assert expected_edges == m_emb

    centers = UnitDiskMapping.trace_centers(res)
    site_index = Dict(nd.loc => i for (i, nd) in enumerate(nodes))
    center_atoms = [site_index[c] - 1 for c in centers]  # 0-based
    mis_overhead = Int(res.mis_overhead)

    emb_min_w = minimum(emb_weights)
    emb_max_w = maximum(emb_weights)
    emb_weight_ratio = round(emb_max_w / emb_min_w; digits=4)

    summary = Dict{String,Any}(
        "n_in" => n_in,
        "m_in" => m_in,
        "n_emb" => n_emb,
        "m_emb" => m_emb,
        "grid_rows" => grid_rows,
        "grid_cols" => grid_cols,
        "weight_scale" => weight_scale,
        "emb_min_w" => emb_min_w,
        "emb_max_w" => emb_max_w,
        "emb_weight_ratio" => emb_weight_ratio,
        "mis_overhead" => mis_overhead,
        "t_map_sec" => t_map_sec,
        "vertex_order" => order_name,
        "udg_verified" => true,
        "rb" => rb,
    )

    meta = copy(summary)
    meta["in_weights"] = w_in
    meta["center_atoms"] = center_atoms
    meta["in_metis"] = abspath(in_metis)

    write_pipeline_inputs(out_prefix, g_emb, coords, emb_weights, rb, meta)
    serialize(out_prefix * ".mapping.jls", (
        res=res,
        g_in=g,
        g_emb=g_emb,
        in_weights=w_in,
        emb_weights=emb_weights,
        weight_scale=weight_scale,
        mis_overhead=mis_overhead,
        center_atoms=center_atoms,
    ))

    return summary
end

function decode_one(mapping_path::AbstractString, emb_sol_path::AbstractString,
                    out_ksol_path::AbstractString, out_report_path::AbstractString)
    data = deserialize(mapping_path)
    bits_emb = read_solution_vec(emb_sol_path)
    n_emb = nv(data.g_emb)
    n_in = nv(data.g_in)
    length(bits_emb) == n_emb || error("Embedded solution length $(length(bits_emb)) != n_emb $n_emb")

    emb_conflicts = count_conflicts(data.g_emb, bits_emb)
    emb_valid = (emb_conflicts == 0)
    emb_size = sum(bits_emb)
    emb_weight = sum(bits_emb[i] * data.emb_weights[i] for i in 1:n_emb)

    cfg_decoded = Int.(UnitDiskMapping.map_config_back(data.res, bits_emb))
    length(cfg_decoded) == n_in || error("Decoded length $(length(cfg_decoded)) != n_in $n_in")

    in_conflicts = count_conflicts(data.g_in, cfg_decoded)
    in_valid = (in_conflicts == 0) && UnitDiskMapping.is_independent_set(data.g_in, cfg_decoded)
    in_size = sum(cfg_decoded)
    in_weight = sum(cfg_decoded[i] * data.in_weights[i] for i in 1:n_in)

    overhead_scaled = data.mis_overhead * data.weight_scale
    weight_from_emb_minus_overhead = emb_weight - overhead_scaled
    weight_identity_match = (weight_from_emb_minus_overhead == in_weight)

    mkpath(dirname(abspath(out_ksol_path)))
    tmp_ksol = out_ksol_path * ".tmp"
    open(tmp_ksol, "w") do io
        for b in cfg_decoded
            println(io, b)
        end
    end
    mv(tmp_ksol, out_ksol_path; force=true)

    report = Dict{String,Any}(
        "n_in" => n_in,
        "n_emb" => n_emb,
        "emb_conflicts" => emb_conflicts,
        "emb_valid" => emb_valid,
        "emb_size" => emb_size,
        "emb_weight" => emb_weight,
        "mis_overhead" => data.mis_overhead,
        "weight_scale" => data.weight_scale,
        "overhead_scaled" => overhead_scaled,
        "weight_from_emb_minus_overhead" => weight_from_emb_minus_overhead,
        "weight_identity_match" => weight_identity_match,
        "in_conflicts" => in_conflicts,
        "in_valid" => in_valid,
        "orig_valid" => in_valid,
        "in_size" => in_size,
        "in_weight" => in_weight,
        "decoded_bits" => cfg_decoded,
        "out_ksol_path" => abspath(out_ksol_path),
    )

    mkpath(dirname(abspath(out_report_path)))
    open(out_report_path, "w") do io
        println(io, to_json(report))
    end

    return report
end

# ---------- CLI Entrypoint ----------

function main()
    length(ARGS) >= 1 || error("Usage: route2_udm_helper.jl <embed|decode|--batch-embed|--batch-decode> ...")
    cmd = ARGS[1]

    if cmd == "embed"
        length(ARGS) >= 3 || error("Usage: embed <in.metis> <out_prefix> [max_exact_n]")
        in_metis = ARGS[2]
        out_prefix = ARGS[3]
        max_exact_n = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 22
        summary = embed_one(in_metis, out_prefix, max_exact_n)
        println(to_json(summary))
    elseif cmd == "decode"
        length(ARGS) >= 5 || error("Usage: decode <mapping.jls> <emb_sol.txt> <out_ksol.txt> <out_report.json>")
        report = decode_one(ARGS[2], ARGS[3], ARGS[4], ARGS[5])
        println(to_json(report))
    elseif cmd == "--batch-embed"
        length(ARGS) >= 2 || error("Usage: --batch-embed <jobs.tsv> [summary.json]")
        jobs_path = ARGS[2]
        summary_path = length(ARGS) >= 3 ? ARGS[3] : nothing
        results = Dict{String,Any}()
        for raw_ln in eachline(jobs_path)
            s = strip(raw_ln)
            (isempty(s) || startswith(s, "#")) && continue
            parts = split(s, '\t')
            length(parts) >= 3 || error("Expected at least 3 tab-separated columns in $jobs_path: $s")
            id, in_metis, out_prefix = parts[1], parts[2], parts[3]
            max_exact_n = length(parts) >= 4 ? parse(Int, parts[4]) : 22
            rep = embed_one(in_metis, out_prefix, max_exact_n)
            results[id] = rep
            @printf("[embed] %-32s (%3d,%4d) -> (%4d,%5d) grid=%dx%d wratio=%.2f t=%.2fs\n",
                    id, rep["n_in"], rep["m_in"], rep["n_emb"], rep["m_emb"],
                    rep["grid_rows"], rep["grid_cols"], rep["emb_weight_ratio"], rep["t_map_sec"])
            flush(stdout)
        end
        if summary_path !== nothing
            mkpath(dirname(abspath(summary_path)))
            open(summary_path, "w") do io
                println(io, to_json(results))
            end
        end
        println(to_json(results))
    elseif cmd == "--batch-decode"
        length(ARGS) >= 2 || error("Usage: --batch-decode <jobs.tsv> [summary.json]")
        jobs_path = ARGS[2]
        summary_path = length(ARGS) >= 3 ? ARGS[3] : nothing
        results = Dict{String,Any}()
        for raw_ln in eachline(jobs_path)
            s = strip(raw_ln)
            (isempty(s) || startswith(s, "#")) && continue
            parts = split(s, '\t')
            length(parts) >= 5 || error("Expected 5 tab-separated columns in $jobs_path: $s")
            id, mpath, esol, ksol, rjson = parts[1], parts[2], parts[3], parts[4], parts[5]
            rep = decode_one(mpath, esol, ksol, rjson)
            results[id] = rep
            @printf("[decode] %-32s emb_valid=%s in_valid=%s in_w=%d id_match=%s\n",
                    id, string(rep["emb_valid"]), string(rep["in_valid"]),
                    rep["in_weight"], string(rep["weight_identity_match"]))
            flush(stdout)
        end
        if summary_path !== nothing
            mkpath(dirname(abspath(summary_path)))
            open(summary_path, "w") do io
                println(io, to_json(results))
            end
        end
        println(to_json(results))
    else
        error("Unknown command: $cmd")
    end
end

main()
