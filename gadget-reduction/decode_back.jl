#!/usr/bin/env julia
# =============================================================================
# decode_back.jl
# Decodes a lifted King's-grid solution (lifted.sol from bridge.py / workflow.py)
# back to the original graph via UnitDiskMapping.map_config_back and checks:
#   1. Validity & weight on the embedded King's grid graph G_emb
#   2. Validity & weight/size of the decoded solution on the original graph G
#   3. Exact optimality match (when exact_orig is known)
# =============================================================================

using UnitDiskMapping
using Graphs
using Serialization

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

function read_solution_vec(path::AbstractString)
    bits = Int[]
    for ln in eachline(path)
        s = strip(ln)
        (isempty(s) || startswith(s, "#")) && continue
        for tok in split(s)
            push!(bits, parse(Int, tok))
        end
    end
    return bits
end

function check_independent(g::SimpleGraph, bits::Vector{Int})
    conflicts = 0
    for e in edges(g)
        if bits[src(e)] == 1 && bits[dst(e)] == 1
            conflicts += 1
        end
    end
    return conflicts
end

function decode_one(mapping_path::AbstractString, sol_path::AbstractString)
    data = deserialize(mapping_path)
    bits_emb = read_solution_vec(sol_path)
    n_emb = nv(data.g_emb)
    length(bits_emb) == n_emb || error("Solution length $(length(bits_emb)) != n_emb $n_emb")

    emb_conflicts = check_independent(data.g_emb, bits_emb)
    emb_weight = sum(bits_emb[i] * data.emb_weights[i] for i in 1:n_emb)
    emb_size = sum(bits_emb)

    cfg_decoded = Int.(map_config_back(data.res, bits_emb))
    orig_conflicts = check_independent(data.g_orig, cfg_decoded)
    orig_valid = (orig_conflicts == 0) && UnitDiskMapping.is_independent_set(data.g_orig, cfg_decoded)
    orig_size = sum(cfg_decoded)
    orig_weight = sum(cfg_decoded[i] * data.orig_weights[i] for i in 1:nv(data.g_orig))

    center_readout = [bits_emb[idx + 1] for idx in data.center_atoms]
    center_matches_decode = (center_readout == cfg_decoded)

    exact_match = data.exact_orig.known ? (orig_valid && orig_weight == data.exact_orig.opt_weight) : nothing
    emb_opt_match = data.expected_emb_opt >= 0 ? (emb_conflicts == 0 && emb_weight == data.expected_emb_opt) : nothing

    return Dict{String,Any}(
        "mode" => data.mode,
        "n_orig" => nv(data.g_orig),
        "n_emb" => n_emb,
        "emb_conflicts" => emb_conflicts,
        "emb_valid" => emb_conflicts == 0,
        "emb_size" => emb_size,
        "emb_weight" => emb_weight,
        "expected_emb_opt_weight" => data.expected_emb_opt,
        "emb_opt_match" => emb_opt_match,
        "decoded_bits" => cfg_decoded,
        "decoded_selected_1based" => findall(==(1), cfg_decoded),
        "orig_conflicts" => orig_conflicts,
        "orig_valid" => orig_valid,
        "orig_size" => orig_size,
        "orig_weight" => orig_weight,
        "exact_orig_known" => data.exact_orig.known,
        "exact_orig_opt_weight" => data.exact_orig.opt_weight,
        "exact_orig_match" => exact_match,
        "center_matches_decode" => center_matches_decode,
    )
end

function main()
    if length(ARGS) >= 2 && ARGS[1] == "--batch"
        # TSV file with columns: id\tmapping_path\tsol_path\tout_json
        batch_tsv = ARGS[2]
        out_all = length(ARGS) >= 3 ? ARGS[3] : nothing
        results = Dict{String,Any}()
        for ln in eachline(batch_tsv)
            s = strip(ln)
            isempty(s) && continue
            parts = split(s, '\t')
            id, mpath, spath, opath = parts[1], parts[2], parts[3], parts[4]
            rep = decode_one(mpath, spath)
            open(opath, "w") do io
                println(io, to_json(rep))
            end
            results[id] = rep
        end
        if out_all !== nothing
            open(out_all, "w") do io
                println(io, to_json(results))
            end
        end
        println("Decoded $(length(results)) solutions.")
        return
    end
    length(ARGS) >= 2 || error("Usage: decode_back.jl <mapping.jls> <lifted.sol> [out.json]  OR  decode_back.jl --batch <jobs.tsv> [summary.json]")
    mapping_path = ARGS[1]
    sol_path = ARGS[2]
    out_path = length(ARGS) >= 3 ? ARGS[3] : nothing

    report = decode_one(mapping_path, sol_path)
    out_str = to_json(report)
    if out_path !== nothing
        open(out_path, "w") do io
            println(io, out_str)
        end
    end
    println(out_str)
end

main()
