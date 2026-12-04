#!/usr/bin/env julia
# =============================================================================
# planA_udm_shots_decode.jl
#
# Batch-decodes 4,096 quantum measurement shots from the 31-atom King's-grid
# embedding back to the 5-vertex K_{2,3} kernel using UnitDiskMapping.map_config_back,
# and also records center-atom readout diagnostics.
#
# Usage:
#   julia --project=D:\desktop\code\UnitDiskMapping planA_udm_shots_decode.jl \
#       <kernel_emb.mapping.jls> <shots_emb.txt> <out_decoded_shots.txt> <out_udm_decode.json>
# =============================================================================

using UnitDiskMapping
using Graphs
using Serialization
using Printf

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

function count_conflicts(g::SimpleGraph, bits::Vector{Int})
    c = 0
    for e in edges(g)
        if bits[src(e)] == 1 && bits[dst(e)] == 1
            c += 1
        end
    end
    return c
end

function main()
    length(ARGS) == 4 || error("Usage: planA_udm_shots_decode.jl <mapping.jls> <shots_emb.txt> <out_decoded_shots.txt> <out_udm_decode.json>")
    mapping_path, shots_path, out_shots_path, out_json_path = ARGS

    data = deserialize(mapping_path)
    n_emb = nv(data.g_emb)
    n_in = nv(data.g_in)
    in_w = data.in_weights
    emb_w = data.emb_weights
    centers_1based = data.center_atoms .+ 1
    overhead_scaled = data.mis_overhead * data.weight_scale

    # Compute exact optimal embedded weight & kernel weight by brute force on kernel (n_in <= 10)
    best_k_w = -1
    for mask in 0:((1 << n_in) - 1)
        bits = [(mask >> (i - 1)) & 1 for i in 1:n_in]
        if count_conflicts(data.g_in, bits) == 0
            w_val = sum(bits[i] * in_w[i] for i in 1:n_in)
            w_val > best_k_w && (best_k_w = w_val)
        end
    end
    expected_opt_emb_w = best_k_w + overhead_scaled

    n_shots = 0
    n_emb_valid = 0
    n_emb_opt = 0
    n_decoded_legal = 0
    n_decoded_opt = 0
    n_weight_identity = 0
    n_center_legal = 0
    n_center_opt = 0
    n_center_matches_decoded = 0

    mkpath(dirname(abspath(out_shots_path)))
    open(out_shots_path, "w") do io_out
        for raw_ln in eachline(shots_path)
            s = strip(raw_ln)
            isempty(s) && continue
            toks = split(s)
            bits_emb = if length(toks) == 1 && length(s) == n_emb
                [c == '1' ? 1 : 0 for c in s]
            else
                [parse(Int, t) for t in toks]
            end
            length(bits_emb) == n_emb || error("Shot length $(length(bits_emb)) != n_emb=$n_emb")
            n_shots += 1

            emb_conf = count_conflicts(data.g_emb, bits_emb)
            emb_valid = (emb_conf == 0)
            emb_valid && (n_emb_valid += 1)

            w_emb = sum(bits_emb[i] * emb_w[i] for i in 1:n_emb)
            is_emb_opt = emb_valid && (w_emb == expected_opt_emb_w)
            is_emb_opt && (n_emb_opt += 1)

            cfg = Int.(UnitDiskMapping.map_config_back(data.res, bits_emb))
            in_conf = count_conflicts(data.g_in, cfg)
            in_legal = (in_conf == 0) && UnitDiskMapping.is_independent_set(data.g_in, cfg)
            w_in = sum(cfg[i] * in_w[i] for i in 1:n_in)

            in_legal && (n_decoded_legal += 1)
            (in_legal && w_in == best_k_w) && (n_decoded_opt += 1)
            (w_emb - overhead_scaled == w_in) && (n_weight_identity += 1)

            center_cfg = [bits_emb[c] for c in centers_1based]
            c_legal = count_conflicts(data.g_in, center_cfg) == 0
            c_w = sum(center_cfg[i] * in_w[i] for i in 1:n_in)
            c_legal && (n_center_legal += 1)
            (c_legal && c_w == best_k_w) && (n_center_opt += 1)
            (center_cfg == cfg) && (n_center_matches_decoded += 1)

            println(io_out, join([in_legal ? 1 : 0, w_in, w_emb, cfg...], " "))
        end
    end

    summary = Dict{String,Any}(
        "n_shots" => n_shots,
        "n_emb" => n_emb,
        "n_in" => n_in,
        "best_kernel_weight" => best_k_w,
        "expected_opt_emb_weight" => expected_opt_emb_w,
        "overhead_scaled" => overhead_scaled,
        "n_emb_valid" => n_emb_valid,
        "n_emb_opt" => n_emb_opt,
        "shot_emb_opt_rate" => n_shots > 0 ? n_emb_opt / n_shots : 0.0,
        "n_decoded_legal" => n_decoded_legal,
        "shot_decoded_legal_rate" => n_shots > 0 ? n_decoded_legal / n_shots : 0.0,
        "n_decoded_opt" => n_decoded_opt,
        "shot_decoded_opt_rate" => n_shots > 0 ? n_decoded_opt / n_shots : 0.0,
        "n_weight_identity_match" => n_weight_identity,
        "n_center_legal" => n_center_legal,
        "shot_center_legal_rate" => n_shots > 0 ? n_center_legal / n_shots : 0.0,
        "n_center_opt" => n_center_opt,
        "shot_center_opt_rate" => n_shots > 0 ? n_center_opt / n_shots : 0.0,
        "n_center_matches_decoded" => n_center_matches_decoded,
    )

    mkpath(dirname(abspath(out_json_path)))
    open(out_json_path, "w") do io
        println(io, to_json(summary))
    end
    println(to_json(summary))
end

main()
