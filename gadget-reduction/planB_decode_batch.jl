#!/usr/bin/env julia
# =============================================================================
# planB_decode_batch.jl
#
# Batch-decodes Monte Carlo defect-injected King's-grid bitstrings back to the
# input graph (original graph for Route 0, kernel graph for Route 2) using
# UnitDiskMapping.map_config_back.
#
# Usage:
#   julia --project=D:\desktop\code\UnitDiskMapping planB_decode_batch.jl <jobs.tsv> [summary.json]
#
# TSV columns (no header, '#' comments ignored):
#   job_id \t mapping_jls \t trials_txt \t out_decoded_txt \t out_summary_json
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

function parse_bitstring(s::AbstractString, n_expected::Int)
    if !occursin(' ', s) && !occursin('\t', s) && length(s) == n_expected
        return [c == '1' ? 1 : (c == '0' ? 0 : error("Invalid bit char '$c'")) for c in s]
    else
        toks = split(s)
        length(toks) == n_expected || error("Expected $n_expected bits, got $(length(toks))")
        return [parse(Int, t) for t in toks]
    end
end

function run_job(job_id::AbstractString, mapping_path::AbstractString,
                 trials_path::AbstractString, out_decoded_path::AbstractString,
                 out_summary_path::AbstractString)
    t0 = time()
    data = deserialize(mapping_path)
    n_emb = nv(data.g_emb)
    n_in = nv(data.g_in)
    in_w = data.in_weights

    n_trials = 0
    n_decode_ok = 0
    n_in_valid = 0
    n_nonbinary = 0
    n_exceptions = 0

    mkpath(dirname(abspath(out_decoded_path)))
    tmp_out = out_decoded_path * ".tmp"
    open(tmp_out, "w") do io_out
        for raw_ln in eachline(trials_path)
            s = strip(raw_ln)
            isempty(s) && continue
            bits_emb = parse_bitstring(s, n_emb)
            n_trials += 1

            decode_ok = true
            binary_ok = true
            in_valid = false
            in_conf = -1
            in_wt = 0
            cfg = zeros(Int, n_in)

            try
                raw_cfg = UnitDiskMapping.map_config_back(data.res, bits_emb)
                length(raw_cfg) == n_in || error("Decoded length $(length(raw_cfg)) != n_in=$n_in")
                cfg = Int.(raw_cfg)
                n_decode_ok += 1
                binary_ok = all(b -> b == 0 || b == 1, cfg)
                if binary_ok
                    in_conf = count_conflicts(data.g_in, cfg)
                    in_valid = (in_conf == 0) && UnitDiskMapping.is_independent_set(data.g_in, cfg)
                    in_valid && (n_in_valid += 1)
                    in_wt = sum(cfg[i] * in_w[i] for i in 1:n_in)
                else
                    n_nonbinary += 1
                end
            catch
                decode_ok = false
                binary_ok = false
                n_exceptions += 1
            end

            println(
                io_out,
                join([decode_ok ? 1 : 0, binary_ok ? 1 : 0, in_valid ? 1 : 0, in_conf, in_wt, cfg...], "\t"),
            )
        end
    end
    mv(tmp_out, out_decoded_path; force=true)

    dt = round(time() - t0; digits=4)
    summary = Dict{String,Any}(
        "job_id" => String(job_id),
        "n_emb" => n_emb,
        "n_in" => n_in,
        "n_trials" => n_trials,
        "n_decode_ok" => n_decode_ok,
        "n_in_valid" => n_in_valid,
        "n_nonbinary" => n_nonbinary,
        "n_exceptions" => n_exceptions,
        "t_sec" => dt,
    )
    mkpath(dirname(abspath(out_summary_path)))
    open(out_summary_path, "w") do io
        println(io, to_json(summary))
    end
    return summary
end

function main()
    length(ARGS) >= 1 || error("Usage: planB_decode_batch.jl <jobs.tsv> [summary.json]")
    jobs_path = ARGS[1]
    summary_path = length(ARGS) >= 2 ? ARGS[2] : nothing
    results = Dict{String,Any}()

    for raw_ln in eachline(jobs_path)
        s = strip(raw_ln)
        (isempty(s) || startswith(s, "#")) && continue
        parts = split(s, '\t')
        length(parts) >= 5 || error("Expected 5 tab-separated columns in $jobs_path: $s")
        job_id, mpath, tpath, opath, spath = parts[1], parts[2], parts[3], parts[4], parts[5]
        rep = run_job(job_id, mpath, tpath, opath, spath)
        results[job_id] = rep
        @printf("[planB_decode] %-36s trials=%d valid=%d nonbin=%d exc=%d t=%.2fs\n",
                job_id, rep["n_trials"], rep["n_in_valid"], rep["n_nonbinary"], rep["n_exceptions"], rep["t_sec"])
        flush(stdout)
    end

    if summary_path !== nothing
        mkpath(dirname(abspath(summary_path)))
        open(summary_path, "w") do io
            println(io, to_json(results))
        end
    end
end

main()
