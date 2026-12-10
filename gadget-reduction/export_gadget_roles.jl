#!/usr/bin/env julia
# =============================================================================
# export_gadget_roles.jl
#
# Automatically annotates every physical atom in a UnitDiskMapping weighted
# King's-grid embedding with structural & gadget-provenance roles:
#   - parity_role_channel: universal <= 6-channel scheme using only
#       {center_atoms, base_weight, degree, BFS center distance parity}
#   - gadget_role_channel: UnitDiskMapping mapping_history replay classifying
#       Cross, TCon/Branch, Turn/WTurn/BranchFix/EndTurn/TrivialTurn, and
#       CopyLine_pure atoms combined with center-distance parity
#
# Usage:
#   julia --project=D:\desktop\code\UnitDiskMapping export_gadget_roles.jl <in_dir> [out_json]
# =============================================================================

using Serialization
using UnitDiskMapping
using Graphs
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

function load_center_atoms(json_path::AbstractString)
    txt = read(json_path, String)
    m = match(r"\"center_atoms\"\s*:\s*\[([^\]]+)\]", txt)
    m === nothing && error("Could not find center_atoms in $json_path")
    return [parse(Int, strip(x)) for x in split(m.captures[1], ',')]
end

function unwrap_gadget(g)
    cur = g
    while true
        if cur isa UnitDiskMapping.WeightedGadget
            cur = cur.gadget
        elseif cur isa UnitDiskMapping.RotatedGadget || cur isa UnitDiskMapping.ReflectedGadget
            cur = cur.gadget
        else
            return cur
        end
    end
end

function gadget_family_name(g)
    raw = unwrap_gadget(g)
    if raw isa UnitDiskMapping.Cross
        return "Cross"
    elseif raw isa UnitDiskMapping.TCon
        return "TCon"
    elseif raw isa UnitDiskMapping.Branch
        return "Branch"
    elseif raw isa UnitDiskMapping.Turn
        return "Turn"
    elseif raw isa UnitDiskMapping.WTurn
        return "WTurn"
    elseif raw isa UnitDiskMapping.BranchFix
        return "BranchFix"
    elseif raw isa UnitDiskMapping.BranchFixB
        return "BranchFixB"
    elseif raw isa UnitDiskMapping.TrivialTurn
        return "TrivialTurn"
    elseif raw isa UnitDiskMapping.EndTurn
        return "EndTurn"
    elseif raw isa UnitDiskMapping.DanglingLeg
        return "DanglingLeg"
    else
        return string(typeof(raw))
    end
end

function export_roles(in_dir::String, out_json::String)
    jls_path = joinpath(in_dir, "kernel_emb.mapping.jls")
    emb_json_path = joinpath(in_dir, "kernel_emb.json")
    isfile(jls_path) || error("Missing $jls_path")
    isfile(emb_json_path) || error("Missing $emb_json_path")

    data = deserialize(jls_path)
    res = data.res
    gg = res.grid_graph
    g_emb, _ = UnitDiskMapping.graph_and_weights(gg)
    locs = [n.loc for n in gg.nodes]
    base_ws = [Int(n.weight) for n in gg.nodes]
    N = length(locs)

    traced_locs = UnitDiskMapping.trace_centers(res)
    loc_to_idx = Dict(loc => i for (i, loc) in enumerate(locs))
    traced_center_0based = [loc_to_idx[loc] - 1 for loc in traced_locs]
    json_center_0based = load_center_atoms(emb_json_path)
    if Set(traced_center_0based) != Set(json_center_0based)
        error("Center mismatch between trace_centers(res)=$traced_center_0based and kernel_emb.json=$json_center_0based")
    end
    cset = Set(traced_center_0based)

    # Replay mapping_history to record gadget touches for each surviving atom
    touches_meta = [Tuple{String,Bool,Int}[] for _ in 1:N]
    touches_str = [String[] for _ in 1:N]
    for (g, i, j) in res.mapping_history
        mlocs, _, mpins = UnitDiskMapping.mapped_graph(g)
        fam = gadget_family_name(g)
        for (local_id, mloc) in enumerate(mlocs)
            gloc = (mloc.loc[1] + i - 1, mloc.loc[2] + j - 1)
            if haskey(loc_to_idx, gloc)
                idx = loc_to_idx[gloc]
                is_pin = (local_id in mpins)
                push!(touches_meta[idx], (fam, is_pin, local_id))
                push!(touches_str[idx], "$(fam):$(is_pin ? "pin" : "int")#$(local_id)")
            end
        end
    end

    # Multi-source BFS from all center atoms on g_emb
    d_cen = fill(-1, N)
    q = Int[]
    for c0 in traced_center_0based
        idx = c0 + 1
        d_cen[idx] = 0
        push!(q, idx)
    end
    head = 1
    while head <= length(q)
        u = q[head]; head += 1
        for v in neighbors(g_emb, u)
            if d_cen[v] == -1
                d_cen[v] = d_cen[u] + 1
                push!(q, v)
            end
        end
    end
    any(==(-1), d_cen) && error("Disconnected component found in g_emb!")

    deg = [degree(g_emb, i) for i in 1:N]
    min_anc_base_w = minimum(base_ws[i] for i in 1:N if !((i - 1) in cset))

    parity_role_channels = Vector{String}(undef, N)
    gadget_role_channels = Vector{String}(undef, N)
    atom_records = Dict{String,Any}[]

    turn_fams = Set(["Turn", "WTurn", "BranchFix", "BranchFixB", "EndTurn", "TrivialTurn"])
    tcon_fams = Set(["TCon", "Branch"])

    for i in 1:N
        c0 = i - 1
        par = d_cen[i] % 2
        if c0 in cset
            p_role = "CENTER"
            g_role = "CENTER"
        else
            # 1. Universal parity_role (<= 6 channels)
            if base_ws[i] == min_anc_base_w
                p_role = "anc_end_p$(par)"
            elseif deg[i] >= 3
                p_role = "anc_junc_p$(par)"
            else
                p_role = "anc_chain_p$(par)"
            end

            # 2. Automatic UnitDiskMapping gadget_role
            non_dangling = [fam for (fam, _, _) in touches_meta[i] if fam != "DanglingLeg"]
            if any(==("Cross"), non_dangling)
                g_role = "anc_cross_p$(par)"
            elseif base_ws[i] == min_anc_base_w
                if deg[i] >= 3
                    g_role = "anc_end_junc"
                else
                    g_role = "anc_end_turn_p$(par)"
                end
            elseif any(f -> f in tcon_fams, non_dangling)
                g_role = "anc_tcon_p$(par)"
            elseif any(f -> f in turn_fams, non_dangling)
                g_role = "anc_turn_p$(par)"
            else
                g_role = "anc_chain_p$(par)"
            end
        end
        parity_role_channels[i] = p_role
        gadget_role_channels[i] = g_role
        push!(atom_records, Dict(
            "idx" => c0,
            "loc" => [locs[i][1], locs[i][2]],
            "base_weight" => base_ws[i],
            "degree" => deg[i],
            "d_cen" => d_cen[i],
            "parity" => par,
            "touches" => isempty(touches_str[i]) ? ["CopyLine_pure"] : touches_str[i],
            "parity_role" => p_role,
            "gadget_role" => g_role,
        ))
    end

    unique_parity = sort(unique(filter(!=("CENTER"), parity_role_channels)))
    unique_gadget = sort(unique(filter(!=("CENTER"), gadget_role_channels)))

    out_obj = Dict(
        "source_dir" => in_dir,
        "n" => N,
        "m_emb" => ne(g_emb),
        "min_anc_base_w" => min_anc_base_w,
        "center_atoms_0based" => json_center_0based,
        "traced_center_atoms_0based" => traced_center_0based,
        "parity_role_channels" => parity_role_channels,
        "gadget_role_channels" => gadget_role_channels,
        "unique_parity_channels" => unique_parity,
        "unique_gadget_channels" => unique_gadget,
        "n_parity_channels" => length(unique_parity),
        "n_gadget_channels" => length(unique_gadget),
        "atoms" => atom_records,
    )

    mkpath(dirname(out_json))
    open(out_json, "w") do io
        println(io, to_json(out_obj))
    end
    @printf("Exported %s: N=%d, centers=%s | parity_channels=%d %s | gadget_channels=%d %s\n",
            out_json, N, string(json_center_0based),
            length(unique_parity), string(unique_parity),
            length(unique_gadget), string(unique_gadget))
end

function main()
    length(ARGS) >= 1 || error("Usage: export_gadget_roles.jl <in_dir> [out_json]")
    in_dir = ARGS[1]
    out_json = length(ARGS) >= 2 ? ARGS[2] : joinpath(in_dir, "atom_roles.json")
    export_roles(in_dir, out_json)
end

main()
