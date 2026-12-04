# =============================================================================
#  adapter_common.jl — shared, read-only adapter helpers
#  ---------------------------------------------------------------------------
#  Loaded after Geometry.jl. It reads geometry/pulse files from the
#  run directory and builds the same SiteLayout in the GRAPE and MPS steps.
#  It never writes into the external MPS tree.
# =============================================================================
using SHA, Printf, LinearAlgebra, CSV, DataFrames, Random, SparseArrays
const PULSE_DURATION_US = 3.0

struct KernelGeometry
    N::Int
    label::String
    rb::Float64
    r_target::Float64
    scale_file::Float64
    weights::Vector{Int}
    positions::Vector{Vector{Float64}}
    edges::Vector{Tuple{Int,Int}}
end

"""Read the normalized geometry.tsv written by mps_pipeline.py."""
function read_geometry(path::AbstractString)
    N = -1
    label = "kernel"
    rb = NaN
    rt = 6.0
    scale_file = NaN
    edge_count = -1
    weight = Dict{Int,Int}()
    pos = Dict{Int,Vector{Float64}}()
    edges = Tuple{Int,Int}[]
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, "#") || startswith(s, "%")) && continue
        t = split(s)
        key = t[1]
        if key == "N"
            N = parse(Int, t[2])
        elseif key == "LABEL"
            label = join(t[2:end], "_")
        elseif key == "RB"
            rb = parse(Float64, t[2])
        elseif key == "R_TARGET"
            rt = parse(Float64, t[2])
        elseif key == "SCALE"
            scale_file = parse(Float64, t[2])
        elseif key == "EDGES"
            edge_count = parse(Int, t[2])
        elseif key == "V"
            i = parse(Int, t[2]) + 1
            weight[i] = parse(Int, t[3])
            pos[i] = [parse(Float64, t[4]), parse(Float64, t[5])]
        elseif key == "E"
            push!(edges, (parse(Int, t[2]) + 1, parse(Int, t[3]) + 1))
        else
            error("unknown geometry line: $(line)")
        end
    end
    N > 0 || error("geometry N missing or zero")
    length(pos) == N || error("geometry has $(length(pos)) vertices, N=$(N)")
    length(weight) == N || error("geometry has $(length(weight)) weights, N=$(N)")
    edge_count == length(edges) ||
        error("geometry EDGES=$(edge_count) but $(length(edges)) E lines")
    for (i, j) in edges
        1 <= i <= N && 1 <= j <= N && i < j ||
            error("bad edge ($(i),$(j)) for N=$(N)")
    end
    any(weight[i] <= 0 for i in 1:N) && error("all weights must be positive")
    positions = [pos[i] for i in 1:N]
    weights = [weight[i] for i in 1:N]
    return KernelGeometry(N, String(label), rb, rt, scale_file,
                          weights, positions, edges)
end

"""Build the exact same scaled SiteLayout in both adapter steps."""
function build_layout(g::KernelGeometry)
    isempty(g.edges) && error("geometry has no edges; use the trivial-kernel path")
    mean_edge = sum(norm(g.positions[i] - g.positions[j]) for (i, j) in g.edges) /
                length(g.edges)
    mean_edge > 0 || error("degenerate geometry: zero mean edge length")
    base = SiteLayout(g.N, g.positions, g.edges, g.label, mean_edge, mean_edge)
    l = layout_for_R(base, g.r_target)
    scale = l.R0 / base.R0
    if isfinite(g.scale_file) && abs(scale - g.scale_file) > 1e-8 * max(1.0, abs(scale))
        error("geometry SCALE=$(g.scale_file) disagrees with computed scale=$(scale)")
    end
    return l, mean_edge, scale
end

mean_edge(l::SiteLayout) =
    sum(norm(l.positions[i] - l.positions[j]) for (i, j) in l.edges) / length(l.edges)

function read_kv(path::AbstractString)
    d = Dict{String,String}()
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, "#")) && continue
        occursin('=', s) || continue
        k, v = split(s, '=', limit = 2)
        d[strip(k)] = strip(v)
    end
    return d
end

function write_kv(path::AbstractString, pairs)
    open(path, "w") do io
        for (k, v) in pairs
            println(io, "$(k)=$(v)")
        end
    end
end

sha256_hex(path::AbstractString) = bytes2hex(sha256(read(path)))

"""Weighted MWIS diagonal: E(s) = -Σ w_i s_i + λ Σ_edges s_u s_v."""
function cost_diag_weighted(N::Int, weights::Vector{Int}, edges::Vector{Tuple{Int,Int}},
                            lambda::Float64)
    d = 2^N
    diag = zeros(Float64, d)
    for k in 1:d
        s = task_bitstring(k, N)      # leftmost = atom 1
        wsum = 0.0
        pen = 0.0
        for i in 1:N
            s[i] == '1' && (wsum += weights[i])
        end
        for (u, v) in edges
            (s[u] == '1' && s[v] == '1') && (pen += 1.0)
        end
        diag[k] = -wsum + lambda * pen
    end
    return diag
end

function sample_cost(bits::Vector{Int}, weights::Vector{Int},
                     edges::Vector{Tuple{Int,Int}}, lambda::Float64)
    wsum = 0
    for i in eachindex(bits)
        bits[i] == 1 && (wsum += weights[i])
    end
    pen = 0
    for (u, v) in edges
        (bits[u] == 1 && bits[v] == 1) && (pen += 1)
    end
    return -Float64(wsum) + lambda * Float64(pen)
end

function read_pulse(path::AbstractString)
    df = CSV.read(path, DataFrame; delim = ',')
    for c in ("t", "omega_re", "omega_im", "delta")
        c in names(df) || error("pulse file missing column $(c)")
    end
    t = Float64.(df.t)
    re = Float64.(df.omega_re)
    im = Float64.(df.omega_im)
    d = Float64.(df.delta)
    length(t) >= 2 || error("pulse file has fewer than 2 samples")
    issorted(t) || error("pulse time grid is not sorted")
    all(isfinite, t) && all(isfinite, re) && all(isfinite, im) && all(isfinite, d) ||
        error("pulse contains non-finite values")
    (t[1] <= 0.0 && t[end] >= 0.99 * PULSE_DURATION_US) ||
        error("pulse time grid does not cover the 3 μs run")
    return t, re, im, d
end

arg_value(args, name, default) =
    (i = findfirst(==(name), args); i === nothing ? default : args[i + 1])
has_flag(args, name) = name in args

"""A deterministic geometric path for MPS; perm[i] is the original kernel site.
Only the tensor-network order changes; graph numbering and output stay fixed.
"""
function spatial_site_order(l::SiteLayout;method="rcm")
    n=l.N
    if method=="rcm"
        adj=[Int[] for _ in 1:n]
        for (i,j) in l.edges
            push!(adj[i],j);push!(adj[j],i)
        end
        seen=falses(n);order=Int[]
        while !all(seen)
            candidates=findall(!,seen)
            start=first(sort(candidates;by=i->(length(adj[i]),i)))
            queue=[start];seen[start]=true;component=Int[];head=1
            while head<=length(queue)
                v=queue[head];head+=1;push!(component,v)
                neighbors=sort([w for w in adj[v] if !seen[w]];by=w->(length(adj[w]),w))
                for w in neighbors
                    !seen[w] && (seen[w]=true;push!(queue,w))
                end
            end
            append!(order,reverse(component))
        end
        inverse=invperm(order)
        edges=[minmax(inverse[i],inverse[j]) for (i,j) in l.edges]
        return SiteLayout(n,l.positions[order],edges,l.label,l.R0,l.R),order
    end
    method=="nearest" || error("site order must be rcm or nearest")
    remaining=collect(1:n)
    start=argmin([(p[1],p[2]) for p in l.positions])
    order=Int[popat!(remaining,start)]
    while !isempty(remaining)
        last=l.positions[order[end]]
        k=argmin([sum(abs2,l.positions[j]-last) for j in remaining])
        push!(order,popat!(remaining,k))
    end
    inverse=invperm(order)
    edges=[minmax(inverse[i],inverse[j]) for (i,j) in l.edges]
    reordered=SiteLayout(n,l.positions[order],edges,l.label,l.R0,l.R)
    return reordered,order
end

# Shared coarse-control/fine-evolution interpolation and its transpose contract.
function control_interpolation(count::Int,q::Int)
    count>=2 && q>=1 || throw(ArgumentError("at least two control nodes and integer q>=1 required"))
    fine=q*(count-1)+1;rows=Int[];cols=Int[];values=Float64[]
    for m in 0:fine-1
        k,r=divrem(m,q)
        push!(rows,m+1);push!(cols,k+1);push!(values,1-r/q)
        if r!=0
            push!(rows,m+1);push!(cols,k+2);push!(values,r/q)
        end
    end
    sparse(rows,cols,values,fine,count)
end
