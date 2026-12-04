using Graphs, UnitDiskMapping, TOML

const OUT = only(ARGS)
const SOURCE_EDGES = [(1,2), (1,3), (2,3), (2,4), (3,4)]
const FIGURE_ROWS = [[5], [4,6,7,8], [5,9], [5,9], [5,8], [2,3,4,5,6,7],
                     [1,5], [1,5], [1,4], [0,2,3], [1]]
const FIGURE_PINS = [(1,10), (4,8), (8,4), (4,1)]
const MAX_STATES = 250_000

edgepairs(g) = [(src(e), dst(e)) for e in edges(g)]
bit(state, i) = Int((state >> (i-1)) & 1)
bits(state, n) = [bit(state, i) for i in 1:n]

function independent_masks(g)
    n = nv(g)
    @assert n <= 60
    forbid = [sum((UInt64(1) << (j-1) for j in neighbors(g, i)); init=UInt64(0))
              for i in 1:n]
    states = UInt64[0]
    for i in 1:n
        newbit = UInt64(1) << (i-1)
        for index in eachindex(states)
            if iszero(states[index] & forbid[i])
                push!(states, states[index] | newbit)
                length(states) <= MAX_STATES || error("state cap exceeded")
            end
        end
    end
    return states
end

function writecsv(name, header, rows)
    open(joinpath(OUT, name), "w") do io
        println(io, header)
        for row in rows
            println(io, join(row, ','))
        end
    end
end

function canonical_layout(coords, pins)
    forms = []
    for swap in (false, true), sx in (-1,1), sy in (-1,1)
        transform(p) = swap ? (sx*p[2], sy*p[1]) : (sx*p[1], sy*p[2])
        points = transform.(coords)
        origin = (minimum(first, points), minimum(last, points))
        push!(forms, (sort!([p .- origin for p in points]),
                      [transform(p) .- origin for p in pins]))
    end
    return forms
end

function main()
    mkpath(OUT)
    source_graph = SimpleGraph(4)
    for (i,j) in SOURCE_EDGES
        add_edge!(source_graph, i, j)
    end
    witness = [(0,65),(-30,0),(30,0),(0,-65)]
    distance_rows = [(i,j,sum(abs2,witness[i] .- witness[j]),Int(has_edge(source_graph,i,j)))
                     for i in 1:4 for j in i+1:4]
    @assert all((d2 < 100^2) == (edge == 1) for (_,_,d2,edge) in distance_rows)
    source_states = independent_masks(source_graph)
    @assert source_states == UInt64[0,1,2,4,8,9]
    alpha = maximum(count_ones, source_states)
    writecsv("source_edges.csv", "u,v", SOURCE_EDGES)
    writecsv("source_udg_witness.csv", "u,v,squared_distance_times_10000,edge", distance_rows)
    writecsv("source_vertices.csv", "vertex,x,y,mis_member",
             [(i,witness[i][1]/100,witness[i][2]/100,bit(9,i)) for i in 1:4])
    figure = [(c,r-1) for (r,row) in enumerate(FIGURE_ROWS) for c in row]
    writecsv("figure1b_digitized.csv", "column,row,source_vertex",
             [(c,r,something(findfirst(==((c,r)), FIGURE_PINS),0)) for (c,r) in figure])
    figure_edges = [(i,j) for i in eachindex(figure) for j in i+1:length(figure)
                    if sum(abs2, figure[i] .- figure[j]) <= 2]
    writecsv("figure1b_grid_edges.csv", "u,v", figure_edges)

    # Bias 1/2 per selected source vertex keeps arithmetic exact and gives a uniform MIS objective.
    start = time()
    automatic = map_graph(Weighted(), source_graph; vertex_order=MinhThiTrick())
    # The reversed automatic order aligns the pin labels with the digitized figure.
    order = reverse(getfield.(automatic.lines,:vertex))
    result = map_graph(Weighted(), source_graph; vertex_order=order)
    mapping_seconds = time() - start
    mapped, base_weights = graph_and_weights(result.grid_graph)
    locs = coordinates(result.grid_graph)
    pins = trace_centers(result)
    pin_ids = [something(findfirst(==(p), locs)) for p in pins]
    @assert allunique(pin_ids)
    source_id = Dict(index => vertex for (vertex,index) in enumerate(pin_ids))
    weights = map_weights(result, fill(0.5, 4))
    @assert all(weights[i]-base_weights[i] == (haskey(source_id,i) ? 0.5 : 0) for i in eachindex(weights))
    n = nv(mapped)
    radius = result.grid_graph.radius
    @assert sqrt(2) < radius < 2 && allunique(locs)
    @assert all(has_edge(mapped,i,j) == (sum(abs2,locs[i] .- locs[j]) <= 2)
                for i in 1:n for j in i+1:n)
    for i in 1:n
        expected = [Int(i == j) for j in pin_ids]
        @assert map_config_back(result, bits(UInt64(1) << (i-1),n)) == expected
    end
    writecsv("embedded_vertices.csv", "atom,row,col,base_weight,weight,source_vertex,auxiliary",
             [(i,locs[i]...,base_weights[i],weights[i],get(source_id,i,0),Int(!haskey(source_id,i))) for i in 1:n])
    writecsv("blockade_edges.csv", "u,v", edgepairs(mapped))
    writecsv("gadget_rewrites.csv", "step,pattern_display,row,col,objective_offset",
             [(k,replace(string(typeof(pattern)), ',' => '|'),row,col,mis_overhead(pattern))
              for (k,(pattern,row,col)) in enumerate(result.mapping_history)])
    start = time()
    states = independent_masks(mapped)
    configs = [bits(state,n) for state in states]
    decoded = UnitDiskMapping.map_configs_back(result, configs)
    @assert all(cfg[pin_ids] == out for (cfg,out) in zip(configs,decoded))
    legal = [UnitDiskMapping.is_independent_set(source_graph, cfg) for cfg in decoded]
    target = legal .& (sum.(decoded) .== alpha)
    objectives = [sum(cfg .* weights) for cfg in configs]
    best = maximum(objectives)
    mapped_optimal = objectives .== best
    @assert best == result.mis_overhead + 0.5alpha
    @assert all(target[mapped_optimal])
    writecsv("basis.csv", "mask,mapped_bits,decoded_bits,legal_decode,target,weight,mapped_optimal",
             [(states[k],join(configs[k]),join(decoded[k]),Int(legal[k]),Int(target[k]),
               objectives[k],Int(mapped_optimal[k])) for k in eachindex(states)])
    summary = Dict(
        "julia"=>string(VERSION), "unitdiskmapping"=>string(pkgversion(UnitDiskMapping)),
        "graphs"=>string(pkgversion(Graphs)), "library_entry"=>pathof(UnitDiskMapping),
        "source_mis"=>[1,4], "source_alpha"=>alpha, "source_bias"=>0.5,
        "automatic_line_order"=>getfield.(automatic.lines,:vertex),
        "requested_vertex_order"=>order, "source_line_order"=>getfield.(result.lines,:vertex),
        "pins_in_source_order"=>pin_ids,
        "radius"=>radius, "grid_size"=>collect(size(result.grid_graph)),
        "padding"=>result.padding, "rewrite_count"=>length(result.mapping_history),
        "mapped_atoms"=>n, "mapped_edges"=>ne(mapped), "mis_overhead"=>result.mis_overhead,
        "mapped_optimum"=>best, "mapped_optimum_count"=>count(mapped_optimal),
        "basis_count"=>length(states), "legal_decode_count"=>count(legal), "target_count"=>count(target),
        "figure_atoms"=>length(figure), "figure_edges"=>length(figure_edges),
        "figure_pinned_grid_match"=>(first(canonical_layout(locs,pins)) in canonical_layout(figure,FIGURE_PINS)),
        "mapping_seconds"=>mapping_seconds, "verification_seconds"=>time()-start)
    open(io->TOML.print(io,summary;sorted=true), joinpath(OUT, "mapping.toml"), "w")
    TOML.print(summary; sorted=true)
end

main()
