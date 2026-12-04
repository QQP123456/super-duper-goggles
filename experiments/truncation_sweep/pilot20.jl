using Statistics

const HELPER = joinpath(@__DIR__, "compare.jl")
const SOURCE = read(HELPER, String)
@assert endswith(strip(SOURCE), "main(only(ARGS))")
include_string(Main, replace(SOURCE, r"main\(only\(ARGS\)\)\s*$"=>""), HELPER)
include(joinpath(@__DIR__, "..", "mps_saved_readout_20261116.jl"))

const ROOT = normpath(joinpath(@__DIR__, "../.."))
const CASE = joinpath(ROOT, "reports/random-udg-kernels-20261103/cases/n100_d16_006/reduced")
const C6 = 5517711.009961534

function exact_optima(weights, edges)
    neighbours = zeros(UInt32, length(weights))
    bit(i) = UInt32(1) << (i-1)
    for (i,j) in edges
        neighbours[i] |= bit(j)
        neighbours[j] |= bit(i)
    end
    best = Ref(-1)
    targets = UInt32[]
    function visit(remaining, mask, weight)
        if iszero(remaining)
            if weight > best[]
                empty!(targets)
                best[] = weight
            end
            weight == best[] && push!(targets, mask)
            return
        end
        i = trailing_zeros(remaining)+1
        rest = remaining & ~bit(i)
        visit(rest, mask, weight)
        visit(rest & ~neighbours[i], mask | bit(i), weight+weights[i])
    end
    visit(bit(length(weights)+1)-1, UInt32(0), 0)
    best[], [Int[!iszero(mask & bit(i)) for i in eachindex(weights)] for mask in targets]
end

function main20(out)
    BLAS.set_num_threads(1)
    mkpath(out)
    graphfile = joinpath(CASE, "kernel.kernel_graph")
    coordsfile = joinpath(CASE, "kernel.coords.tsv")
    pulsefile = joinpath(ROOT, "reports/n12-bloqade-native-opt-20261124/summary.toml")
    graph = filter(l->!isempty(l)&&!startswith(l,"%"), readlines(graphfile))
    n, m, _ = parse.(Int, split(graph[1]))
    adjacency = [parse.(Int,split(l)) for l in graph[2:end]]
    weights = first.(adjacency)
    edges = [(i,j) for i in 1:n for j in adjacency[i][2:end] if i<j]
    coordinates = filter(l->!isempty(l)&&!startswith(l,"#"), readlines(coordsfile))
    raw = [parse.(Float64,split(l)[3:4]) for l in coordinates]
    @assert n == length(raw) == length(weights) == 20 && m == length(edges) == 38
    @assert [parse(Int,split(l)[1]) for l in coordinates] == collect(0:n-1)
    pairs = [(i,j) for i in 1:n for j in i+1:n]
    @assert Set(edges) == Set((i,j) for (i,j) in pairs if norm(raw[i]-raw[j]) <= 226812)
    scale = 6/mean(norm(raw[i]-raw[j]) for (i,j) in edges)
    positions = raw .* scale
    optimum, targets = exact_optima(weights, edges)
    lambda = Float64(maximum(weights)+1)
    amplitude, initial, final, bend = TOML.parsefile(pulsefile)["selected_parameters"]
    mindist = minimum(norm(positions[i]-positions[j]) for (i,j) in pairs)
    open(joinpath(out, "input.toml"), "w") do io
        TOML.print(io, Dict("n"=>n, "edges"=>m, "minimum_distance_um"=>mindist,
            "vmax_rad_per_us"=>C6/mindist^6, "scale"=>scale, "lambda"=>lambda,
            "exact_kernel_weight"=>optimum, "exact_targets"=>join.(targets),
            "pulse_parameters"=>[amplitude, initial, final, bend],
            "input_hashes"=>Dict(basename(p)=>bytes2hex(sha256(read(p)))
                for p in (graphfile, coordsfile, pulsefile))))
    end
    rows = NamedTuple[]
    for (chi, steps) in ((16,300),(16,1500),(16,3000),(32,1500))
        dt = 3/steps
        u = range(0, 1; length=steps+1)
        physical = hcat(amplitude .* sinpi.(u).^2, zeros(steps+1),
            initial .- (initial+final) .* (u .+ bend .* u .* (1 .- u)))
        @assert size(physical)==(steps+1,3)
        model = Smooth.build_model(positions, weights, edges, lambda;
            dt, c6=C6, maxdim=chi, cap=chi, cutoff=1e-6)
        hard = Hard.HardFused.Model(model.model, model.full_stars)
        folder = joinpath(out, "chi$(chi)_steps$(steps)")
        println("START chi=",chi," steps=",steps); flush(stdout)
        seconds = @elapsed result = forward(:hard, hard, physical)
        nrm = norm(result.state)
        @assert abs(nrm-1)<1e-8 && isfinite(result.value)
        r = SavedMPSReadout.readout(result.state, collect(1:n), weights, edges, folder;
            shots=4096, seed=20261125, seconds=60., state_id=basename(folder))
        @assert r.summary["shots"] == 4096
        d = real.(expect(result.state, [0. 0.; 0. 1.]))
        @assert length(d)==n && all(-1e-10 .<= d .<= 1+1e-10)
        CSV.write(joinpath(folder,"density.csv"),
            [(atom=i, x=positions[i][1], y=positions[i][2], excitation=d[i]) for i in 1:n])
        popt = sum(SavedMPSReadout.probability(result.state, target) for target in targets)
        weight = isempty(r.legal) ? 0 : first(r.legal).weight
        push!(rows,(;chi, steps, dt, cost=result.value, popt, best_sample_weight=weight,
            legal_samples=r.summary["feasible_samples"], shots=r.summary["shots"],
            legal_low=r.summary["wilson95_low"], legal_high=r.summary["wilson95_high"],
            total_excitation=sum(d), norm=nrm, max_linkdim=maxlinkdim(result.state),
            capped_stars=sum(x.capped_stars for x in result.stats),
            max_local_error=maximum(x.max_discarded_weight for x in result.stats), seconds))
        CSV.write(joinpath(out,"results.csv.writing"),rows)
        mv(joinpath(out,"results.csv.writing"),joinpath(out,"results.csv");force=true)
        println(last(rows)); flush(stdout)
    end
end

main20(only(ARGS))
