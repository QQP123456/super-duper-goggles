using LinearAlgebra
using Serialization, TOML
include("polar.jl")

# Mixed-sign phase and drive gradients detect sin sign or column-order mistakes.
polar = [0. 0. 25.; 7.5 -0.6 3.; 2.8 0.7 -4.; 1e-31 0. -30.]
physical = to_physical(polar)
weights = [1. -1. .1; -2. 4. -.6; 3. 1. .8; .2 .3 -.5]
objective(z) = sum(weights .* to_physical(z))
predicted = polar_gradient(polar, weights)
for i in (2,3), col in 1:3
    dir = zeros(size(polar)); dir[i,col] = 1
    eps = 1e-5
    fd = (objective(polar + eps*dir) - objective(polar - eps*dir)) / (2eps)
    @assert isapprox(fd, predicted[i,col]; atol=1e-8)
end
free = vec(polar[2:end-1,:])
@assert assemble(free,polar,physical)[2] == physical
changed = assemble(free .+ .05, polar, physical)[2]
@assert changed[[1,end],:] == physical[[1,end],:]
@assert changed[2:end-1,:] != physical[2:end-1,:]
@assert isapprox(to_polar(physical),polar; atol=1e-13)
@assert optimize_bounds(2)[2,:] == [0,0,-pi,-pi,-40,-40]
@assert optimize_bounds(2)[3,:] == [32,32,pi,pi,45,45]
println("PASS: signed polar chain rule, interior layout, bounds and exact physical endpoints")

if "--saved" in ARGS
    root = normpath(joinpath(@__DIR__,"../../.."))
    report = joinpath(root,"reports/n12-matched-budget-20261125")
    out = joinpath(report,"gradient")
    physical_csv(path) = reduce(vcat, [reshape(parse.(Float64,split(line,',')[2:end]),1,3)
                                       for line in readlines(path)[2:end]])
    start = physical_csv(joinpath(report,"input/start_pulse.csv"))
    summary = TOML.parsefile(joinpath(out,"training_summary.toml"))
    candidates = [deserialize(joinpath(out,"fg_$(lpad(k,3,'0')).jls"))
                  for k in 1:summary["completed_fg"]]
    @assert candidates[1].physical == start
    for (k, candidate) in enumerate(candidates)
        @assert candidate.row.evaluation == k && size(candidate.physical)==(301,3)
        @assert candidate.physical[[1,end],:] == start[[1,end],:]
        @assert all(isfinite,candidate.physical_gradient) && all(isfinite,candidate.pullback)
        for j in 1:3
            @assert all(LOWER[j] .<= candidate.polar[:,j] .<= UPPER[j])
        end
        @assert candidate.pullback == polar_gradient(candidate.polar,candidate.physical_gradient)
        @assert isapprox(candidate.physical,to_physical(candidate.polar);atol=1e-13,rtol=0)
    end
    _, winner = findmin([candidate.row.cost for candidate in candidates])
    @assert winner == summary["best_fg"]
    @assert physical_csv(joinpath(out,"best_pulse.csv")) == candidates[winner].physical
    println("PASS: all saved FG states and pullbacks, exact shared baseline, endpoints and best CSV")
end
