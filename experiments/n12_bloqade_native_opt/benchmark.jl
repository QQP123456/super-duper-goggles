using LinearAlgebra: BLAS, dot
using TOML
using BloqadeExpr: rydberg_h, SumOfX, SumOfN
using BloqadeMIS: blockade_subspace
using BloqadeODE: BloqadeODE, SchrodingerProblem, Vern8, solve
using YaoSubspaceArrayReg: zero_state, statevec

const C6 = 5517711.009961534
const T = 3.0
const OMEGA_QAA = 2π * 4
const SEARCH_TOL = (1e-7, 1e-9)
const REPLAY_TOL = (1e-9, 1e-11)
const LOWER = (4.0, 4.0, 2.0, -0.85)
const UPPER = (32.0, 45.0, 40.0, 0.85)
const STEP = [6.0, 7.0, 6.0, 0.38]

function geometry(path)
    rows = split.(readlines(path))
    field(key) = only(r[2] for r in rows if r[1] == key)
    @assert field("N") == "12" && field("LABEL") == "n050_d16_010"
    scale, rb = parse(Float64, field("SCALE")), parse(Int, field("RB"))
    vertices = [parse.(Int, r[2:end]) for r in rows if r[1] == "V"]
    @assert first.(vertices) == 0:11
    weights = getindex.(vertices, 2)
    atoms = [(x * scale, y * scale) for (_, _, x, y) in vertices]
    edges = [(i + 1, j + 1) for (i, j) in (parse.(Int, r[2:end]) for r in rows if r[1] == "E")]
    n = length(atoms)
    distances = [(i, j, hypot((atoms[i] .- atoms[j])...)) for i in 1:n for j in i+1:n]
    radius = rb * scale
    @assert length(distances) == 66 && length(edges) == 21
    @assert [(i, j) for (i, j, d) in distances if d <= radius] == edges
    return (; atoms, n, weights, edges, radius, distances)
end

isexcited(mask, i) = !iszero(mask & (1 << (i - 1)))
bits(mask, n) = reverse(string(mask; base=2, pad=n))

function scoring(g)
    masks = 0:(1 << g.n)-1
    weights = [sum(w * isexcited(m, i) for (i, w) in enumerate(g.weights)) for m in masks]
    conflicts = [sum(isexcited(m, i) && isexcited(m, j) for (i, j) in g.edges) for m in masks]
    legal = findall(iszero, conflicts)
    cost = -weights + 11 * conflicts
    opt = only(i for i in legal if weights[i] == maximum(weights[legal]))
    @assert length(legal) == 155 && weights[opt] == 33 && minimum(cost) == -33
    @assert bits(opt - 1, g.n) == "011000100101"
    return (; masks, weights, conflicts, legal, cost, opt)
end

function global_controls(x)
    amp, start_mag, finish, bend = x
    omega(t) = amp * sinpi(t / T)^2
    function detuning(t)
        s = t / T
        return -start_mag + (start_mag + finish) * (s + bend * s * (1 - s))
    end
    return omega, detuning
end

function local_controls(g)
    omega(t) = OMEGA_QAA * sinpi(t / T)^2
    delta = map(g.weights) do weight
        depth = (3 * OMEGA_QAA) * weight / maximum(g.weights)
        t -> depth * (2t / T - 1)
    end
    return omega, delta
end

function solve_native(h, n, basis; tol)
    reg = isnothing(basis) ? zero_state(n) : zero_state(basis)
    u0 = statevec(reg)
    @assert isone(first(u0)) && all(iszero, u0[2:end])
    algo = Vern8()
    prob = SchrodingerProblem(reg, (0.0, T), h; algo, reltol=tol[1], abstol=tol[2],
                              save_on=true, save_end=true, maxiters=150_000)
    run = @timed solve(prob, algo)
    sol = run.value
    @assert BloqadeODE.SciMLBase.successful_retcode(sol)
    @assert only(sol.t) == T
    state = only(sol.u)
    @assert abs(sum(abs2, state) - 1) < 1e-6
    return (; state, seconds=run.time, bytes=run.bytes, accepted=sol.stats.naccept,
            rejected=sol.stats.nreject, peak_rss=Int(Sys.maxrss()))
end

function row_metrics(state, score, basis, n)
    full = zeros(ComplexF64, length(score.masks))
    if isnothing(basis)
        full .= state
    else
        full[basis.subspace_v .+ 1] .= state
    end
    p = abs2.(full)
    leader = score.legal[argmax(p[score.legal])]
    return (; cost=dot(p, score.cost), popt=p[score.opt], legal_rate=sum(p[score.legal]),
            legal_leader=bits(leader - 1, n), leader_weight=score.weights[leader],
            leader_probability=p[leader], norm_squared=sum(p), p, full)
end

function save_wave(path, omega, detuning, n)
    channels = detuning isa AbstractVector ? detuning : [detuning]
    @assert length(channels) in (1, n)
    labels = length(channels) == 1 ? ["delta_bloqade"] : ["delta_bloqade_$i" for i in 0:n-1]
    open(path, "w") do io
        println(io, join(["t_us", "omega_re", "omega_im", labels...], ','))
        for t in range(0, T; length=601)
            println(io, join((t, omega(t), 0.0, (f(t) for f in channels)...), ','))
        end
    end
end

function save_distribution(path, m, score, n)
    open(path, "w") do io
        println(io, "bitstring,probability,cost,weight,conflicts,real,imag")
        for mask in score.masks
            i = mask + 1
            println(io, join((bits(mask, n), m.p[i], score.cost[i], score.weights[i],
                              score.conflicts[i], real(m.full[i]), imag(m.full[i])), ','))
        end
    end
end

function qualification(g, out, x)
    omega, delta = global_controls(x)
    h = rydberg_h(g.atoms; C=C6, Ω=omega, Δ=delta)
    probe = SchrodingerProblem(zero_state(g.n), T, h; algo=Vern8())
    input = zeros(ComplexF64, 1 << g.n)
    output = similar(input)
    t = 0.37T
    input[1] = 1
    probe.f(output, input, nothing, t)
    @assert all(i -> isapprox(im * output[1 + (1 << i)], omega(t) / 2; atol=1e-12), 0:g.n-1)
    input[1] = 0
    open(joinpath(out, "pair_check.csv"), "w") do io
        println(io, "i,j,distance_um,expected_V,measured_V")
        for (i, j, d) in g.distances
            idx = 1 + (1 << (i - 1)) + (1 << (j - 1))
            input[idx] = 1
            probe.f(output, input, nothing, t)
            input[idx] = 0
            expected = C6 / d^6
            measured = im * output[idx] + 2 * delta(t)
            @assert abs(measured - expected) < 1e-9
            println(io, join((i - 1, j - 1, d, expected, real(measured)), ','))
        end
    end
end

function record(io, number, phase, x, m, run)
    println(io, join((number, phase, x..., m.cost, m.legal_rate, m.popt, m.legal_leader,
                      m.leader_weight, m.leader_probability, m.norm_squared,
                      run.seconds, run.bytes, run.accepted, run.rejected, run.peak_rss), ','))
    flush(io)
    println((; number, phase, x, cost=m.cost, legal=m.legal_rate, popt=m.popt, seconds=run.seconds))
    flush(stdout)
end

function run_global(x, tol, g, score)
    omega, delta = global_controls(x)
    h = rydberg_h(g.atoms; C=C6, Ω=omega, Δ=delta)
    run = solve_native(h, g.n, nothing; tol)
    return row_metrics(run.state, score, nothing, g.n), run
end

function wait_budget(out)
    path = joinpath(out, "budget.toml")
    started = time_ns()
    while !isfile(path)
        (time_ns() - started) / 1e9 < 240 || error("No search budget after the pilot")
        sleep(0.5)
    end
    spec = TOML.parsefile(path)
    @assert 1 <= spec["max_search_evals"] <= 32
    @assert 20 <= spec["search_seconds"] <= 700
    return spec
end

function search!(history, out, g, score, x0, initial, pilot_seconds, budget)
    xbest, best, best_id = x0, initial, 1
    step = copy(STEP)
    visited = Set([Tuple(x0)])
    attempts = 0
    accepted_improvements = 0
    started = time_ns()
    max_seconds = Float64(budget["search_seconds"])
    typical = pilot_seconds
    reason = "evaluation_limit"
    while attempts < budget["max_search_evals"]
        anchor = copy(xbest)
        improved = false
        time_limited = false
        for (i, direction) in Iterators.product(1:4, (1, -1))
            candidate = copy(anchor)
            candidate[i] = clamp(anchor[i] + direction * step[i], LOWER[i], UPPER[i])
            key = Tuple(candidate)
            key in visited && continue
            if (time_ns() - started) / 1e9 + 1.15 * typical > max_seconds
                time_limited = true
                break
            end
            attempts >= budget["max_search_evals"] && break
            push!(visited, key)
            attempts += 1
            m, run = run_global(candidate, SEARCH_TOL, g, score)
            typical = max(typical, run.seconds)
            number = attempts + 2
            record(history, number, "global_search", candidate, m, run)
            if m.cost < best.cost - 1e-8
                xbest, best, best_id = candidate, m, number
                accepted_improvements += 1
                improved = true
            end
        end
        if time_limited
            reason = "wall_budget_reserved_for_next_eval"
            break
        end
        if !improved
            step ./= 2
            if maximum(step ./ STEP) < 0.125
                reason = "grid_step_floor"
                break
            end
        end
    end
    return (; xbest, best, best_id, attempts, accepted_improvements, reason,
            search_seconds=(time_ns() - started) / 1e9)
end

function endpoint(path, g, score, global_finish, local_delta)
    couplings = [sum(C6 / d^6 * (isexcited(m, i) && isexcited(m, j))
                     for (i, j, d) in g.distances) for m in score.masks]
    model_energies = (
        ("global_full", collect(eachindex(couplings)), couplings .- global_finish .* count_ones.(score.masks)),
        ("local_tutorial_tail_free", score.legal,
         [-sum(f(T) * isexcited(m, i) for (i, f) in enumerate(local_delta)) for m in score.masks]),
        ("local_transfer_full", collect(eachindex(couplings)),
         [couplings[m+1] - sum(f(T) * isexcited(m, i) for (i, f) in enumerate(local_delta)) for m in score.masks]),
    )
    open(path, "w") do io
        println(io, "model,ground_bitstring,ground_weight,ground_conflicts,ground_energy,optimal_state_energy")
        for (name, allowed, energies) in model_energies
            i = allowed[argmin(energies[allowed])]
            println(io, join((name, bits(i - 1, g.n), score.weights[i], score.conflicts[i],
                              energies[i], energies[score.opt]), ','))
        end
    end
end

function main(geometry_path, out)
    BLAS.set_num_threads(1)
    g = geometry(geometry_path)
    score = scoring(g)
    x0 = [OMEGA_QAA, OMEGA_QAA, C6 / g.radius^6, 0.0]
    println((; julia=VERSION, bloqade_ode=pkgversion(BloqadeODE),
             ordinary_diffeq=pkgversion(BloqadeODE.OrdinaryDiffEq), g.radius, x0))
    flush(stdout)
    qualification(g, out, x0)
    omega, delta = global_controls(x0)
    save_wave(joinpath(out, "global_initial_waveform.csv"), omega, delta, g.n)
    open(joinpath(out, "evaluations.csv"), "w") do history
        println(history, "id,phase,omega_peak,delta_start_mag,delta_finish,bend,cost,legal_rate,popt,legal_leader,leader_weight,leader_probability,norm_squared,solve_seconds,solve_allocated_bytes,accepted_steps,rejected_steps,process_peak_rss_bytes")
        init, r1 = run_global(x0, SEARCH_TOL, g, score)
        record(history, 1, "pilot_search_tolerance", x0, init, r1)
        check, r2 = run_global(x0, REPLAY_TOL, g, score)
        record(history, 2, "pilot_replay_tolerance", x0, check, r2)
        tv = sum(abs, init.p - check.p) / 2
        @assert tv < 1e-4 && abs(init.cost - check.cost) < 1e-3
        save_distribution(joinpath(out, "global_initial_distribution.csv"), check, score, g.n)
        pilot = Dict("warm_strict_seconds" => r2.seconds, "cold_search_seconds" => r1.seconds,
                     "tv" => tv, "cost_difference" => abs(init.cost - check.cost))
        open(joinpath(out, "pilot.toml.tmp"), "w") do io
            TOML.print(io, pilot)
        end
        mv(joinpath(out, "pilot.toml.tmp"), joinpath(out, "pilot.toml"); force=true)
        budget = wait_budget(out)
        result = search!(history, out, g, score, x0, init, r2.seconds, budget)
        id = result.attempts + 3
        x = result.xbest
        final, run = run_global(x, REPLAY_TOL, g, score)
        record(history, id, "global_final_replay", x, final, run)
        omega_final, delta_final = global_controls(x)
        save_wave(joinpath(out, "global_final_waveform.csv"), omega_final, delta_final, g.n)
        save_distribution(joinpath(out, "global_final_distribution.csv"), final, score, g.n)

        basis = blockade_subspace(g.atoms, g.radius)
        @assert basis.subspace_v == score.legal .- 1
        local_omega, local_delta = local_controls(g)
        save_wave(joinpath(out, "local_qaa_waveform.csv"), local_omega, local_delta, g.n)
        tutorial = SumOfX(g.n, local_omega) / 2 - SumOfN(g.n, local_delta)
        reduced = solve_native(tutorial, g.n, basis; tol=REPLAY_TOL)
        m = row_metrics(reduced.state, score, basis, g.n)
        record(history, id + 1, "local_tutorial_tail_free", fill("", 4), m, reduced)
        save_distribution(joinpath(out, "local_tutorial_distribution.csv"), m, score, g.n)
        transfer_h = rydberg_h(g.atoms; C=C6, Ω=local_omega, Δ=local_delta)
        transfer = solve_native(transfer_h, g.n, nothing; tol=REPLAY_TOL)
        transfer_m = row_metrics(transfer.state, score, nothing, g.n)
        record(history, id + 2, "local_transfer_full", fill("", 4), transfer_m, transfer)
        save_distribution(joinpath(out, "local_transfer_distribution.csv"), transfer_m, score, g.n)
        endpoint(joinpath(out, "endpoint_encoding.csv"), g, score, x[3], local_delta)
        summary = Dict(
            "start_parameters" => x0, "selected_parameters" => x, "selected_id" => result.best_id,
            "search_evals" => result.attempts, "total_evolutions" => id + 2,
            "accepted_improvements" => result.accepted_improvements, "stop_reason" => result.reason,
            "search_wall_seconds" => result.search_seconds,
            "replay_tv" => sum(abs, final.p - result.best.p) / 2,
            "replay_cost_difference" => abs(final.cost - result.best.cost),
            "full_basis" => 1 << g.n, "local_tutorial_basis" => length(basis),
        )
        open(joinpath(out, "summary.toml"), "w") do io
            TOML.print(io, summary)
        end
    end
end

main(ARGS...)
