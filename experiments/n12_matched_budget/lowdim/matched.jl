using LinearAlgebra: BLAS, dot
using TOML
using SHA
using BloqadeExpr: rydberg_h
using BloqadeODE: BloqadeODE, SchrodingerProblem, Vern8, solve
using YaoSubspaceArrayReg: zero_state, statevec

const SCIML = BloqadeODE.SciMLBase
const C6 = 5517711.009961534
const T = 3.0
const X0 = [31.132741228718345, 25.132741228718345, 32.77404760876945, 0.0]
const LOWER = [4.0, 4.0, 2.0, -0.85]
const UPPER = [32.0, 45.0, 40.0, 0.85]
const STEP = [3.0, 3.5, 3.0, 0.19]
const ACTIVE_NS = UInt64(600_000_000_000)
const SEARCH_TOL = (1e-7, 1e-9)
const REPLAY_TOL = (1e-10, 1e-12)
const HEADER = "t,omega_re,omega_im,delta"
const MASKS = 0:4095

function read_geometry(path)
    rows = split.(readlines(path))
    attr(name) = only(r[2] for r in rows if r[1] == name)
    @assert attr("LABEL") == "n050_d16_010" && attr("N") == "12"
    scale = parse(Float64, attr("SCALE"))
    vertices = [parse.(Int, r[2:end]) for r in rows if r[1] == "V"]
    @assert first.(vertices) == 0:11
    atoms = [(x * scale, y * scale) for (_, _, x, y) in vertices]
    weights = getindex.(vertices, 2)
    edges = [(i + 1, j + 1) for (i, j) in (parse.(Int, r[2:3]) for r in rows if r[1] == "E")]
    radius = parse(Int, attr("RB")) * scale
    pairs = [(i, j) for i in 1:12 for j in i+1:12]
    @assert length(pairs) == 66 && length(edges) == 21
    @assert [p for p in pairs if hypot((atoms[p[1]] .- atoms[p[2]])...) <= radius] == edges
    return (; atoms, weights, edges)
end

excited(mask, site) = !iszero(mask & (1 << (site - 1)))
bitstring_original(mask) = reverse(string(mask; base=2, pad=12))

function scoring(g)
    weights = [sum(w * excited(mask, i) for (i, w) in enumerate(g.weights)) for mask in MASKS]
    conflicts = [sum(excited(mask, i) && excited(mask, j) for (i, j) in g.edges) for mask in MASKS]
    cost = -weights + 11 * conflicts
    legal = findall(iszero, conflicts)
    opt = only(i for i in legal if weights[i] >= 33)
    @assert length(legal) == 155 && weights[opt] == 33 && minimum(cost) == -33
    @assert bitstring_original(opt - 1) == "011000100101"
    return (; weights, conflicts, cost, legal, opt)
end

function read_pulse(path)
    lines = readlines(path)
    @assert strip(replace(first(lines), '\ufeff' => "")) == HEADER
    values = [Tuple(parse.(Float64, split(line, ','))) for line in lines[2:end]]
    @assert length(values) == 301 && all(r -> length(r) == 4 && all(isfinite, r), values)
    times = first.(values)
    @assert maximum(abs, times - collect(0:300) ./ 100) <= 1e-12
    @assert first(times) == 0 && last(times) == T && all(>(0), diff(times))
    return (; times, re=getindex.(values, 2), im=getindex.(values, 3), delta=last.(values))
end

function generated(x, times)
    amp, start, finish, bend = x
    s = times ./ T
    re = amp .* sinpi.(s) .^ 2
    delta = start .- (start + finish) .* (s .+ bend .* s .* (1 .- s))
    return (; times, re, im=zeros(length(times)), delta)
end

function linear(t, times, values)
    i = clamp(searchsortedlast(times, t), 1, length(times) - 1)
    fraction = (t - times[i]) / (times[i+1] - times[i])
    return (1 - fraction) * values[i] + fraction * values[i+1]
end

function hamiltonian(p, g; force_complex=false)
    delta(t) = -linear(t, p.times, p.delta)
    if !force_complex && all(iszero, p.im)
        omega(t) = linear(t, p.times, p.re)
        return rydberg_h(g.atoms; C=C6, Ω=omega, Δ=delta)
    end
    drive = complex.(p.re, p.im)
    value(t) = linear(t, p.times, drive)
    return rydberg_h(g.atoms; C=C6, Ω=t -> abs(value(t)), ϕ=t -> angle(value(t)), Δ=delta)
end

function evaluate(p, g, score, tol, deadline; force_complex=false)
    h = hamiltonian(p, g; force_complex)
    reg = zero_state(12)
    state = statevec(reg)
    @assert length(state) == 4096 && isone(first(state)) && all(iszero, state[2:end])
    algo = Vern8()
    stop = SCIML.DiscreteCallback(
        (u, t, integrator) -> time_ns() >= deadline,
        integrator -> SCIML.terminate!(integrator); save_positions=(false, false),
    )
    prob = SchrodingerProblem(reg, (0.0, T), h; algo, reltol=tol[1], abstol=tol[2],
                              tstops=p.times[2:end-1], maxiters=150_000, save_on=true,
                              save_end=true, callback=stop)
    run = @timed solve(prob, algo)
    sol = run.value
    time_ns() >= deadline && return nothing
    @assert SCIML.successful_retcode(sol) && only(sol.t) == T
    final = only(sol.u)
    probs = abs2.(final)
    norm_squared = sum(probs)
    @assert abs(norm_squared - 1) < 1e-6
    leader = score.legal[argmax(probs[score.legal])]
    return (; cost=dot(probs, score.cost), popt=probs[score.opt], legal_rate=sum(probs[score.legal]),
            legal_leader=bitstring_original(leader-1), leader_weight=score.weights[leader],
            leader_probability=probs[leader], norm_squared, state=final, probs,
            solve_seconds=run.time, accepted_steps=sol.stats.naccept, rejected_steps=sol.stats.nreject)
end

function save_pulse(path, p)
    open(path, "w") do io
        println(io, HEADER)
        for sample in zip(p.times, p.re, p.im, p.delta)
            println(io, join(sample, ','))
        end
    end
end

function save_distribution(path, m, score)
    open(path, "w") do io
        println(io, "bitstring,probability,cost,weight,conflicts,real,imag")
        for original in MASKS
            bits = string(original; base=2, pad=12)
            i = parse(Int, reverse(bits); base=2) + 1
            println(io, join((bits, m.probs[i], score.cost[i], score.weights[i], score.conflicts[i],
                              real(m.state[i]), imag(m.state[i])), ','))
        end
    end
end

function metrics(m)
    return Dict(string(k) => getproperty(m, k) for k in
                (:cost, :popt, :legal_rate, :legal_leader, :leader_weight, :leader_probability,
                 :norm_squared, :solve_seconds, :accepted_steps, :rejected_steps))
end

function save_toml(path, value)
    open(path, "w") do io
        TOML.print(io, value)
    end
end

function log_eval(io, id, x, m, seconds, updated)
    println(io, join((id, x..., m.cost, m.popt, m.legal_rate, m.legal_leader, m.leader_weight,
                      m.leader_probability, m.norm_squared, seconds, m.solve_seconds,
                      m.accepted_steps, m.rejected_steps, updated), ','))
    flush(io)
    println((; id, x, m.cost, m.popt, m.legal_rate, active_seconds=seconds, updated))
    flush(stdout)
end

key(x) = Tuple(round.(x; digits=12))
elapsed(start) = (time_ns() - start) / 1e9

function search(g, score, out, start_path)
    source_hash = bytes2hex(sha256(read(start_path)))
    shared = read_pulse(start_path)
    from_params = generated(X0, shared.times)
    error_by_channel = [maximum(abs, getproperty(from_params, c) - getproperty(shared, c))
                        for c in (:re, :im, :delta)]
    @assert maximum(error_by_channel) <= 1e-12
    save_toml(joinpath(out, "identity.toml"), Dict("source_sha256"=>source_hash,
        "max_abs_re_im_delta"=>error_by_channel, "control_nodes"=>length(shared.times)))
    println((; max_abs_re_im_delta=error_by_channel))
    flush(stdout)

    open(joinpath(out, "evaluations.csv"), "w") do log
        println(log, "id,A,D_i,D_f,b,cost,popt,legal_rate,legal_leader,leader_weight,leader_probability,norm_squared,active_elapsed_s,solve_seconds,accepted_steps,rejected_steps,best_update")
        started = time_ns()
        deadline = started + ACTIVE_NS
        baseline = evaluate(shared, g, score, SEARCH_TOL, deadline)
        baseline === nothing && error("Baseline did not complete before deadline")
        log_eval(log, 0, X0, baseline, elapsed(started), false)
        save_pulse(joinpath(out, "baseline_pulse.csv"), shared)
        save_distribution(joinpath(out, "baseline_distribution.csv"), baseline, score)
        best, best_pulse, xbest, best_id = baseline, shared, X0, 0
        attempts = completed = updates = 0
        visited = Set([key(X0)])
        step = copy(STEP)
        reason = "active_wall_limit"
        while time_ns() < deadline
            anchor = copy(xbest)
            improved = timed_out = false
            for (i, direction) in Iterators.product(1:4, (1, -1))
                trial = copy(anchor)
                trial[i] = clamp(anchor[i] + direction * step[i], LOWER[i], UPPER[i])
                k = key(trial)
                k in visited && continue
                if time_ns() >= deadline
                    timed_out = true
                    break
                end
                push!(visited, k)
                attempts += 1
                pulse = generated(trial, shared.times)
                result = evaluate(pulse, g, score, SEARCH_TOL, deadline)
                if result === nothing || time_ns() >= deadline
                    timed_out = true
                    break
                end
                completed += 1
                better = result.cost < best.cost - 1e-8
                if better
                    best, best_pulse, xbest, best_id = result, pulse, trial, completed
                    updates += 1
                    improved = true
                end
                log_eval(log, completed, trial, result, elapsed(started), better)
            end
            timed_out && break
            if !improved
                step ./= 2
                if maximum(step ./ STEP) < 0.125
                    reason = "grid_step_floor"
                    break
                end
            end
        end
        search_seconds = elapsed(started)
        save_pulse(joinpath(out, "best_pulse.csv"), best_pulse)
        save_distribution(joinpath(out, "best_distribution.csv"), best, score)
        @assert source_hash == bytes2hex(sha256(read(start_path)))
        save_toml(joinpath(out, "summary.toml"), Dict(
            "stop_reason"=>reason, "active_seconds"=>search_seconds, "budget_seconds"=>600,
            "tail_seconds"=>elapsed(started)-search_seconds, "baseline_evaluations"=>1,
            "started_candidate_evaluations"=>attempts, "completed_candidate_evaluations"=>completed,
            "incomplete_candidate_evaluations"=>attempts-completed, "best_updates"=>updates,
            "best_id"=>best_id, "best_parameters"=>xbest, "final_step"=>step,
            "baseline"=>metrics(baseline), "best"=>metrics(best),
        ))
    end
end

function replay(g, score, out, specs)
    directory = joinpath(out, "common_replay")
    mkpath(directory)
    for spec in specs
        label, path = split(spec, '='; limit=2)
        @assert occursin(r"^[A-Za-z0-9_-]+$", label)
        p = read_pulse(path)
        digest = bytes2hex(sha256(read(path)))
        m = evaluate(p, g, score, REPLAY_TOL, typemax(UInt64); force_complex=true)
        @assert digest == bytes2hex(sha256(read(path)))
        save_distribution(joinpath(directory, label * "_distribution.csv"), m, score)
        data = metrics(m)
        merge!(data, Dict("pulse_path"=>abspath(path), "pulse_sha256"=>digest,
                          "reltol"=>REPLAY_TOL[1], "abstol"=>REPLAY_TOL[2], "basis"=>4096))
        save_toml(joinpath(directory, label * "_score.toml"), data)
    end
end

function main(mode, geo, out, specs...)
    BLAS.set_num_threads(1)
    println((; julia=VERSION, bloqade_ode=pkgversion(BloqadeODE),
             ordinary_diffeq=pkgversion(BloqadeODE.OrdinaryDiffEq)))
    g = read_geometry(geo)
    score = scoring(g)
    mode == "search" ? search(g, score, out, only(specs)) : replay(g, score, out, specs)
end

main(ARGS...)
