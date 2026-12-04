using Dates

const sweep_path = joinpath(@__DIR__, "sweep.jl")
const sweep_source = strip(read(sweep_path, String))
const sweep_entry = "sweep(only(ARGS))"
@assert endswith(sweep_source, sweep_entry)
include_string(Main, chop(sweep_source; tail=length(sweep_entry)), sweep_path)

save_rows(out, name, rows) = CSV.write(joinpath(out, name * ".csv"), rows)

function cutoff_probe(out)
    rows = NamedTuple[]
    for (graph, nx, ny, chi) in ((:chain8, 8, 1, 2), (:ladder8, 4, 2, 8))
        p = problem(nx, ny)
        controls = pulse(36, :original)
        ref = dense_forward(models(p, 0.08, chi, 1e-6).smooth, controls, p.terms, p.n)
        for cutoff in (1e-8, 1e-4)
            pair = models(p, 0.08, chi, cutoff)
            for method in (:hard, :smooth)
                model = getproperty(pair, method)
                trace = NamedTuple[]
                result = forward(method, model, controls; trace)
                v = statevector(result, model.sites)
                @assert abs(norm(v)-1) < 1e-10
                @assert isapprox(dot(abs2.(v), p.cost), result.value; atol=1e-9)
                push!(rows, (;graph, variant=:original, steps=36, chi, cutoff, method,
                    measure(p, v, ref)..., splits=length(trace),
                    cap_over_budget=count(r->r.rank==chi<r.capacity && r.discarded>cutoff, trace),
                    max_local_error=maximum(r.discarded for r in trace)))
            end
        end
        save_rows(out, "cutoff_probe", rows)
    end
end

# Differentiate the independent dense split circuit in one specified direction.
# The upper right block of exp([A dA; 0 A]) is the Fréchet derivative.
control_matrix(x, y, d) = ComplexF64[0 (x+im*y)/2; (x-im*y)/2 d]

function dense_tangent(p, dt, controls, direction)
    half = cis.(-dt/2 .* p.terms)
    full = cis.(-dt .* p.terms)
    v = zeros(ComplexF64, length(p.terms))
    v[1] = 1
    dv = zero(v)
    v .*= half
    for k in 1:(size(controls, 1)-1)
        A = -im*dt * control_matrix(((controls[k,:] + controls[k+1,:])/2)...)
        dA = -im*dt * control_matrix(((direction[k,:] + direction[k+1,:])/2)...)
        block = exp([A dA; zeros(ComplexF64, 2, 2) A])
        U, dU = block[1:2,1:2], block[1:2,3:4]
        for site in 1:p.n
            stride = 1 << (site-1)
            for base in 1:(2stride):length(v), j in base:(base+stride-1)
                right = j+stride
                a, b = v[j], v[right]
                da, db = dv[j], dv[right]
                v[j], v[right] = U[1,1]*a + U[1,2]*b, U[2,1]*a + U[2,2]*b
                dv[j] = dU[1,1]*a + dU[1,2]*b + U[1,1]*da + U[1,2]*db
                dv[right] = dU[2,1]*a + dU[2,2]*b + U[2,1]*da + U[2,2]*db
            end
        end
        phase = k == size(controls, 1)-1 ? half : full
        v .*= phase
        dv .*= phase
        scale = norm(v)
        v ./= scale
        dv .= (dv .- v .* real(dot(v,dv))) ./ scale
    end
    (;v, slope=2real(dot(dv, p.cost .* v)))
end

function gradient_probe(out)
    rows = NamedTuple[]
    branches = NamedTuple[]
    epsilons = (1e-4, 1e-5, 1e-6)
    for (graph, nx, ny, chi) in ((:ladder8,4,2,4), (:ladder8,4,2,8), (:grid9,3,3,2))
        p = problem(nx, ny)
        dt = 0.08
        control = pulse(36, :original)
        model = models(p, dt, chi, 1e-6).smooth
        baseline = NamedTuple[]
        replay = NamedTuple[]
        evaluation = @timed Smooth.evaluate(model, control; gradient=true, block=6,
            compression_trace=baseline, replay_diagnostics=replay)
        fit = evaluation.value
        @assert all(isfinite, fit.gradient)
        rank_plan = Smooth.SmoothADV4.rank_plan(baseline)
        @assert length(rank_plan)==length(baseline)
        for r in replay
            push!(branches, (;graph, chi, fg_seconds=evaluation.time, r...))
        end
        save_rows(out, "gradient_replay", branches)
        dense(u) = dot(abs2.(dense_forward(model, u, p.terms, p.n)), p.cost)
        for seed in (117, 239, 503)
            direction = randn(MersenneTwister(seed), size(control))
            direction[[1,end],:] .= 0
            direction ./= norm(direction)
            tangent = dense_tangent(p, dt, control, direction)
            @assert norm(tangent.v-dense_forward(model,control,p.terms,p.n)) < 1e-11
            check = (dense(control+1e-4direction)-dense(control-1e-4direction))/2e-4
            @assert isapprox(check,tangent.slope;atol=1e-8)
            ad = dot(fit.gradient, direction)
            for epsilon in epsilons
                trace_plus = NamedTuple[]
                trace_minus = NamedTuple[]
                plus = forward(:smooth,model,control+epsilon*direction;trace=trace_plus).value
                minus = forward(:smooth,model,control-epsilon*direction;trace=trace_minus).value
                @assert length(trace_plus)==length(trace_minus)==length(rank_plan)
                changes(trace) = count(r->get(rank_plan,r.key,-1)!=r.rank,trace)
                slope = (plus-minus)/(2epsilon)
                push!(rows, (;graph, chi, seed, epsilon, plus, minus, smooth_cost=fit.value,
                    smooth_ad=ad, smooth_fd=slope, dense_tangent=tangent.slope,
                    dense_fd_check=check, plus_rank_changes=changes(trace_plus),
                    minus_rank_changes=changes(trace_minus)))
            end
        end
        save_rows(out, "gradient_probe", rows)
    end
end

function optimization_probe(out)
    p = problem(4, 2)
    pair = models(p, 0.08, 4, 1e-6)
    base = pulse(36, :original)
    u = range(0, 1; length=size(base,1))
    basis = hcat(sinpi.(u), sinpi.(2u), sinpi.(u))
    controls(x) = base + basis .* transpose(x)
    dense(u) = dense_forward(pair.smooth, u, p.terms, p.n)
    dense_cost(u) = dot(abs2.(dense(u)), p.cost)
    rows = NamedTuple[]
    candidates = NamedTuple[]
    pulse_rows = NamedTuple[]
    terminal_rows = NamedTuple[]
    for method in (:hard, :smooth, :dense)
        model = method === :dense ? pair.smooth : getproperty(pair,method)
        objective(x) = method === :dense ? dense_cost(controls(x)) : forward(method,model,controls(x)).value
        x = zeros(3)
        for iteration in 0:5
            control = controls(x)
            ref = dense(control)
            v = method === :dense ? ref : statevector(forward(method,model,control),model.sites)
            push!(rows, (;graph=:ladder8, chi=4, method, iteration,
                x_drive=x[1], y_drive=x[2], detuning=x[3], measure(p,v,ref)...))
            iteration==5 && break
            value = dot(abs2.(v),p.cost)
            unit_axes = Matrix{Float64}(I,3,3)
            epsilon = 1e-4
            g = [(objective(x+epsilon*unit_axes[:,j])-objective(x-epsilon*unit_axes[:,j]))/(2epsilon) for j in 1:3]
            @assert all(isfinite,g)
            for alpha in (0.2, 0.1, 0.05, 0.025)
                trial = x-alpha*g
                trial_cost = objective(trial)
                accepted = trial_cost <= value - 1e-4*alpha*sum(abs2,g)
                push!(candidates, (;method, iteration, alpha, accepted, trial_cost,
                    gx=g[1], gy=g[2], gd=g[3], tx=trial[1], ty=trial[2], td=trial[3]))
                if accepted
                    x = trial
                    break
                end
            end
        end
        final = controls(x)
        append!(pulse_rows, [(;method, time=(k-1)*0.08, x=final[k,1], y=final[k,2],
            detuning=final[k,3]) for k in axes(final,1)])
        ref = dense(final)
        for evaluator in (:hard, :smooth)
            eval_model = getproperty(pair, evaluator)
            trace = NamedTuple[]
            result = forward(evaluator, eval_model, final; trace)
            state = statevector(result, eval_model.sites)
            @assert isapprox(dot(abs2.(state), p.cost), result.value; atol=1e-9)
            push!(terminal_rows, (;optimized_with=method, evaluator, measure(p,state,ref)...,
                cap_over_budget=count(r->r.rank==4<r.capacity && r.discarded>1e-6, trace)))
        end
        save_rows(out, "optimization", rows)
        save_rows(out, "optimization_attempts", candidates)
        save_rows(out, "optimization_pulses", pulse_rows)
        save_rows(out, "optimization_cross_eval", terminal_rows)
    end
end

function supplement(out)
    BLAS.set_num_threads(1)
    mkpath(out)
    for probe in (cutoff_probe, gradient_probe, optimization_probe)
        println(now(), " start ", probe)
        flush(stdout)
        probe(out)
    end
    open(joinpath(out,"supplement_provenance.toml"),"w") do f
        TOML.print(f, Dict("julia"=>string(VERSION),"itensors"=>string(pkgversion(ITensors)),
            "itensormps"=>string(pkgversion(ITensorMPS)),"julia_threads"=>Threads.nthreads(),
            "blas_threads"=>BLAS.get_num_threads(),"project"=>Base.active_project(),
            "source_sha"=>Smooth.source_identity().source_sha,
            "helper_sha"=>bytes2hex(sha256(read(helper))),
            "sweep_sha"=>bytes2hex(sha256(read(sweep_path))),
            "supplement_sha"=>bytes2hex(sha256(read(@__FILE__)))))
    end
    println(now(), " supplement complete")
end

supplement(only(ARGS))
