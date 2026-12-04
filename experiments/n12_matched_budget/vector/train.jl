const PROCESS_START = time_ns()
using LinearAlgebra
using SparseArrays
using SHA
using TOML
include("vector_core.jl")
include("../gradient/polar.jl")

const LBFGSB = Base.require(Base.PkgId(Base.UUID("5be7bae1-8223-5378-bac3-9e7378a2f6e6"), "LBFGSB"))
const ROOT = normpath(joinpath(@__DIR__, "../../.."))
const RUN = joinpath(ROOT, "reports/n12-matched-budget-20261125")
const OUT = joinpath(RUN, "vector")
const C6 = 5517711.009961534
const CUTOFF = 600.0
const GUARD = 0.1
const CAP = 100
const B_COST = -4.550765444994081
const COARSE_TOL = 1e-6
const FINE_TOL = 0.05
const FD_TOL = 1e-5

seconds(t) = (time_ns()-t)/1e9
digest(path) = bytes2hex(sha256(read(path)))
occupied(mask, i) = !iszero(mask & (1 << (12-i)))

struct WallLimit <: Exception end
struct FGLimit <: Exception end

function write_toml(name, value)
    path = joinpath(OUT, name)
    open(io -> TOML.print(io, value; sorted=true), path * ".writing", "w")
    mv(path * ".writing", path; force=true)
end

function write_pulse(name, times, p)
    path = joinpath(OUT, name)
    open(path * ".writing", "w") do io
        println(io, "t,omega_re,omega_im,delta")
        for i in eachindex(times)
            println(io, join((times[i], p[i,1], p[i,2], p[i,3]), ','))
        end
    end
    mv(path * ".writing", path; force=true)
end

function setup()
    geometry = joinpath(ROOT,"reports/n12-performance-job-20261112/input/geometry.tsv")
    pulse = joinpath(RUN,"input/start_pulse.csv")
    b_setup = joinpath(RUN,"gradient/setup.toml")
    a_summary = joinpath(RUN,"lowdim/summary.toml")
    polar_code = normpath(joinpath(@__DIR__,"../gradient/polar.jl"))
    sources = [geometry, pulse, b_setup, a_summary, polar_code,
               joinpath(ROOT,"exp/recovery_n12_vector20.jl"),
               joinpath(ROOT,"MPS-UDG-Framework/mps_grape_core.jl"),
               joinpath(ROOT,"MPS-UDG-Framework/adapter_common.jl")]
    hashes = Dict(p=>digest(p) for p in sources)
    rows = split.(readlines(geometry))
    attr(key) = only(r[2] for r in rows if r[1] == key)
    @assert attr("N") == "12" && attr("LABEL") == "n050_d16_010"
    original = [parse.(Int,r[2:end]) for r in rows if r[1] == "V"]
    @assert first.(original) == 0:11
    scale = parse(Float64,attr("SCALE"))
    positions = [[scale * x, scale * y] for (_,_,x,y) in original]
    old_edges = [(i+1,j+1) for (i,j) in (parse.(Int,r[2:3]) for r in rows if r[1] == "E")]
    @assert length(old_edges) == 21
    b = TOML.parsefile(b_setup)
    @assert b["dt"] == .01 && b["c6"] == C6 && b["lambda"] == 11
    @assert b["input_sha"]["start_pulse"] == hashes[pulse] && b["input_sha"]["geometry"] == hashes[geometry]
    @assert b["lower"] == collect(LOWER) && b["upper"] == collect(UPPER)
    order = b["rcm_order_0based"] .+ 1
    @assert sort(order) == 1:12
    inverse = invperm(order)
    edges = [(inverse[i],inverse[j]) for (i,j) in old_edges]
    weights = getindex.(original,2)[order]
    ordered = positions[order]
    pairs = [(i,j,C6/norm(ordered[i]-ordered[j])^6) for i in 1:11 for j in i+1:12]
    @assert length(pairs) == 66
    interaction = [sum(v * (occupied(mask,i) && occupied(mask,j)) for (i,j,v) in pairs) for mask in 0:4095]
    weight = [sum(w * occupied(mask,i) for (i,w) in enumerate(weights)) for mask in 0:4095]
    conflicts = [sum(occupied(mask,i) && occupied(mask,j) for (i,j) in edges) for mask in 0:4095]
    cost = -weight + 11 * conflicts
    legal = findall(iszero,conflicts)
    opt = only(i for i in legal if weight[i] >= 33)
    @assert weight[opt] == 33 && length(legal) == 155 && minimum(cost) == -33
    a = TOML.parsefile(a_summary)
    @assert a["baseline_evaluations"] == 1
    lines = readlines(pulse)
    @assert strip(replace(first(lines), '\ufeff'=>"")) == "t,omega_re,omega_im,delta"
    vals = reduce(hcat, [parse.(Float64,split(x,',')) for x in lines[2:end]])'
    times, physical = vals[:,1], Matrix(vals[:,2:end])
    @assert size(physical) == (301,3) && all(isfinite,physical)
    @assert maximum(abs,times - collect(0:300)/100) <= 1e-12
    polar = to_polar(physical)
    @assert maximum(abs,to_physical(polar)-physical) <= 1e-13
    @assert all(j -> all(LOWER[j] .<= polar[:,j] .<= UPPER[j]), 1:3)
    (;interaction, cost, legal, opt, times, physical, polar, order, hashes, a_cost=a["baseline"]["cost"])
end

function evaluate(s, R, p, gradient, check)
    result = vector_fg(s.interaction, s.cost, R*p; gradient, check)
    if gradient
        v, fine, state = result
        g = transpose(R)*fine
        @assert all(isfinite,g)
    else
        v, state = result
        g = nothing
    end
    probs = abs2.(state)
    @assert all(isfinite,probs) && abs(sum(probs)-1) <= 1e-10 && isfinite(v)
    check()
    (;v, g, probs, popt=probs[s.opt], legal_rate=sum(probs[s.legal]), norm_squared=sum(probs))
end

function save_distribution(name, probs, order)
    values = zeros(length(probs))
    for mask in 0:4095
        original = sum((1 << (12-v)) * occupied(mask,i) for (i,v) in enumerate(order))
        values[original+1] = probs[mask+1]
    end
    open(joinpath(OUT,name),"w") do io
        println(io,"bitstring,probability")
        for (i,p) in enumerate(values)
            println(io, string(i-1;base=2,pad=12), ",", p)
        end
    end
end

function train(s, q_values)
    initial = vec(s.polar[2:end-1,:])
    bounds = optimize_bounds(299)
    opt = LBFGSB.L_BFGS_B(length(initial),10)
    attempts = Dict("coarse_forward"=>0, "baseline_fg"=>0, "fd_forward"=>0, "candidate_fg"=>0)
    completed = copy(attempts)
    optimizer_requests = cache_hits = best_id = 0
    best_cost = Inf
    stop = "not_started"
    fine_dt = 0.0
    fd = Dict{String,Any}()
    failure = nothing
    baseline_cost = NaN
    started = time_ns()
    check() = seconds(started) >= CUTOFF-GUARD ? throw(WallLimit()) : nothing
    open(joinpath(OUT,"history.csv"),"w") do log
        println(log,"call_id,phase,dt,accepted_before,cost,gradient_norm,popt,legal_rate,norm_squared,call_seconds,active_elapsed,best_update")
        flush(log)
        call_id = 0
        function eval_at(phase, q, R, p; grad, polar=nothing)
            check()
            timer = time_ns()
            attempts[phase] += 1
            r = evaluate(s,R,p,grad,check)
            g = grad ? vec(polar_gradient(polar,r.g)[2:end-1,:]) : nothing
            grad && @assert all(isfinite,g)
            check()
            completed[phase] += 1
            call_id += 1
            gnorm = grad ? norm(g) : ""
            update = phase == "candidate_fg" && r.v < best_cost
            if update
                best_cost, best_id = r.v, call_id
                write_pulse("best_pulse.csv",s.times,p)
                save_distribution("best_distribution.csv",r.probs,s.order)
            end
            println(log,join((call_id,phase,.01/q,Int(opt.isave[30]),r.v,gnorm,r.popt,r.legal_rate,
                              r.norm_squared,seconds(timer),seconds(started),update),','))
            flush(log)
            println((;call_id,phase,dt=.01/q,cost=r.v,active=seconds(started),update))
            flush(stdout)
            return r,g
        end

        try
            start = time_ns()
            c,_ = eval_at("coarse_forward",1,q_values[1],s.physical;grad=false)
            coarse = Dict{String,Any}("D"=>c.v,"B_D"=>B_COST,"abs_delta"=>abs(c.v-B_COST),
                          "tolerance"=>COARSE_TOL,"pass"=>abs(c.v-B_COST)<=COARSE_TOL)
            write_toml("coarse_gate.toml",coarse)
            selected = nothing
            fine_rows = Dict{String,Any}()
            for q in (10,20)
                r,g = eval_at("baseline_fg",q,q_values[q],s.physical;grad=true,polar=s.polar)
                present = Dict{String,Any}("dt"=>.01/q,"D"=>r.v,"A_D"=>s.a_cost,"abs_delta"=>abs(r.v-s.a_cost),
                               "popt"=>r.popt,"legal_rate"=>r.legal_rate,
                               "pass"=>abs(r.v-s.a_cost)<=FINE_TOL)
                fine_rows[string(q)] = present
                write_toml("fine_gate.toml",fine_rows)
                if present["pass"]
                    selected = (;q,r,g,id=call_id)
                    break
                end
            end
            selected === nothing && error("Neither fine baseline passed the absolute 0.05 gate")
            q,R = selected.q,q_values[selected.q]
            fine_dt = .01/q
            baseline_cost = selected.r.v
            write_pulse("baseline_pulse.csv",s.times,s.physical)
            save_distribution("baseline_distribution.csv",selected.r.probs,s.order)
            best_cost,best_id = baseline_cost,selected.id
            write_pulse("best_pulse.csv",s.times,s.physical)
            save_distribution("best_distribution.csv",selected.r.probs,s.order)
            # Predetermined mixed amplitude/phase/detuning direction on the free nodes.
            u = (1:299)./300
            direction = vec(hcat(sinpi.(2u),cospi.(4u),sinpi.(3u)))
            direction ./= norm(direction)
            eps = 1e-4
            xplus,xminus = initial+eps*direction,initial-eps*direction
            @assert all(bounds[2,:] .< xplus .< bounds[3,:]) && all(bounds[2,:] .< xminus .< bounds[3,:])
            _,plus_p = assemble(xplus,s.polar,s.physical)
            _,minus_p = assemble(xminus,s.polar,s.physical)
            plus,_ = eval_at("fd_forward",q,R,plus_p;grad=false)
            minus,_ = eval_at("fd_forward",q,R,minus_p;grad=false)
            fd_value = (plus.v-minus.v)/(2eps)
            prediction = dot(selected.g,direction)
            abs_error = abs(fd_value-prediction)
            relative = abs_error/max(abs(fd_value),abs(prediction),1e-12)
            fd = Dict{String,Any}("dt"=>fine_dt,"epsilon"=>eps,"plus"=>plus.v,"minus"=>minus.v,
                      "fd"=>fd_value,"prediction"=>prediction,"abs_error"=>abs_error,
                      "relative_error"=>relative,"pass"=>abs_error<=FD_TOL && relative<=FD_TOL)
            write_toml("fd_gate.toml",fd)
            fd["pass"] || error("Directional centered FD failed")
            println((;qualification_seconds=seconds(start), fine_dt, fd_relative_error=relative))
            flush(stdout)
            function objective(x)
                optimizer_requests += 1
                check()
                if optimizer_requests == 1
                    @assert x == initial
                    cache_hits += 1
                    return selected.r.v, selected.g
                end
                completed["baseline_fg"] + completed["candidate_fg"] >= CAP && throw(FGLimit())
                z,p = assemble(x,s.polar,s.physical)
                @assert p[1,:] == s.physical[1,:] && p[end,:] == s.physical[end,:]
                r,g = eval_at("candidate_fg",q,R,p;grad=true,polar=z)
                return r.v,g
            end
            opt(objective,initial,bounds;m=10,factr=1e1,pgtol=1e-15,iprint=-1,maxiter=100,maxfun=100)
            stop = strip(String(copy(opt.task)))
        catch err
            if err isa WallLimit
                stop = "active_wall_limit"
            elseif err isa FGLimit
                stop = "actual_fg_cap"
            else
                stop = "error_or_gate_failure"
                failure = sprint(showerror,err,catch_backtrace())
            end
        end
    end
    wall = seconds(started)
    summary = Dict(
        "active_seconds"=>wall,"budget_seconds"=>CUTOFF,"guard_seconds"=>GUARD,"stop_reason"=>stop,
        "attempted"=>attempts,"completed"=>completed,"completed_actual_fg"=>completed["baseline_fg"]+completed["candidate_fg"],
        "optimizer_requests"=>optimizer_requests,"optimizer_baseline_cache_hits"=>cache_hits,
        "optimizer_task"=>strip(String(copy(opt.task))),"accepted_iterations"=>Int(opt.isave[30]),
        "baseline_cost"=>baseline_cost,"best_cost"=>best_cost,"best_call_id"=>best_id,"selected_dt"=>fine_dt,
        "source_hashes"=>s.hashes,
    )
    if failure !== nothing
        summary["error"] = failure
    end
    write_toml("summary.toml",summary)
    @assert all(digest(p)==h for (p,h) in s.hashes)
    failure === nothing || error(failure)
    @assert fine_dt > 0 && get(fd,"pass",false) && wall <= CUTOFF
end

function main()
    BLAS.set_num_threads(1)
    s = setup()
    matrices = Dict(q=>control_interpolation(301,q) for q in (1,10,20))
    @assert size(matrices[10]) == (3001,301) && size(matrices[20]) == (6001,301)
    @assert all(R -> R[1:size(R,1)÷300:end,:]*s.physical == s.physical, values(matrices))
    write_toml("setup.toml",Dict("julia"=>string(VERSION),"lbfgsb"=>string(pkgversion(LBFGSB)),
        "julia_threads"=>Threads.nthreads(),"blas_threads"=>BLAS.get_num_threads(),
        "startup_seconds"=>seconds(PROCESS_START),"pair_count"=>66,"C6"=>C6,"nodes"=>301,"free"=>897,
        "rcm_order_0based"=>s.order.-1,"lower"=>collect(LOWER),"upper"=>collect(UPPER)))
    println("ACTIVE_START: coarse, fine, FD and search share the 600-second wall")
    flush(stdout)
    train(s,matrices)
end

main()
