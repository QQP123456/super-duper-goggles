const SCRIPT_START = time_ns()
const ROOT = normpath(joinpath(@__DIR__, "../../.."))
using CSV, DataFrames, LinearAlgebra, SHA, Serialization, TOML
include("polar.jl")
include(joinpath(ROOT,"exp/recovery_grid_adapter.jl"))
include(joinpath(ROOT,"exp/mps_performance_backend.jl"))
const B = GridBackend
const DT = .01
const LIMIT = 600.
const GUARD = 1.

seconds(t) = (time_ns()-t)/1e9
digest(path) = bytes2hex(sha256(read(path)))
function write_toml(path, data)
    open(io->TOML.print(io,data;sorted=true),path*".writing","w")
    mv(path*".writing",path;force=true)
end

function write_csv(path, data)
    CSV.write(path*".writing",DataFrame(data))
    mv(path*".writing",path;force=true)
end

function write_pulse(path, times, physical)
    write_csv(path,(t=times,omega_re=physical[:,1],omega_im=physical[:,2],delta=physical[:,3]))
end

struct ActiveWallLimit <: Exception end
mutable struct Budget
    start::UInt64
    enabled::Bool
end
function (budget::Budget)()
    if budget.enabled && seconds(budget.start) >= LIMIT-GUARD
        throw(ActiveWallLimit())
    end
    nothing
end

function evaluate(model, gates, physical, check, gradient)
    full, inverse = gates
    diagnostics = Dict{String,Any}()
    value, g, state, accuracy = performance_evaluate(model,physical;
        full_stars=full,inverse_full_stars=inverse,block=32,phase_backend=:qr,
        gradient,diagnostics,check)
    check()
    nrm = norm(state)
    @assert diagnostics["maxlinkdim"] <= 64 && diagnostics["capped"] == 0
    @assert diagnostics["max_discarded"] <= 1e-12
    @assert all(r.capped_stars==0 && r.max_discarded_weight==0 for r in accuracy)
    @assert abs(nrm-1) <= 1e-10 && isfinite(value)
    (;value,g,nrm,diagnostics)
end

function short_check(model,gates,start_polar,check,out)
    # Seven nodes, fixed endpoints, both signs of phi, real grid dt and geometry.
    z = copy(start_polar[89:95,:])
    z[2:end-1,2] .= [-.70,.45,-.32,.78,-.42]
    h = to_physical(z)
    re, quadrature, delta = h[3,:]
    expected = exp(-1im*DT*ComplexF64[0 (re+1im*quadrature)/2; (re-1im*quadrature)/2 delta])
    gate_error = norm(expected-B.local_unitary(h[3,:],DT))
    gate_error <= 1e-13 || error("local phase convention mismatch")
    result = evaluate(model,gates,h,check,true)
    g = polar_gradient(z,result.g)
    rows = NamedTuple[]
    for (channel, name) in enumerate(("amplitude","phase","detuning"))
        direction = zeros(size(z))
        direction[2:end-1,channel] .= [1.,-.70,.42,.31,-.25]
        direction ./= norm(direction)
        epsilon = 1e-4
        plus = evaluate(model,gates,to_physical(z+epsilon*direction),check,false).value
        minus = evaluate(model,gates,to_physical(z-epsilon*direction),check,false).value
        fd = (plus-minus)/(2epsilon)
        analytic = dot(g,direction)
        abs_error = abs(fd-analytic)
        relative = abs_error/max(abs(fd),abs(analytic),1e-10)
        push!(rows,(;direction=name,epsilon,plus,minus,fd,analytic,abs_error,relative,gate_error))
    end
    write_csv(joinpath(out,"short_gradient_check.csv"),rows)
    all(row.abs_error <= 1e-7 && row.relative <= 1e-4 for row in rows) ||
        error("short analytic/FD mismatch")
    abs(rows[2].fd) > 1e-5 || error("phase FD did not excite a measurable response")
    println("SHORT_GRADIENT_PASS ", rows)
    flush(stdout)
end

function setup(report)
    model_start = time_ns()
    geometry = joinpath(ROOT,"reports/n12-performance-job-20261112/input/geometry.tsv")
    pulse = joinpath(report,"input","start_pulse.csv")
    manifest = Dict("geometry"=>digest(geometry),"start_pulse"=>digest(pulse))
    geo = B.read_geometry(geometry)
    @assert geo.N==12 && geo.label=="n050_d16_010" && length(geo.edges)==21
    layout, _, scale = B.build_layout(geo)
    @assert isapprox(scale,geo.scale_file;rtol=1e-12)
    ordered, order = B.spatial_site_order(layout;method="rcm")
    previous_order = CSV.read(joinpath(dirname(geometry),"../setup/order.csv"),DataFrame)
    @assert order .- 1 == previous_order.original_vertex_0based
    @assert sum(12-i for i in 1:11)==66
    model = B.mps_grape_model(ordered.positions,geo.weights[order],ordered.edges,11.;
        dt=DT,c6=B.C6,maxdim=64,cutoff=0.,adaptive_maxdim=64)
    gates = (B.phase_star_mpos(ordered.positions,model.sites,DT,B.C6),
             B.phase_star_mpos(ordered.positions,model.sites,-DT,B.C6))
    @assert all(sum(length(s.mpo)-1 for s in phase)==66 for phase in (gates...,model.half_stars))
    controls = CSV.read(pulse, DataFrame)
    @assert names(controls)==["t","omega_re","omega_im","delta"]
    times = controls.t
    physical = Matrix{Float64}(controls[:,2:4])
    @assert size(physical)==(301,3) && all(isfinite,physical)
    @assert maximum(abs,times-collect(0:DT:3)) <= 1e-12
    polar = to_polar(physical)
    @assert maximum(abs,to_physical(polar)-physical) <= 1e-13
    for j in 1:3
        @assert all(LOWER[j] .<= polar[:,j] .<= UPPER[j])
    end
    (;model,gates,times,physical,polar,order,manifest,geometry,pulse,model_seconds=seconds(model_start))
end

function run_search(s, out, budget, optimizer, bounds, initial)
    history = NamedTuple[]
    best = Inf
    best_id = 0
    requests = 0
    stop_reason = "running"
    stop_error = nothing
    function fg(free)
        requests += 1
        budget()
        k = length(history)+1
        fg_start = time_ns()
        z, physical = assemble(free,s.polar,s.physical)
        if k==1
            @assert physical == s.physical
        end
        println("FG_START k=$k accepted=$(optimizer.isave[30]) active=$(seconds(budget.start))")
        flush(stdout)
        result = evaluate(s.model,s.gates,physical,budget,true)
        derivative = polar_gradient(z,result.g)
        g = vec(derivative[2:end-1,:])
        @assert all(isfinite,g)
        budget()
        diag = result.diagnostics
        row = (;evaluation=k,accepted_before=Int(optimizer.isave[30]),cost=result.value,
            gradient_norm=norm(g),wall_seconds=seconds(fg_start),active_elapsed=seconds(budget.start),
            maxlinkdim=diag["maxlinkdim"],max_discarded=diag["max_discarded"],
            capped=diag["capped"],norm=result.nrm)
        file = joinpath(out,"fg_$(lpad(k,3,'0')).jls")
        serialize(file*".writing",(;row,physical,polar=z,pullback=derivative,physical_gradient=result.g))
        mv(file*".writing",file;force=true)
        push!(history,row)
        write_csv(joinpath(out,"history.csv"),history)
        if result.value<best
            best, best_id = result.value, k
            write_pulse(joinpath(out,"best_pulse.csv"),s.times,physical)
        end
        println("FG_COMPLETE ",row," best=",best," best_id=",best_id)
        flush(stdout)
        result.value,g
    end
    budget.start = time_ns()
    budget.enabled = true
    try
        optimizer(fg,initial,bounds;m=10,factr=1e1,pgtol=1e-15,iprint=-1,maxiter=10_000,maxfun=10_000)
        stop_reason = strip(String(copy(optimizer.task)))
    catch err
        if err isa ActiveWallLimit
            stop_reason = "active_wall_limit"
        else
            stop_reason = "error"
            stop_error = sprint(showerror,err,catch_backtrace())
        end
    end
    elapsed = seconds(budget.start)
    budget.enabled = false
    summary = Dict("stop_reason"=>stop_reason,"active_elapsed"=>elapsed,"active_budget"=>LIMIT,
        "stop_guard_seconds"=>GUARD,"completed_fg"=>length(history),"fg_requests"=>requests,
        "accepted_iterations"=>Int(optimizer.isave[30]),"best_fg"=>best_id,"best_cost"=>best,
        "initial_cost"=>isempty(history) ? NaN : first(history).cost,
        "all_completed_fg_no_truncation"=>!isempty(history) &&
            all(r.capped==0 && r.max_discarded<=1e-12 && r.maxlinkdim<=64 for r in history))
    stop_error!==nothing && (summary["error"] = stop_error)
    write_toml(joinpath(out,"training_summary.toml"),summary)
    println("SEARCH_COMPLETE ",summary)
    flush(stdout)
    stop_error===nothing || error(stop_error)
    !isempty(history) || error("no completed baseline FG")
    elapsed<=LIMIT || error("active wall exceeded requested limit")
    summary
end

function main()
    report = joinpath(ROOT,"reports/n12-matched-budget-20261125")
    gate = joinpath(report,"lowdim","FINISHED.txt")
    isfile(gate) || error("waiting for the authoritative lowdim/FINISHED.txt marker")
    out = joinpath(report,"gradient")
    isfile(joinpath(out,"setup.toml")) && error("refusing to overwrite an existing search")
    mkpath(out)
    BLAS.set_num_threads(1)
    startup = seconds(SCRIPT_START)
    s = setup(report)
    b = Budget(0,false)
    t = time_ns()
    short_check(s.model,s.gates,s.polar,b,out)
    check_seconds = seconds(t)
    free = vec(s.polar[2:end-1,:])
    optimizer = B.LBFGSB.L_BFGS_B(length(free),10)
    bounds = optimize_bounds(299)
    src_paths = ("exp/mps_performance_backend.jl","exp/n12_coarse_limit.jl",
        "MPS-UDG-Framework/mps_fullcapacity.jl","MPS-UDG-Framework/mps_grape_core.jl",
        "MPS-UDG-Framework/mps_phase_mpo.jl","exp/recovery_grid_adapter.jl",
        "exp/recovery_mps_backend.jl")
    setup_info = Dict("startup_import_seconds"=>startup,"model_seconds"=>s.model_seconds,
        "short_check_seconds"=>check_seconds,"source_sha"=>Dict(p=>digest(joinpath(ROOT,p)) for p in src_paths),
        "input_sha"=>s.manifest,"geometry"=>relpath(s.geometry,ROOT),
        "julia"=>string(VERSION),"julia_threads"=>Threads.nthreads(),"blas_threads"=>BLAS.get_num_threads(),
        "rcm_order_0based"=>s.order.-1,"dt"=>DT,"steps"=>300,"physical_nodes"=>301,
        "free_parameters"=>length(free),"maxdim"=>64,"cap"=>64,"cutoff"=>0.,
        "c6"=>B.C6,"pair_count"=>66,"lambda"=>11.,"duration_us"=>3.,
        "phase_backend"=>"exact_qr","lower"=>collect(LOWER),"upper"=>collect(UPPER),
        "lowdim_marker_sha"=>digest(gate))
    write_toml(joinpath(out,"setup.toml"),setup_info)
    println("ACTIVE_SEARCH_START 600 seconds including baseline FG")
    flush(stdout)
    summary = run_search(s,out,b,optimizer,bounds,free)
    @assert s.manifest["geometry"]==digest(s.geometry) && s.manifest["start_pulse"]==digest(s.pulse)
    @assert all(hash==digest(joinpath(ROOT,path)) for (path,hash) in setup_info["source_sha"])
    write_toml(joinpath(out,"verified.toml"),
        Dict("inputs_and_backend_sources_unchanged"=>true,"best_pulse_sha"=>digest(joinpath(out,"best_pulse.csv")),
             "completed_fg"=>summary["completed_fg"],"best_fg"=>summary["best_fg"]))
end

main()
