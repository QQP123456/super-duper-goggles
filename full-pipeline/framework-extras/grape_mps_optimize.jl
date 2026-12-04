# MPS-native GRAPE entry point; preserves the pulse interface of the dense adapter.
using CSV, DataFrames, Interpolations, Printf, SHA
using Serialization
include(joinpath(@__DIR__, "mps_grape_core.jl"))
const CORE = get(ENV,"MPS_CORE_DIR","D:/Desktop/code/张量优化/MPS")
include(joinpath(CORE,"Geometry.jl"))
const τ = 3.0
const c6 = 5517711.009961534
const Ω0 = 27pi/7
task_bitstring(k,n) = lpad(string(k-1,base=2),n,'0')
include(joinpath(@__DIR__,"adapter_common.jl"))

function main()
    geo = arg_value(ARGS,"--geometry",nothing)
    out = arg_value(ARGS,"--out-dir",nothing)
    g = read_geometry(geo)
    layout, mean_orig, scale = build_layout(g)
    ordering=arg_value(ARGS,"--site-order","rcm")
    layout, order = spatial_site_order(layout;method=ordering)
    CSV.write(joinpath(mkpath(out),"optimizer_site_order.csv"),
        DataFrame(mps_site=0:g.N-1,kernel_vertex=order.-1))
    iters = parse(Int,arg_value(ARGS,"--iters","5"))
    dt_requested = parse(Float64,arg_value(ARGS,"--dt-opt","0.01"))
    steps = ceil(Int,τ/dt_requested)
    dt = τ/steps
    maxdim = parse(Int,arg_value(ARGS,"--maxdim","64"))
    adaptive_maxdim=parse(Int,arg_value(ARGS,"--adaptive-maxdim",string(2maxdim)))
    adaptive_maxdim>=maxdim || error("adaptive-maxdim must be >= maxdim")
    cutoff = parse(Float64,arg_value(ARGS,"--cutoff","1e-10"))
    workers=min(parse(Int,arg_value(ARGS,"--workers","1")),Threads.nthreads())
    lambda = Float64(maximum(g.weights)+1)
    m = mps_grape_model(layout.positions,g.weights[order],layout.edges,lambda;
                        dt,c6,maxdim,cutoff,progress=g.N>10,adaptive_maxdim)
    println("MPS-GRAPE model ready: N=$(g.N) model_bytes=$(Base.summarysize(m)) cost_mpo_bond=$(maxlinkdim(m.cost)) dt=$dt maxdim=$maxdim")
    flush(stdout)
    times = collect(range(0,τ,length=steps+1))
    controls = zeros(steps+1,3)
    for (k,t) in enumerate(times)
        # Smooth switch-on/off and the original detuning sweep, physical controls.
        envelope = min(1.0,t/.15,(τ-t)/.15)
        controls[k,1] = Ω0 * sin(pi*envelope/2)^2
        controls[k,3] = 6*2pi * clamp((t-τ/2)/(τ/2-.15),-1,1)
    end
    initial_pulse=arg_value(ARGS,"--initial-pulse",nothing)
    if initial_pulse!==nothing
        table=CSV.read(initial_pulse,DataFrame)
        all(c->c in propertynames(table),[:t,:omega_re,:omega_im,:delta]) || error("initial pulse missing columns")
        all(isfinite,Matrix(table[:,[:t,:omega_re,:omega_im,:delta]])) || error("initial pulse contains nonfinite values")
        all(diff(table.t).>0) && first(table.t)<=0 && last(table.t)>=τ || error("initial pulse must cover [0,3] with increasing times")
        controls=hcat([linear_interpolation(table.t,table[!,name]).(times) for name in [:omega_re,:omega_im,:delta]]...)
        all(controls[:,1].>=0) && maximum(abs,controls[:,1:2])<=80*2pi && maximum(abs,controls[:,3])<=6*2pi || error("initial pulse exceeds optimizer bounds")
    end
    mkpath(out)
    callback = row -> begin
        @printf("MPS-GRAPE iter=%d cost=%.10f |g|=%.5g step=%.5g\n",
                row.iteration,row.cost,row.gradient_norm,row.step)
        flush(stdout)
    end
    started = time()
    line_search_trials=parse(Int,arg_value(ARGS,"--line-search-trials","8"))
    result = optimize_mps_grape(m,controls;iters,workers,callback,line_search_trials)
    elapsed = time()-started
    fine_times = collect(range(0,τ,step=.01))
    fine_controls = hcat([linear_interpolation(times,result.controls[:,j]).(fine_times) for j in 1:3]...)
    CSV.write(joinpath(out,"pulse.csv"),DataFrame(t=fine_times,
        omega_re=fine_controls[:,1],omega_im=fine_controls[:,2],delta=fine_controls[:,3]))
    state_path=joinpath(out,"optimized_state.jls")
    serialize(state_path,(;psi=result.psi,order,geometry_sha256=sha256_hex(geo),
        pulse_sha256=sha256_hex(joinpath(out,"pulse.csv")),dt_opt=dt))
    CSV.write(joinpath(out,"optimization_history.csv"),DataFrame(result.history))
    CSV.write(joinpath(out,"optimization_accuracy.csv"),DataFrame(result.accuracy))
    # Optional small-kernel diagnostics only; production cost remains an MPO.
    diagnostic = g.N <= 10
    extra = Pair{String,Any}[]
    if diagnostic
        cd = cost_diag_weighted(g.N,g.weights,g.edges,lambda)
        CSV.write(joinpath(out,"cost_diag.csv"),DataFrame(index=1:length(cd),
            bitstring=[task_bitstring(k,g.N) for k in eachindex(cd)],cost=cd))
        push!(extra,"cost_min"=>minimum(cd))
    end
    write_kv(joinpath(out,"pulse_meta.txt"),vcat(Pair{String,Any}[
        "solver"=>"mps-grape-strang-adjoint",
        "representation"=>"MPS-state/MPO-cost/bond2-phase-MPOs",
        "interaction_propagator"=>"exact-bond2-star-MPOs",
        "phase_contraction"=>"exact-product-adaptive-SVD-suffix",
        "site_order_method"=>ordering,"adaptive_maxdim"=>adaptive_maxdim,
        "max_discarded_weight"=>maximum(r.max_discarded_weight for r in result.accuracy),
        "capped_stars"=>sum(r.capped_stars for r in result.accuracy),
        "accuracy_target_met"=>all(r.measured && r.capped_stars==0 for r in result.accuracy),
        "state_file"=>basename(state_path),"state_sha256"=>sha256_hex(state_path),
        "geometry_sha256"=>sha256_hex(geo), "N"=>g.N,"edges"=>length(g.edges),
        "rb"=>g.rb,"r_target"=>g.r_target,"scale"=>scale,
        "mean_edge_before"=>mean_orig,"mean_edge_after"=>mean_edge(layout),
        "lambda"=>lambda,"weights_in_objective"=>"true","weights_in_evolution"=>"false",
        "control_channels"=>"global_omega_re,global_omega_im,global_delta",
        "delta_convention"=>"+n","t_end"=>τ,"dt_opt"=>dt,"dt_pulse"=>.01,
        "iters"=>length(result.history)-1,"optimizer_jt"=>result.cost,
        "initial_pulse_source"=>something(initial_pulse,"built_in_ansatz"),
        "line_search_trials"=>line_search_trials,
        "parallel_workers"=>workers,"julia_threads"=>Threads.nthreads(),
        "initial_task_cost"=>result.initial_cost,"mps_expected_task_cost"=>result.cost,
        "optimization_improved"=>(result.cost < result.initial_cost-1e-8),
        "optimizer_seconds"=>elapsed,"maxdim"=>maxdim,"cutoff"=>cutoff,
        "norm_error"=>abs(norm(result.psi)-1),"maxlinkdim"=>maxlinkdim(result.psi),
        "gradient"=>"discrete_adjoint_ignores_svd_truncation",
        "pulse_rows"=>length(fine_times),"optimality_proven"=>"false",
        "cost_diagnostic_written"=>diagnostic],extra))
    @printf("MPS-GRAPE complete: %.10f -> %.10f, %.2fs, maxlinkdim=%d\n",
            result.initial_cost,result.cost,elapsed,maxlinkdim(result.psi))
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    main()
end
