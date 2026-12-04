# Explicit N12 full-capacity entry. Public LBFGSB; MPS forward and adjoint only.
using CSV, DataFrames, Interpolations, LinearAlgebra, Serialization, SparseArrays
using GRAPE
using QuantumPropagators.Shapes: flattop
include("mps_grape_core.jl")
include("mps_fullcapacity.jl")
include(joinpath(get(ENV,"MPS_CORE_DIR","D:/Desktop/code/张量优化/MPS"),"Geometry.jl"))
include("adapter_common.jl")

control_grid(count,q)=control_interpolation(count,q)

atomic(path,data)=(serialize(path*".writing",data);mv(path*".writing",path;force=true))

function main(args=ARGS)
    BLAS.set_num_threads(parse(Int,get(ENV,"OPENBLAS_NUM_THREADS","1")))
    geometry=arg_value(args,"--geometry",nothing);out=arg_value(args,"--out-dir",nothing)
    phase_backend=Symbol(arg_value(args,"--phase-backend","qr"))
    phase_backend in (:svd,:qr) || error("phase-backend must be svd or qr")
    g=read_geometry(geometry);g.N==12 || error("full-capacity backend supports exactly N12; finite-chi backend is a separate method")
    maxdim=parse(Int,arg_value(args,"--maxdim","64"));cutoff=parse(Float64,arg_value(args,"--cutoff","0"))
    cap=parse(Int,arg_value(args,"--adaptive-maxdim","64"))
    maxdim==64 && cap==64 && cutoff==0. || error("full-capacity requires maxdim=cap=64 and cutoff=0")
    requested=parse(Float64,arg_value(args,"--dt-opt","0.001"))
    q=round(Int,.01/requested);q>=1 && isapprox(q*requested,.01;atol=1e-12,rtol=0) || error("dt-opt must divide 0.01 exactly")
    dt=.01/q;times=collect(range(0.,3.;length=301));R=control_grid(301,q)
    layout,mean_orig,scale=build_layout(g);method=arg_value(args,"--site-order","rcm")
    ordered,order=spatial_site_order(layout;method);lambda=Float64(maximum(g.weights)+1)
    shapes=hcat([flattop(t;T=3.,t_rise=.15) for t in times],
        [flattop(t;T=3.,t_rise=.15) for t in times],
        linear_interpolation([0.,.15,2.85,3.],[-1.,-1.,1.,1.]).(times))
    x0=hcat(fill(27pi/7,301),zeros(301),fill(6*2pi,301))
    initial_path=arg_value(args,"--initial-pulse",nothing)
    if initial_path!==nothing
        p=CSV.read(initial_path,DataFrame)
        physical=hcat([linear_interpolation(p.t,p[!,c]).(times) for c in (:omega_re,:omega_im,:delta)]...)
        for i in eachindex(x0)
            if abs(shapes[i])>1e-14
                x0[i]=physical[i]/shapes[i]
            else
                abs(physical[i])<=1e-12 || error("initial physical pulse incompatible with zero shape")
            end
        end
        maximum(abs,shapes.*x0-physical)<=1e-12 || error("initial shape identity failed")
    end
    lower=vcat(fill(0.,301),fill(-80*2pi,301),fill(-6*2pi,301))
    upper=vcat(fill(80*2pi,301),fill(80*2pi,301),fill(6*2pi,301))
    all(isfinite,x0) && all(lower.<=vec(x0)) && all(vec(x0).<=upper) || error("initial envelope outside bounds")
    mkpath(out)
    CSV.write(joinpath(out,"optimizer_site_order.csv"),DataFrame(mps_site=0:11,kernel_vertex=order.-1))
    if "--setup-only" in args
        atomic(joinpath(out,"setup.jls"),(;x0,shapes,R,dt,order,lambda,phase_backend))
        println("SETUP_PASS fullcapacity N12; no FG executed");return
    end
    model=mps_grape_model(ordered.positions,g.weights[order],ordered.edges,lambda;
        dt,c6=5517711.009961534,maxdim,cutoff,adaptive_maxdim=cap)
    full=phase_star_mpos(ordered.positions,model.sites,dt,5517711.009961534)
    inverse=phase_star_mpos(ordered.positions,model.sites,-dt,5517711.009961534)
    optimizer=GRAPE.LBFGSB.L_BFGS_B(903,10)
    bounds=vcat(reshape(fill(2.,903),1,:),reshape(lower,1,:),reshape(upper,1,:))
    history=NamedTuple[];best=nothing;started=time();requests=0;cache_hits=0;cache=Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()
    function publish_best()
        best===nothing && return
        CSV.write(joinpath(out,"pulse.csv"),DataFrame(t=times,omega_re=best.physical301[:,1],omega_im=best.physical301[:,2],delta=best.physical301[:,3]))
        state_path=joinpath(out,"optimized_state.jls")
        atomic(state_path,(;psi=best.psi,order,geometry_sha256=sha256_hex(geometry),pulse_sha256=sha256_hex(joinpath(out,"pulse.csv")),dt_opt=dt))
        CSV.write(joinpath(out,"optimization_accuracy.csv"),DataFrame(best.accuracy))
        write_kv(joinpath(out,"pulse_meta.txt"),Pair{String,Any}[
            "solver"=>"mps-lbfgsb-fullcapacity","phase_backend"=>String(phase_backend),"gradient"=>"untruncated_discrete_analytic_adjoint",
            "geometry_sha256"=>sha256_hex(geometry),"state_sha256"=>sha256_hex(state_path),"state_file"=>basename(state_path),
            "weights_in_objective"=>"true","weights_in_evolution"=>"false",
            "control_channels"=>"global_omega_re,global_omega_im,global_delta","delta_convention"=>"+n","pulse_rows"=>301,
            "rb"=>g.rb,"r_target"=>g.r_target,"mean_edge_after"=>mean_edge(ordered),
            "N"=>12,"lambda"=>lambda,"scale"=>scale,"mean_edge_before"=>mean_orig,"site_order_method"=>method,
            "t_end"=>3.,"dt_opt"=>dt,"dt_pulse"=>.01,"maxdim"=>64,"adaptive_maxdim"=>64,"cutoff"=>0.,
            "optimizer_jt"=>best.cost,"initial_task_cost"=>history[1].cost,"iters"=>Int(optimizer.isave[30]),
            "parallel_workers"=>1,"julia_threads"=>Threads.nthreads(),"completed_fg"=>length(history),"fg_requests"=>requests,"cache_hits"=>cache_hits,"maxfun"=>maxfun,"stop_reason"=>strip(String(copy(optimizer.task))),"optimizer_seconds"=>time()-started,
            "accuracy_target_met"=>true,"capped_stars"=>0,"max_discarded_weight"=>0.,"optimality_proven"=>false])
    end
    function fg(x)
        requests+=1
        if haskey(cache,x)
            cache_hits+=1;v,g=cache[x];return v,copy(g)
        end
        k=length(history)+1;physical=shapes.*reshape(x,301,3);diag=Dict{String,Any}()
        value,gfine,state,accuracy=MPSFullCapacity.evaluate(model,R*physical;full_stars=full,inverse_full_stars=inverse,
            diagnostics=diag,phase_backend,on_forward=(v,s,a,t)->atomic(joinpath(out,"latest_forward.jls"),(;cost=v,psi=s,physical301=physical,order)))
        grad=shapes.*(transpose(R)*gfine)
        data=(;cost=value,gradient=grad,psi=state,physical301=copy(physical),accuracy,diagnostics=diag,order,evaluation=k)
        atomic(joinpath(out,"candidate_$(lpad(k,3,'0')).jls"),data)
        all(isfinite,grad) && isfinite(value) || error("nonfinite candidate saved; previous best retained")
        push!(history,(evaluation=k,iteration=Int(optimizer.isave[30]),cost=value,gradient_norm=norm(grad),elapsed=time()-started))
        CSV.write(joinpath(out,"optimization_history.csv"),DataFrame(history));println(last(history));flush(stdout)
        if best===nothing || value<best.cost
            best=data;atomic(joinpath(out,"best_candidate.jls"),best)
            publish_best()
        end
        cache[copy(x)]=(value,vec(copy(grad)));value,vec(grad)
    end
    iters=parse(Int,arg_value(args,"--iters","20"));maxfun=2iters+4
    try
        value,x=optimizer(fg,vec(x0),bounds;m=10,factr=1e1,pgtol=1e-15,iprint=1,maxiter=iters,maxfun)
        atomic(joinpath(out,"optimizer_returned.jls"),(;cost=value,envelopes=reshape(x,301,3),message=String(copy(optimizer.task))))
    finally
        publish_best()
    end

end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
