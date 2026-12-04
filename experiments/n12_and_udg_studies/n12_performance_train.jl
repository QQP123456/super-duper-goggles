using CSV,DataFrames,LinearAlgebra,Serialization,SHA,Interpolations
include("recovery_grid_adapter.jl")
const B=GridBackend
include("mps_performance_backend.jl")
function atomic(path,data)
    serialize(path*".writing",data);mv(path*".writing",path;force=true)
end
function main()
    stage=abspath(ARGS[1]);setup_only="--setup-only" in ARGS
    out=joinpath(stage,setup_only ? "setup" : "train");mkpath(out)
    BLAS.set_num_threads(1)
    geometry=joinpath(stage,"input/geometry.tsv");pulse_path=joinpath(stage,"input/pulse.csv")
    geo=B.read_geometry(geometry);geo.N==12 || error("N12 only")
    layout,_,_=B.build_layout(geo);ordered,order=B.spatial_site_order(layout;method="rcm")
    mapping=zeros(Int,4096)
    for mask in 0:4095
        mapping[mask+1]=1+sum(((mask>>(12-i))&1)<<(12-order[i]) for i in 1:12)
    end
    pulse=CSV.read(pulse_path,DataFrame);times=Float64.(pulse.t)
    shapes=hcat([B.flattop(t;T=3.,t_rise=.15) for t in times],
        [B.flattop(t;T=3.,t_rise=.15) for t in times],
        linear_interpolation([0.,.15,2.85,3.],[-1.,-1.,1.,1.]).(times))
    initial=hcat(fill(B.OMEGA0,301),zeros(301),fill(6*2pi,301))
    maximum(abs,shapes.*initial-Matrix{Float64}(pulse[:,[:omega_re,:omega_im,:delta]]))<=1e-12 || error("initial identity mismatch")
    R=control_interpolation(301,10);block=32
    hashes=Dict(p=>bytes2hex(sha256(read(p))) for p in (geometry,pulse_path))
    model=B.mps_grape_model(ordered.positions,geo.weights[order],ordered.edges,11.;dt=.001,c6=B.C6,
        maxdim=64,cutoff=0.,adaptive_maxdim=64,progress=false)
    full=B.phase_star_mpos(ordered.positions,model.sites,.001,B.C6)
    inverse=B.phase_star_mpos(ordered.positions,model.sites,-.001,B.C6)
    CSV.write(joinpath(out,"order.csv"),DataFrame(site_0based=0:11,original_vertex_0based=order.-1))
    CSV.write(joinpath(out,"shapes.csv"),DataFrame(t=times,omega_re=shapes[:,1],omega_im=shapes[:,2],delta=shapes[:,3]))
    optimizer=B.LBFGSB.L_BFGS_B(903,10)
    bounds=zeros(3,903);bounds[1,:].=2
    bounds[2,:].=vcat(fill(0.,301),fill(-80*2pi,301),fill(-6*2pi,301))
    bounds[3,:].=vcat(fill(80*2pi,301),fill(80*2pi,301),fill(6*2pi,301))
    if setup_only
        size(bounds)==(3,903) && size(R)==(3001,301) || error("setup shape mismatch")
        atomic(joinpath(out,"setup.jls"),(;initial,shapes,physical301=shapes.*initial,order,mapping,bounds))
        println("SETUP_PASS N12 chi64/cutoff0; original pulse identity; 903 parameters; q10; no FG/optimizer executed")
        return
    end
    history=NamedTuple[];best_cost=Inf;started=time();cache=Dict{String,Any}();requests=0;cache_hits=0
    actual_iterations=0;stop_reason="running"
    deadline=time()+21600-90
    function check()
        time()<deadline || error("wall_clock_limit")
    end
    function fg(x)
        requests+=1;actual_iterations=Int(optimizer.isave[30])
        key=bytes2hex(sha256(reinterpret(UInt8,x)))
        if haskey(cache,key)
            cache_hits+=1;println("MPS-PERFORMANCE exact FG cache hit request=$requests");flush(stdout)
            cached_value,cached_gradient=cache[key]
            return cached_value,copy(cached_gradient)
        end
        length(history)>=40 && error("maxfun_limit: 40 complete unique FG")
        k=length(history)+1;timer=time();physical=shapes.*reshape(copy(x),301,3)
        println("MPS-PERFORMANCE fg=$k request=$requests accepted=$actual_iterations start elapsed=$(time()-started)");flush(stdout)
        diagnostics=Dict{String,Any}()
        function save_forward(value,state,accuracy,seconds)
            atomic(joinpath(out,"latest_forward.jls"),(;cost=value,state,accuracy,
                physical301=physical,order,mapping,hashes,evaluation=k,has_gradient=false,seconds))
            println("MPS-PERFORMANCE fg=$k T3 forward saved cost=$value");flush(stdout)
        end
        value,gfine,state,accuracy=performance_evaluate(model,R*physical;full_stars=full,inverse_full_stars=inverse,
            block,diagnostics,check,on_forward=save_forward,
            progress=r->begin r.step%250==0 && (println(r);flush(stdout));end)
        g301=transpose(R)*gfine;grad=shapes.*g301
        data=(;envelopes=reshape(copy(x),301,3),physical301=physical,cost=value,gradient=grad,
            state,accuracy,diagnostics,order,mapping,hashes,
            dt=.001,maxdim=64,cap=64,cutoff=0.,checkpoint_block=block,evaluation=k,iteration=actual_iterations,
            backend="full-capacity fused MPS analytic adjoint with shared mixed environments")
        atomic(joinpath(out,"candidate_$(lpad(k,3,'0')).jls"),data)
        finite=isfinite(value)&&all(isfinite,grad)&&isfinite(norm(state))
        push!(history,(evaluation=k,completed_iterations=actual_iterations,cost=value,gradient_norm=norm(grad),
            capped_stars=diagnostics["capped"],max_discarded=diagnostics["max_discarded"],
            maxlinkdim=diagnostics["maxlinkdim"],norm=norm(state),seconds=time()-timer,elapsed=time()-started))
        CSV.write(joinpath(out,"history.csv"),DataFrame(history))
        println(last(history));flush(stdout)
        k==1 && abs(value-(-7.50256531))>.1 && error("initial objective sanity failed")
        if finite && value<best_cost
            best_cost=value;atomic(joinpath(out,"best_candidate.jls"),data)
            CSV.write(joinpath(out,"best_pulse.csv"),DataFrame(t=times,omega_re=physical[:,1],omega_im=physical[:,2],delta=physical[:,3]))
        end
        finite || error("nonfinite candidate saved; prior best retained")
        k==1 && atomic(joinpath(out,"initial_candidate.jls"),data)
        cache[key]=(value,vec(copy(grad)))
        value,copy(vec(grad))
    end
    try
        value,x=optimizer(fg,vec(initial),bounds;m=10,factr=1e1,pgtol=1e-15,iprint=1,maxiter=20,maxfun=40)
        actual_iterations=Int(optimizer.isave[30]);stop_reason=strip(String(copy(optimizer.task)))
        atomic(joinpath(out,"optimizer_returned.jls"),(envelopes=reshape(x,301,3),cost=value,stop_reason))
    catch error
        stop_reason=sprint(showerror,error)
        println("STOP: $stop_reason");flush(stdout)
    finally
        summary=(initial_cost=isempty(history) ? NaN : history[1].cost,best_cost,
            actual_iterations=Int(optimizer.isave[30]),completed_unique_fg=length(history),fg_requests=requests,
            cache_hits,stop_reason,seconds=time()-started,checkpoint_block=block,dt=.001,
            maxdim=64,cap=64,cutoff=0.)
        CSV.write(joinpath(out,"training_summary.csv"),DataFrame([summary]));println(summary);flush(stdout)
    end
end
main()
