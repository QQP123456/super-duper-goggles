# Isolated full-trajectory V4 timing/training entry.
const PROBE_STARTED=time()
using SHA,TOML,Serialization,LinearAlgebra
const OUT=ARGS[1]
mkpath(OUT)
const ROOT=normpath(joinpath(@__DIR__,".."))
function toml_atomic(path,data)
    open(path*".writing","w") do io;TOML.print(io,data);end
    mv(path*".writing",path;force=true)
end
atomic(p,x)=(serialize(p*".writing",x);mv(p*".writing",p;force=true))
filehash(p)=bytes2hex(sha256(read(p)))
function environment_identity()
    project=Base.active_project();manifest=project===nothing ? nothing : Base.project_file_manifest_path(project)
    paths=String[]
    project!==nothing && isfile(project) && push!(paths,project)
    manifest!==nothing && isfile(manifest) && push!(paths,manifest)
    Dict("julia_version"=>string(VERSION),"active_project"=>something(project,"unavailable"),
        "manifest"=>something(manifest,"unavailable"),"files"=>Dict(p=>filehash(p) for p in paths))
end
toml_atomic(joinpath(OUT,"environment_before.toml"),environment_identity())
toml_atomic(joinpath(OUT,"stage.toml"),Dict("stage"=>"cold_import","seconds"=>time()-PROBE_STARTED))
using CSV,DataFrames,ITensors,ITensorMPS
include(joinpath(@__DIR__,"smooth_mps_backend_v4_20261116.jl"))
const SB=SmoothMPSBackendV4
function stage(name)
    toml_atomic(joinpath(OUT,"stage.toml"),Dict("stage"=>name,"seconds"=>time()-PROBE_STARTED))
    println("STAGE ",name," seconds=",time()-PROBE_STARTED);flush(stdout)
end
function read_geometry(path)
    header=Dict{String,String}();vertices=Dict{Int,Tuple{Int,Vector{Float64}}}();edges=Tuple{Int,Int}[]
    for line in eachline(path)
        t=split(strip(line));(isempty(t)||startswith(t[1],"#")) && continue
        if t[1]=="V"
            i=parse(Int,t[2])+1;haskey(vertices,i) && error("duplicate vertex")
            vertices[i]=(parse(Int,t[3]),parse.(Float64,t[4:5]))
        elseif t[1]=="E"
            push!(edges,(parse(Int,t[2])+1,parse(Int,t[3])+1))
        else
            header[t[1]]=t[2]
        end
    end
    n=parse(Int,header["N"]);@assert n==43 && sort(collect(keys(vertices)))==collect(1:n)
    @assert length(edges)==parse(Int,header["EDGES"]) && all(e->all(i->1<=i<=n,e),edges)
    positions=[vertices[i][2] for i in 1:n];weights=[vertices[i][1] for i in 1:n]
    scale=parse(Float64,header["SCALE"]);rb=parse(Float64,header["RB"]);target=parse(Float64,header["R_TARGET"])
    mean_edge=sum(norm(positions[i]-positions[j]) for (i,j) in edges)/length(edges)
    expected=target/mean_edge
    @assert isfinite(scale)&&scale>0&&isapprox(scale,expected;rtol=1e-12,atol=0)
    (;n,positions,weights,edges,scale,rb,target,mean_edge,expected)
end

using Interpolations,GRAPE,Random
const LBFGSB=GRAPE.LBFGSB
struct RunStop <: Exception
    reason::String
end
function pulse_csv(path,p)
    CSV.write(path*".writing",DataFrame(t=collect(range(0.,3.;length=151)),omega_re=p[:,1],omega_im=p[:,2],delta=p[:,3]))
    mv(path*".writing",path;force=true)
end
function setup()
    BLAS.set_num_threads(1)
    input=joinpath(ROOT,"reports/mps43-10iter-5h-20261110/input")
    geo=read_geometry(joinpath(input,"geometry.tsv"))
    old=deserialize(joinpath(ROOT,"reports/mps43-10iter-5h-20261110/train/best_candidate.jls"))
    order=collect(old.order);@assert sort(order)==collect(1:43)
    inverse=invperm(order)
    positions=[p.*geo.scale for p in geo.positions[order]]
    weights=geo.weights[order];edges=[(inverse[i],inverse[j]) for (i,j) in geo.edges]
    @assert [(order[i],order[j]) for (i,j) in edges]==geo.edges
    pulse=CSV.read(joinpath(input,"initial_pulse.csv"),DataFrame)
    times=collect(range(0.,3.;length=151))
    controls=hcat([linear_interpolation(Float64.(pulse.t),Float64.(pulse[!,c])).(times) for c in (:omega_re,:omega_im,:delta)]...)
    lower=vcat(fill(0.,151),fill(-80*2pi,151),fill(-6*2pi,151))
    upper=vcat(fill(80*2pi,151),fill(80*2pi,151),fill(6*2pi,151))
    for k in (1,151,152,302);lower[k]=upper[k]=vec(controls)[k];end
    @assert all(isfinite,controls)&&all(lower.-1e-12 .<=vec(controls))&&all(vec(controls).<=upper.+1e-12)
    identity=SB.source_identity()
    hashes=Dict(name=>filehash(joinpath(input,name)) for name in ("geometry.tsv","initial_pulse.csv","expected.kernel_graph","expected.mapping.csv","original.metis"))
    config=(;positions,weights,edges,original_weights=geo.weights,original_edges=geo.edges,order,controls,lower,upper,
        dt=.02,c6=5517711.009961534,lambda=11.,maxdim=32,cap=32,cutoff=1e-6,block=1,
        replay_workers=4,identity,hashes,initial_state="ground",classification="exploratory smooth finite-chi surrogate")
    atomic(joinpath(OUT,"config.jls"),config);pulse_csv(joinpath(OUT,"initial_pulse.csv"),controls)
    write(joinpath(OUT,"generated_core.jl"),SB.core);write(joinpath(OUT,"generated_fused.jl"),SB.fused)
    toml_atomic(joinpath(OUT,"local_graph.toml"),Dict("sources"=>Dict(joinpath(ROOT,p)=>h for (p,h) in identity.source_sha)))
    toml_atomic(joinpath(OUT,"setup.toml"),Dict("passed"=>true,"n"=>43,"steps"=>150,"initial_state"=>"ground","scale"=>geo.scale,"scaled_rb"=>geo.rb*geo.scale,"free_variables"=>count(lower.!=upper)))
    config
end

function main()
    mode=length(ARGS)>=2 ? ARGS[2] : "setup"
    cfg=setup();mode=="setup" && return
    mode in ("timing","train") || error("mode must be setup/timing/train")
    stage("model_build");timer=time()
    model=SB.build_model(cfg.positions,cfg.weights,cfg.edges,cfg.lambda;dt=cfg.dt,c6=cfg.c6,maxdim=cfg.maxdim,cap=cfg.cap,cutoff=cfg.cutoff)
    @assert norm(MPS(collect(model.initial)))≈1 && maxlinkdim(MPS(collect(model.initial)))==1
    model_seconds=time()-timer
    maxiter=parse(Int,get(ENV,"SMOOTH_MAXITER","20"));maxfg=parse(Int,get(ENV,"SMOOTH_MAXFG","44"))
    mode=="train" && !haskey(ENV,"SMOOTH_TRAIN_SECONDS") && error("explicit independent train budget required")
    deadline=time()+parse(Float64,get(ENV,"SMOOTH_TRAIN_SECONDS","7000"))
    history=NamedTuple[];accepted=NamedTuple[];requests=0;complete=0;cache_hits=0;best=Inf
    cached_x=nothing;cached_result=nothing;reason="";started=time();new_started=0
    function evaluate(x)
        requests+=1
        if cached_x!==nothing && x==cached_x
            cache_hits+=1;return cached_result
        end
        time()>=deadline && throw(RunStop("wall_clock_limit"))
        new_started>=maxfg && throw(RunStop("maxfun_limit"))
        if !isempty(history) && deadline-time()<1.2*maximum(z.seconds for z in history[max(1,end-2):end])
            throw(RunStop("insufficient_time_for_new_fg"))
        end
        new_started+=1;id=new_started;controls=reshape(copy(x),151,3);tick=time()
        stage("fg_$(id)_started")
        trace=NamedTuple[];replay=NamedTuple[]
        # Trace is required for real deterministic replay checks; keep binary once perFG,
        # avoid duplicating everySVD as textualCSV.
        r=try
            SB.evaluate(model,controls;gradient=true,block=cfg.block,replay_workers=cfg.replay_workers,
                canonical_qr=true,star_checkpoint=true,compression_trace=trace,replay_diagnostics=replay,progress=true,
                forward_callback=f->begin
                    atomic(joinpath(OUT,"forward_latest.jls"),(;f,controls,id,order=cfg.order,identity=cfg.identity,hashes=cfg.hashes))
                    id==1 && atomic(joinpath(OUT,"baseline_forward.jls"),(;f,controls,id,order=cfg.order))
                    stage("fg_$(id)_forward_saved")
                    time()>=deadline && throw(RunStop("wall_clock_limit_after_forward"))
                end)
        finally
            id==1 && atomic(joinpath(OUT,"first_trace.jls"),trace)
            !isempty(replay) && CSV.write(joinpath(OUT,"replay_latest.csv"),DataFrame(replay))
        end
        data=(;r,physical151=controls,order=cfg.order,weights=cfg.original_weights,edges=cfg.original_edges,
            lambda=cfg.lambda,id,identity=cfg.identity,hashes=cfg.hashes,dt=cfg.dt,cap=cfg.cap,cutoff=cfg.cutoff)
        atomic(joinpath(OUT,"candidate_latest.jls"),data)
        finite=isfinite(r.value)&&all(isfinite,r.gradient)&&abs(norm(r.state)-1)<=1e-8
        replay_valid=!isempty(replay)&&all(z->z.rank_checks>0&&z.rank_mismatches==0&&z.tensor_error<=1e-10,replay)
        finite&&replay_valid || throw(RunStop("invalid_fg_or_replay"))
        @assert cfg.identity==SB.source_identity()
        complete+=1
        row=(;id,completed_fg=complete,cost=r.value,gradient_norm=norm(r.gradient),seconds=time()-tick,
            elapsed=time()-started,maxchi=maximum(z.maxlinkdim for z in r.stats),
            capped=sum(z.capped_stars for z in r.stats),max_discard=maximum(z.max_discarded_weight for z in r.stats),
            state_norm=norm(r.state),rank_checks=sum(z.rank_checks for z in replay),accepted_so_far=length(accepted))
        push!(history,row);CSV.write(joinpath(OUT,"history.csv"),DataFrame(history))
        if r.value<best
            best=r.value;atomic(joinpath(OUT,"best_candidate.jls"),data);pulse_csv(joinpath(OUT,"best_pulse.csv"),controls)
        end
        id==1 && atomic(joinpath(OUT,"baseline_fg.jls"),data)
        # Bound cache to one exact physical point. f/g requests share this result.
        cached_x=copy(x);cached_result=(r.value,vec(copy(r.gradient)))
        println("COMPLETE_FG ",row);flush(stdout)
        cached_result
    end
    x=vec(copy(cfg.controls));f=NaN;optimizer=nothing
    stall_cost=NaN;stall_gradient=nothing;stall_accepted=-1;stall_count=0
    if mode=="train" && haskey(ENV,"SMOOTH_BASELINE_CACHE")
        saved=deserialize(ENV["SMOOTH_BASELINE_CACHE"])
        @assert saved.identity==cfg.identity && saved.hashes==cfg.hashes && saved.physical151==cfg.controls
        @assert saved.order==cfg.order && saved.dt==cfg.dt && saved.cap==cfg.cap && saved.cutoff==cfg.cutoff
        @assert isfinite(saved.r.value)&&all(isfinite,saved.r.gradient)&&abs(norm(saved.r.state)-1)<=1e-8
        cached_x=copy(x);cached_result=(saved.r.value,vec(copy(saved.r.gradient)))
        best=saved.r.value;atomic(joinpath(OUT,"best_candidate.jls"),saved)
        atomic(joinpath(OUT,"baseline_fg.jls"),saved);pulse_csv(joinpath(OUT,"best_pulse.csv"),cfg.controls)
    end
    try
        if mode=="timing"
            f,g=evaluate(x)
            # Exercise cache without any new propagation.
            cf,cg=evaluate(copy(x));@assert cf==f && cg==g && complete==1 && cache_hits==1
            reason="timing_complete_no_optimization"
        else
            optimizer=LBFGSB.L_BFGS_B(length(x),10);optimizer.nbd.=2;optimizer.l.=cfg.lower;optimizer.u.=cfg.upper
            optimizer.task[1:5]=b"START"
            while true
                LBFGSB.setulb(length(x),10,x,optimizer.l,optimizer.u,optimizer.nbd,f,optimizer.g,1e1,1e-15,
                    optimizer.wa,optimizer.iwa,optimizer.task,-1,optimizer.csave,optimizer.lsave,optimizer.isave,optimizer.dsave)
                if optimizer.task[1:2]==b"FG"
                    f,g=evaluate(x);optimizer.g.=g
                    if length(accepted)==stall_accepted && isequal(f,stall_cost) && stall_gradient!==nothing && g==stall_gradient
                        stall_count+=1
                    else
                        stall_count=1
                    end
                    stall_cost=f;stall_gradient=copy(g);stall_accepted=length(accepted)
                    stall_count>=6 && throw(RunStop("stall_no_accept"))
                elseif optimizer.task[1:5]==b"NEW_X"
                    push!(accepted,(iteration=length(accepted)+1,cost=f,completed_fg=complete,elapsed=time()-started))
                    CSV.write(joinpath(OUT,"accepted.csv"),DataFrame(accepted))
                    length(accepted)>=maxiter && (reason="iteration_limit";break)
                else
                    reason="native_"*strip(String(copy(optimizer.task)));break
                end
            end
        end
    catch e
        reason=e isa RunStop ? e.reason : "exception_"*string(typeof(e))
        e isa RunStop || rethrow()
    finally
        atomic(joinpath(OUT,"optimizer_returned.jls"),(;physical151=reshape(copy(x),151,3),last_fg_cost=f,reason,
            cost_matches_returned_point=cached_x!==nothing&&cached_x==x))
        toml_atomic(joinpath(OUT,"summary.toml"),Dict("mode"=>mode,"stop_reason"=>reason,"new_fg_started"=>new_started,
            "completed_fg"=>complete,"requests"=>requests,"cache_hits"=>cache_hits,"accepted"=>length(accepted),
            "model_seconds"=>model_seconds,"seconds"=>time()-started,"best_cost"=>best,"source_unchanged"=>cfg.identity==SB.source_identity(),
            "physical_accuracy_qualified"=>false))
    end
end
try
    main()
catch e
    toml_atomic(joinpath(OUT,"failure.toml"),Dict("exception"=>sprint(showerror,e),"seconds"=>time()-PROBE_STARTED));rethrow()
finally
    toml_atomic(joinpath(OUT,"environment_after.toml"),environment_identity())
end
