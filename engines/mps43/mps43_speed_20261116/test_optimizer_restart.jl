# Fresh-process real L-BFGS-B continuation test; classical4D Rosenbrock only.
using GRAPE,Serialization,TOML,LinearAlgebra
include("optimizer_checkpoint.jl")
const OC=OptimizerCheckpoint
const LB=GRAPE.LBFGSB
function objective(x)
    f=0.;g=zeros(length(x))
    for i in 1:2:length(x)
        a=x[i+1]-x[i]^2;b=1-x[i]
        f+=100a^2+b^2;g[i]=-400x[i]*a-2b;g[i+1]=200a
    end
    f,g
end
function main()
    mode,out,kind=ARGS;mkpath(out);checkpoint=joinpath(out,"optimizer_checkpoint.jls")
    o=LB.L_BFGS_B(4,10);o.nbd.=2;o.l.=-2.;o.u.=2.;o.task[1:5]=b"START"
    x=[-1.2,1.,-1.2,1.];f=NaN;phase=:call_solver;complete=0;accepted=0
    trace=NamedTuple[];accepted_trace=NamedTuple[]
    if mode=="resume"
        loaded=OC.load(checkpoint);s=loaded.payload;o=OC.restore(LB,s.optimizer)
        @assert all(isequal(getfield(o,k),getproperty(s.optimizer,k)) for k in fieldnames(typeof(o)))
        x=s.x;f=s.f;phase=s.phase;complete=s.complete;accepted=s.accepted
        trace=s.trace;accepted_trace=s.accepted_trace
        OC.assert_identity(s.identity,(;test="rosenbrock4",version=1))
    end
    while accepted<20
        stop=kind=="pending_fg" ? phase==:evaluate_fg&&complete==5 :
             kind=="completed_fg" ? phase==:call_solver&&complete==6&&o.task[1:2]==b"FG" :
             kind=="accepted" ? phase==:call_solver&&accepted==4 : false
        if mode=="checkpoint" && stop
            record=OC.save(checkpoint,(;optimizer=OC.pack(o),x,f,phase,complete,accepted,trace,accepted_trace,
                identity=(;test="rosenbrock4",version=1)))
            println("SAVED ",kind," ",record);return
        end
        if phase==:call_solver
            LB.setulb(length(x),10,x,o.l,o.u,o.nbd,f,o.g,1e1,1e-15,o.wa,o.iwa,o.task,-1,o.csave,o.lsave,o.isave,o.dsave)
            if o.task[1:2]==b"FG"
                phase=:evaluate_fg;continue
            elseif o.task[1:5]==b"NEW_X"
                accepted+=1;push!(accepted_trace,(;iteration=accepted,x=copy(x),f));continue
            else
                break
            end
        end
        if phase==:evaluate_fg
            f,g=objective(x);o.g.=g;complete+=1
            push!(trace,(;id=complete,x=copy(x),f,g=copy(g)));phase=:call_solver
        end
    end
    if mode=="checkpoint";error("Checkpoint boundary not reached");end
    result=(;x,f,phase,complete,accepted,trace,accepted_trace,task=copy(o.task))
    path=joinpath(out,mode=="baseline" ? "baseline.jls" : "resumed.jls")
    serialize(path,result)
    if mode=="resume"
        baseline=deserialize(joinpath(dirname(out),"baseline/baseline.jls"))
        @assert isequal(result,baseline) "fresh-process trajectory differs"
        # Check checksum recovery on separate synthetic files, not the optimizer state.
        trial=joinpath(out,"checksum_test.jls");OC.save(trial,(;generation=1));OC.save(trial,(;generation=2))
        open(trial,"w") do io;write(io,"corrupt");end
        previous=OC.load(trial);@assert previous.fallback && previous.payload.generation==1
        mismatch=false
        try OC.assert_identity((;a=1),(;a=2));catch;mismatch=true;end
        @assert mismatch
        open(joinpath(out,"PASS.toml"),"w") do io
            TOML.print(io,Dict("passed"=>true,"boundary"=>kind,"FG"=>complete,"accepted"=>accepted,
                "trajectory_bitwise_equal"=>true,"all_optimizer_fields_restored"=>true,
                "checksum_fallback_passed"=>true,"identity_mismatch_rejected"=>true))
        end
        println("RESTART_PASS ",kind," ",complete,"fg/",accepted,"accepted")
    end
end
main()
