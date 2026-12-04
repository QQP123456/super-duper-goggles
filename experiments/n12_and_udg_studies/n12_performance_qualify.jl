using CSV,DataFrames,LinearAlgebra,Serialization,Random
include("recovery_grid_adapter.jl")
include("mps_performance_backend.jl")
include("mps_fullcapacity_backend.jl")
const B=GridBackend
BLAS.set_num_threads(1)
stage=abspath(ARGS[1]);out=joinpath(stage,"qualification");mkpath(out)
function atomic(path,x)
    serialize(path*".writing",x);mv(path*".writing",path;force=true)
end
saved=deserialize(joinpath(stage,"input/candidate_003.jls"))
geo=B.read_geometry(joinpath(stage,"input/geometry.tsv"))
layout,_,_=B.build_layout(geo);ordered,order=B.spatial_site_order(layout;method="rcm")
order==saved.order || error("order mismatch")
model=B.mps_grape_model(ordered.positions,geo.weights[order],ordered.edges,11.;dt=.001,c6=B.C6,
    maxdim=64,cutoff=0.,adaptive_maxdim=64,progress=false)
full=B.phase_star_mpos(ordered.positions,model.sites,.001,B.C6)
inverse=B.phase_star_mpos(ordered.positions,model.sites,-.001,B.C6)
R=control_interpolation(301,10);physical=saved.physical301
Random.seed!(20261111);direction=randn(301,3);direction/=norm(direction)
atomic(joinpath(out,"registered_direction.jls"),direction)

# Local contraction identity against the established three-control MPO formula.
psi=copy(saved.state)
for i in 1:12
    psi[i]=B.replaceinds(psi[i],B.siteind(psi,i)=>model.sites[i])
end
chi=copy(psi);chi=B.apply_local_unitary(B.local_unitary([2.,3.,4.],.03),chi,model.sites)
transition=local_transition_sum(chi,psi,model.sites)
overlaps=[B.inner(chi',op,psi) for op in model.controls];identity=B.inner(chi,psi)
_,ds=B.local_unitary([2.,3.,4.],.001;derivatives=true)
U=B.local_unitary([2.,3.,4.],.001)
contraction_error=maximum(abs(2real(sum((d*U').*transition))-2real(12*(d*U')[1,1]*identity+
    ((d*U')[1,2]+(d*U')[2,1])*overlaps[1]+1im*((d*U')[1,2]-(d*U')[2,1])*overlaps[2]+
    ((d*U')[2,2]-(d*U')[1,1])*overlaps[3])) for d in ds)
contraction_error<=1e-10 || error("shared environment contraction mismatch: $contraction_error")
println("LOCAL_CONTRACTION_PASS error=$contraction_error");flush(stdout)
# Regression on an entangled input and multiple checkpoint blocks, before T3.
probe=B.mps_grape_model(ordered.positions,geo.weights[order],ordered.edges,11.;dt=.001,c6=B.C6,
    maxdim=64,cutoff=0.,adaptive_maxdim=64,progress=false)
for i in 1:12
    probe.initial[i]=B.replaceinds(saved.state[i],B.siteind(saved.state,i)=>probe.sites[i])
end
probe_full=B.phase_star_mpos(ordered.positions,probe.sites,.001,B.C6)
probe_inverse=B.phase_star_mpos(ordered.positions,probe.sites,-.001,B.C6)
short_controls=(R*physical)[1400:1408,:]
vold,gold,sold,_=fullcapacity_evaluate(probe,short_controls;block=3)
vnew,gnew,snew,_=performance_evaluate(probe,short_controls;full_stars=probe_full,inverse_full_stars=probe_inverse,block=3)
short_cost=abs(vnew-vold);short_gradient=norm(gnew-gold)/max(norm(gold),1e-12)
atomic(joinpath(out,"short_regression.jls"),(;short_cost,short_gradient))
short_cost<=1e-9 && short_gradient<=1e-7 || error("short checkpoint replay regression failed")
println("SHORT_REPLAY_PASS cost=$short_cost gradient=$short_gradient");flush(stdout)
diag=Dict{String,Any}();started=time()
value,g,state,accuracy=performance_evaluate(model,R*physical;full_stars=full,inverse_full_stars=inverse,
    block=32,diagnostics=diag,progress=r->begin println(r);flush(stdout);end,
    on_forward=(v,s,a,t)->atomic(joinpath(out,"T3-forward.jls"),(;cost=v,state=s,accuracy=a,seconds=t)))
fg_seconds=time()-started;g301=transpose(R)*g
atomic(joinpath(out,"FG.jls"),(;value,g301,gradient_fine=g,state,accuracy,diagnostics=diag,physical,order))
old=deserialize(joinpath(stage,"input/baseline_FG.jls"))
oldstate=copy(old.state)
for i in 1:12
    oldstate[i]=B.replaceinds(oldstate[i],B.siteind(oldstate,i)=>model.sites[i])
end
state_fidelity=abs(B.inner(oldstate,state))^2/(norm(oldstate)^2*norm(state)^2)
cost_difference=abs(value-old.value)
gradient_relative=norm(g301-old.g301)/max(norm(old.g301),1e-12)
CSV.write(joinpath(out,"equivalence.csv"),DataFrame([(;cost_difference,state_fidelity,gradient_relative,fg_seconds)]))
# Gauge-only full-capacity fusion should preserve the circuit and gradient.
cost_difference<=1e-8 && 1-state_fidelity<=1e-10 && gradient_relative<=1e-7 || error("fusion equivalence gate failed")
records=NamedTuple[]
for sign in (1.,-1.)
    timer=time();d=Dict{String,Any}()
    v,_,s,a=performance_evaluate(model,R*(physical+sign*.001*direction);full_stars=full,inverse_full_stars=inverse,
        block=32,gradient=false,diagnostics=d)
    atomic(joinpath(out,sign>0 ? "fd_plus.jls" : "fd_minus.jls"),(;cost=v,state=s,accuracy=a,diagnostics=d))
    push!(records,(sign,cost=v,seconds=time()-timer,norm=norm(s)))
    CSV.write(joinpath(out,"fd_calls.csv"),DataFrame(records));println(last(records));flush(stdout)
end
fd=(records[1].cost-records[2].cost)/.002;predicted=dot(g301,direction)
fd_relative=abs(fd-predicted)/max(abs(fd),abs(predicted),1e-12)
passed=fd_relative<=1e-4 && max(abs(fd),abs(predicted))>=1e-6 && all(abs(r.norm-1)<=1e-8 for r in records)
result=(;passed,contraction_error,cost=value,cost_difference,state_fidelity,gradient_relative,
    fg_seconds,fd,predicted,fd_relative,maxlinkdim=diag["maxlinkdim"],max_discarded=diag["max_discarded"],capped=diag["capped"])
CSV.write(joinpath(out,"result.csv"),DataFrame([result]));println(result);flush(stdout)
passed || error("full T3 directional FD gate failed")
