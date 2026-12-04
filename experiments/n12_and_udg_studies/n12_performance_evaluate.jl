# MPS-only fixed-best evaluation. Full vectors are extracted only for N12 readout.
using CSV,DataFrames,LinearAlgebra,Serialization
include("recovery_grid_adapter.jl")
include("mps_performance_backend.jl")
const B=GridBackend
BLAS.set_num_threads(1)
stage=abspath(ARGS[1]);out=joinpath(stage,"evaluation");mkpath(out)
function atomic(path,x)
    serialize(path*".writing",x);mv(path*".writing",path;force=true)
end
best=deserialize(joinpath(stage,"train/best_candidate.jls"))
initial=deserialize(joinpath(stage,"train/initial_candidate.jls"))
geo=B.read_geometry(joinpath(stage,"input/geometry.tsv"));layout,_,_=B.build_layout(geo)
ordered,order=B.spatial_site_order(layout;method="rcm");order==best.order || error("order mismatch")
model=B.mps_grape_model(ordered.positions,geo.weights[order],ordered.edges,11.;dt=.0005,c6=B.C6,
    maxdim=64,cutoff=0.,adaptive_maxdim=64,progress=false)
full=B.phase_star_mpos(ordered.positions,model.sites,.0005,B.C6)
inverse=B.phase_star_mpos(ordered.positions,model.sites,-.0005,B.C6)
diagnostics=Dict{String,Any}();started=time()
value,_,state,accuracy=performance_evaluate(model,control_interpolation(301,20)*best.physical301;
    full_stars=full,inverse_full_stars=inverse,gradient=false,block=32,diagnostics,
    on_forward=(v,s,a,t)->atomic(joinpath(out,"fine_mps.jls"),(;cost=v,state=s,accuracy=a,seconds=t,diagnostics)))
function probabilities(state)
    rcm=B.statevector(state);original=similar(rcm);original[best.mapping]=rcm
    abs2.(original)
end
fine=probabilities(state);coarse=probabilities(best.state);pinitial=probabilities(initial.state)
cost=zeros(4096);weight=zeros(Int,4096);feasible=falses(4096)
for mask in 0:4095
    bits=[(mask>>(12-i))&1 for i in 1:12]
    weight[mask+1]=dot(geo.weights,bits)
    violations=sum(bits[i]*bits[j] for (i,j) in layout.edges)
    cost[mask+1]=-weight[mask+1]+11violations;feasible[mask+1]=violations==0
end
optimal=feasible .& (weight.==33)
maximum(weight[feasible])==33 || error("evaluation-only exact weight mismatch")
records=NamedTuple[];tops=NamedTuple[]
for (method,p) in (("initial_mps_dt001",pinitial),("best_mps_dt001",coarse),("best_mps_dt0005",fine))
    CSV.write(joinpath(out,method*"_probabilities.csv"),DataFrame(bitstring=[string(k;base=2,pad=12) for k in 0:4095],
        probability=p,cost=cost,weight=weight,independent=feasible))
    push!(records,(;method,cost=dot(cost,p)/sum(p),Popt=sum(p[optimal]),feasible_probability=sum(p[feasible]),norm=sqrt(sum(p))))
    for (kind,indices) in (("all",collect(1:4096)),("independent",findall(feasible)))
        for (rank,index) in enumerate(sort(indices;by=i->p[i],rev=true)[1:10])
            bits=[((index-1)>>(12-i))&1 for i in 1:12]
            push!(tops,(;method,kind,rank,bitstring=string(index-1;base=2,pad=12),probability=p[index],
                cost=cost[index],weight=weight[index],independent=feasible[index],
                vertices_0based=join(findall(==(1),bits).-1,";")))
        end
    end
end
max_delta_p=maximum(abs,coarse-fine);delta_Popt=abs(sum(coarse[optimal])-sum(fine[optimal]))
passed=max_delta_p<=1e-3 && delta_Popt<=5e-3 && all(abs(r.norm-1)<=1e-8 for r in records)
CSV.write(joinpath(out,"methods.csv"),DataFrame(records));CSV.write(joinpath(out,"top10.csv"),DataFrame(tops))
CSV.write(joinpath(out,"accuracy.csv"),DataFrame([(;passed,max_delta_p,delta_Popt,
    cost_difference=abs(records[2].cost-records[3].cost),max_discarded=diagnostics["max_discarded"],capped=diagnostics["capped"],seconds=time()-started)]))
CSV.write(joinpath(out,"geometry.csv"),DataFrame(vertex=0:11,weight=geo.weights,
    x=[p[1] for p in layout.positions],y=[p[2] for p in layout.positions]))
CSV.write(joinpath(out,"edges.csv"),DataFrame(i=[i-1 for (i,j) in layout.edges],j=[j-1 for (i,j) in layout.edges]))
println(records);println((;passed,max_delta_p,delta_Popt));flush(stdout)
