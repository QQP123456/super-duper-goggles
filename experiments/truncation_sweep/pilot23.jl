using Statistics

const helper = joinpath(@__DIR__, "compare.jl")
const helper_source = read(helper, String)
@assert endswith(strip(helper_source), "main(only(ARGS))")
include_string(Main, replace(helper_source, r"main\(only\(ARGS\)\)\s*$"=>""), helper)
include(joinpath(@__DIR__, "..", "mps_saved_readout_20261116.jl"))

function run_pilot(out)
    BLAS.set_num_threads(1)
    mkpath(out)
    root=normpath(joinpath(@__DIR__,"../.."))
    input=joinpath(root,"reports/random-udg-kernels-20261103/cases/n050_d32_006/reduced")
    graph=filter(l->!isempty(l)&&!startswith(l,"%"),readlines(joinpath(input,"kernel.kernel_graph")))
    n, m, _ = parse.(Int,split(graph[1]))
    adj=[parse.(Int,split(l)) for l in graph[2:end]]
    weights=first.(adj)
    edges=[(i,j) for i in 1:n for j in adj[i][2:end] if i<j]
    coords=filter(l->!isempty(l)&&!startswith(l,"#"),readlines(joinpath(input,"kernel.coords.tsv")))
    raw=[parse.(Float64,split(l)[3:4]) for l in coords]
    @assert n==length(raw)==23 && m==length(edges)==92
    @assert Set(edges)==Set((i,j) for i in 1:n for j in i+1:n if norm(raw[i]-raw[j])<=455934)
    scale=6/mean(norm(raw[i]-raw[j]) for (i,j) in edges)
    positions=[x*scale for x in raw]
    target=Int.(in.(1:n,Ref(Set([3,9,13,14,23]))))
    @assert dot(target,weights)==39 && all(target[i]*target[j]==0 for (i,j) in edges)
    # Frozen 12-site Bloqade analytic controls, transferred as a probe. Convert
    # Bloqade -Delta*n to this code's +Delta*n convention.
    amplitude, initial, final = 31.132741228718345,25.132741228718345,32.77404760876945
    settings=((8,150),(16,150),(16,300))
    results=NamedTuple[]
    for (chi,steps) in settings
        dt=3/steps
        control=reduce(vcat,[reshape([amplitude*sinpi(u)^2,0.,initial-(initial+final)*u],1,3) for u in range(0,1;length=steps+1)])
        model=Smooth.build_model(positions,weights,edges,Float64(maximum(weights)+1);
            dt,c6=5517711.009961534,maxdim=chi,cap=chi,cutoff=1e-6)
        hard=Hard.HardFused.Model(model.model,model.full_stars)
        println("start chi=",chi," steps=",steps);flush(stdout)
        seconds=@elapsed r=forward(:hard,hard,control)
        folder=joinpath(out,"chi$(chi)_steps$(steps)")
        read=SavedMPSReadout.readout(r.state,collect(1:n),weights,edges,folder;shots=4096,seconds=90.,state_id="chi$(chi)_steps$(steps)")
        @assert abs(norm(r.state)-1)<1e-8
        popt=SavedMPSReadout.probability(r.state,target)
        push!(results,(;chi,steps,dt,cost=r.value,popt,
            shots=read.summary["shots"],feasible_samples=read.summary["feasible_samples"],
            capped_stars=sum(x.capped_stars for x in r.stats),max_local_error=maximum(x.max_discarded_weight for x in r.stats),seconds))
        CSV.write(joinpath(out,"results.csv"),results)
        println(last(results));flush(stdout)
    end
    # MPSs use separately created site indices, so compare scalar observables
    # and sampling only. These pilot values do not certify full distributions.
end

run_pilot(only(ARGS))
