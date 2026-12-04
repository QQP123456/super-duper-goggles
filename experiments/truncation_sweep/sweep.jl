using Random

# Reuse the verified adapters and independent dense circuit without running the
# single-case experiment. The original experiment remains unchanged.
const helper = joinpath(@__DIR__, "compare.jl")
const helper_source = read(helper, String)
@assert endswith(strip(helper_source), "main(only(ARGS))")
include_string(Main, replace(helper_source, r"main\(only\(ARGS\)\)\s*$"=>""), helper)

function problem(nx, ny)
    positions = [[Float64(x), Float64(y)] for y in 0:ny-1 for x in 0:nx-1]
    n = length(positions)
    weights = [2,1,3,2,1,3,2,1,4][1:n]
    pairs = [(i,j) for i in 1:n for j in i+1:n]
    distance = [norm(positions[i]-positions[j]) for (i,j) in pairs]
    edges = pairs[distance .<= 1]
    configs = [isodd(mask >> (i-1)) for mask in 0:(2^n-1), i in 1:n]
    terms = [sum(5/d^6 * row[i]*row[j] for ((i,j),d) in zip(pairs,distance)) for row in eachrow(configs)]
    conflicts = [sum(row[i]*row[j] for (i,j) in edges) for row in eachrow(configs)]
    weight = configs*weights
    legal = conflicts .== 0
    optimum = maximum(weight[legal])
    optimal = legal .& (weight .== optimum)
    cost = -weight + 5*conflicts
    (;n, positions, weights, edges, terms, legal, optimal, cost, optimum)
end

function pulse(steps, variant)
    a, b, d = variant == :original ? (4.5,1.3,3.5) : (6.,0.8,-3.5)
    reduce(vcat, [reshape([a*sinpi(u),b*sinpi(2u),d*(1-2u)], 1, 3) for u in range(0,1;length=steps+1)])
end

function models(p, dt, chi, cutoff)
    m = Smooth.build_model(p.positions,p.weights,p.edges,5.;dt,c6=5.,maxdim=chi,cap=chi,cutoff)
    hard = Hard.HardFused.Model(m.model,m.full_stars)
    (;smooth=m, hard)
end

function measure(p, v, ref)
    prob=abs2.(v); target=abs2.(ref)
    (;fidelity=abs2(dot(ref,v))/(sum(prob)*sum(target)),
      tv=sum(abs,prob-target)/2, max_p_error=maximum(abs,prob-target),
      popt=sum(prob[p.optimal]), legal=sum(prob[p.legal]), cost=dot(prob,p.cost),
      popt_ref=sum(target[p.optimal]), legal_ref=sum(target[p.legal]), cost_ref=dot(target,p.cost))
end

function sweep(out)
    BLAS.set_num_threads(1)
    mkpath(out)
    geometry = ((:chain8,8,1),(:ladder8,4,2),(:grid9,3,3))
    rows=NamedTuple[]; mesh=NamedTuple[]; fd=NamedTuple[]
    for (graph,nx,ny) in geometry
        p=problem(nx,ny)
        for variant in (:original,:reverse_stronger)
            fine_model=models(p,0.02,2,1e-6).smooth
            fine_ref=dense_forward(fine_model,pulse(144,variant),p.terms,p.n)
            for steps in (36,72)
                dt=2.88/steps
                control=pulse(steps,variant)
                base=models(p,dt,2,1e-6).smooth
                ref=dense_forward(base,control,p.terms,p.n)
                push!(mesh,(;graph,variant,steps,dt,measure(p,ref,fine_ref)...))
                for chi in (2,4,8)
                    pair=models(p,dt,chi,1e-6)
                    for method in (isodd(steps÷36 + chi÷2) ? (:hard,:smooth) : (:smooth,:hard))
                        model=getproperty(pair,method)
                        trace=NamedTuple[]
                        r=forward(method,model,control;trace)
                        v=statevector(r,pair.smooth.sites)
                        @assert abs(norm(v)-1)<1e-10 && abs(dot(abs2.(v),p.cost)-r.value)<1e-9
                        @assert !isempty(trace) && all(x->x.rank<=chi,trace)
                        push!(rows,(;graph,variant,steps,dt,chi,method,measure(p,v,ref)...,
                            splits=length(trace),cap_over_budget=count(x->x.rank==chi<x.capacity&&x.discarded>1e-6,trace),
                            max_local_error=maximum(x.discarded for x in trace)))
                    end
                    CSV.write(joinpath(out,"forward.csv"),rows)
                end
            end
        end
    end
    CSV.write(joinpath(out,"mesh_reference.csv"),mesh)
    # Measure finite-difference stability of the actual forward implementations.
    # These secants are not comparisons of reverse-mode derivatives.
    for (graph,nx,ny) in geometry[2:end], chi in (2,4,8)
        p=problem(nx,ny)
        pair=models(p,0.08,chi,1e-6)
        control=pulse(36,:original)
        for seed in (117,239,503)
            direction=randn(MersenneTwister(seed),size(control))
            direction[[1,end],:] .= 0
            direction ./= norm(direction)
            for method in (:hard,:smooth)
                model=getproperty(pair,method)
                for epsilon in (1e-2,1e-3,1e-4)
                    a=forward(method,model,control+epsilon*direction).value
                    b=forward(method,model,control-epsilon*direction).value
                    push!(fd,(;graph,chi,seed,method,epsilon,plus=a,minus=b,slope=(a-b)/(2epsilon)))
                end
            end
        end
        CSV.write(joinpath(out,"directional_fd.csv"),fd)
    end
    open(joinpath(out,"provenance.toml"),"w") do f
        TOML.print(f, Dict("julia"=>string(VERSION),"itensors"=>string(pkgversion(ITensors)),
            "cutoff"=>1e-6,"forward_cases"=>length(rows),"directional_slopes"=>length(fd),
            "source_sha"=>Smooth.source_identity().source_sha,
            "helper_sha"=>bytes2hex(sha256(read(helper))),"sweep_sha"=>bytes2hex(sha256(read(@__FILE__)))))
    end
    println("sweep complete: ",length(rows)," forward rows, ",length(fd)," slopes")
end

sweep(only(ARGS))
