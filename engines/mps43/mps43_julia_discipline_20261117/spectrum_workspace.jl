# Included inside SmoothSpectralParts. These buffers never escape to the tape.
const SPECTRUM_KEY=gensym(:spectrum_workspace)
struct SpectrumWorkspace
    values::Vector{Float64}
    residual::Vector{Float64}
end
mutable struct SpectrumPool
    owner::Task
    entries::Dict{Int,SpectrumWorkspace}
    order::Vector{Int}
end
function spectrum_workspace(n)
    storage=task_local_storage();pool=get(storage,SPECTRUM_KEY,nothing)
    if pool===nothing || pool.owner!==current_task()
        pool=SpectrumPool(current_task(),Dict{Int,SpectrumWorkspace}(),Int[])
        storage[SPECTRUM_KEY]=pool
    end
    spectrum_workspace(pool::SpectrumPool,n)
end
function spectrum_workspace(pool::SpectrumPool,n)
    if haskey(pool.entries,n)
        deleteat!(pool.order,findfirst(==(n),pool.order));push!(pool.order,n)
        return pool.entries[n]
    end
    length(pool.order)>=8 && delete!(pool.entries,popfirst!(pool.order))
    value=SpectrumWorkspace(Vector{Float64}(undef,n),Vector{Float64}(undef,n))
    pool.entries[n]=value;push!(pool.order,n);value
end
function shrink_values!(g,s,tau)
    fill!(g,0.)
    for i in eachindex(s)
        x=s[i]
        if x>tau
            z=((x-tau)*(x+tau))/x^2
            g[i]=x*z^2
        end
    end
    g
end
function residual_error!(w,s,g)
    w.residual .= s .- g
    sum(abs2,w.residual)
end
# Float64 is the active solver contract. Other element types retain the original method.
function spectrum(s::AbstractVector{Float64},cap,cutoff)
    spectrum(s,cap,cutoff,spectrum_workspace(length(s)))
end
function spectrum(s,cap,cutoff,w::SpectrumWorkspace)
    total=sum(abs2,s);target=cutoff*total
    tau_cap=length(s)>cap ? s[cap+1] : 0.
    if tau_cap>0
        cg,cgs,cgt=shrink(s,tau_cap)
        if residual_error!(w,s,cg)>target
            cdt=zeros(length(s));cdt[cap+1]=1.
            return cg,cgs,cgt,cdt,tau_cap
        end
    end
    lo=0.;hi=maximum(s)
    if cutoff>0
        for _ in 1:55
            mid=(lo+hi)/2;shrink_values!(w.values,s,mid)
            if residual_error!(w,s,w.values)<=target;lo=mid;else;hi=mid;end
        end
    end
    tau_budget=lo;tau_cap=length(s)>cap ? s[cap+1] : 0.
    tau=max(tau_budget,tau_cap);g,gs,gt=shrink(s,tau)
    dt=zeros(length(s))
    if tau_cap>tau_budget
        dt[cap+1]=1.
    elseif tau_budget>0
        residual=s-g
        et=-2dot(residual,gt)
        et>0 || error("degenerate implicit shrink threshold")
        dt.=-(2residual.*(1 .- gs).-2cutoff.*s)./et
    end
    g,gs,gt,dt,tau
end
