"""Task-owned, bounded shape cache for the existing smooth spectral VJP.

Only intermediates are reused. The returned gradient always owns fresh storage.
No input, cached SVD or tensor-tape value is overwritten.
"""
module SpectralWorkspace
using LinearAlgebra
const MatrixC=Matrix{ComplexF64}
const KEY=gensym(:spectral_workspace)
const MAX_SHAPES=8
struct Scratch
    projected::MatrixC
    C::MatrixC
    kernel::MatrixC
    left::MatrixC
    left_aux::MatrixC
    right_aux::MatrixC
    scale::Vector{Float64}
    diagonal_real::Vector{Float64}
end
function Scratch(m,n)
    p=min(m,n)
    Scratch(MatrixC(undef,p,n),MatrixC(undef,p,p),MatrixC(undef,p,p),MatrixC(undef,m,p),
            MatrixC(undef,m>p ? m : 0,m>p ? p : 0),
            MatrixC(undef,n>p ? p : 0,n>p ? n : 0),Vector{Float64}(undef,p),Vector{Float64}(undef,p))
end
mutable struct Pool
    owner::Task
    entries::Dict{Tuple{Int,Int},Scratch}
    order::Vector{Tuple{Int,Int}}
    hits::Int
    misses::Int
    evictions::Int
end
function pool()
    storage=task_local_storage()
    value=get(storage,KEY,nothing)
    if value===nothing || value.owner!==current_task()
        value=Pool(current_task(),Dict{Tuple{Int,Int},Scratch}(),Tuple{Int,Int}[],0,0,0)
        storage[KEY]=value
    end
    value::Pool
end
function workspace(m,n)
    cache=pool();key=(m,n)
    if haskey(cache.entries,key)
        cache.hits+=1
        deleteat!(cache.order,findfirst(==(key),cache.order));push!(cache.order,key)
        return cache.entries[key]
    end
    cache.misses+=1
    if length(cache.order)==MAX_SHAPES
        delete!(cache.entries,popfirst!(cache.order));cache.evictions+=1
    end
    value=Scratch(m,n);cache.entries[key]=value;push!(cache.order,key);value
end
function stats()
    cache=pool()
    (;hits=cache.hits,misses=cache.misses,evictions=cache.evictions,
      shapes=length(cache.entries),bytes_proxy=Base.summarysize(cache.entries))
end
function pullback(F,Z,g,gs,gt,dt,tau)
    U=F.U;Vh=F.Vt;V=adjoint(Vh);s=F.S;p=length(s)
    m,n=size(Z);w=workspace(m,n)
    T=w.projected;C=w.C;K=w.kernel;L=w.left
    mul!(T,adjoint(U),Z);mul!(C,T,V)
    @inbounds for j in 1:p,i in 1:p
        x=s[i];y=s[j];plus=0.
        if i==j
            plus=gs[i]
        elseif g[i]>0 && g[j]>0
            plus=1+2tau^2/(x*y)-tau^4*(x^2+x*y+y^2)/(x^3*y^3)
        elseif x!=y
            plus=(g[i]-g[j])/(x-y)
        end
        minus=x+y>0 ? (g[i]+g[j])/(x+y) : 0.
        z=C[i,j];zt=conj(C[j,i])
        K[i,j]=plus*((z+zt)/2)+minus*((z-zt)/2)
    end
    # Output escapes to the caller / ITensor cotangent: never return scratch.
    G=MatrixC(undef,m,n)
    mul!(L,U,K);mul!(G,L,Vh)
    @inbounds for i in 1:p
        w.scale[i]=s[i]>0 ? g[i]/s[i] : 0.
        w.diagonal_real[i]=real(C[i,i])
    end
    if m>p
        mul!(L,Z,V);mul!(w.left_aux,U,C)
        @inbounds for j in 1:p,i in 1:m
            L[i,j]=(L[i,j]-w.left_aux[i,j])*w.scale[j]
        end
        mul!(G,L,Vh,1.,1.)
    end
    if n>p
        mul!(w.right_aux,C,Vh)
        T .-= w.right_aux
        @inbounds for j in 1:p,i in 1:m
            L[i,j]=U[i,j]*w.scale[j]
        end
        mul!(G,L,T,1.,1.)
    end
    coupling=dot(w.diagonal_real,gt)
    @inbounds for j in 1:p,i in 1:m
        L[i,j]=U[i,j]*(coupling*dt[j])
    end
    mul!(G,L,Vh,1.,1.)
    G
end
end
