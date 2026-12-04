# Experimental C1 spectral shrinkage, with an implicit Frobenius-error budget.
# This changes the approximate forward. It is NOT the derivative of hard TSVD.
module SmoothSpectralParts
using LinearAlgebra,ITensors
include(joinpath(@__DIR__,"../projector_chart_compression_20261115.jl"))
function shrink(s,tau)
    g=zeros(length(s));gs=zero(g);gt=zero(g)
    for i in eachindex(s)
        x=s[i]
        if x>tau
            z=((x-tau)*(x+tau))/x^2
            g[i]=x*z^2
            v=tau/x
            gs[i]=1+2v^2-3v^4
            gt[i]=-4v*z
        end
    end
    g,gs,gt
end
function spectrum(s,cap,cutoff)
    total=sum(abs2,s);target=cutoff*total
    # If the cap already exceeds the error budget, max(tau_budget,tau_cap)
    # is provably tau_cap. Keep the SAME shrink/error reduction and derivative
    # branch; avoid55 irrelevant root iterations and their arrays.
    tau_cap=length(s)>cap ? s[cap+1] : 0.
    if tau_cap>0
        cg,cgs,cgt=shrink(s,tau_cap)
        if sum(abs2,s-cg)>target
            cdt=zeros(length(s));cdt[cap+1]=1.
            return cg,cgs,cgt,cdt,tau_cap
        end
    end
    lo=0.;hi=maximum(s)
    if cutoff>0
        for _ in 1:55
            mid=(lo+hi)/2;g,_,_=shrink(s,mid)
            if sum(abs2,s-g)<=target;lo=mid;else;hi=mid;end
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
function masked_spectrum(s,cap,cutoff;floor_rtol=32eps(Float64))
    # tau is determined by the ORIGINAL smooth budget, before numerical clipping.
    # On a fixed mask branch only output g/gs/gt are masked; dt stays unchanged.
    g,gs,gt,dt,tau=spectrum(s,cap,cutoff)
    keep=g .> floor_rtol*maximum(s)
    g[.!keep].=0.;gs[.!keep].=0.;gt[.!keep].=0.
    g,gs,gt,dt,tau
end
function spectral_pullback(F,Z,g,gs,gt,dt,tau)
    U=F.U;V=F.V;Vh=F.Vt;s=F.S;p=length(s)
    C=U'*Z*V;hs=(C+C')/2;ha=(C-C')/2
    plus=zeros(p,p);minus=zeros(p,p)
    for j in 1:p,i in 1:p
        x=s[i];y=s[j]
        if i==j
            plus[i,j]=gs[i]
        elseif g[i]>0 && g[j]>0
            plus[i,j]=1+2tau^2/(x*y)-tau^4*(x^2+x*y+y^2)/(x^3*y^3)
        elseif x!=y
            plus[i,j]=(g[i]-g[j])/(x-y)
        end
        minus[i,j]=x+y>0 ? (g[i]+g[j])/(x+y) : 0.
    end
    G=U*(plus.*hs+minus.*ha)*Vh
    scale=[x>0 ? y/x : 0. for (x,y) in zip(s,g)]
    if size(U,1)>p
        G+=(Z*V-U*C)*Diagonal(scale)*Vh
    end
    if size(V,1)>p
        G+=U*Diagonal(scale)*(U'*Z-C*Vh)
    end
    G+=U*Diagonal(dot(real.(diag(C)),gt).*dt)*Vh
    G
end
function chart_projector_pullback(A,F,r,Delta,side)
    r<length(F.S) && return ProjectorChart.projector_pullback(A,F,r,Delta;side)
    W=side===:right ? F.V : F.U
    Z=Delta*W;Z-=W*(W'*Z);Z./=transpose(F.S.^2)
    G=Z*W';G+=G'
    side===:right ? 2A*G : 2G*A
end
const MatrixC=Matrix{ComplexF64}
const Parts=NamedTuple{(:g,:gs,:gt,:dt,:tau,:r,:error,:filtered,:basis,:pivots,:Q,:Rq,:L,:R),
    Tuple{Vector{Float64},Vector{Float64},Vector{Float64},Vector{Float64},Float64,Int,Float64,MatrixC,MatrixC,Vector{Int},MatrixC,MatrixC,MatrixC,MatrixC}}
function compression_parts(A,F,side,cap,cutoff)
    s=F.S;p=length(s)
    g,gs,gt,dt,tau=masked_spectrum(s,cap,cutoff)
    r=min(max(1,count(>(0),g)),cap)
    error=sum(abs2,s-g)/max(sum(abs2,s),eps(Float64))
    filtered=F.U*Diagonal(g)*F.Vt
    basis=side===:right ? F.V[:,1:r] : F.U[:,1:r]
    pivots=qr(Matrix(basis'),ColumnNorm()).p[1:r]
    Y=basis*basis[pivots,:]';Q,Rq=ProjectorChart.positive_qr(Y)
    L,R=side===:right ? (filtered*Q,Matrix(Q')) : (Q,Q'*filtered)
    (;g,gs,gt,dt,tau,r,error,filtered,basis,pivots,Q,Rq,L,R)
end
function split_smooth!(t,a,A,F,li,ri,side,cap,cutoff)
    t.fixed_ranks===nothing || throw(ArgumentError("SmoothSpectralV4 does not support fixed_ranks; use natural-rank compression_trace"))
    t.split_pullback===nothing || throw(ArgumentError("SmoothSpectralV4 does not support custom split_pullback; use the built-in smooth VJP"))
    AD=parentmodule(typeof(t));s=F.S;p=length(s)
    parts=AD.FactorCache.memo(Parts,(:smooth,side,cap,cutoff),A) do
        compression_parts(A,F,side,cap,cutoff)
    end
    (;g,gs,gt,dt,tau,r,error,filtered,basis,pivots,Q,Rq,L,R)=parts
    Y=basis*basis[pivots,:]' # needed by QR pullback; preserves exact arithmetic
    if t.compression_trace!==nothing
        push!(t.compression_trace,(key=t.context,rank=r,capacity=p,ceiling=cap,
            retained=s[r],next=r<p ? s[r+1] : 0.,scale=maximum(s),discarded=error))
    end
    t.svds+=1;t.discarded=max(t.discarded,error);t.discarded_sum+=error
    r<p && (t.min_gap=min(t.min_gap,(s[r]-s[r+1])/max(s[1],eps(Float64))))
    link=Index(r,"Link,smooth_spectral_v2")
    l=AD.leaf!(t,itensor(reshape(L,dim.(li)...,r),li...,link))
    z=AD.leaf!(t,itensor(reshape(R,r,dim.(ri)...),link,ri...))
    if t.recording
        push!(t.backwards,()->begin
            gl=t.bars[l];gr=t.bars[z];gl===nothing && gr===nothing && return
            dL=gl===nothing ? zero(L) : reshape(array(gl,li...,link),size(L))
            dR=gr===nothing ? zero(R) : reshape(array(gr,link,ri...),size(R))
            if side===:right
                dB=dL*Q';dQ=filtered'*dL+dR'
            else
                dB=Q*dR;dQ=dL+filtered*dR'
            end
            dY=zeros(ComplexF64,size(Y));AD.SVDPullbacks.qr_pullback!(dY,Y,(Q,Rq),(dQ,zero(Rq)))
            dP=zeros(ComplexF64,size(Q,1),size(Q,1));dP[:,pivots].+=dY;dP=(dP+dP')/2
            dA=spectral_pullback(F,dB,g,gs,gt,dt,tau)
            if r<p || size(basis,1)>p
                dA+=chart_projector_pullback(A,F,r,dP,side)
            end
            AD.accumulate!(t,a,itensor(reshape(dA,dim.(li)...,dim.(ri)...),li...,ri...))
        end)
    end
    l,z
end
include("spectrum_workspace.jl")
end
