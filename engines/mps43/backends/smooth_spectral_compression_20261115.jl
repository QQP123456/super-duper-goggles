# Experimental C1 spectral shrinkage, with an implicit Frobenius-error budget.
# This changes the approximate forward. It is NOT the derivative of hard TSVD.
module SmoothSpectral
using LinearAlgebra,ITensors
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
function split_smooth!(t,a,A,F,li,ri,side,cap,cutoff)
    AD=parentmodule(typeof(t));s=F.S;p=length(s)
    g,gs,gt,dt,tau=spectrum(s,cap,cutoff)
    r=max(1,count(x->x>32eps(Float64)*maximum(s),g));r=min(r,cap)
    g[r+1:end].=0.
    error=sum(abs2,s-g)/max(sum(abs2,s),eps(Float64))
    t.svds+=1;t.discarded=max(t.discarded,error);t.discarded_sum+=error
    r<p && (t.min_gap=min(t.min_gap,(s[r]-s[r+1])/max(s[1],eps(Float64))))
    U=F.U[:,1:r];V=F.Vt[1:r,:];G=Diagonal(g[1:r])
    L,R=side===:left ? (U,G*V) : (U*G,V)
    link=Index(r,"Link,smooth_spectral")
    l=AD.leaf!(t,itensor(reshape(L,dim.(li)...,r),li...,link))
    z=AD.leaf!(t,itensor(reshape(R,r,dim.(ri)...),link,ri...))
    if t.recording
        push!(t.backwards,()->begin
            gl=t.bars[l];gr=t.bars[z];gl===nothing && gr===nothing && return
            dL=gl===nothing ? zero(L) : reshape(array(gl,li...,link),size(L))
            dR=gr===nothing ? zero(R) : reshape(array(gr,link,ri...),size(R))
            dU=zeros(ComplexF64,size(F.U));dV=zeros(ComplexF64,size(F.Vt));q=zeros(p)
            if side===:left
                dU[:,1:r].=dL;dV[1:r,:].=G*dR;q[1:r].=real.(diag(dR*V'))
            else
                dU[:,1:r].=dL*G;dV[1:r,:].=dR;q[1:r].=real.(diag(U'*dL))
            end
            ds=q.*gs+dot(q,gt).*dt
            dA=zeros(ComplexF64,size(A))
            AD.SVDPullbacks.svd_pullback!(dA,A,(F.U,Diagonal(s),F.Vt),(dU,Diagonal(ds),dV))
            AD.accumulate!(t,a,itensor(reshape(dA,dim.(li)...,dim.(ri)...),li...,ri...))
        end)
    end
    l,z
end
end
