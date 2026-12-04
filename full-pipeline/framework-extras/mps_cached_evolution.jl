# Large-kernel replay: build the long-range MPO once, reuse it for all steps.
# Hamiltonian and pulse convention match build_Ht_opt in the read-only core.
function evolve_cached_mps(l;dt_fine,maxdim,cutoff,t_end,pulse_ω,pulse_ω_im,pulse_δ)
    sites=siteinds("Qubit",l.N)
    os=OpSum()
    for i in 1:l.N-1,j in i+1:l.N
        os += (-1im*c6/norm(l.positions[i]-l.positions[j])^6),"ProjDn",i,"ProjDn",j
    end
    hint=MPO(os,sites)
    controls=MPO[]
    for (name,factor) in (("Sx",-1im),("Sy",1im),("ProjDn",-1im))
        cs=OpSum()
        for i in 1:l.N
            cs += factor,name,i
        end
        push!(controls,MPO(cs,sites))
    end
    psi=MPS(ComplexF64,sites,"0")
    steps=ceil(Int,t_end/dt_fine)
    dt=t_end/steps
    started=time()
    min_retained_norm=1.0
    println("Cached MPO ready: N=$(l.N) interaction_bond=$(maxlinkdim(hint)) bytes=$(Base.summarysize(hint)) steps=$steps")
    flush(stdout)
    for k in 1:steps
        t=(k-.5)*dt
        vals=(pulse_ω(t),pulse_ω_im(t),pulse_δ(t))
        terms=MPO[hint]
        for j in 1:3
            vals[j] != 0 && push!(terms,vals[j]*controls[j])
        end
        psi=tdvp(terms,dt,psi;time_step=dt,maxdim,cutoff,normalize=false,outputlevel=0)
        retained=norm(psi)
        min_retained_norm=min(min_retained_norm,retained)
        normalize!(psi)
        if k==1 || k%10==0 || k==steps
            println("MPS replay $k/$steps elapsed=$(round(time()-started,digits=1))s maxlinkdim=$(maxlinkdim(psi)) retained_norm=$retained")
            flush(stdout)
        end
    end
    return (;ψ=psi,min_retained_norm,interaction_mpo_bond=maxlinkdim(hint))
end
