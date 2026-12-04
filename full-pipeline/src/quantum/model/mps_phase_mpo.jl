# Exact grouping of the commuting all-pair diagonal interaction gates.
# Each controlled star has MPO bond dimension 2; no nonlocal site swaps.
using ITensors,ITensorMPS,LinearAlgebra

struct PhaseStar
    center::Int
    mpo::MPO
end

function phase_star_mpo(positions,sites,center,dt,c6; suffix=false)
    n=length(sites)
    bonds=[Index(k<center ? 1 : 2,"Link,phase=$center,b=$k") for k in 1:n-1]
    tensors=ITensor[]
    for k in (suffix ? center : 1):n
        ident=op("Id",sites[k])
        if k<center
            t=ident
            k>1 && !suffix && (t*=onehot(bonds[k-1]=>1))
            k<n && (t*=onehot(bonds[k]=>1))
        elseif k==center
            excited=op("ProjDn",sites[k])
            t=(ident-excited)*onehot(bonds[k]=>1)+excited*onehot(bonds[k]=>2)
            k>1 && !suffix && (t*=onehot(bonds[k-1]=>1))
        else
            angle=c6/norm(positions[center]-positions[k])^6*dt
            rotation=ident+(cis(-angle)-1)*op("ProjDn",sites[k])
            if k<n
                t=ident*onehot(bonds[k-1]=>1,bonds[k]=>1)+
                  rotation*onehot(bonds[k-1]=>2,bonds[k]=>2)
            else
                t=ident*onehot(bonds[k-1]=>1)+rotation*onehot(bonds[k-1]=>2)
            end
        end
        push!(tensors,t)
    end
    return MPO(tensors)
end

phase_star_mpos(positions,sites,dt,c6) =
    [PhaseStar(i,phase_star_mpo(positions,sites,i,dt,c6;suffix=true)) for i in 1:length(sites)-1]

"""Local discarded-weight control; maxdim is an initial ceiling, cap is absolute.

Each MPO is multiplied without truncation, then compressed with the library's
per-bond discarded-weight callback. Retry compression only when the ceiling
prevents meeting cutoff. Stats are local to a call (safe for parallel candidates).
"""
struct PhaseAccuracy
    cap::Int
end

function apply_phase_stars(stars,psi;maxdim,cutoff,policy=nothing,stats=nothing)
    psi=copy(psi)
    worst=0.; discarded_sum=0.; capped=0; retries=0
    for star in stars
        i=star.center
        orthogonalize!(psi,i)
        # Bond-2 density-matrix contraction avoids a separate QR+SVD sweep.
        suffix=MPS(psi[i:end];ortho_lims=1:1)
        if policy === nothing
            psi[i:end]=apply(star.mpo,suffix;alg="densitymatrix",maxdim,cutoff)
        else
            expanded=apply(star.mpo,suffix;alg="naive",truncate=false)
            ceiling=min(policy.cap,max(maxdim,maxlinkdim(suffix)))
            errors=Float64[]
            compressed=expanded
            while true
                empty!(errors)
                compressed=copy(expanded)
                callback=(;link,truncation_error)->push!(errors,truncation_error)
                truncate!(compressed;maxdim=ceiling,cutoff,callback)
                local_worst=maximum(errors;init=0.)
                if local_worst<=max(cutoff*1.01,1e-14) || ceiling>=policy.cap
                    worst=max(worst,local_worst)
                    discarded_sum+=sum(errors)
                    capped+=local_worst>max(cutoff*1.01,1e-14)
                    break
                end
                ceiling=min(policy.cap,2ceiling)
                retries+=1
            end
            psi[i:end]=compressed
        end
    end
    stats!==nothing && (stats[]=(;max_discarded_weight=policy===nothing ? NaN : worst,
        sum_discarded_weight=policy===nothing ? NaN : discarded_sum,capped_stars=capped,retries,
        measured=policy!==nothing,
        scope=policy===nothing ? "unavailable_densitymatrix" : "per_bond_final_svd"))
    return psi
end

function apply_local_unitary(U,psi,sites)
    tensors=ITensor[]
    for i in eachindex(sites)
        push!(tensors,noprime(ITensor(U,prime(sites[i]),dag(sites[i]))*psi[i]))
    end
    return MPS(tensors;ortho_lims=ITensorMPS.ortho_lims(psi))
end
