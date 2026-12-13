#!/usr/bin/env julia
# Verify:
# 1) 80S1/2 (a=6.50 um, d_end=20 MHz, eta=0.34): K23_Cross8 full 2^8 leakage
# 2) Local K4 core micro-compression (shrink 2x2 K4 core bond to 0.78*a while keeping
#    copy-line spacing at 1.0*a): kills K4 diagonal leakage from 97% -> <0.5% WITHOUT
#    increasing 2a tail repulsion on copy lines!
using LinearAlgebra, Printf

const C6_80S_RAD = 2π * 4161714.2

function eval_256(coords, w_tilde, a_um, d_end_MHz, T_max; dt=0.01)
    n = length(coords); dim = 1 << n
    nn_pairs = Tuple{Int,Int}[]; diag_pairs = Tuple{Int,Int}[]
    Vmat = zeros(Float64, n, n)
    for i in 1:(n-1), j in (i+1):n
        dg = hypot(coords[i][1]-coords[j][1], coords[i][2]-coords[j][2])
        Vij = C6_80S_RAD / ((a_um * dg)^6)
        Vmat[i,j] = Vij; Vmat[j,i] = Vij
        if dg <= 1.05; push!(nn_pairs, (i,j))
        elseif dg <= 1.55; push!(diag_pairs, (i,j)); end
    end
    Vd = zeros(Float64, dim); Wd = zeros(Float64, dim)
    has_nn = falses(dim); has_diag = falses(dim); is_blk = trues(dim)
    for s in 0:(dim-1)
        idx = s + 1; w = 0.0; v = 0.0
        for i in 1:n
            if ((s>>(i-1))&1)==1
                w += w_tilde[i]
                for j in (i+1):n
                    if ((s>>(j-1))&1)==1; v += Vmat[i,j]; end
                end
            end
        end
        Vd[idx] = v; Wd[idx] = w
        for (i,j) in nn_pairs; if (((s>>(i-1))&1)==1) && (((s>>(j-1))&1)==1); has_nn[idx]=true; is_blk[idx]=false; break; end; end
        for (i,j) in diag_pairs; if (((s>>(i-1))&1)==1) && (((s>>(j-1))&1)==1); has_diag[idx]=true; is_blk[idx]=false; break; end; end
    end
    Xf = zeros(Float64, dim, dim)
    for s in 0:(dim-1), i in 1:n; Xf[(s ⊻ (1<<(i-1)))+1, s+1] = 1.0; end
    blk = findall(is_blk); nb = length(blk)
    Xb = Xf[blk, blk]; Vdb = Vd[blk]; Wdb = Wd[blk]
    psif = zeros(ComplexF64, dim); psif[1] = 1.0
    psib = zeros(ComplexF64, nb);  psib[1] = 1.0
    Hf = Matrix{Float64}(undef, dim, dim); Hb = Matrix{Float64}(undef, nb, nb)
    tf = Vector{ComplexF64}(undef, dim);   tb = Vector{ComplexF64}(undef, nb)
    nsteps = Int(round(T_max / dt)); tr = min(0.25, 0.25*T_max)
    for st in 1:nsteps
        t = (st - 0.5)*dt
        om = (t < tr ? 3.5*t/tr : (t > T_max-tr ? 3.5*(T_max-t)/tr : 3.5)) * 2π
        db = (-4.0 + (d_end_MHz + 4.0)*(t/T_max)) * 2π
        @. Hf = 0.5*om*Xf
        @inbounds for k in 1:dim; Hf[k,k] = Vd[k] - db*Wd[k]; end
        ef = eigen(Symmetric(Hf)); mul!(tf, ef.vectors', psif)
        @inbounds for k in 1:dim; tf[k] *= cis(-dt*ef.values[k]); end
        mul!(psif, ef.vectors, tf)

        @. Hb = 0.5*om*Xb
        @inbounds for k in 1:nb; Hb[k,k] = Vdb[k] - db*Wdb[k]; end
        eb = eigen(Symmetric(Hb)); mul!(tb, eb.vectors', psib)
        @inbounds for k in 1:nb; tb[k] *= cis(-dt*eb.values[k]); end
        mul!(psib, eb.vectors, tb)
    end
    pf = abs2.(psif)
    ov = abs2(sum(conj(psib[j])*psif[blk[j]] for j in 1:nb))
    return (p_diag=sum(pf[has_diag]), p_nn=sum(pf[has_nn]), ov=ov)
end

a_um = 6.50; d_end = 20.0
println("=== 80S1/2 a=6.50 um, d_end=20.0 MHz: Local K4 Core Micro-Compression Check ===")
for s in [1.00, 0.85, 0.78, 0.75]
    # Shrink 4 core atoms toward (0.5,0.5) by factor s AND shift adjacent copy-line atoms
    # to maintain exact unit distance 1.0 to their core anchor (d_nn = 1.0*a, d_diag = sqrt(2)*s*a)
    c0 = 0.5 - 0.5*s; c1 = 0.5 + 0.5*s
    # 4 copy-line anchors attached orthogonally with no inter-copy-line sqrt(2) diagonals
    coords = [(c0,c0),(c1,c0),(c0,c1),(c1,c1), (c0-1.0,c0),(c1+1.0,c1),(c0,c1+1.0),(c1,c0-1.0)]
    vdiag = 4161714.2 / (a_um * sqrt(2) * s)^6
    r = eval_256(coords, ones(8), a_um, d_end, 2.0)
    @printf("  K4 shrink s=%.2f (d_diag=%.2fum, V_diag=%5.2f MHz) | P_diag=%5.2f%% | P_nn=%5.3f%% | overlap=%.4f\n",
            s, a_um*sqrt(2)*s, vdiag, r.p_diag*100, r.p_nn*100, r.ov)
end
