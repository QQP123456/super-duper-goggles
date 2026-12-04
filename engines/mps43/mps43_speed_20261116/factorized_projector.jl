"""Exact low-rank action of the Hermitian chart cotangent; no dense m×m projector."""
module FactorizedProjector
using LinearAlgebra
function pullback(A,F,r,dY,pivots,side)
    W=side===:right ? F.V : F.U;K=W[:,1:r];p=length(F.S)
    # Delta=(scatter_columns(dY,pivots)+adjoint)/2, applied only to K.
    DK=dY*K[pivots,:]
    DK[pivots,:].+=dY'*K
    DK./=2
    Z=zeros(ComplexF64,size(K))
    if r<p
        J=W[:,r+1:end];gap=transpose(F.S[1:r].^2).-F.S[r+1:end].^2
        minimum(gap)>64eps(Float64)*maximum(F.S)^2 || error("closed projector spectral gap")
        Z.=J*((J'*DK)./gap)
    end
    if size(W,1)>p
        Z.+=(DK-W*(W'*DK))./transpose(F.S[1:r].^2)
    end
    # G=Z*K'+K*Z'; distribute multiplication by A before materializing G.
    side===:right ? 2*((A*Z)*K'+(A*K)*Z') : 2*(Z*(K'*A)+K*(Z'*A))
end
end
