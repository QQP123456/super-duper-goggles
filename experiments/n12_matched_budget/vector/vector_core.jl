# Isolated copies of the frozen local unitary, vector adjoint and interpolation.
const MPS_GRAPE_CONTROLS = (ComplexF64[0 .5; .5 0],
                            ComplexF64[0 .5im; -.5im 0],
                            ComplexF64[0 0; 0 1])

# Frechet derivative of the 2x2 exponential, via a 4x4 block exponential.
# This is analytic differentiation of each gate, not finite-difference GRAPE.
function local_unitary(control, dt; derivatives=false)
    A = -1im*dt*sum(control[k]*MPS_GRAPE_CONTROLS[k] for k in 1:3)
    U = exp(A)
    derivatives || return U
    derivs = Matrix{ComplexF64}[]
    for B in MPS_GRAPE_CONTROLS
        block = zeros(ComplexF64,4,4)
        block[1:2,1:2] = A
        block[3:4,3:4] = A
        block[1:2,3:4] = -1im*dt*B
        push!(derivs, exp(block)[1:2,3:4])
    end
    return U, derivs
end

function local_vector!(psi,U)
    @inbounds for site in 1:12
        span=1<<(12-site)
        for base in 0:2span:4095,offset in 0:span-1
            a=base+offset+1;b=a+span;x=psi[a];y=psi[b]
            psi[a]=U[1,1]*x+U[1,2]*y;psi[b]=U[2,1]*x+U[2,2]*y
        end
    end
    psi
end

function vector_fg(interaction,cost,controls;gradient=true, check=()->nothing)
    steps=size(controls,1)-1;dt=3/steps
    phase=cis.(-dt/2 .* interaction);backphase=conj.(phase)
    psi=zeros(ComplexF64,4096);psi[1]=1
    states=Vector{Vector{ComplexF64}}(undef,gradient ? steps : 0)
    us=Vector{Matrix{ComplexF64}}(undef,gradient ? steps : 0)
    ds=Vector{Vector{Matrix{ComplexF64}}}(undef,gradient ? steps : 0)
    norms=zeros(steps)
    for k in 1:steps
        check()
        psi .*= phase
        control=(controls[k,:]+controls[k+1,:])/2
        if gradient
            U,dU=local_unitary(control,dt;derivatives=true)
            us[k]=U;ds[k]=dU
        else
            U=local_unitary(control,dt)
        end
        local_vector!(psi,U)
        gradient && (states[k]=copy(psi))
        psi .*= phase;norms[k]=norm(psi);psi ./= norms[k]
    end
    value=real(dot(psi,cost.*psi))/real(dot(psi,psi))
    gradient || return value,psi
    chi=(cost.-value).*psi
    grad=zeros(size(controls))
    for k in steps:-1:1
        check()
        chi ./= norms[k];chi .*= backphase
        localstate=states[k]
        # Sum local transition matrix elements, without 4096-square operators.
        k11=0.0im;k12=0.0im;k21=0.0im;k22=0.0im
        @inbounds for site in 1:12
            span=1<<(12-site)
            for base in 0:2span:4095,offset in 0:span-1
                a=base+offset+1;b=a+span
                ca=conj(chi[a]);cb=conj(chi[b])
                k11+=ca*localstate[a];k12+=ca*localstate[b]
                k21+=cb*localstate[a];k22+=cb*localstate[b]
            end
        end
        U=us[k]
        for channel in 1:3
            D=ds[k][channel]*U'
            response=2real(D[1,1]*k11+D[1,2]*k12+D[2,1]*k21+D[2,2]*k22)
            grad[k,channel]+=response/2;grad[k+1,channel]+=response/2
        end
        local_vector!(chi,U');chi .*= backphase
    end
    value,grad,psi
end

function control_interpolation(count::Int,q::Int)
    count>=2 && q>=1 || throw(ArgumentError("at least two control nodes and integer q>=1 required"))
    fine=q*(count-1)+1;rows=Int[];cols=Int[];values=Float64[]
    for m in 0:fine-1
        k,r=divrem(m,q)
        push!(rows,m+1);push!(cols,k+1);push!(values,1-r/q)
        if r!=0
            push!(rows,m+1);push!(cols,k+2);push!(values,r/q)
        end
    end
    sparse(rows,cols,values,fine,count)
end
