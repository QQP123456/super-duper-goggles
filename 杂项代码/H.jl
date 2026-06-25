using Plots
using CSV
using DataFrames
using DifferentialEquations

τ = 3;
tf1 = 0.25 * τ ;
tf2 = 0.75 * τ;
tf3 = τ;

Num_atoms =3
c6 = -5517711.009961534
R = 5.74
function Δt(t,n) 
    Δi = 2pi * -6;
    Δf0 = 2pi * 6;
    Δf = zeros(Num_atoms)
    for i=1:Num_atoms
       Δf[i] = i.*Δf0
    end
    a= (Δf[n]+Δi)/(6tf1^3)
    b=(-7Δi-Δf[n])/(6tf1)
    c=Δi
    if t < tf1
        return Δi
    elseif tf1 <= t < tf2
        return a*(t-tf1)^3+b*(t-tf1)+c
    elseif tf2 <= t <= tf3
        return Δf[n]
    else
        return 0
    end
end


function Ωt(t)
    ΩB = 2pi * 60
    ΩR = 2pi * 36
    Δm = 2pi * 560;
    Ω0 = (ΩB * ΩR) / (2 * Δm)

    if 0.1 <= t <= tf2
        return (Ω0)
    else
        return 0
    end
end

function Hamiltonian(t)
    H0 = Vector{Matrix{Float64}}(undef, Num_atoms)
    for i=1:Num_atoms
       H0[i] = [0 0.5Ωt(t); 0.5Ωt(t) Δt(t,i)]
    end
    I = Float64[1 0;0 1]
    n = Float64[0 0;0 1]
    H1 = H_int = zeros(2^Num_atoms,2^Num_atoms)
    for i=1:Num_atoms
        term = fill(I,Num_atoms)
        term[i] = H0[i]
        H1 += reduce(kron,term)
    end
    for i=1:Num_atoms
        term = fill(I,Num_atoms)
        term[i] = n
        for j=i+1:Num_atoms
            term1 = term[:]
            term1[j] = n
            H_int += (c6/(((j-i)*R)^6))*reduce(kron,term1)
        end
    end
    return H1 + H_int
end

display(Hamiltonian(1))
# p=0:0.1:τ
# y = [Ωt.(p) Δt.(p)]
# plot(p,y,label=[Ωt Δt],layout=(2,1),color=[:blue :red])

# function odef1(dpsi,psi, p, t)
#     dpsi .= -im * Hamiltonian(t) * psi
# end

# psi0 = zeros(ComplexF64,2^Num_atoms)
# psi0[1] = 1



# tspan = (0,τ)
# prob = ODEProblem(odef1,psi0,tspan)
# alg = Tsit5()
# TimePoint = 0.1
# sol = solve(prob,saveat=TimePoint,alg,reltol=1e-12, abstol=1e-12)


# x = Iterators.flatten(sol.u)
# B = reshape(collect(x), :, length(sol.u))

# dt = DataFrame(Hamiltonian(1),:auto)
# CSV.write("H:\\DATA\\Hamiltonian(1)Delta_int.csv",dt)

# col1 = B[1,:]
# plot(sol.t,abs.(col1))

# solv = [abs.(sol[1,:]) abs.(sol[2,:])]
# for i=2:Num_atoms
#     hcat(solv,sol[i,:])
# end
# plot(sol.t,solv)



# print(typeof(sol.u))


# # prob_ggg=zeros(Num_time,1+2^Num_atoms);
# time=range(0,τ,Num_time)
# for i=1:Num_time
#     prob_ggg[i,1]=
#     push!(timeggg,time[i]);
#     push!(probggg,abs(solv[iq][1]));
# end
# println(timeggg)
# println(probggg)
# plot(timeggg,probggg)
