using Plots
using CSV
using DataFrames
using DifferentialEquations
using LinearAlgebra
using Base.Threads

τ = 3;
tf1 = 0.25 * τ ;
tf2 = 0.75 * τ;
tf3 = τ;
ΩB = 2pi * 60
ΩR = 2pi * 36
Δm = 2pi * 560;
Ω0 = (ΩB * ΩR) / (2 * Δm)
c6 = 5517711.009961534
data_path = "H:\\DATA\\qaoa"
aux_atoms = []
TimePoint = 0.01

# Num_atoms = 4
# # ======== Define graphics ======== 
# function Create_graph(; Num_atoms, R)
#     g = SimpleGraph(Num_atoms)
#     edge_list = [(1,2),(1,3),(1,4)]
#     for (u, v) in edge_list
#         add_edge!(g, u, v)
#     end
#     layout = Spring(
#         C = R,
#         initialtemp=2.0,
#         pin=Dict(1=>(0.0,0.0)),
#         initialpos=Dict(
#             1=>(0.0,0.0),
#             2=>(0.0,5.0),
#             3=>(5.0,0.0),
#             4=>(-5.0,0.0),
#         ),
#     )
#     layout(g)
#     return layout(g)
# end
# points = Create_graph(; Num_atoms, R = 5.74)

points = [[0.0,0.0]]
w(i, j) = c6 / (4 * (norm(points[i].-points[j]))^6)

Num_atoms = length(points)
# ======== Pre-compute the basis matrix ========
function precompute_single_body_bases(Num_atoms)
    I3 = ComplexF64[1 0 0;0 1 0;0 0 1]
    X_half = ComplexF64[0 0 0.5;0 0 0.5;0.5 0.5 0]
    # Y_half = ComplexF64[0 -0.5im; 0.5im 0]
    # Z_half = ComplexF64[0.5 0; 0 -0.5]
    X_bases = Matrix{ComplexF64}[]
    # Y_bases = Matrix{ComplexF64}[]
    # Z_bases = Matrix{ComplexF64}[]
    for i in 1:Num_atoms
        term_X = fill(I3, Num_atoms)
        term_X[i] = X_half
        push!(X_bases, reduce(kron, term_X))
        # term_Y = fill(I2, Num_atoms)
        # term_Y[i] = Y_half
        # push!(Y_bases, reduce(kron, term_Y))
        # term_n = fill(I2, Num_atoms)
        # term_n[i] = (I2/2)-Z_half
        # push!(Z_bases, reduce(kron, term_n))
    end
    return X_bases
end
X_bases = precompute_single_body_bases(Num_atoms)


# ======== 制备初态 ======== 
function superposition()
    function Ω_pi2(t)
        if t < pi/(2*Ω0)
            return Ω0
        else
            return 0
        end
    end
    function Ω_pi(t)
        if  t < pi/Ω0
            return Ω0
        else
            return 0
        end
    end

    function Hamiltonian_fast(t, H_int, H_buf)
        ω_pi2 = ComplexF64(Ω_pi2(t))
        ω_pi = ComplexF64(Ω_pi(t))
        fill!(H_buf, 0.0)

        H_buf .+= ω_pi.*X_bases[1]

        return H_buf
    end
    # function H_int_st()
    #     I2 = ComplexF64[1 0;0 1]
    #     Z = ComplexF64[1 0;0 -1]
    #     H_int = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
    #     for i=1:Num_atoms
    #         term = fill(I2, Num_atoms)
    #         term[i] = Z - I2
    #         for j=i+1:Num_atoms
    #             term1 = term[:]
    #             term1[j] = Z - I2
    #             H_int += w(i,j)*reduce(kron, term1)
    #         end
    #     end
    #     return H_int
    # end
    H_int = 0
    H_buf = zeros(ComplexF64,3^Num_atoms, 3^Num_atoms)
    function Equation(dpsi, psi, p, t)
        Hamiltonian_fast(t, H_int, H_buf)
        dpsi .= -im .* (H_buf * psi)
    end
    psi0 = zeros(ComplexF64,3^Num_atoms)
    psi0[2] = 1 

    tspan = (0, τ)
    prob = ODEProblem(Equation,psi0,tspan)
    alg = Tsit5()
    sol = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
    return sol.u[end]
end
# function Create_x(n)
#     string1 = String[]
#     for i in 0:2^n-1
#         add = lpad(string(i, base=2), n, '0')
#         string2 = replace(add, '0' => 'g', '1' => 'r')
#         push!(string1, string2)
#     end
#     return string1
# end
state1 = superposition()
bar(abs2.(state1),xrotation=60,xticks=(1:length(state1)))


# # ======== 酉算子 ======== 
# function doHc(psi_0,γ)
#     H_int = precompute_H_int()
#     function Equation(dpsi, psi, p, t)
#         dpsi .= -im .* (H_int * psi)
#     end
#     psi0 = zeros(ComplexF64,2^Num_atoms)
#     tspan = (0,γ)
#     psi0 = psi_0
#     prob = ODEProblem(Equation,psi0,tspan)
#     alg = Tsit5()
#     sol = solve(prob,alg;saveat=TimePoint,reltol=1e-12, abstol=1e-12)
#     return sol.u[end]
# end
# function doHb(psi_0,β)
#     H_int = precompute_H_int()
#     H_buf = zeros(ComplexF64,2^Num_atoms, 2^Num_atoms)
#     function Equation(dpsi, psi, p, t)
#         ω = ComplexF64(3.0 * flattop(t, T = β, t_rise = 0.01β);)
#         fill!(H_buf, 0.0)
#         for i=1:Num_atoms
#             wij =0
#             for j = 1:Num_atoms
#                 if i != j 
#                     wij+=w(i,j)
#                 end
#             end
#             H_buf .+= ω .* X_bases[i]
#         end
#         H_buf .+= H_int
#         dpsi .= -im .* (H_buf * psi)
#     end
#     psi0 = zeros(ComplexF64,2^Num_atoms)
#     psi0 = psi_0
#     tspan = (0,β)
#     prob = ODEProblem(Equation,psi0,tspan)
#     alg = Tsit5()
#     sol = solve(prob,alg;saveat=tlist,reltol=1e-12, abstol=1e-12)
#     return sol.u[end]
# end

# # ======== p层近似 ======== 
# function QAOA(p,γ,β)
#     st_psi = superposition()
#     for i=1:p
#         st_psi = doHc(st_psi,γ)
#         st_psi = doHb(st_psi,β)
#     end
#     bar(abs2.(st_psi))
# end

# R = 5.74
# Δf = 4Ω0
# # Savecsv(R,Δf)
# df = DataFrame(precompute_H_int(R),:auto)
# CSV.write("$data_path\\Hc.csv",df)
# plottime()
