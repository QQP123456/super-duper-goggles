using CSV
using DataFrames
using Plots

Matrix_1 = abs.(Matrix(CSV.read("H:\\DATA\\Hamiltonian(1)Delta_int.csv", DataFrame)))
Matrix_2 = abs.(parse.(ComplexF64,Matrix(CSV.read("H:\\DATA\\Hamiltonian(1)Bloqade_int.csv", DataFrame))))
com_m = Matrix_1 - Matrix_2
heatmap(com_m)
# Matrix_3 = Matrix_1 - Matrix_2