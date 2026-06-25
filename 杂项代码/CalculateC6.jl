using PyCall
arc = pyimport("arc")
using CSV
using DataFrames

data_path = "H:\\DATA\\CalculateC6"
if !isdir(data_path) mkpath(data_path) end

Atom1 = arc.Rubidium87();
n1=70;  #principal quantum number of the first atom
l1=0; #orbital angular momentum for the first atom
j1=0.5;   #total angular momentum for the first atom
m1=-0.5; #projection of the total angular momentum on z-axis for the first atom

Atom2 = arc.Rubidium87();
n2=70;  #principal quantum number of the second atom
l2=0; #orbital angular momentum for the second atom
j2=0.5;   #total angular momentum for the second atom
m2=-0.5; #projection of the total angular momentum on z-axis for the second atom

calc = arc.PairStateInteractions(
    Atom1,
    n1, l1, j1,
    n2, l2, j2,
    m1, m2,
    s=0.5,
    atom2=Atom2,
    s2=0.5
);

theta=pi/2;
phi=0;
dn = 2; 
dl = 2;
deltaMax = 25e9 
RLeRoy = calc.getLeRoyRadius()
calc.defineBasis(theta,phi, dn,dl, deltaMax,progressOutput=1)
r=collect(RLeRoy:0.1:20)
nEig=5 #Number of eigenstates to extract
calc.diagonalise(r,nEig,progressOutput=1)
println("")
n_basis = length(basis_states)

basis_df = DataFrame(calc[:basisStates], :auto)
CSV.write(joinpath(data_path, "Basis.csv"), basis_df)
matE_df = DataFrame(calc[:y], :auto)
CSV.write(joinpath(data_path, "matE.csv"), matE_df)
Highlight_df = DataFrame(calc[:highlight], :auto)
CSV.write(joinpath(data_path, "highlight.csv"), Highlight_df)

println("saved")