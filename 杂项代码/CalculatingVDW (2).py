#!/usr/bin/env python3
#--------------%%%%%%%%%%%%%%%%--------------#
#--------------Preliminery Part--------------#
#--------------%%%%%%%%%%%%%%%%--------------#
# Configure matplotlib for inline plotting (works in Jupyter or with IPython)
import matplotlib
matplotlib.use('TkAgg');  # Use interactive backend for regular Python scripts
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display, HTML, Markdown  # Now these will work!

from arc import *
import os
#--------------%%%%%%%%%%%%%%%%--------------#
#--------------    ARC Code    --------------#
#--------------%%%%%%%%%%%%%%%%--------------#
Atom1 = Rubidium();
n1=70;  #principal quantum number of the first atom
l1=0; #orbital angular momentum for the first atom
j1=0.5;   #total angular momentum for the first atom
m1=-0.5; #projection of the total angular momentum on z-axis for the first atom

Atom2 = Rubidium();
n2=70;  #principal quantum number of the second atom
l2=0; #orbital angular momentum for the second atom
j2=0.5;   #total angular momentum for the second atom
m2=-0.5; #projection of the total angular momentum on z-axis for the second atom

print("========================================");
print("========================================");
print("Life time of Rybdrg state =",((Atom1.getStateLifetime(n1,l1,j1))*10**6)," mu s." );
print("========================================");
print("========================================");


calc = PairStateInteractions(
    Atom1,
    n1, l1, j1,
    n2, l2, j2,
    m1, m2,
    s=0.5,
    atom2=Atom2,
    s2=0.5
    );

theta=np.pi/2; #Polar Angle [0-pi]
phi=0; #Azimuthal Angle [0-2pi]
dn = 2; #Range of n to consider (n0-dn:n0+dn)
dl = 2; #Range of l values
deltaMax = 25e9 #Max pair-state energy difference [Hz]

RLeRoy = calc.getLeRoyRadius()
print("========================================");
print("LeRoy radius = %.1f mum" % RLeRoy);
print("========================================");

C6 = calc.getC6perturbatively(theta,phi, dn, deltaMax);
print("========================================");
print("C_6 = %.5f GHz (mu m)^6" % (C6));
print("========================================");

#Generate pair-state interaction Hamiltonian
calc.defineBasis(theta,phi, dn,dl, deltaMax,progressOutput=True, debugOutput=False)
#Diagonalise
r=np.linspace(RLeRoy,20,100)
nEig=150 #Number of eigenstates to extract
calc.diagonalise(r,nEig,progressOutput=True)
#Plot
calc.plotLevelDiagram()
#Zoom-on on pair state
calc.ax.set_xlim(RLeRoy,20)
# calc.ax.set_ylim(-0.4,0.4)
calc.showPlot();  # by default program will plot interactive plots
# however plots are interactive only if open oin standard window
# and not in the %inline mode of the notebooks
rvdw = calc.getVdwFromLevelDiagram(RLeRoy,20,minStateContribution=0,showPlot=True)
C3=calc.getC3fromLevelDiagram(RLeRoy, 20,showPlot=True,minStateContribution=0)
C6=calc.getC6fromLevelDiagram(RLeRoy, 20.,showPlot=True,minStateContribution=0)

directory = "/Users/ahmedm.farouk/Downloads/WORK DATA/EIT 2020/Anatoli-2025/Meeting 17.10.2025/PythonFiles"
filename = "fitC6.pdf"
full_path = os.path.join(directory, filename)
calc.savePlot(filename=full_path)