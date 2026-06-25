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

#--------------%%%%%%%%%%%%%%%%--------------#
#--------------    ARC Code    --------------#
#--------------%%%%%%%%%%%%%%%%--------------#
# (1) Calculating the Lifetimes of atomic levels:
atom = Rubidium();
n=70;
l=0;
j=0.5;
Lifetime=atom.getStateLifetime(n, l, j, temperature=0, includeLevelsUpTo=n+1, s=0.5);
print("========================================");
print("Life time =",round(Lifetime*(10**6),2)," \mu s");
print("Life time =",Lifetime," Seconds");
print("Life time =",Lifetime/3600," hours");
print("========================================");
#--------------%%%%%%%%%%%%%%%%--------------#
#--------------%%%%%%%%%%%%%%%%--------------#
nmin=6;
nmax=70;
nprin1=[];
nprin2=[];
nprin3=[];
nprin4=[];
nprin5=[];
l=0;
j=0.5;
time1=[];
time2=[];
time3=[];
time4=[];
time5=[];

for n1 in range(nmin, nmax):
    Lifetime1=atom.getStateLifetime(n1,l,j,temperature=0, includeLevelsUpTo=0,s=0.5);
    nprin1.append(n1);
    time1.append(Lifetime1*10**6);
# print("n=",n1," ---, life time = ",Lifetime1*10**6," mu s.");

for n2 in range(nmin, nmax):
    Lifetime2=atom.getStateLifetime(n2,l+1,j,temperature=0, includeLevelsUpTo=0, s=0.5);
    nprin2.append(n2);
    time2.append(Lifetime2*10**6);
# print("n=",n2," ---, life time = ",Lifetime2*10**6," mu s.");

for n3 in range(nmin, nmax):
    Lifetime3=atom.getStateLifetime(n3,l+1,j+1,temperature=0, includeLevelsUpTo=0, s=0.5);
    nprin3.append(n3);
    time3.append(Lifetime3*10**6);
# print("n=",n3," ---, life time = ",Lifetime3*10**6," mu s.");

for n4 in range(nmin, nmax):
    Lifetime4=atom.getStateLifetime(n4,l+2,j+1,temperature=0, includeLevelsUpTo=0, s=0.5);
    nprin4.append(n4);
    time4.append(Lifetime4*10**6);
# print("n=",n4," ---, life time = ",Lifetime4*10**6," mu s.");

for n5 in range(nmin, nmax):
    Lifetime5=atom.getStateLifetime(n5,l+2,j+2,temperature=0, includeLevelsUpTo=0, s=0.5);
    nprin5.append(n5);
    time5.append(Lifetime5*10**6);
# print("n=",n5," ---, life time = ",Lifetime5*10**6," mu s.");

ax = plt.subplot(111)
ax.plot(nprin1,time1,color="r", label="$nS_{1/2}$");
#plt.legend("$nS_{1/2}$", fontsize=13);

ax.plot(nprin2,time2,color="k", label="$nP_{1/2}$");
#plt.legend("$nP_{1/2}$", fontsize=13);

ax.plot(nprin3,time3,color="g", label="$nP_{3/2}$");
#plt.legend("$nSP_{3/2}$", fontsize=13);

ax.plot(nprin4,time4,color="b", label="$nD_{3/2}$");
#plt.legend("$nSP_{3/2}$", fontsize=13);

ax.plot(nprin5,time5,color="c", label="$nD_{5/2}$");
plt.legend("$nSP_{3/2}$", fontsize=13);

plt.legend(("$nS_{1/2}$","$nP_{1/2}$","$nP_{3/2}$","$nD_{3/2}$","$nD_{5/2}$"), fontsize=13);
ax.set_xlabel("Principal quantum number $n$", fontsize=13);
ax.set_ylabel("Life time ($\mu$s.)", fontsize=13);
plt.show();