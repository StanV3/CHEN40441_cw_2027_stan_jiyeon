# this is the file for CHEN40441 - coursework 26-26
# title: Blueprint for Survival
# authors: Stan Valev, Jiyeon Chang
# start date: 27/10/2026
#               _   _                     
#    ___  _ __ | |_(_)_ __ ___  _   _ ___ 
#   / _ \| '_ \| __| | '_ ` _ \| | | / __|
#  | (_) | |_) | |_| | | | | | | |_| \__ \
#   \___/| .__/ \__|_|_| |_| |_|\__,_|___/
#        |_|             
# gihub: https://github.com/StanV3/CHEN40441_cw_2027_stan_jiyeon       
# develop a mathematical model to simulate the time-dependent evolution of the solid and liquid pahses in a seeded batch crys porcess for Optimus

# growth rate is independant of the size

# how to solve the population balance - differential equations - taking the initial variables
# partial - ordinary
# solving for the system
# method of moments - yes - because in the marking scheme (4th points) - compare it with the method of moments - the only way we know if that is correct
# 
# nucleation and groth rate - useful to the model
# 
# snesitivity analysis? optimisation? - keep in mind that there are only 2 pages and 1 Figure allowed (7 in and 4 in)- judged in what way we show the document - how that fits into the sorty
# more marks for understanding that what we have done - nice and insightfull discussion
# when reading the papers - see what people do with the figures
    # comparison of different temperatures and gorths etc


import pandas as pd # this was from the 'working with csv files in python' page
import numpy as np
import math # for pi
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
filename = "SoF-Coursework-26-27-KineticData.csv" 

kietic_data = pd.read_csv(filename)

#getting the data from csv - Optimus kinetics
supersaturation = kietic_data['Supersaturation [-]']
growth_rate = kietic_data['Growth rate [μm s^{-1}]']
nucleation_rate = kietic_data['Nucleation rate [s^{-1} kg^{-1}]']

# SHOWING THIS DATA
plt.subplot(2,1,1)
plt.plot(supersaturation, growth_rate, 'b')
plt.xlabel("supersaturation")
plt.ylabel("growth rate")
plt.title("1) supersaturation vs growth rate")

plt.subplot(2,1,2)
plt.plot(supersaturation, nucleation_rate, 'r')
plt.xlabel("supersaturation")
plt.ylabel("nucleation rate")
plt.title("2) supersaturation vs nucleation rate")

plt.tight_layout()
plt.savefig("testofplt.png")

# initial conditions for simulation
initial_conc = 8 # g kg-1
initial_temp = 15 # deg c

# seed parameters (normal dist)
average_length = 100 # micro meters
standard_devation_of_length = 10 # micro meters
seed_mass = 1 #g

#particle params
crystal_density = 1.11e-12 #g micrometers -3
shape_factor = math.pi/4 # - for cylinder

# num parameters (spatial discretization)
max_length = 500 # micro meters
bin_length = 1 # micro meters
simulation_time = 86400 # s

# equations:
# growth rate (1)
# G = k_1(S-1)^k_2

# nucleation rate (2)
# J = A*exp(-B/((lnS)^2))

# solubility eqaution (3)
# c* =  a exp(bT)
# where a:
a_solubility = 3.37 # g/kg
b_solubility = 0.0359 # degC^-1


