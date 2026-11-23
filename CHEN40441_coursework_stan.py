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
# build an equation for MoM - compare them

import pandas as pd
import numpy as np
import math
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
filename = "SoF-Coursework-26-27-KineticData.csv"
from scipy.optimize import curve_fit 

# getting all the variables in from the files
##################################################
kietic_data = pd.read_csv(filename)
#getting the data from csv - Optimus kinetics
supersaturation = kietic_data['Supersaturation [-]']
growth_rate = kietic_data['Growth rate [μm s^{-1}]']
nucleation_rate = kietic_data['Nucleation rate [s^{-1} kg^{-1}]']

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
##################################################
# solubility eqaution (3)
# c* =  a exp(bT)
# where a:
a_solubility = 3.37 # g/kg
b_solubility = 0.0359 # degC^-1
##################################################

#need a mask to normalise the data so that log fits work
# growth:
growth_fit_supersaturation = []
growth_fit_rate = []
for i in range(len(supersaturation)):
    if supersaturation[i] > 1 and growth_rate[i]>0:
        growth_fit_supersaturation.append(supersaturation[i])
        growth_fit_rate.append(growth_rate[i])

#nucleation
nucleation_fit_supersaturation = []
nucleation_fit_rate = []
for i in range(len(supersaturation)):
    if supersaturation[i] >1 and nucleation_rate[i]>0:
        nucleation_fit_supersaturation.append(supersaturation[i])
        nucleation_fit_rate.append(nucleation_rate[i])

#turn into numpy arrays:
growth_fit_supersaturation = np.array(growth_fit_supersaturation)
growth_fit_rate = np.array(growth_fit_rate)
nucleation_fit_supersaturation = np.array(nucleation_fit_supersaturation)
nucleation_fit_rate = np.array(nucleation_fit_rate)

# logs for fitting the data
ln_S_minus_1 = np.log(growth_fit_supersaturation -1)
ln_growth_rate = np.log(growth_fit_rate)
inverse_lnS_sq = 1/np.log(nucleation_fit_supersaturation) ** 2
ln_nucleation_rate = np.log(nucleation_fit_rate)

#checking that the size of the fitted parameters add up:
#print(len(nucleation_fit_supersaturation), len(nucleation_fit_rate))

##################################################
# function for the growth power
# equations:
# growth rate (1)
# G = k_1(S-1)^k_2
# turns into: ln(G) = ln(k_1) + k_2*ln(S-1)

def ln_growth_power_law(supersaturation_values,k1,k2):
    return np.log(k1)+k2*np.log(supersaturation_values - 1)

# straight line fit starting guess for the fit
line_slope, line_intercept = np.polyfit(ln_S_minus_1, ln_growth_rate, 1)

fitted_params_power, covariance_power = curve_fit(
    ln_growth_power_law,
    growth_fit_supersaturation,
    ln_growth_rate,
    p0=[np.exp(line_intercept), line_slope],
    bounds=(0, np.inf)
)

#R^2

def r_sq(y_data, y_fitted):
    return 1 - np.sum((y_data - y_fitted)**2)/np.sum((y_data - np.mean(y_data))**2)

k1_fitted, k2_fitted = fitted_params_power

print("k1 = {k1}, k2 = {k2}".format(k1=fitted_params_power[0], k2=fitted_params_power[1]))
      
print("R^2 = {R}".format(R = r_sq(ln_growth_rate,ln_growth_power_law(growth_fit_supersaturation, k1_fitted, k2_fitted))))

# nucleation rate (2)
# J = A*exp(-B/((lnS)^2))

##################################################
# SHOWING THIS DATA
# plt.subplot(2,1,1)
# plt.plot(supersaturation, growth_rate, 'b')
# plt.xlabel("supersaturation")
# plt.ylabel("growth rate")
# plt.title("1) supersaturation vs growth rate")

# plt.subplot(2,1,2)
# plt.plot(supersaturation, nucleation_rate, 'r')
# plt.xlabel("supersaturation")
# plt.ylabel("nucleation rate")
# plt.title("2) supersaturation vs nucleation rate")

# plt.tight_layout()
# plt.savefig("testofplt.png")
##################################################


