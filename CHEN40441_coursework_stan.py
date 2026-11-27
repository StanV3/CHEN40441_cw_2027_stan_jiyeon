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

print("---------------------------")
print("model 1 (original) - G = k_1*(S-1)^k_2")
print("k1 = {k1}, k2 = {k2}".format(k1=fitted_params_power[0], k2=fitted_params_power[1]))
      
print("R^2 = {R}".format(R = r_sq(ln_growth_rate,ln_growth_power_law(growth_fit_supersaturation, k1_fitted, k2_fitted))))
print("---------------------------")

# refining the fit, since the R^2 value was 0.844 ->
# creating a different equation entirely with an extra parameter, k3 - if okay - check!!!
# G = k_1*(S-1)^k_2 * exp(-k3/(S-1))
# ln(G) = ln(k_1) + k_2*ln(S-1)-k_3/(S-1)
# original model fit when k_3 = 0

def ln_growth_extended_model(supersaturation_values, k1, k2, k3):
    return (np.log(k1)
            + k2*np.log(supersaturation_values -1)
            - k3/(supersaturation_values-1))

# initial guesses: k1 = 21.7 (original value) k2 = 2.7 (original value), k3 = 0.1 (something other than zero)
fitted_params_extended, covariance_extended = curve_fit(
    ln_growth_extended_model,
    growth_fit_supersaturation,
    ln_growth_rate,
    p0=[21.7, 2.7, 0.1],
    bounds=(0, np.inf)
)

k1_extended, k2_extended, k3_extended = fitted_params_extended

# getting the uncertianty for the model for each parameter using numpy and scipy - getting values from the matrix
uncertainty_of_extended = np.sqrt(np.diag(covariance_extended))

print("model 2 - G = k_1*(S-1)^k_2 * exp(-k3/(S-1))")
print("k1 = {k1}, k2 = {k2}, k3 = {k3}".format(k1=fitted_params_extended[0], k2=fitted_params_extended[1], k3=fitted_params_extended[2]))

print("Uncertianty = {un}".format(un=uncertainty_of_extended))
      
print("R^2 = {R}".format(R = r_sq(ln_growth_rate,ln_growth_extended_model(growth_fit_supersaturation, k1_extended, k2_extended, k3_extended))))
print("---------------------------")

# nucleation rate (2)
# J = A*exp(-B/((lnS)^2))
# model: ln(J) = ln(A) - B*(1/(ln(S)^2))

inverse_lnS_sq = 1/np.log(nucleation_fit_supersaturation) ** 2
ln_nucleation_rate = np.log(nucleation_fit_rate)

def ln_nucleation(supersaturatiion_values, A, B):
    return np.log(A)- B/(np.log(supersaturatiion_values)**2)

# 1 will be the initial 

# values for A and B
nuc_line_slope, nuc_line_intercept = np.polyfit(inverse_lnS_sq, ln_nucleation_rate, 1)

fitted_params_nuc, covariance_nuc = curve_fit(
    ln_nucleation,
    nucleation_fit_supersaturation,
    ln_nucleation_rate,
    p0=[np.exp(nuc_line_intercept), -nuc_line_slope],
    bounds=(0, np.inf)
)

A_fitted, B_fitted = fitted_params_nuc
uncertainty_nuc = np.sqrt(np.diag(covariance_nuc))

print("A = {a}, B = {b}".format(a = fitted_params_nuc[0], b= fitted_params_nuc[1]))
print("Uncertainty = {un}".format(un = uncertainty_nuc))

R_sq_nuc = r_sq(ln_nucleation_rate, ln_nucleation(nucleation_fit_supersaturation, A_fitted, B_fitted))

print("R^2 = {rsqnuc}".format(rsqnuc = R_sq_nuc))
print("---------------------------")

# building these equations:
# G(rowth) = k_1*(S-1)^k_2 * exp(-k3/(S-1))

def growth(supersaturation_value):
    if supersaturation_value <= 1:
        return 0.0
    return (k1_extended*(supersaturation_value-1)**k2_extended * np.exp(-k3_extended/(supersaturation_value-1)))



# J(nucleation) = A*exp(-B/((lnS)^2))
def nucleation(supersaturation_value):
    return 1



# c* (solubility) =  a exp(bT)
a_solubility = 3.37 # g/kg
b_solubility = 0.0359 # degC^-1
def get_solubility(temperature):
    return a_solubility + np.exp(b_solubility *temperature)

# supersaturation equation - concentration/solubility
def get_supersaturation(concentration, temperature):
    return concentration/get_solubility(temperature)




##################################################
# okay phew, now that we have the parameters:
# nucleation:
# A_fitted = 140000012.23960868 (1.4e8)
# B_fitted = 9.999999951117086 (10)
##################################################
# orignal model: R^2 = 0.8445032271662474
# k1_fitted = 21.72857448711995
# k2_fitted = 2.745915759365508
##################################################
# extended model: R^2 = 0.9999992519214921
# k1_extended = 46.73621605326343
# k2_extended = 0.8107186693704015
# k3_extended = 0.5730548616288923
##################################################


##################################################
# now we need to plot this




##################################################

# population balance equation - bin sizes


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


# method of moments - verify the PBE

# plotting the concentration, supersaturation, size distribution over time

# solid phase evolution

# parametric study - concentration, temperature and seeds?
# recoding:
# final mean size
# yield
# batch time
# productivity [crystal mass/unit time] or/and [crystal size/unit volume]
# optimise to reduce nucleation
# finidng the operating window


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


