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
import os
import math
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
# folder of this .py file, so the csv is found and the figure is saved here
folder = os.path.dirname(os.path.abspath(__file__))
filename = "SoF-Coursework-26-27-KineticData.csv"
##################################################
# Table 1 - reference conditions
initial_conc = 8            # g/kg solvent
initial_temp = 15           # deg C

# seed parameters (normal distribution)
average_length = 100                # micro m
standard_deviation_of_length = 10   # micro m
seed_mass = 1                       # g

# particle properties
crystal_density = 1.11e-12  # g/micro m^3
shape_factor = math.pi / 4  # cylinder

# numerical parameters
max_length = 500            # micro m
bin_length = 1              # micro m
simulation_time = 86400     # s

# solubility c* = a exp(bT)
a_solubility = 3.37         # g/kg
b_solubility = 0.0359       # 1/deg C

batch_time = 3600           # s, time used for productivity (crystal mass gained per hour)

##################################################
# kinetic data and fitted parameters
kinetic_data = pd.read_csv(os.path.join(folder, filename), encoding="utf-8-sig")
supersaturation = kinetic_data['Supersaturation [-]'].values
growth_rate = kinetic_data['Growth rate [μm s^{-1}]'].values
nucleation_rate = kinetic_data['Nucleation rate [s^{-1} kg^{-1}]'].values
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

##################################################
# kinetic equations

# growth rate, two equations:
# "power_law" (1):  G = k1 (S-1)^k2
# "extended":       G = k1 (S-1)^k2 exp(-k3/(S-1))     (3 k model, used for the PBE, MoM and parametric study)
def growth(supersaturation_value, model="extended"):
    if supersaturation_value <= 1:
        return 0.0
    if model == "power_law":
        return k1_fitted * (supersaturation_value - 1) ** k2_fitted
    return k1_extended * (supersaturation_value - 1) ** k2_extended * np.exp(-k3_extended / (supersaturation_value - 1))

# nucleation rate (2): J = A exp(-B/(ln S)^2)
def nucleation(supersaturation_value):
    if supersaturation_value <= 1:
        return 0.0
    return A_fitted * np.exp(-B_fitted / np.log(supersaturation_value) ** 2)

# solubility (3): c* = a exp(bT)
def get_solubility(temperature):
    return a_solubility * np.exp(b_solubility * temperature)

def get_supersaturation(concentration, temperature):
    return concentration / get_solubility(temperature)

# S at which nucleation becomes significant (J = 1 per kg per s) -> upper limit of the operating window
S_onset = math.exp(math.sqrt(B_fitted / math.log(A_fitted / 1)))

##################################################
# size grid and seed distribution
number_of_bins = int(max_length / bin_length)
bin_edges = np.linspace(0, max_length, number_of_bins + 1)
L = (bin_edges[:-1] + bin_edges[1:]) / 2    # crystal size at the centre of each bin

# normal distribution, scaled so that the seed mass is 1 g
seed_shape = np.exp(-(L - average_length) ** 2 / (2 * standard_deviation_of_length ** 2))
seed_shape_mass = crystal_density * shape_factor * np.sum(L ** 3 * seed_shape * bin_length)
seed_distribution = seed_shape * seed_mass / seed_shape_mass   # n(L, t=0) in #/(micro m kg)

# times where the solution is saved: log spaced (fast start), plus t = 0 and the batch time
output_times = np.logspace(-2, np.log10(simulation_time), 499)
output_times[-1] = simulation_time
output_times = np.union1d(np.append(0, output_times), batch_time)

##################################################
# PBE solver - semi-discrete finite volume method
# dn/dt + d(G n)/dL = 0, nuclei enter at L = 0 with rate J
# the L direction is split into bins -> one ODE per bin, solved in time with solve_ivp

def get_fluxes(n, G, J):
    # flux[i] = crystals per second crossing the left edge of bin i
    flux = np.zeros(number_of_bins + 1)
    flux[0] = J                     # nucleation at L = 0
    flux[1] = G * n[0]              # first order upwind next to the boundary
    # van Leer limiter: edge value = n of the bin on the left + 0.5 * limited slope
    slope_left = n[1:-1] - n[:-2]
    slope_right = n[2:] - n[1:-1]
    limited_slope = ((slope_left * np.abs(slope_right) + np.abs(slope_left) * slope_right)
                     / (np.abs(slope_left) + np.abs(slope_right) + 1e-30))
    flux[2:-1] = G * (n[1:-1] + 0.5 * limited_slope)
    flux[-1] = 0                    # crystals do not leave at L_max (checked below)
    return flux

def pbe_equations(time, y, temperature, model):
    n = y[:number_of_bins]
    concentration = y[number_of_bins]
    S = get_supersaturation(concentration, temperature)
    flux = get_fluxes(n, growth(S, model), nucleation(S))
    dn_dt = (flux[:-1] - flux[1:]) / bin_length
    # mass balance: solute lost from the liquid = crystal mass gained (rho kv d(mu3)/dt)
    dc_dt = -crystal_density * shape_factor * np.sum(L ** 3 * dn_dt * bin_length)
    return np.append(dn_dt, dc_dt)

def run_pbe(concentration_0, temperature, model="extended"):
    y0 = np.append(seed_distribution, concentration_0)
    tolerance = np.append(np.full(number_of_bins, 1e-8 * seed_distribution.max()), 1e-10)
    solution = solve_ivp(pbe_equations, (0, simulation_time), y0, method="LSODA", t_eval=output_times,
                         rtol=1e-6, atol=tolerance, args=(temperature, model))
    n = solution.y[:number_of_bins].T       # row = time, column = size bin
    concentration = solution.y[number_of_bins]
    return n, concentration

def get_moments(n):
    # mu_j = sum of n L^j dL for j = 0...4, at every saved time
    moments = []
    for j in range(5):
        moments.append(np.sum(n * L ** j * bin_length, axis=1))
    return np.array(moments)

##################################################
# method of moments (MoM) - valid because G does not depend on L and nuclei are born at L = 0
# dmu0/dt = J,  dmuj/dt = j G mu(j-1),  dc/dt = -rho kv dmu3/dt

def mom_equations(time, y, temperature, model):
    mu = y[:5]
    concentration = y[5]
    S = get_supersaturation(concentration, temperature)
    G = growth(S, model)
    dmu_dt = [nucleation(S), 1 * G * mu[0], 2 * G * mu[1], 3 * G * mu[2], 4 * G * mu[3]]
    dc_dt = -crystal_density * shape_factor * dmu_dt[3]
    return dmu_dt + [dc_dt]

def run_mom(concentration_0, temperature, model="extended"):
    # moments of one normal distribution (mean m, standard deviation s)
    m = average_length
    s = standard_deviation_of_length
    moments_of_normal = [1, m, m**2 + s**2, m**3 + 3*m*s**2, m**4 + 6*m**2*s**2 + 3*s**4]
    number_of_seeds = seed_mass / (crystal_density * shape_factor * moments_of_normal[3])
    y0 = [number_of_seeds * x for x in moments_of_normal] + [concentration_0]
    solution = solve_ivp(mom_equations, (0, simulation_time), y0, method="LSODA", t_eval=output_times,
                         rtol=1e-10, atol=1e-12, args=(temperature, model))
    return solution.y[:5], solution.y[5]

# mean sizes from the moments: L10 = mu1/mu0, L43 = mu4/mu3, std from mu2
def get_mean_sizes(moments):
    L10 = moments[1] / moments[0]
    L43 = moments[4] / moments[3]
    std = np.sqrt(moments[2] / moments[0] - L10 ** 2)
    return L10, L43, std

# time when the yield first reaches the target (linear interpolation between saved times)
def time_to_yield(yield_values, target):
    if yield_values[-1] < target:
        return "not reached"
    return "{t:.3g} s".format(t=np.interp(target, yield_values, output_times))

def compare_pbe_mom(concentration_0, temperature, model="extended"):
    n, conc = run_pbe(concentration_0, temperature, model)
    mu_mom, conc_mom = run_mom(concentration_0, temperature, model)
    mu_pbe = get_moments(n)
    pbe = [conc, mu_pbe[0], mu_pbe[3]] + list(get_mean_sizes(mu_pbe))
    mom = [conc_mom, mu_mom[0], mu_mom[3]] + list(get_mean_sizes(mu_mom))
    names = ["c", "mu0", "mu3", "L10", "L43", "std"]
    print("PBE vs MoM ({m} model), c0 = {c0} g/kg (max relative difference):".format(m=model, c0=concentration_0))
    for i in range(len(names)):
        print("   {name} = {err:.2e}".format(name=names[i], err=np.max(np.abs(pbe[i] - mom[i]) / np.abs(mom[i]))))
    print("   nuclei born = {nb:.3g} per kg".format(nb=mu_pbe[0][-1] - mu_pbe[0][0]))

##################################################
# reference simulation (Table 1)
n_ref, conc_ref = run_pbe(initial_conc, initial_temp)
mu_ref = get_moments(n_ref)
L10_ref, L43_ref, std_ref = get_mean_sizes(mu_ref)
mu_mom_ref, conc_mom_ref = run_mom(initial_conc, initial_temp)
L10_mom_ref = get_mean_sizes(mu_mom_ref)[0]

solubility_ref = get_solubility(initial_temp)
S_ref = conc_ref / solubility_ref
crystal_mass = crystal_density * shape_factor * mu_ref[3]                 # g per kg solvent
yield_ref = (initial_conc - conc_ref) / (initial_conc - solubility_ref)
mass_gain_batch = np.interp(batch_time, output_times, crystal_mass) - crystal_mass[0]
mass_balance_error = np.max(np.abs((initial_conc - conc_ref) - (crystal_mass - crystal_mass[0])))
largest_crystal = L[n_ref[-1] > 1e-6 * n_ref.max()].max()

print("---------------------------")
print("reference: c0 = {c0} g/kg, T = {T} C, c* = {cs:.4f} g/kg".format(c0=initial_conc, T=initial_temp, cs=solubility_ref))
print("G(S0) = {G:.4g} um/s (3 k) vs {G2:.4g} um/s (2 k), J(S0) = {J:.3e} #/(kg s)".format(G=growth(S_ref[0]), G2=growth(S_ref[0], "power_law"), J=nucleation(S_ref[0])))
print("nucleation becomes significant (J = 1) at S = {S:.3f}".format(S=S_onset))
print("-- liquid phase --")
print("S: {a:.4f} -> {b:.4f}".format(a=S_ref[0], b=S_ref[-1]))
print("c: {a:.4f} -> {b:.4f} g/kg".format(a=conc_ref[0], b=conc_ref[-1]))
print("yield at 24 h: {y:.4f}".format(y=yield_ref[-1]))
for target in [0.5, 0.8, 0.9, 0.95]:
    print("time to {p:.0%} yield: {t}".format(p=target, t=time_to_yield(yield_ref, target)))
print("-- solid phase --")
print("L10: {a:.2f} -> {b:.2f} um".format(a=L10_ref[0], b=L10_ref[-1]))
print("L43: {a:.2f} -> {b:.2f} um".format(a=L43_ref[0], b=L43_ref[-1]))
print("CSD std: {a:.2f} -> {b:.2f} um".format(a=std_ref[0], b=std_ref[-1]))
print("crystal mass: {a:.4f} -> {b:.4f} g".format(a=crystal_mass[0], b=crystal_mass[-1]))
print("productivity: {p:.4g} g/h (mass gained in the first {h:g} h)".format(p=mass_gain_batch / (batch_time / 3600), h=batch_time / 3600))
print("-- checks --")
print("mass balance error: {e:.2e} g".format(e=mass_balance_error))
print("largest crystal: {Lc:.0f} um (must stay below L_max = {Lm} um)".format(Lc=largest_crystal, Lm=max_length))
print("---------------------------")
compare_pbe_mom(initial_conc, initial_temp)
compare_pbe_mom(16, initial_temp)      # high c0 -> nucleation happens -> checks the J term
print("---------------------------")

# comparison: same conditions, original 2 k power law instead of the 3 k model
n_2k, conc_2k = run_pbe(initial_conc, initial_temp, "power_law")
L10_2k = get_mean_sizes(get_moments(n_2k))[0]
crystal_mass_2k = crystal_density * shape_factor * get_moments(n_2k)[3]
yield_2k = (initial_conc - conc_2k) / (initial_conc - solubility_ref)
mass_gain_batch_2k = np.interp(batch_time, output_times, crystal_mass_2k) - crystal_mass_2k[0]
print("comparison: 3 k model (used for the PBE and MoM) vs 2 k power law")
print("G(S0): {a:.4g} vs {b:.4g} um/s".format(a=growth(S_ref[0]), b=growth(S_ref[0], "power_law")))
for target in [0.5, 0.8, 0.9]:
    print("time to {p:.0%} yield: {a} vs {b}".format(p=target, a=time_to_yield(yield_ref, target), b=time_to_yield(yield_2k, target)))
print("yield at 24 h: {a:.4f} vs {b:.4f}".format(a=yield_ref[-1], b=yield_2k[-1]))
print("L10 at 24 h: {a:.2f} vs {b:.2f} um".format(a=L10_ref[-1], b=L10_2k[-1]))
print("productivity: {a:.4g} vs {b:.4g} g/h".format(a=mass_gain_batch / (batch_time / 3600), b=mass_gain_batch_2k / (batch_time / 3600)))
print("---------------------------")

##################################################
# parametric study: which cooling temperature and initial concentration give the highest productivity?
# productivity = crystal mass gained in the first hour (batch_time), per hour
# constraint for easy downstream processing: almost no new nuclei (fines)
temperatures = np.arange(0, 31, 1)          # deg C, cooling temperature
concentrations = np.arange(6, 21, 1)        # g/kg, up to 20 g/kg = solubility at about 50 C (assumed dissolution temperature)
max_nuclei_fraction = 0.001                 # nuclei born must be < 0.1 % of the number of seeds
study_model = "extended"                    # 3 k model; change to "power_law" to repeat the study with the 2 k equation
number_of_seeds = mu_ref[0][0]

productivity_map = np.full((len(concentrations), len(temperatures)), np.nan)
nuclei_map = np.full((len(concentrations), len(temperatures)), np.nan)
for i in range(len(concentrations)):
    for j in range(len(temperatures)):
        if concentrations[i] <= get_solubility(temperatures[j]):
            continue                        # not supersaturated -> nothing crystallises
        n, conc = run_pbe(concentrations[i], temperatures[j], study_model)
        mu = get_moments(n)
        mass = crystal_density * shape_factor * mu[3]
        productivity_map[i, j] = (np.interp(batch_time, output_times, mass) - mass[0]) / (batch_time / 3600)
        nuclei_map[i, j] = (mu[0][-1] - mu[0][0]) / number_of_seeds

# best point that satisfies the nuclei constraint
best_productivity = 0
for i in range(len(concentrations)):
    for j in range(len(temperatures)):
        if nuclei_map[i, j] < max_nuclei_fraction and productivity_map[i, j] > best_productivity:
            best_productivity = productivity_map[i, j]
            best_conc = concentrations[i]
            best_temp = temperatures[j]

n_best, conc_best = run_pbe(best_conc, best_temp, study_model)
mu_best = get_moments(n_best)
L10_best, L43_best, std_best = get_mean_sizes(mu_best)
yield_best = (best_conc - conc_best) / (best_conc - get_solubility(best_temp))
print("parametric study (" + study_model + "): T = {T0}...{T1} C, c0 = {c0}...{c1} g/kg, {runs} simulations".format(
    T0=temperatures[0], T1=temperatures[-1], c0=concentrations[0], c1=concentrations[-1], runs=np.sum(~np.isnan(productivity_map))))
print("optimum (nuclei < {f:.1%} of seeds): T = {T} C, c0 = {c} g/kg".format(f=max_nuclei_fraction, T=best_temp, c=best_conc))
print("   S0 = {S:.3f}, productivity = {p:.4g} g/h".format(S=get_supersaturation(best_conc, best_temp), p=best_productivity))
print("   yield after {h:g} h = {y:.1%}, L43 = {L:.1f} um, nuclei = {nf:.2%} of seeds".format(
    h=batch_time / 3600, y=np.interp(batch_time, output_times, yield_best), L=np.interp(batch_time, output_times, L43_best),
    nf=(mu_best[0][-1] - mu_best[0][0]) / number_of_seeds))
print("---------------------------")

##################################################
# figure: one figure, 4 subplots, 7 x 5 inches (brief)
plt.rcParams.update({"font.size": 6.5, "legend.fontsize": 5, "lines.linewidth": 1.0, "lines.markersize": 2.5})
fig, axs = plt.subplots(2, 2, figsize=(7, 5.6))

# (a) kinetics: data and fitted equations
ax = axs[0, 0]
S_plot = np.linspace(1.0001, supersaturation.max(), 600)
ax.semilogy(supersaturation[growth_rate > 0], growth_rate[growth_rate > 0], "o", color="black", label="G data")
ax.semilogy(S_plot, [growth(s, "power_law") for s in S_plot], "--", color="tab:green", label="G fit, (eq. 1)")
ax.semilogy(S_plot, [growth(s) for s in S_plot], "-", color="tab:blue", label="G fit, (eq. 2)")
ax.axvline(S_ref[0], ls=":", color="gray", label="reference S0 = {s:.2f}".format(s=S_ref[0]))
ax.axvline(S_onset, ls="-.", color="tab:red", label="J = 1 at S = {s:.2f}".format(s=S_onset))
ax.set_ylim(growth_rate[growth_rate > 0].min() / 10, growth_rate.max() * 10)
ax.set_xlabel("Supersaturation S [-]")
ax.set_ylabel("Growth rate G [µm/s]")
ax_J = ax.twinx()
ax_J.semilogy(supersaturation[nucleation_rate > 0], nucleation_rate[nucleation_rate > 0], "s", mfc="none", color="tab:orange", label="J data")
ax_J.semilogy(S_plot, [nucleation(s) for s in S_plot], "-", color="tab:orange", label="J fit (eq. 3)")
ax_J.set_ylim(nucleation_rate[nucleation_rate > 0].min() / 10, nucleation_rate.max() * 10)
ax_J.set_ylabel("Nucleation rate J [#/(kg s)]", color="tab:orange")
ax.legend(loc="lower right")
ax_J.legend(loc="upper left")
ax.set_title("(a) Kinetics")

# (b) liquid phase: concentration and mean size over time, MoM as markers
ax = axs[0, 1]
ax.semilogx(output_times[1:], conc_ref[1:], "-", color="tab:red", label="c (PBE, 3 k)")
ax.semilogx(output_times[1:], np.full(len(output_times) - 1, solubility_ref), "--", color="gray", label="c* (solubility limit)")
markers = np.unique(np.searchsorted(output_times, np.logspace(-1, np.log10(simulation_time), 18)))
ax.semilogx(output_times[markers], conc_mom_ref[markers], "o", mfc="none", color="tab:red", label="c (MoM, 3 k)")
ax.semilogx(output_times[1:], conc_2k[1:], ":", lw=2, color="tab:red", label="c (PBE, 2 k)")
ax.set_xlabel("Time [s]")
ax.set_ylabel("Concentration [g/kg solvent]", color="tab:red")
ax_L = ax.twinx()
ax_L.semilogx(output_times[1:], L10_ref[1:], "-", color="tab:blue", label="$L_{1,0}$ (PBE, 3 k)")
ax_L.semilogx(output_times[markers], L10_mom_ref[markers], "s", mfc="none", color="tab:blue", label="$L_{1,0}$ (MoM, 3 k)")
ax_L.semilogx(output_times[1:], L10_2k[1:], ":", lw=2, color="tab:blue", label="$L_{1,0}$ (PBE, 2 k)")
ax_L.set_ylabel("Mean length $L_{1,0}$ [µm]", color="tab:blue")
ax.legend(loc="center left")
ax_L.legend(loc="center right")
ax.set_title("(b) Liquid and Solid Phases Over Time: MoM and 2 k vs 3 k")

# (c) solid phase: CSD at different yields
ax = axs[1, 0]
snapshot_times = [0] + list(np.interp([0.25, 0.5, 0.75, 0.85], yield_ref, output_times)) + [simulation_time]
n_snap = len(snapshot_times)
for k in range(n_snap):
    i = np.argmin(np.abs(output_times - snapshot_times[k]))
    t = output_times[i]
    if k >= n_snap - 2:  # final two snapshots: minutes and hours
        if t < 3600:
            t_label = "{:.3g} minutes".format(t / 60)
        else:
            t_label = "{:.3g} hours".format(t / 3600)
    else:
        t_label = "{:.3g} s".format(t)
    ax.plot(L, n_ref[i], color=plt.cm.coolwarm(k / (n_snap - 1)),
            label="t = {t} (yield {y:.0%})".format(t=t_label, y=yield_ref[i]))
# for k in range(len(snapshot_times)):
#     i = np.argmin(np.abs(output_times - snapshot_times[k]))
#     ax.plot(L, n_ref[i], color=plt.cm.viridis(k / (len(snapshot_times) - 1)),
#             label="t = {t:.3g} s (yield {y:.0%})".format(t=output_times[i], y=yield_ref[i]))
ax.set_xlim(0, largest_crystal + 20)
ax.set_xlabel("Crystal size L [µm]")
ax.set_ylabel("n [#/(µm kg solvent)]")
ax.legend(loc="upper left")
ax.set_title("(c) Solid Phase Crystal Size Distribution")

# (d) parametric study: productivity against c0, lines every 5 C plus the optimum temperature
ax = axs[1, 1]
for j in range(len(temperatures)):
    if temperatures[j] % 5 != 0 and temperatures[j] != best_temp:
        continue                                # only draw every 5 C and the optimum
    colour = plt.cm.viridis(0.85 * j / (len(temperatures) - 1))
    transparency = 0.6                          # other temperatures slightly faded
    label = "T = {T} C".format(T=temperatures[j])
    if temperatures[j] == best_temp:
        colour = "tab:red"
        transparency = 1
        label = label + " (optimum)"
    ax.plot(concentrations, productivity_map[:, j], "-", color=colour, alpha=transparency, label=label)
    too_many_nuclei = nuclei_map[:, j] >= max_nuclei_fraction
    ax.plot(concentrations[too_many_nuclei], productivity_map[too_many_nuclei, j], "x", color=colour, alpha=transparency)
ax.plot([], [], "x", color="gray", label="nuclei > {f:.1%} of seeds".format(f=max_nuclei_fraction))
ax.set_xlabel("Initial concentration c0 [g/kg]")
ax.set_ylabel("Productivity [g/(h kg solvent)]")
ax.set_ylim(0, 17)
ax.legend(loc="upper left", ncol=2)
ax.set_title("(d) Parametric Study: Temperature and Initial Concentration")

# equations for MoM

eq = (r"$\frac{\mathrm{d}\mu_0(t)}{\mathrm{d}t} = J \qquad "
      r"\frac{\mathrm{d}\mu_j(t)}{\mathrm{d}t} = j\,G\,\mu_{j-1}(t),\ \forall j \geq 1 \qquad "
      r"\frac{\mathrm{d}c(t)}{\mathrm{d}t} = -\rho_c k_v \frac{\mathrm{d}\mu_3(t)}{\mathrm{d}t}$")

fig.tight_layout(pad=0.3)
fig.subplots_adjust(hspace=0.5)

pos_b = axs[0, 1].get_position()
x_centre = pos_b.x0 + pos_b.width / 2
fig.text(x_centre, pos_b.y0 - 0.07, "Method of moments equations:",
         ha="center", va="top", fontsize=6, fontweight="bold")
fig.text(x_centre, pos_b.y0 - 0.10, eq, ha="center", va="top", fontsize=6,
         bbox=dict(boxstyle="square,pad=0.4", fc="white", ec="black", lw=0.6))

fig.savefig(os.path.join(folder, "fig_report.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)