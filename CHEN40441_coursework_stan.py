# this is the file for CHEN40441
# autor: Stan Valev
# start date: 27/10/2026

# population balance
import pandas as pd # this was from the 'working with csv files in python' page
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import csv # unused package, i think pandas is better
filename = "SoF-Coursework-26-27-KineticData.csv" 


# fields = []  # Column names
# rows = []    # Data rows
# with open(filename, 'r') as csvfile:
#     csvreader = csv.reader(csvfile)  # Reader object
#     fields = next(csvreader)  # Read header
#     for row in csvreader:     # Read rows
#         rows.append(row)


kietic_data = pd.read_csv(filename)
#print(data)

#getting the data from csv
supersaturation = kietic_data['Supersaturation [-]']
growth_rate = kietic_data['Growth rate [μm s^{-1}]']
nucleation_rate = kietic_data['Nucleation rate [s^{-1} kg^{-1}]']

# nucleation
plt.subplot(2,1,1)
plt.plot(growth_rate, supersaturation, 'b')
plt.ylabel("supersaturation")
plt.xlabel("growth rate")
plt.title("1) supersaturation vs growth rate")

plt.subplot(2,1,2)
plt.plot(nucleation_rate, supersaturation, 'r')
plt.ylabel("supersaturation")
plt.xlabel("nucleation rate")
plt.title("2) supersaturation vs nucleation rate")

plt.tight_layout()
plt.savefig("testofplt.png")

# growth rates
