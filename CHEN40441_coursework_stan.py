# this is the file for CHEN40441
# autor: Stan Valev
# start date: 27/10/2026

# population balance

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import csv # this was from the 'working with csv files in python' page
filename = "SoF-Coursework-26-27-KineticData.csv" 
fields = []  # Column names
rows = []    # Data rows

with open(filename, 'r') as csvfile:
    csvreader = csv.reader(csvfile)  # Reader object
    fields = next(csvreader)  # Read header
    for row in csvreader:     # Read rows
        rows.append(row)

# print("Total no. of rows: %d" % csvreader.line_num)  
# print('Field names are: ' + ', '.join(fields))
# print('\nFirst 2 rows are:\n')
# for row in rows[:2]:
#     for col in row:
#         print("%10s" % col, end=" ")
#     print('\n')

print("hello how are you?")


