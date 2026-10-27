import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# A fluid enters an empty unpacked pipe at a constant velocity of 2 m s-1 . The pipe length is 30 m. The solute is transported solely by advection (no diffusion or reaction). The inlet solute concentration increases linearly (from 0 mol m-3) for the first 5 seconds at a rate of 2 mol m-3  s-1; after 5 seconds it remains constant. Obtain the concentration distribution over time.
# assumptions:
# no variation in the radial direction
# plug flow

initial_conc = 0 # mol m-3

velocity = 2.0 # 
feed_conc_rate = 2.0 # mol m-3 s-1
steady_state_time = 5 # s

# grid
grid_spacing = 0.1 # delta z
length = 30 # m

length_array = np.arange(grid_spacing, length+grid_spacing, grid_spacing)
# print(length_array.shape)
initial_conc_dist = np.zeros(shape=length_array.shape)

# ode for the problem - look at solve_ivp documentation

def ode_system(t, conc,
rate, # 2
steady_state_time, # 5
velocity # 2
):
    # t is a scalar - position in time
    if t <= 5:
        feed_conc = rate * t
    else:
        feed_conc = rate*steady_state_time # 2 * 5 because after 5 seconds of a 2/s increase
    # init
    dcdt = np.zeros(length_array.size)

    # gradient at feed - boundary conditions
    dcdt[0] = - velocity * (conc[0] - feed_conc) / grid_spacing

    # filling out the interior points
    for i in range(1, length_array.size):
        dcdt[i] = - velocity*(conc[i] - conc[i-1]) / grid_spacing

    return dcdt


time_span = [0, 30]

solution = solve_ivp(ode_system, 
time_span,
initial_conc_dist,
method= 'Radau',
args=(feed_conc_rate, steady_state_time, velocity),
t_eval= np.linspace(time_span[0], time_span[1], 100),
)

times_array = solution.t # vector (0, t1, t2, .., 40)
conc_dists = solution.y # matrix (sapce, time)

plt.plot(times_array, conc_dists[-1, :])
plt.xlabel("time (s)")
plt.ylabel("concentration (mol/m3)")
plt.title("concentration over time")

plt.savefig("example.png")

# for more tutorials - any chemcial reactor design problem - model a pfr (model it at startup - time), cstr, batch, etc, ANY MHMT energy balance, heat balance, mass balace

#testing out the branches