import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Parameters
# ----------------------------
K1 = 0.01   # forward reaction rate constant
K2 = 0.005  # backward reaction rate constant

dt = 0.1    # time step
T = 50      # total simulation time
n_steps = int(T / dt)

# ----------------------------
# Initial Conditions
# ----------------------------
C1_0 = 10.0   # initial amount of Ch1
C2_0 = 10.0   # initial amount of Ch2
C3_0 = 0.0    # initial amount of Ch3

# ----------------------------
# Storage arrays
# ----------------------------
time = np.ones(n_steps)
C1 = np.ones(n_steps)
C2 = np.ones(n_steps)
C3 = np.ones(n_steps)

# Initial values
C1[0] = C1_0
C2[0] = C2_0
C3[0] = C3_0

# ----------------------------
# Euler Simulation Loop
# ----------------------------
for i in range(1, n_steps):
    dC1_dt = K2 * C3[i-1] - K1 * C1[i-1] * C2[i-1]
    dC2_dt = K2 * C3[i-1] - K1 * C1[i-1] * C2[i-1]
    dC3_dt = 2 * K1 * C1[i-1] * C2[i-1] - 2 * K2 * C3[i-1]

    C1[i] = C1[i-1] + dC1_dt * dt
    C2[i] = C2[i-1] + dC2_dt * dt
    C3[i] = C3[i-1] + dC3_dt * dt
    time[i] = time[i-1] + dt

# ----------------------------
# Plotting
# ----------------------------
plt.figure()
plt.plot(time, C1, label="C1 (Ch1)")
plt.plot(time, C2, label="C2 (Ch2)")
plt.plot(time, C3, label="C3 (Ch3)")
plt.xlabel("Time")
plt.ylabel("Concentration")
plt.title("Simulation of Chemical Reaction System")
plt.legend()
plt.grid()
plt.show()

