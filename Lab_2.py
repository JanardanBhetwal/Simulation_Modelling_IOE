import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------
# Lab 2: R-C Amplifier (Continuous System)
# -------------------------------------------
# Mathematical model
# dV1/dt = (ein - V1) / (R1*C1)
# dV2/dt = (A/(R2*C2)) * (ein - V1) - ((R2 + R3)/(R2*R3*C2)) * V2


R1 = 2e3      # Ohm
R2 = 1e3      # Ohm
R3 = 1e3      # Ohm
C1 = 20e-6    # Farad
C2 = 1e-6     # Farad
A = 10        # Amplifier gain


def ein(t):
    return 15  # constant input voltage

# -----------------------------
# Convert to state-space coefficients
# -----------------------------
a11 = -1.0 / (R1 * C1)
a21 = -A / (R2 * C2)
a22 = -(R2 + R3) / (R2 * R3 * C2)
b1 = -a11
b2 = -a21

#
h = 0.00002   # time interval
N = 15000     # number of time intervals
t = np.arange(N) * h


v1 = np.zeros(N)
v2 = np.zeros(N)

# -----------------------------
# Derivatives
# -----------------------------
def del_v1(v1_val, ein_val):
    return a11 * v1_val + b1 * ein_val

def del_v2(v1_val, v2_val, ein_val):
    return a21 * v1_val + a22 * v2_val + b2 * ein_val

# -----------------------------
# Runge-Kutta 4th Order Simulation
# -----------------------------
for i in range(N - 1):
    e1 = ein(t[i])
    e2 = ein(t[i] + h / 2)
    e4 = ein(t[i] + h)

    k1_v1 = del_v1(v1[i], e1)
    k1_v2 = del_v2(v1[i], v2[i], e1)

    k2_v1 = del_v1(v1[i] + k1_v1 * h / 2, e2)
    k2_v2 = del_v2(v1[i] + k1_v1 * h / 2, v2[i] + k1_v2 * h / 2, e2)

    k3_v1 = del_v1(v1[i] + k2_v1 * h / 2, e2)
    k3_v2 = del_v2(v1[i] + k2_v1 * h / 2, v2[i] + k2_v2 * h / 2, e2)

    k4_v1 = del_v1(v1[i] + k3_v1 * h, e4)
    k4_v2 = del_v2(v1[i] + k3_v1 * h, v2[i] + k3_v2 * h, e4)

    v1[i + 1] = v1[i] + (h / 6) * (k1_v1 + 2 * k2_v1 + 2 * k3_v1 + k4_v1)
    v2[i + 1] = v2[i] + (h / 6) * (k1_v2 + 2 * k2_v2 + 2 * k3_v2 + k4_v2)

# -----------------------------
# Plot Results
# -----------------------------
vin = np.vectorize(ein)(t)

plt.figure(figsize=(10, 8))

plt.subplot(3, 1, 1)
plt.plot(t, vin, 'k')
plt.grid(True)
plt.ylabel('Input Voltage (V)')
plt.title('R-C Amplifier Simulation (RK4)')

plt.subplot(3, 1, 2)
plt.plot(t, v1, 'b')
plt.grid(True)
plt.ylabel('V1 (V)')

plt.subplot(3, 1, 3)
plt.plot(t, v2, 'r')
plt.grid(True)
plt.xlabel('Time (s)')
plt.ylabel('V2 (V)')

plt.tight_layout()
plt.show()
