import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------
# Lab 4: Mass-Spring-Damper (Continuous System)
# -------------------------------------------
# Mathematical model:
# M * d2x/dt2 + D * dx/dt + K * x = K * r(t)
# where r(t) is the applied force (unit step here).

# -----------------------------
# System Parameters (edit as needed)
# -----------------------------
M = 1.0       # Mass
K = 10.0      # Spring constant

# Unit step force
def r(t):
	return 1.0 if t >= 0 else 0.0

# -----------------------------
# Simulation Parameters
# -----------------------------
h = 0.001
t_end = 5.0
N = int(t_end / h) + 1
t = np.linspace(0, t_end, N)

# Damping ratios to compare
zeta_list = [0.2, 0.7, 1.0, 1.5]

# -----------------------------
# RK4 Solver for each zeta
# -----------------------------
def simulate_response(zeta):
	D = 2 * zeta * np.sqrt(K * M)

	x = np.zeros(N)
	v = np.zeros(N)

	for i in range(N - 1):
		ti = t[i]

		def dx_dt(x_val, v_val, ti_val):
			return v_val

		def dv_dt(x_val, v_val, ti_val):
			return (K * r(ti_val) - D * v_val - K * x_val) / M

		k1_x = dx_dt(x[i], v[i], ti)
		k1_v = dv_dt(x[i], v[i], ti)

		k2_x = dx_dt(x[i] + k1_x * h / 2, v[i] + k1_v * h / 2, ti + h / 2)
		k2_v = dv_dt(x[i] + k1_x * h / 2, v[i] + k1_v * h / 2, ti + h / 2)

		k3_x = dx_dt(x[i] + k2_x * h / 2, v[i] + k2_v * h / 2, ti + h / 2)
		k3_v = dv_dt(x[i] + k2_x * h / 2, v[i] + k2_v * h / 2, ti + h / 2)

		k4_x = dx_dt(x[i] + k3_x * h, v[i] + k3_v * h, ti + h)
		k4_v = dv_dt(x[i] + k3_x * h, v[i] + k3_v * h, ti + h)

		x[i + 1] = x[i] + (h / 6) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
		v[i + 1] = v[i] + (h / 6) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

	return x

# -----------------------------
# Plot Results
# -----------------------------
plt.figure(figsize=(9, 6))

for zeta in zeta_list:
	x_resp = simulate_response(zeta)
	plt.plot(t, x_resp, label=f"ζ = {zeta}")

plt.title("Mass-Spring-Damper Response to Unit Step Force")
plt.xlabel("Time (s)")
plt.ylabel("Displacement x(t)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
