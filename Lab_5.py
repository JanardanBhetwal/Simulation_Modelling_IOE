import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------
# Lab 5: National Econometric System (Lag Model)
# -------------------------------------------
# Dynamic model with one lagged variable Y_{t-1}:
# Y = 45.45 + 2.27 (I + G)
# I = 2 + 0.1 Y_{t-1}
# T = 0.2 Y
# C = 20 + 0.7 (Y - T)

# Government expenditure (G) for each interval
G = np.array([
	20000, 30000, 25000, 35000,
	28000, 32000, 27000, 40000,
	29000, 38000, 26000, 31000,
	33000, 27000, 36000, 31000
], dtype=float)

Y = np.zeros(len(G))
I = np.zeros_like(G)
T = np.zeros_like(G)
C = np.zeros_like(G)

for i in range(1, len(G)):
	I[i] = 2 + 0.1 * Y[i - 1]
	Y[i] = 45.45 + 2.27 * (I[i] + G[i])
	T[i] = 0.2 * Y[i]
	C[i] = 20 + 0.7 * (Y[i] - T[i])

n = np.arange(len(G))

print("Year\tG\tI\tY\tT\tC")
for i in range(len(G)):
	print(f"{i+1}\t{G[i]:.2f}\t{I[i]:.2f}\t{Y[i]:.2f}\t{T[i]:.2f}\t{C[i]:.2f}")

plt.figure(figsize=(10, 6))
plt.plot(n, Y, label="Y (Income)")
plt.plot(n, C, label="C (Consumption)")
plt.plot(n, I, label="I (Investment)")
plt.plot(n, T, label="T (Taxes)")
plt.plot(n, G, label="G (Government Expenditure)")
plt.title("National Econometric System (Lag Model)")
plt.xlabel("Year Index")
plt.ylabel("Value")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
