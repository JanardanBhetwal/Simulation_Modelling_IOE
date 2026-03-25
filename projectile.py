import numpy as np
import matplotlib.pyplot as plt

# Common parameters
v0 = 50
theta = 45
g = 9.81
k = 0.1
dt = 0.01

theta_rad = np.radians(theta)

def simulate(wind_speed, wind_angle):
    wind_angle_rad = np.radians(wind_angle)
    vwx = wind_speed * np.cos(wind_angle_rad)
    vwy = wind_speed * np.sin(wind_angle_rad)

    x, y = 0, 0
    vx = v0 * np.cos(theta_rad)
    vy = v0 * np.sin(theta_rad)

    X, Y = [], []

    while y >= 0:
        X.append(x)
        Y.append(y)

        # Relative velocity
        vrx = vx - vwx
        vry = vy - vwy

        # Accelerations
        ax = -k * vrx
        ay = -g - k * vry

        # Update velocity
        vx += ax * dt
        vy += ay * dt

        # Update position
        x += vx * dt
        y += vy * dt

    return X, Y

# Simulations
X_nowind, Y_nowind = simulate(0, 0)
X_wind1, Y_wind1 = simulate(15, 180)
X_wind2, Y_wind2 = simulate(10, 90)

# Plot
plt.plot(X_nowind, Y_nowind, label="Without wind")
plt.plot(X_wind1, Y_wind1, label="With wind (15 m/s @ 180°)")
plt.plot(X_wind2, Y_wind2, label="With wind (10 m/s @ 90°)")

plt.xlabel("Distance (m)")
plt.ylabel("Height (m)")
plt.title("Projectile Motion: With vs Without Wind")
plt.legend()
plt.grid()
plt.show()
