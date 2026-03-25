import numpy as np
import matplotlib.pyplot as plt

num_iterations = 100

C1 = np.zeros(shape = num_iterations)
C2 = np.zeros(shape = num_iterations)
C3 = np.ones(shape = num_iterations)*3

# C1[0]=100
# C2[0]=50
# C3[0]=10
dt = 0.001
k1=1
k2=4

for i in range(0, num_iterations-1):
    C1[i+1] = C1[i] + (k2*C3[i] - k1*C1[i]*C2[i])*dt
    C2[i+1] = C2[i] + (k2*C3[i] - k1*C1[i]*C2[i])*dt
    C3[i+1] = C3[i] + (2*k1*C1[i] - 2*k2*C3[i])*dt


fig = plt.figure()
plt.plot(C1, label = "C1")
plt.plot(C2, label = "C2")
plt.plot(C3, label = "C3")

plt.legend()
plt.show()