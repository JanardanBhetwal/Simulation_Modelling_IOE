import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------
# Lab 3: Pseudo Random Number Generation
#        and Chi-square Frequency Test
# -------------------------------------------

# -----------------------------
# LCG Parameters (Mixed Method)
# ri+1 = (ri * a + b) mod P
# -----------------------------
P = 10000   # modulus (upper limit of random numbers)
a = 17      # multiplier
b = 23      # increment
seed = 71    # r0 (seed)

N = 1000    # number of random numbers
n_classes = 10  # number of classes for chi-square test


def lcg_random_numbers(seed_val, a_val, b_val, p_val, count):
	r = np.zeros(count, dtype=int)
	r[0] = seed_val
	for i in range(1, count):
		r[i] = (r[i - 1] * a_val + b_val) % p_val
	return r

random_numbers = lcg_random_numbers(seed, a, b, P, N)
uniform_values = random_numbers / P  # scale to [0, 1)


def chi_square_test(samples, n_bins):
	counts, _ = np.histogram(samples, bins=n_bins, range=(0.0, 1.0))
	expected = len(samples) / n_bins
	chi_square = np.sum((counts - expected) ** 2 / expected)
	return chi_square, counts

chi_value, observed_counts = chi_square_test(uniform_values, n_classes)

print("--- LCG Parameters ---")
print(f"P = {P}, a = {a}, b = {b}, seed = {seed}")
print("--- Chi-square Test ---")
print(f"Number of samples (N): {N}")
print(f"Number of classes (n): {n_classes}")
print(f"Observed counts: {observed_counts}")
print(f"Chi-square value: {chi_value:.4f}")
print("Compare chi-square with table value for df = n-1 at desired confidence level.")

# -----------------------------
# Plot Histogram
# -----------------------------
plt.figure(figsize=(8, 4))
plt.hist(uniform_values, bins=n_classes, range=(0.0, 1.0), edgecolor='black')
plt.title("LCG Random Numbers Histogram")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
