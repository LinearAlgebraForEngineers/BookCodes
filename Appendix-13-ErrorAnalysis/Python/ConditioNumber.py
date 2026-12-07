
import numpy as np

# Condition Number from the SVD

epsilon = 1e-6

A = np.array([
    [1.0, 1.0],
    [1.0, 1.0 + epsilon]
])

# Singular value decomposition
U, sigma, VT = np.linalg.svd(A)

# Condition number from the singular values
kappa = sigma[0] / sigma[-1]

print("Singular values:")
print(sigma)

print("\nCondition number from SVD:")
print(kappa)

print("\nCondition number using NumPy:")
print(np.linalg.cond(A))
