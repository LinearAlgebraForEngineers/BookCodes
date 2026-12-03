import numpy as np
from scipy.linalg import expm

# Matrix A
A = np.array([
    [1, 0, 1],
    [0, 2, 0],
    [0, 0, 2]
], dtype=float)

# Matrix exponential using SciPy
E1 = expm(A)

# Closed-form expression
E2 = np.array([
    [np.exp(1), 0, np.exp(2) - np.exp(1)],
    [0, np.exp(2), 0],
    [0, 0, np.exp(2)]
])

# Display results
print("expm(A) =")
print(E1)

print("\nClosed-form expression =")
print(E2)

# Difference
print("\nDifference expm(A) - closed-form expression =")
print(E1 - E2)

# Numerical verification
tol = 1e-12

if np.linalg.norm(E1 - E2, ord='fro') < tol:
    print("\nVerification successful: both matrices are equal.")
else:
    print("\nMatrices are NOT equal.")
################################################################################################
# expm(A) =
# [[2.71828183 0.         4.67077427]
 # [0.         7.3890561  0.        ]
 # [0.         0.         7.3890561 ]]
# Closed-form expression =[[2.71828183 0.         4.67077427]
 # [0.         7.3890561  0.        ]
 # [0.         0.         7.3890561 ]]
# Difference expm(A) - closed-form expression =[[4.4408921e-16 0.0000000e+00 0.0000000e+00]
 # [0.0000000e+00 0.0000000e+00 0.0000000e+00]
 # [0.0000000e+00 0.0000000e+00 0.0000000e+00]]