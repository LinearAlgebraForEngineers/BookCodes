import numpy as np
from scipy.linalg import norm
from sympy import Matrix

# Matrix A
A = Matrix([
    [ 2,  1, 0,  0, 0, 0],
    [-1,  3, 1,  0, 0, 0],
    [-1,  0, 4,  0, 0, 0],
    [ 0,  0, 0,  0, 1, 2],
    [ 0,  0, 0, -3, 4, 2],
    [ 0,  0, 0, -5, 1, 7]
])

# Jordan canonical form
P, J = A.jordan_form()

print("\nJordan canonical form J:")
print(np.array(J.tolist(), dtype=int))

print("\nTransformation matrix P:")
print(np.array(P.tolist(), dtype=int))

# Symbolic verification: P^(-1) * A * P = J
verification = P.inv() * A * P

print("\nVerification: P^(-1) * A * P:")
print(np.array(verification.tolist(), dtype=int))

# Numerical verification
A_num = np.array(A.tolist(), dtype=float)
P_num = np.array(P.tolist(), dtype=float)
J_num = np.array(J.tolist(), dtype=float)

err = norm(np.linalg.solve(P_num, A_num @ P_num) - J_num, ord='fro')

print(f"\nVerification error: {err:.2e}")
##################################
# Jordan canonical form J:[[3 1 0 0 0 0]
 # [0 3 1 0 0 0]
 # [0 0 3 0 0 0]
 # [0 0 0 3 1 0]
 # [0 0 0 0 3 0]
 # [0 0 0 0 0 5]]
# Transformation matrix P:[[-1  1  0  0  0  0]
 # [-1  0  1  0  0  0]
 # [-1  0  0  0  0  0]
 # [ 0  0  0  1  0  0]
 # [ 0  0  0  1  1  0]
 # [ 0  0  0  1  0  1]]
# Verification: P^(-1) * A * P:[[3 1 0 0 0 0]
 # [0 3 1 0 0 0]
 # [0 0 3 0 0 0]
 # [0 0 0 3 1 0]
 # [0 0 0 0 3 0]
 # [0 0 0 0 0 5]]
# Verification error: 0.00e+00