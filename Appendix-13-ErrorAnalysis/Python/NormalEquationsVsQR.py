
import numpy as np

# Least Squares: Normal Equations versus QR

x = np.linspace(0, 1, 20)

A = np.column_stack((
    np.ones_like(x),
    x,
    x**2,
    x**3,
    x**4,
    x**5
))

b = np.exp(x)

# Normal equations
x_normal = np.linalg.solve(A.T @ A, A.T @ b)

# QR factorization
Q, R = np.linalg.qr(A, mode='reduced')
x_qr = np.linalg.solve(R, Q.T @ b)

# SVD / pseudoinverse
x_svd = np.linalg.pinv(A) @ b

# Condition numbers
print("cond(A) =", np.linalg.cond(A))
print("cond(A.T @ A) =", np.linalg.cond(A.T @ A))

# Residual norms
print("\nResidual norms:")

print("||A*x_normal - b|| =",
      np.linalg.norm(A @ x_normal - b))

print("||A*x_qr - b|| =",
      np.linalg.norm(A @ x_qr - b))

print("||A*x_svd - b|| =",
      np.linalg.norm(A @ x_svd - b))
