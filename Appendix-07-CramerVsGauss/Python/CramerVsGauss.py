import numpy as np
import time

# ==================================================
# Functions
# ==================================================

def cramer(A, b):

    n = len(b)

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")

    detA = np.linalg.det(A)

    if np.linalg.matrix_rank(A) < n:
        raise ValueError("Matrix is singular.")

    x = np.zeros((n, 1))

    for i in range(n):
        Ai = A.copy()
        Ai[:, i] = b[:, 0]
        x[i, 0] = np.linalg.det(Ai) / detA

    return x


def gauss(A, b):

    n = len(b)

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")

    # Augmented matrix
    Ab = np.hstack((A.astype(float), b.astype(float)))

    # Numerical pivot tolerance
    tol = np.finfo(float).eps * n * np.linalg.norm(A, np.inf)

    # Forward elimination with partial pivoting
    for k in range(n - 1):

        # Pivot selection
        p = np.argmax(np.abs(Ab[k:n, k])) + k

        # Check pivot
        if abs(Ab[p, k]) < tol:
            raise ValueError("Matrix is singular or numerically singular.")

        # Row interchange
        if p != k:
            Ab[[k, p], :] = Ab[[p, k], :]

        # Elimination
        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]

    # Check final pivot
    if abs(Ab[n - 1, n - 1]) < tol:
        raise ValueError("Matrix is singular or numerically singular.")

    # Back substitution
    x = np.zeros((n, 1))

    for i in range(n - 1, -1, -1):
        x[i, 0] = (
            Ab[i, -1] - Ab[i, i + 1:n] @ x[i + 1:n, 0]
        ) / Ab[i, i]

    return x


# ==================================================
# compare_specific_system.py
# ==================================================

# Define the system
n = 500

np.random.seed(42)  # Reproducible results

A = np.random.rand(n, n)
b = np.random.rand(n, 1)

# --------------------------------------------------
# Cramer's rule
# --------------------------------------------------

start = time.perf_counter()
x_cramer = cramer(A, b)
t_cramer = time.perf_counter() - start

# --------------------------------------------------
# Gaussian elimination
# --------------------------------------------------

start = time.perf_counter()
x_gauss = gauss(A, b)
t_gauss = time.perf_counter() - start

# --------------------------------------------------
# NumPy built-in solution (verification)
# --------------------------------------------------

x_numpy = np.linalg.solve(A, b)

# --------------------------------------------------
# Display results
# --------------------------------------------------

print("Difference (Cramer - Gauss):")
print(np.linalg.norm(x_cramer - x_gauss))

print("Difference (Gauss - NumPy):")
print(np.linalg.norm(x_gauss - x_numpy))

print(f"Time Cramer: {t_cramer:.6e} s")
print(f"Time Gauss:  {t_gauss:.6e} s")
