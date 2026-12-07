
import numpy as np

# Basis matrix
E = np.array([[1., 1.],
              [1., -1.]])

# Dual basis
Edual = np.linalg.inv(E)

print("Dual basis matrix:")
print(Edual)

# Vector coordinates
x = np.array([3., 1.])
coords = Edual @ x

print("Coordinates:")
print(coords)

# Bilinear form
A = np.array([[2., 1.],
              [1., 3.]])

y = np.array([2., -1.])
Bxy = x @ A @ y

print("B(x,y):")
print(Bxy)

# Kronecker product
K = np.kron(E, E)

print("Kronecker product:")
print(K)
