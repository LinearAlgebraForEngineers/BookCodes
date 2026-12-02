
import numpy as np

# Rotation matrices about the coordinate axes
def Re1(alpha):
    return np.array([
        [1, 0, 0],
        [0, np.cos(alpha), -np.sin(alpha)],
        [0, np.sin(alpha),  np.cos(alpha)]
    ])

def Re2(beta):
    return np.array([
        [ np.cos(beta), 0, np.sin(beta)],
        [0, 1, 0],
        [-np.sin(beta), 0, np.cos(beta)]
    ])

def Re3(gamma):
    return np.array([
        [np.cos(gamma), -np.sin(gamma), 0],
        [np.sin(gamma),  np.cos(gamma), 0],
        [0, 0, 1]
    ])

# Angles (in radians)
alpha = np.pi / 4
beta = np.pi / 8
gamma = -np.pi / 3

# Combined rotation matrix
R = Re1(alpha) @ Re2(beta) @ Re3(gamma)

print("Rotation matrix R:")
print(R)

# Determinant
print(f"\ndet(R) = {np.linalg.det(R):.6f}")

# Norms of columns
print("\nNorms of columns:")
for j in range(3):
    print(f"Column {j+1}: {np.linalg.norm(R[:, j]):.6f}")

# Norms of rows
print("\nNorms of rows:")
for i in range(3):
    print(f"Row {i+1}: {np.linalg.norm(R[i, :]):.6f}")

# Orthogonality of columns
print("\nDot products of columns:")
for i in range(3):
    for j in range(i + 1, 3):
        print(f"Columns {i+1} and {j+1}: "
              f"{np.dot(R[:, i], R[:, j]):.6e}")

# Orthogonality of rows
print("\nDot products of rows:")
for i in range(3):
    for j in range(i + 1, 3):
        print(f"Rows {i+1} and {j+1}: "
              f"{np.dot(R[i, :], R[j, :]):.6e}")

# Verify the orthogonality condition
print("\nR.T @ R:")
print(R.T @ R)

# Verify the rotation matrix conditions
print("\nIs R a proper rotation matrix?")
print(np.allclose(R.T @ R, np.eye(3)) and
      np.isclose(np.linalg.det(R), 1.0))
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
#[[ 0.46193977 0.80010315 0.38268343]
#[ -0.47707341 0.58789818 -0.65328148]
#[ -0.74767146 0.11920861 0.65328148]]
#det ( R ) = 1.0
#norms of col1 = 1.0
#norms of col2 = 0.9999999999999999
#norms of col3 = 1.0
#norms of row1 = 1.0
#norms of row2 = 0.9999999999999999
#norms of row3 = 1.0
#dot product col1 , col2 = -1.3877787807814457 e -17
#dot product col1 , col3 = 5.551115123125783 e -17
#dot product col2 , col3 = 8.326672684688674 e -17
#dot product row1 , row2 = -8.326672684688674 e -17
#dot product row1 , row3 = 2.7755575615628914 e -17
#dot product row2 , row3 = 0.0