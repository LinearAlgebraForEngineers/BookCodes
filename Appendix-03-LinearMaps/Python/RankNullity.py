import numpy as np
from numpy.linalg import matrix_rank
from scipy.linalg import null_space

# Matrix A representing the linear transformation f: R^3 -> R^4
A = np.array([
    [1, 2, 1],
    [2, 4, 1],
    [3, 6, 1],
    [4, 8, 2]
], dtype=float)

# Rank of A
r = matrix_rank(A)
print(f"rank(A) = {r}")

# Null space (kernel)
# SciPy's null_space returns an orthonormal basis for the kernel
K = null_space(A)
print("A basis for the kernel of A is:")
print(K)

# Verify the Rank-Nullity Theorem
n = A.shape[1]  # Dimension of the domain = number of columns
nullity = K.shape[1]

print(f"Dimension of domain = {n}")
print(
    f"rank(A) + nullity(A) = {r} + {nullity} = "
    f"{r + nullity}"
)
# - - - - - - - - - - - - - - - Python Results - - - - - - - - - - - -
#rank ( A ) = 2
#A basis for the kernel of A is :
#[[ -0.89442719]
#[ 0.4472136 ]
#[ 0. ]]
#Dimension of domain = 3
#rank ( A ) + nullity ( A ) = 2 + 1 = 3