
import numpy as np


def hat(phi):
    """Return the skew-symmetric matrix associated with phi."""
    x, y, z = phi

    return np.array([
        [0.0, -z,   y],
        [z,    0.0, -x],
        [-y,   x,   0.0]
    ])


def so3_exp(phi):
    """Compute the SO(3) exponential map using Rodrigues' formula."""

    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi)
    Omega = hat(phi)

    if theta < 1e-8:
        A = 1.0 - theta**2/6.0 + theta**4/120.0
        B = 0.5 - theta**2/24.0 + theta**4/720.0
    else:
        A = np.sin(theta)/theta
        B = (1.0-np.cos(theta))/theta**2

    return np.eye(3) + A*Omega + B*(Omega @ Omega)


# Example: 90-degree rotation about the z-axis
if __name__ == "__main__":

    phi = np.array([0.0, 0.0, np.pi/2])

    R = so3_exp(phi)

    print("Rotation vector:")
    print(phi)

    print("\nRotation matrix:")
    print(R)

    print("\nOrthogonality check:")
    print(np.linalg.norm(R.T @ R - np.eye(3)))

    print("\nDeterminant:")
    print(np.linalg.det(R))
