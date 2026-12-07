
"""
ellipse_fit_demo.py

Generates noisy points sampled from a known ellipse and recovers the
ellipse parameters using Fitzgibbon's direct least-squares fit
(Fitzgibbon, Pilu, Fisher, 1999).

Run this file directly:
    python ellipse_fit_demo.py
"""

import numpy as np
from scipy.linalg import eig
import matplotlib.pyplot as plt


# ============================================================
# 1. Define the ground-truth ellipse
# ============================================================

cx = 10          # center x
cy = -5          # center y
a_ax = 5         # semi-minor axis
b_ax = 10        # semi-major axis
phi = np.deg2rad(30)   # rotation angle (radians)

n_points = 100   # number of sample points along the ellipse
sigma = 0.5      # noise standard deviation


# ============================================================
# 2. Sample points on the ellipse and add Gaussian noise
# ============================================================

theta = np.linspace(0, 2 * np.pi, n_points + 1)[:-1]

# Points on the un-rotated, centered ellipse
x0 = a_ax * np.cos(theta)
y0 = b_ax * np.sin(theta)

# Rotate by phi and translate to (cx, cy)
R = np.array([
    [np.cos(phi), -np.sin(phi)],
    [np.sin(phi),  np.cos(phi)]
])

xy = R @ np.vstack([x0, y0]) + np.array([[cx], [cy]])

x_clean = xy[0, :]
y_clean = xy[1, :]

# Add isotropic Gaussian noise with standard deviation sigma
rng = np.random.default_rng(1)
x = x_clean + sigma * rng.standard_normal(x_clean.shape)
y = y_clean + sigma * rng.standard_normal(y_clean.shape)


# ============================================================
# 3. Local functions
# ============================================================

def fit_ellipse(x, y):
    """
    Direct least-squares ellipse fit (Fitzgibbon et al., 1999).

    Returns conic coefficients a = [A, B, C, D, E, F] such that

        A*x^2 + B*x*y + C*y^2 + D*x + E*y + F = 0

    is the fitted ellipse through the points (x, y).
    """

    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    # Build design matrix
    D = np.column_stack([
        x * x, x * y, y * y, x, y, np.ones_like(x)
    ])

    # Build scatter matrix
    S = D.T @ D

    # Build 6x6 constraint matrix
    C = np.zeros((6, 6))
    C[0, 2] = -2
    C[1, 1] = 1
    C[2, 0] = -2

    # Solve generalized eigensystem S*v = lambda*C*v
    geval, gevec = eig(S, C)
    geval = geval.real

    # Find the negative, finite eigenvalue
    valid = (geval < 0) & np.isfinite(geval)
    idx = np.flatnonzero(valid)

    if idx.size == 0:
        raise ValueError(
            "No negative finite generalized eigenvalue found."
        )

    a = gevec[:, idx[0]].real
    return a


def plot_conic(ax_handle, a, x, y):
    """
    Overlay the zero level-set of a general conic:

        a[0]*X^2 + a[1]*X*Y + a[2]*Y^2
        + a[3]*X + a[4]*Y + a[5] = 0
    """

    pad = 0.3 * max(np.ptp(x), np.ptp(y))

    xg = np.linspace(x.min() - pad, x.max() + pad, 400)
    yg = np.linspace(y.min() - pad, y.max() + pad, 400)

    X, Y = np.meshgrid(xg, yg)

    F = (
        a[0] * X**2
        + a[1] * X * Y
        + a[2] * Y**2
        + a[3] * X
        + a[4] * Y
        + a[5]
    )

    ax_handle.contour(
        X, Y, F,
        levels=[0],
        colors='r',
        linewidths=1.5
    )

    # Add a proxy artist for the legend
    ax_handle.plot(
        [], [], 'r-',
        linewidth=1.5,
        label='Fitted ellipse'
    )


# ============================================================
# 4. Fit the ellipse using Fitzgibbon's method
# ============================================================

a = fit_ellipse(x, y)

print("Fitted conic coefficients [A B C D E F]:")
print(a)


# ============================================================
# 5. Plot the true ellipse, noisy samples and fitted ellipse
# ============================================================

fig, ax = plt.subplots()

ax.set_aspect('equal')
ax.grid(True)

# True (noise-free) ellipse outline
t_fine = np.linspace(0, 2 * np.pi, 400)

xy_true = (
    R @ np.vstack([
        a_ax * np.cos(t_fine),
        b_ax * np.sin(t_fine)
    ])
    + np.array([[cx], [cy]])
)

ax.plot(
    xy_true[0, :],
    xy_true[1, :],
    'g-',
    linewidth=1.5,
    label='True ellipse'
)

# Noisy data points
ax.plot(
    x, y,
    'ko',
    markerfacecolor='k',
    markersize=4,
    label='Noisy samples'
)

# Fitted ellipse
plot_conic(ax, a, x, y)

ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))

ax.set_xlabel('x')
ax.set_ylabel('y')

ax.set_title(
    f'Ellipse fit (Fitzgibbon method), $\\sigma$ = {sigma:.2f}'
)

plt.tight_layout()
plt.show()
