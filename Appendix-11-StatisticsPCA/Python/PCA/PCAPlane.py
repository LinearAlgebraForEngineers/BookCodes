
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ============================================================
# PCA of points approximately lying on a plane in R^3
# ============================================================

# 1. Generate points close to a plane
rng = np.random.default_rng(42)

N = 1000
x = 4 * rng.random(N) - 2
y = 4 * rng.random(N) - 2

sigma_noise = 0.08
noise = sigma_noise * rng.standard_normal(N)

z = 0.15*x + 0.10*y + 1 + noise
X = np.column_stack((x, y, z))

# 2. Center the data
mu = np.mean(X, axis=0)
Xc = X - mu

# 3. Covariance matrix
Sigma = np.cov(Xc, rowvar=False)

# 4. Eigenvalue decomposition
eigenvalues, eigenvectors = np.linalg.eigh(Sigma)

# Sort eigenvalues in decreasing order
idx = np.argsort(eigenvalues)[::-1]
lam = eigenvalues[idx]
V = eigenvectors[:, idx]

# 5. Display PCA results
np.set_printoptions(precision=6, suppress=True)

print("\nMean vector:")
print(mu)

print("Covariance matrix:")
print(Sigma)

print("Eigenvalues:")
print(lam)

print("Principal directions:")
print(V)

explained = 100 * lam / np.sum(lam)

print("Explained variance (%):")
print(explained)

# 6. Compare estimated and theoretical normal vectors
n_est = V[:, 2].copy()

n_theoretical = np.array([-0.15, -0.10, 1.0])
n_theoretical /= np.linalg.norm(n_theoretical)

# Eigenvector sign is arbitrary
if np.dot(n_est, n_theoretical) < 0:
    n_est = -n_est

cosine = np.clip(
    np.dot(n_est, n_theoretical), -1.0, 1.0
)

angle_error = np.degrees(np.arccos(cosine))

print("Estimated normal vector:")
print(n_est)

print("Theoretical normal vector:")
print(n_theoretical)

print(f"Angular error (degrees): {angle_error:.4f}")

# 7. Construct the PCA plane
scores = Xc @ V[:, :2]

u = np.linspace(
    np.min(scores[:, 0]),
    np.max(scores[:, 0]),
    30
)

v = np.linspace(
    np.min(scores[:, 1]),
    np.max(scores[:, 1]),
    30
)

Ugrid, Vgrid = np.meshgrid(u, v)

P = (
    mu[None, None, :]
    + Ugrid[:, :, None] * V[:, 0]
    + Vgrid[:, :, None] * V[:, 1]
)

Xp = P[:, :, 0]
Yp = P[:, :, 1]
Zp = P[:, :, 2]

# 8. Plot original points and estimated plane
fig = plt.figure(figsize=(8, 6), facecolor="white")
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    X[:, 0], X[:, 1], X[:, 2],
    s=12,
    color=(0.1, 0.35, 0.8)
)

ax.plot_surface(
    Xp, Yp, Zp,
    color=(0.9, 0.3, 0.2),
    alpha=0.5,
    edgecolor="none"
)

ax.scatter(
    mu[0], mu[1], mu[2],
    color="black",
    s=45
)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")

ax.set_title("PCA: Original points and estimated plane")

legend_elements = [
    Line2D(
        [0], [0], marker="o", linestyle="",
        color=(0.1, 0.35, 0.8),
        label="Original points"
    ),
    Patch(
        facecolor=(0.9, 0.3, 0.2),
        alpha=0.5,
        label="PCA plane"
    ),
    Line2D(
        [0], [0], marker="o", linestyle="",
        color="black",
        label="Centroid"
    )
]

ax.legend(handles=legend_elements, loc="best")
ax.set_box_aspect((1, 1, 1))
ax.grid(True)
ax.view_init(elev=25, azim=45)

plt.tight_layout()

# 9. Plot eigenvalues
fig2, ax2 = plt.subplots(figsize=(6, 4))

ax2.bar([1, 2, 3], lam)

ax2.set_xlabel("Principal component")
ax2.set_ylabel("Eigenvalue")
ax2.set_title("PCA eigenvalues")

ax2.set_xticks(
    [1, 2, 3],
    ["PC1", "PC2", "PC3"]
)

ax2.grid(True, axis="y")

plt.tight_layout()
plt.show()
