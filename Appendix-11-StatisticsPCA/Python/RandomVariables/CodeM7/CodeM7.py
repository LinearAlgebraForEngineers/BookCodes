import numpy as np
import matplotlib.pyplot as plt

u1, u2 = 5, -2
sigma1, sigma2 = 10, 20
corr = 0.5

x = np.random.randn(100000)
y = np.random.randn(100000)

z1 = sigma1 * x + u1
z2 = sigma2 * (corr * x + np.sqrt(1 - corr**2) * y) + u2

nbins = 50

edges1 = np.linspace(z1.min(), z1.max(), nbins + 1)
edges2 = np.linspace(z2.min(), z2.max(), nbins + 1)

ar, _, _ = np.histogram2d(z1, z2, bins=[edges1, edges2])

Xc = (edges1[:-1] + edges1[1:]) / 2
Yc = (edges2[:-1] + edges2[1:]) / 2
X, Y = np.meshgrid(Xc, Yc)

fig1 = plt.figure(1)
ax = fig1.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, ar.T, cmap='viridis')

fig2 = plt.figure(2)
plt.contour(X, Y, ar.T)

plt.show()