import numpy as np
import matplotlib.pyplot as plt

# Generate two independent standard normal random variables
x = np.random.randn(50000)
y = np.random.randn(50000)

# Define the histogram bin edges (50 bins per dimension)
edges = np.linspace(-4, 4, 51)

# Compute the 2D histogram
ar, _, _ = np.histogram2d(x, y, bins=[edges, edges])

# Compute bin centers
centers = (edges[:-1] + edges[1:]) / 2

# Create coordinate grids
X, Y = np.meshgrid(centers, centers)

# Surface plot
fig1 = plt.figure()
ax1 = fig1.add_subplot(111, projection='3d')
ax1.plot_surface(X, Y, ar.T)
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Counts')
ax1.set_title('2D Histogram: Independent Standard Normal Variables')

# Contour plot
fig2 = plt.figure()
plt.contour(X, Y, ar.T)
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Contour Plot: Independent Standard Normal Variables')

plt.show()