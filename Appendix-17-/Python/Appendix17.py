
import numpy as np
import matplotlib.pyplot as plt

# Control points
P0 = np.array([0.0, 0.0])
P1 = np.array([1.0, 2.0])
P2 = np.array([3.0, 2.0])
P3 = np.array([4.0, 0.0])

# Parameter values
t = np.linspace(0.0, 1.0, 200)

# Cubic Bezier curve
B = ((1-t)**3)[:,None] * P0 \
    + (3*(1-t)**2*t)[:,None] * P1 \
    + (3*(1-t)*t**2)[:,None] * P2 \
    + (t**3)[:,None] * P3

# Plot Bezier curve and control polygon
plt.plot(B[:,0], B[:,1], linewidth=2)

plt.plot([P0[0],P1[0],P2[0],P3[0]],
         [P0[1],P1[1],P2[1],P3[1]], 'o--')

plt.axis('equal')
plt.grid(True)
plt.xlabel('x')
plt.ylabel('y')
plt.legend(['Bezier curve','Control polygon'])
plt.title('Cubic Bezier Curve')

plt.show()
