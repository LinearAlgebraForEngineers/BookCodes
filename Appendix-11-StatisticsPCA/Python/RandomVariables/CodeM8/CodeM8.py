import numpy as np

u1, u2 = 5, -2
sigma1, sigma2 = 10, 20
corr = 0.5

x = np.random.randn(100000)
y = np.random.randn(100000)

z1 = sigma1 * x + u1
z2 = sigma2 * (corr * x + np.sqrt(1 - corr**2) * y) + u2

print(np.corrcoef(z1, z2))