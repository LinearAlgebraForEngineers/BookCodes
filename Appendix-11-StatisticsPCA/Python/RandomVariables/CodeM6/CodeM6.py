import numpy as np

# Generate two independent standard normal random variables
x = np.random.randn(50000)
y = np.random.randn(50000)

print(np.cov(x, y))