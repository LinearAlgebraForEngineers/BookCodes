import numpy as np

y = 10 + 3 * np.random.randn(50000)

print(np.mean(y))
print(np.var(y, ddof=1))