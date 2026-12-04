import numpy as np

y = np.random.randn(50000)

print(np.mean(y))
print(np.var(y, ddof=1))