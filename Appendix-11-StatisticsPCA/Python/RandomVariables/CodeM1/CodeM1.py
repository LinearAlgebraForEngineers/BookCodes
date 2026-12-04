import numpy as np
import matplotlib.pyplot as plt

y = np.random.randn(50000)

y1 = y[(y >= -2.95) & (y < 2.95)]

edges = np.linspace(-2.95, 2.95, 60)

plt.hist(y1, bins=edges)
plt.show()