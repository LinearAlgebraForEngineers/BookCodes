import numpy as np
import matplotlib.pyplot as plt

y = 10 + 3 * np.random.randn(50000)

y1 = y[(y >= 0) & (y <= 20)]

edges = np.linspace(-0.05, 20.05, 202)

plt.hist(y1, bins=edges)
plt.show()