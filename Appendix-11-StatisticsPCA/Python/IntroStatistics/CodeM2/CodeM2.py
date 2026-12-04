import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 20, 400)
f = 1 / (3 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - 10) / 3)**2)

plt.plot(x, f)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Normal distribution N(10, 3^2)')
plt.show()