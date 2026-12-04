import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-3, 3, 400)
f = 1 / np.sqrt(2 * np.pi) * np.exp(-0.5 * x**2)

plt.plot(x, f)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Standard normal distribution N(0,1)')
plt.show()