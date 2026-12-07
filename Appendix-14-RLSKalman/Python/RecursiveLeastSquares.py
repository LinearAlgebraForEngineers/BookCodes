
import numpy as np
import matplotlib.pyplot as plt

# True model parameters
a_true = 2.0
b_true = 1.0

# Generate measurements
N = 100
x = np.linspace(0, 10, N)
sigma = 0.5

rng = np.random.default_rng(1)
y = a_true * x + b_true + sigma * rng.standard_normal(N)

# Initialize RLS
theta = np.zeros(2)
P = 1000.0 * np.eye(2)

theta_history = np.zeros((2, N))

# Recursive estimation
for k in range(N):
    phi = np.array([x[k], 1.0])

    K = P @ phi / (1.0 + phi @ P @ phi)
    innovation = y[k] - phi @ theta

    theta = theta + K * innovation
    P = (np.eye(2) - np.outer(K, phi)) @ P

    theta_history[:, k] = theta

# Display final estimates
print("True slope:", a_true)
print("Estimated slope:", theta[0])
print("True intercept:", b_true)
print("Estimated intercept:", theta[1])

# Plot measurements and estimated model
plt.figure()
plt.plot(x, y, 'o')
plt.plot(x, a_true*x + b_true, linewidth=2)
plt.plot(x, theta[0]*x + theta[1], '--', linewidth=2)
plt.xlabel('x')
plt.ylabel('y')
plt.legend(['Measurements', 'True model', 'RLS estimate'])
plt.title('Recursive Least Squares: Straight-Line Estimation')
plt.grid(True)

# Plot convergence of the slope estimate
plt.figure()
plt.plot(np.arange(1, N+1), theta_history[0, :], linewidth=2)
plt.plot(np.arange(1, N+1),
         a_true*np.ones(N), '--', linewidth=2)
plt.xlabel('Measurement number')
plt.ylabel('Slope estimate')
plt.legend(['Estimated slope', 'True slope'])
plt.title('RLS Convergence')
plt.grid(True)

plt.show()
