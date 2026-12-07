
import numpy as np
import matplotlib.pyplot as plt

# Sampling interval and number of measurements
dt = 0.1
N = 200

# State transition matrix
F = np.array([[1.0, dt],
              [0.0, 1.0]])

# Measurement matrix
H = np.array([[1.0, 0.0]])

# Process-noise covariance
Q = np.array([[0.001, 0.0],
              [0.0,   0.01]])

# Measurement-noise variance
R = 0.25

# Initialize the filter
xhat = np.array([0.0, 0.0])
P = np.eye(2)

# Simulate the true motion
xtrue = np.zeros((2, N))
y = np.zeros(N)

xtrue[:, 0] = np.array([0.0, 1.0])

rng = np.random.default_rng(2)

for k in range(1, N):
    xtrue[:, k] = F @ xtrue[:, k-1]

# Generate noisy position measurements
y = xtrue[0, :] + np.sqrt(R) * rng.standard_normal(N)

# Store state estimates
xhat_history = np.zeros((2, N))

# Run the Kalman filter
for k in range(N):

    # Prediction
    xpred = F @ xhat
    Ppred = F @ P @ F.T + Q

    # Measurement update
    innovation = y[k] - (H @ xpred)[0]
    S = H @ Ppred @ H.T + R
    K = np.linalg.solve(S, H @ Ppred).T

    xhat = xpred + K[:, 0] * innovation

    # Joseph covariance update
    I = np.eye(2)
    P = ((I - K @ H) @ Ppred @ (I - K @ H).T
         + R * (K @ K.T))

    xhat_history[:, k] = xhat

# Plot position estimate
plt.figure()
plt.plot(np.arange(1, N+1), xtrue[0, :], linewidth=2)
plt.plot(np.arange(1, N+1), y, '.')
plt.plot(np.arange(1, N+1), xhat_history[0, :],
         '--', linewidth=2)
plt.xlabel('Sample')
plt.ylabel('Position')
plt.legend(['True position', 'Measurements', 'Kalman estimate'])
plt.title('Kalman Filter: Position Estimation')
plt.grid(True)

# Plot velocity estimate
plt.figure()
plt.plot(np.arange(1, N+1), xtrue[1, :], linewidth=2)
plt.plot(np.arange(1, N+1), xhat_history[1, :],
         '--', linewidth=2)
plt.xlabel('Sample')
plt.ylabel('Velocity')
plt.legend(['True velocity', 'Kalman estimate'])
plt.title('Kalman Filter: Velocity Estimation')
plt.grid(True)

plt.show()
