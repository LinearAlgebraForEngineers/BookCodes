
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Least-squares intersection of lines
# --------------------------------------------------

def lineIntersect3D(pi, vi):

    dimension = pi.shape[0]
    nPoints = pi.shape[1]

    A = vi @ vi.T - nPoints * np.eye(dimension)

    B = np.sum(vi @ (vi.T * pi.T), axis=1) - np.sum(pi, axis=1)

    P_intersect = np.linalg.pinv(A) @ B

    distances = np.zeros(nPoints)

    for i in range(nPoints):
        ui = (P_intersect - pi[:, i]).T @ vi[:, i]

        distances[i] = np.linalg.norm(
            (P_intersect - pi[:, i]) - ui * vi[:, i]
        )

    return P_intersect, distances


# --------------------------------------------------
# Define four lines in 2D
# --------------------------------------------------

v = np.zeros((2, 4))

v[:, 0] = [1, 2]
v[:, 1] = [1, 0]
v[:, 2] = [1, 2.5]
v[:, 3] = [1, 0.1]

pi = np.zeros((2, 4))

pi[:, 0] = [0.6, 1.7]
pi[:, 1] = [0, 2]
pi[:, 2] = [-1.8, 1.5]
pi[:, 3] = [0, 1.5]


# --------------------------------------------------
# Normalize direction vectors
# --------------------------------------------------

for i in range(v.shape[1]):
    v[:, i] = v[:, i] / np.linalg.norm(v[:, i])


# --------------------------------------------------
# Compute least-squares intersection
# --------------------------------------------------

P_intersect, distances = lineIntersect3D(pi, v)


# --------------------------------------------------
# Plot the lines and intersection point
# --------------------------------------------------

plt.figure(figsize=(8, 6))
plt.axis("equal")

t = np.arange(-2, 2.1, 0.1)

for i in range(v.shape[1]):

    ri = pi[:, i].reshape(2, 1) + v[:, i].reshape(2, 1) * t

    plt.plot(ri[0, :], ri[1, :], "r-")

    # Mark the point defining each line
    plt.plot(pi[0, i], pi[1, i], "b.")

# Mark the least-squares intersection
plt.plot(P_intersect[0], P_intersect[1], "ko",
         label="Least-squares intersection")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Least-squares intersection of four lines in 2D")
plt.grid(True)
plt.legend()
plt.show()


# --------------------------------------------------
# Display numerical results
# --------------------------------------------------

print("P_intersect =")
print(P_intersect)

print("\nDistances =")
print(distances)
