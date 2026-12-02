
import numpy as np

np.set_printoptions(precision=6, suppress=True)

nLink = 6

Ti = [None] * nLink

Ti[0] = np.eye(4)  # base to first link
Ti[1] = np.array([
    [1,  0,  0,   0],
    [0,  0,  1,   0],
    [0, -1,  0, 290],
    [0,  0,  0,   1]
])
Ti[2] = np.array([
    [1,  0,  0,    0],
    [0,  1,  0, -270],
    [0,  0,  1,    0],
    [0,  0,  0,    1]
])
Ti[3] = np.array([
    [0,  0,  1,   0],
    [1,  0,  0, -70],
    [0,  1,  0,   0],
    [0,  0,  0,   1]
])
Ti[4] = np.array([
    [1,  0,  0,   0],
    [0,  0,  1,   0],
    [0, -1,  0, 302],
    [0,  0,  0,   1]
])
Ti[5] = np.array([
    [1,  0,  0,   0],
    [0,  0, -1, -72],
    [0,  1,  0,   0],
    [0,  0,  0,   1]
])

T6_f = np.eye(4)  # last link to flange

theta = np.deg2rad([-10, -20, -30, -30, 50, -50])

# --------------------------------------------------
# Rotation matrices
# --------------------------------------------------

def Re1(alpha):
    return np.array([
        [1, 0, 0],
        [0, np.cos(alpha), -np.sin(alpha)],
        [0, np.sin(alpha),  np.cos(alpha)]
    ])

def Re2(beta):
    return np.array([
        [ np.cos(beta), 0, np.sin(beta)],
        [ 0,            1, 0           ],
        [-np.sin(beta), 0, np.cos(beta)]
    ])

def Re3(gamma):
    return np.array([
        [np.cos(gamma), -np.sin(gamma), 0],
        [np.sin(gamma),  np.cos(gamma), 0],
        [0,              0,             1]
    ])

# --------------------------------------------------
# Forward Kinematics
# --------------------------------------------------

def FKin(theta, Ti, T6_f, nLink):
    T = np.eye(4)

    for i in range(nLink):
        Rz = Re3(theta[i])

        T_theta = np.block([
            [Rz,              np.zeros((3, 1))],
            [np.zeros((1, 3)), np.array([[1]])]
        ])

        T = T @ Ti[i] @ T_theta

    T = T @ T6_f

    return T

# --------------------------------------------------
# Compute forward kinematics
# --------------------------------------------------

T = FKin(theta, Ti, T6_f, nLink)

print("T =")
print(T)

# --------------------------------------------------
# Orientation test (same as MATLAB)
# --------------------------------------------------

Rx = np.deg2rad(-85.94)
Ry = np.deg2rad(21.16)
Rz = np.deg2rad(-121.11)

R = Re3(Rz) @ Re2(Ry) @ Re1(Rx)

print("\nR =")
print(R)
################
#T =
#[[-0.481789  0.246606  0.840872 107.964502]
# [-0.798471  0.271775 -0.537199 -47.040083]
# [-0.361004 -0.930228  0.065970 824.807374]
# [ 0.        0.        0.        1.      ]]