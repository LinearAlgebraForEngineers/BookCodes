
import numpy as np

N = 16
n = np.arange(N)

x = np.sin(2*np.pi*n/N) + 0.5*(n >= 8)

# Unitary DFT
X = np.fft.fft(x) / np.sqrt(N)

# Normalized Hadamard transform
from scipy.linalg import hadamard
H = hadamard(N) / np.sqrt(N)
XH = H @ x

# First-level Haar transform
a = (x[0::2] + x[1::2]) / np.sqrt(2)
d = (x[0::2] - x[1::2]) / np.sqrt(2)
cHaar = np.concatenate((a, d))
