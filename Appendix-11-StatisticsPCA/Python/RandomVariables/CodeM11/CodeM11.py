import numpy as np

caract = np.array([
    [54, 23, 13],
    [57, 21, 15],
    [52, 22, 11],
    [50, 20, 10],
])

print(np.mean(caract, axis=0))
print(np.cov(caract, rowvar=False))