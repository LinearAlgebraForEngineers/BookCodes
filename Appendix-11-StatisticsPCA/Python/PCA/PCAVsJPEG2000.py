
# ============================================================
# Image compression comparison: PCA versus JPEG 2000
#
# PCA ranks:
#   k = 15, 7, 2
#
# The original image is used at its native resolution.
# JPEG 2000 reconstructions are selected to have approximately
# the same PSNR as the corresponding PCA reconstructions.
#
# PCA storage assumes double-precision coefficients.
# JPEG 2000 storage uses actual encoded file sizes.
#
# Figures:
#   Figure 1: PCA and JPEG 2000 reconstructions
#   Figure 2: Compression ratio comparison
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, features


# ============================================================
# Auxiliary functions
# ============================================================

def calculate_psnr(I, Irec):
    """Calculate PSNR for images with intensities in [0,1]."""
    mse = np.mean((I - Irec)**2)

    if mse == 0:
        return np.inf

    return 10 * np.log10(1.0 / mse)


def calculate_relative_error(I, Irec):
    """Relative Frobenius norm of the reconstruction error."""
    return (
        np.linalg.norm(I - Irec, ord="fro")
        / np.linalg.norm(I, ord="fro")
    )


def save_jpeg2000(image, filename, ratio):
    """Save an image using lossy JPEG 2000 compression."""
    image.save(
        filename,
        format="JPEG2000",
        irreversible=True,
        quality_mode="rates",
        quality_layers=[float(ratio)]
    )


# ============================================================
# 1. Load original image (native resolution)
# ============================================================

image_file = "cameraman.tif"

if not os.path.exists(image_file):
    raise FileNotFoundError(
        f"Image '{image_file}' not found. "
        "Place cameraman.tif in the working directory."
    )

# Check JPEG 2000 support in Pillow
if not features.check("jpg_2000"):
    raise RuntimeError(
        "JPEG 2000 support is not available in this Pillow installation. "
        "Install a Pillow build with OpenJPEG support."
    )

# Read grayscale image
I_original = Image.open(image_file).convert("L")

# Convert to double precision, normalized to [0,1]
I_uint8 = np.asarray(I_original, dtype=np.uint8)
I = I_uint8.astype(np.float64) / 255.0

m, n = I.shape
num_pixels = m * n

# Original image size: uncompressed 8-bit grayscale
original_bytes = num_pixels

print(f"Original image size: {m} x {n} pixels")

output_dir = "compression_results"
os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 2. Compute SVD
# ============================================================

mu = np.mean(I, axis=0)

X = I - mu

# Economy SVD
U, s, Vh = np.linalg.svd(X, full_matrices=False)


# ============================================================
# 3. PCA: generate reconstructions for selected ranks
# ============================================================

selected_k = [15, 7, 2]

num_targets = len(selected_k)

pca_images = []

pca_cr = np.zeros(num_targets)
pca_psnr = np.zeros(num_targets)
pca_error = np.zeros(num_targets)
pca_bytes = np.zeros(num_targets)

for i, k in enumerate(selected_k):

    # Rank-k reconstruction
    Xrec = (U[:, :k] * s[:k]) @ Vh[:k, :]

    Ipca = Xrec + mu

    # Clip intensities to valid display range
    Ipca = np.clip(Ipca, 0, 1)

    pca_images.append(Ipca)

    # PCA storage model:
    # mean vector + U + singular values + V
    stored_values = n + k * (m + n + 1)

    # Double precision: 8 bytes per coefficient
    compressed_bytes = 8 * stored_values

    pca_bytes[i] = compressed_bytes

    pca_cr[i] = original_bytes / compressed_bytes

    # Reconstruction quality
    pca_psnr[i] = calculate_psnr(I, Ipca)

    pca_error[i] = calculate_relative_error(I, Ipca)


# ============================================================
# 4. JPEG 2000: generate candidate reconstructions
# ============================================================

candidate_ratios = range(1, 101)

num_candidates = len(candidate_ratios)

jp2_psnr_all = np.zeros(num_candidates)
jp2_cr_all = np.zeros(num_candidates)
jp2_error_all = np.zeros(num_candidates)
jp2_bytes_all = np.zeros(num_candidates)

jp2_images_all = []

temp_jp2_file = os.path.join(output_dir, "temp.jp2")

original_pil = Image.fromarray(I_uint8, mode="L")

for j, r in enumerate(candidate_ratios):

    # Compress using JPEG 2000
    save_jpeg2000(original_pil, temp_jp2_file, r)

    # Read reconstructed image
    Ijp2_pil = Image.open(temp_jp2_file).convert("L")

    Ijp2 = np.asarray(
        Ijp2_pil,
        dtype=np.float64
    ) / 255.0

    # Actual encoded file size
    compressed_bytes = os.path.getsize(temp_jp2_file)

    jp2_bytes_all[j] = compressed_bytes

    jp2_cr_all[j] = original_bytes / compressed_bytes

    # Reconstruction quality
    jp2_psnr_all[j] = calculate_psnr(I, Ijp2)

    jp2_error_all[j] = calculate_relative_error(I, Ijp2)

    jp2_images_all.append(Ijp2)


# ============================================================
# 5. Match JPEG 2000 quality to PCA quality
# ============================================================

jp2_images = []

jp2_ratio = np.zeros(num_targets)
jp2_cr = np.zeros(num_targets)
jp2_psnr = np.zeros(num_targets)
jp2_error = np.zeros(num_targets)
jp2_bytes = np.zeros(num_targets)

jp2_quality_difference = np.zeros(num_targets)

candidate_ratios_array = np.array(list(candidate_ratios))

for i in range(num_targets):

    # Find JPEG 2000 candidate with closest PSNR to PCA
    idx = np.argmin(
        np.abs(jp2_psnr_all - pca_psnr[i])
    )

    jp2_ratio[i] = candidate_ratios_array[idx]

    jp2_images.append(jp2_images_all[idx])

    jp2_cr[i] = jp2_cr_all[idx]
    jp2_psnr[i] = jp2_psnr_all[idx]
    jp2_error[i] = jp2_error_all[idx]
    jp2_bytes[i] = jp2_bytes_all[idx]

    jp2_quality_difference[i] = (
        jp2_psnr[i] - pca_psnr[i]
    )

    # Save selected JPEG 2000 reconstruction
    filename = f"JPEG2000_match_k_{selected_k[i]:02d}.jp2"

    output_file = os.path.join(output_dir, filename)

    save_jpeg2000(
        original_pil,
        output_file,
        jp2_ratio[i]
    )


# ============================================================
# 6. Figure 1: Display PCA and JPEG 2000 reconstructions
# ============================================================

fig, axes = plt.subplots(
    num_targets,
    2,
    figsize=(8.5, 6.5)
)

fig.suptitle(
    "PCA versus JPEG 2000",
    fontsize=13
)

for i in range(num_targets):

    # PCA reconstruction
    axes[i, 0].imshow(
        pca_images[i],
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 0].set_title(
        f"PCA: k={selected_k[i]}, "
        f"PSNR={pca_psnr[i]:.2f} dB",
        fontsize=10
    )

    axes[i, 0].axis("off")

    # JPEG 2000 reconstruction
    axes[i, 1].imshow(
        jp2_images[i],
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 1].set_title(
        f"JPEG 2000: R={jp2_ratio[i]:.0f}, "
        f"PSNR={jp2_psnr[i]:.2f} dB",
        fontsize=10
    )

    axes[i, 1].axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# 7. Figure 2: Compare compression ratios as points
# ============================================================

fig, ax = plt.subplots(figsize=(7.5, 4.5))

ax.plot(
    selected_k,
    pca_cr,
    "o-",
    linewidth=1.5,
    markersize=8,
    label="PCA"
)

ax.plot(
    selected_k,
    jp2_cr,
    "s-",
    linewidth=1.5,
    markersize=8,
    label="JPEG 2000"
)

ax.set_xlabel("PCA rank k")
ax.set_ylabel("Compression ratio")

ax.legend(loc="best")

ax.set_xticks(sorted(selected_k))
ax.invert_xaxis()

ax.grid(True)

ax.set_title(
    "Compression ratios at approximately equal PSNR"
)

plt.tight_layout()
plt.show()


# ============================================================
# 8. Calculate compression advantage
# ============================================================

compression_advantage = jp2_cr / pca_cr

compression_difference_percent = (
    100 * (jp2_cr - pca_cr) / pca_cr
)


# ============================================================
# 9. Numerical results
# ============================================================

Results = pd.DataFrame({

    "PCA_Rank": selected_k,

    "PCA_PSNR": pca_psnr,

    "JP2_PSNR": jp2_psnr,

    "PSNR_Difference": jp2_quality_difference,

    "PCA_CR": pca_cr,

    "JP2_CR": jp2_cr,

    "CR_Difference_Percent": compression_difference_percent,

    "PCA_Bytes": pca_bytes,

    "JP2_Bytes": jp2_bytes,

    "PCA_Error": pca_error,

    "JP2_Error": jp2_error

})

print("\nNumerical results:\n")
print(Results.to_string(index=False))


# ============================================================
# 10. Save results
# ============================================================

csv_file = os.path.join(
    output_dir,
    "matched_quality_results.csv"
)

Results.to_csv(csv_file, index=False)

print("\nComparison completed.")
print(f"Original image: {m} x {n} pixels")
print(f"Results saved in folder: {output_dir}")
print(f"CSV file: {csv_file}")
