import numpy as np

from shelf.classical import load_rgb, back_mask

name = "shelf_0263.jpg"
rgb = load_rgb(f"data/shelves/images/{name}")
back_share = back_mask(rgb).mean(axis=1)

median = np.median(rgb, axis=1)
norm = np.linalg.norm(median, axis=1) + 1e-6
k = np.einsum("hwc,hc->hw", rgb, median) / (norm ** 2)[:, None]
residual = np.linalg.norm(rgb - k[..., None] * median[:, None, :], axis=2) / norm[:, None]
uniform = ((residual < 0.12) & (k > 0.55) & (k < 1.2)).mean(axis=1)

print("y, back_share, uniform")
for y in range(0, 480, 8):
    print(y, round(float(back_share[y]), 2), round(float(uniform[y]), 2))