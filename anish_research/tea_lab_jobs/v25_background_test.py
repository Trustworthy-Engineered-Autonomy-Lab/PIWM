from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation, distance_transform_edt

DATA = Path("/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz")
SPLIT = Path("/blue/iruchkin/anish.mannem/spatial_comparison/baseline_final_recovery_01/split_indices.npz")
OUT = Path("/blue/iruchkin/anish.mannem/spatial_comparison/v2_5_prototype")
OUT.mkdir(parents=True, exist_ok=True)

with np.load(SPLIT) as split:
    ids = split["val"][:8].copy()

with np.load(DATA) as data:
    images = data["frame"][ids].copy()

def make_mask(image):
    rgb = (np.clip(image[..., :3], 0, 1) * 255).astype(np.uint8)
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]

    mask = (b > 100) & (b > g + 20) & (r > 50) & (r < 220)

    if mask.sum() < 20:
        return np.zeros(mask.shape, dtype=bool)

    return binary_dilation(mask, iterations=4)

def restore(image, mask):
    if not mask.any() or mask.all():
        return image.copy()

    # Nearest unmasked pixel, as a simple baseline.
    _, nearest = distance_transform_edt(
        mask, return_indices=True
    )

    result = image.copy()
    result[mask] = image[
        nearest[0][mask],
        nearest[1][mask]
    ]
    return result

fig, axes = plt.subplots(8, 4, figsize=(15, 25))

for i, image in enumerate(images):
    image = image.astype(np.float32)
    if image.max() > 1:
        image = image / 255.0

    image = np.clip(image[..., :3], 0, 1)

    mask = make_mask(image)
    cleaned = restore(image, mask)
    difference = np.abs(cleaned - image)

    panels = [
        image,
        mask.astype(float),
        cleaned,
        np.clip(difference * 5, 0, 1)
    ]

    for j, panel in enumerate(panels):
        axes[i, j].imshow(
            panel,
            cmap="gray" if j == 1 else None,
            vmin=0 if j == 1 else None,
            vmax=1 if j == 1 else None,
            interpolation="nearest"
        )
        axes[i, j].axis("off")

        if i == 0:
            axes[i, j].set_title([
                "Original",
                "Removal mask",
                "Restored background",
                "Difference x5"
            ][j])

    print(
        f"Frame {i}: removed {mask.sum()} pixels",
        flush=True
    )

fig.tight_layout()
path = OUT / "background_restoration_test.png"
fig.savefig(path, dpi=180, bbox_inches="tight")
plt.close(fig)

print("Saved:", path, flush=True)
