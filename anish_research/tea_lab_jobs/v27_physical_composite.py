from pathlib import Path
import numpy as np
from scipy.ndimage import (
    binary_dilation, binary_closing,
    distance_transform_edt, label
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz"
SPLIT = "/blue/iruchkin/anish.mannem/spatial_comparison/baseline_final_recovery_01/split_indices.npz"
OUT = Path("/blue/iruchkin/anish.mannem/spatial_comparison/v2_5_prototype")
OUT.mkdir(parents=True, exist_ok=True)

# From the existing checker's X pixel-to-world calibration.
# V2.4 learned world-to-screen mapping.
W = np.array([
    [1.1102196, 0.0015192702],
    [0.00071605487, -1.1165155]
], dtype=np.float64)

B = np.array([-0.00523388, 0.47027433], dtype=np.float64)

THETA_BIAS = 0.1244991347193718

def world_to_pixel(x, y):
    xy = np.tanh(W @ np.array([x, y]) + B)
    return np.array([
        (xy[0] + 1) * 64 - 0.5,
        (xy[1] + 1) * 48 - 0.5
    ])

with np.load(SPLIT) as s:
    ids = s["val"].copy()

with np.load(DATA) as d:
    frames = d["frame"][ids].copy()
    states = d["state"][ids, :3].copy()

if frames.dtype == np.uint8:
    frames = frames.astype(np.float32) / 255.0
else:
    frames = frames.astype(np.float32)
    if frames.max() > 1:
        frames /= 255.0

frames = np.clip(frames[..., :3], 0, 1)

def get_mask(im):
    rgb = (im * 255).astype(np.uint8)
    r, g, b = [rgb[..., k].astype(np.int16) for k in range(3)]

    purple = (b > 100) & (b > g + 20) & (r > 50) & (r < 220)

    components, count = label(purple)
    if count == 0:
        return None

    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    chosen = np.argmax(sizes)

    if sizes[chosen] < 20:
        return None

    core = components == chosen
    yy, xx = np.where(core)

    # Avoid cropped landers and landers too close to terrain.
    if (
        xx.min() < 18 or xx.max() >= im.shape[1] - 18
        or yy.min() < 18 or yy.max() >= im.shape[0] - 18
    ):
        return None

    # Capture nearby red/colored details as well as the purple body.
    nearby = binary_dilation(core, iterations=5)
    colored = (
        ((r > 45) | (g > 45) | (b > 45))
        & (np.maximum.reduce([r, g, b])
           - np.minimum.reduce([r, g, b]) > 18)
    )

    mask = core | (nearby & colored)
    mask = binary_closing(mask, iterations=1)
    mask = binary_dilation(mask, iterations=4)

    # Reject samples where the expanded mask touches terrain.
    if np.any(mask & (im[..., 0] > 0.90) & (im[..., 1] > 0.90)):
        return None

    return mask

def restore(im, mask):
    _, indices = distance_transform_edt(mask, return_indices=True)
    cleaned = im.copy()

    # Restore pixels using nearby unmasked background.
    cleaned[mask] = im[indices[0][mask], indices[1][mask]]

    # Preserve the terrain and landing flags.
    return cleaned

def sprite_from_image(im, mask):
    yy, xx = np.where(mask)
    y0, y1 = yy.min(), yy.max() + 1
    x0, x1 = xx.min(), xx.max() + 1

    sprite = im[y0:y1, x0:x1].copy()
    alpha = mask[y0:y1, x0:x1].astype(np.float32)

    cx = (x0 + x1 - 1) / 2
    cy = (y0 + y1 - 1) / 2
    return sprite, alpha, cx, cy

def paste(background, sprite, alpha, cx, cy):
    result = background.copy()
    h, w = alpha.shape
    H, W = background.shape[:2]

    x0 = int(round(cx - (w - 1) / 2))
    y0 = int(round(cy - (h - 1) / 2))

    xa, xb = max(0, x0), min(W, x0 + w)
    ya, yb = max(0, y0), min(H, y0 + h)

    if xa >= xb or ya >= yb:
        return result

    sx, sy = xa - x0, ya - y0
    a = alpha[sy:sy + yb - ya, sx:sx + xb - xa, None]
    fg = sprite[sy:sy + yb - ya, sx:sx + xb - xa]

    result[ya:yb, xa:xb] = (
        result[ya:yb, xa:xb] * (1 - a) + fg * a
    )
    return result

selected = []
for i, im in enumerate(frames):
    mask = get_mask(im)
    if mask is not None:
        selected.append((int(ids[i]), im, mask, states[i]))
    if len(selected) == 8:
        break

if not selected:
    raise RuntimeError("No suitable fully visible landers found.")

print(f"Selected {len(selected)} frames:", [x[0] for x in selected], flush=True)
print("Using V2.4 state-dependent XY geometry", flush=True)

fig, axes = plt.subplots(len(selected), 5,
                         figsize=(17, 3.2 * len(selected)),
                         squeeze=False)

titles = [
    "Original", "Clean background",
    "Move left", "Move right", "Rotate +90°"
]

for row, (idx, im, mask, state) in enumerate(selected):
    bg = restore(im, mask)
    sprite, alpha, cx, cy = sprite_from_image(im, mask)

    x, y, theta = map(float, state)

    source = world_to_pixel(x, y)
    left = world_to_pixel(x - 0.3, y)
    right = world_to_pixel(x + 0.3, y)

    delta_left = left - source
    delta_right = right - source

    rotated_sprite = np.rot90(sprite, k=-1)
    rotated_alpha = np.rot90(alpha, k=-1)

    panels = [
        im,
        bg,
        paste(
            bg, sprite, alpha,
            cx + delta_left[0],
            cy + delta_left[1]
        ),
        paste(
            bg, sprite, alpha,
            cx + delta_right[0],
            cy + delta_right[1]
        ),
        paste(
            bg, rotated_sprite, rotated_alpha,
            cx, cy
        )
    ]

    for col, panel in enumerate(panels):
        axes[row, col].imshow(panel, interpolation="nearest")
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(titles[col])
        if col == 0:
            axes[row, col].set_ylabel(str(idx))

fig.tight_layout()
path = OUT / "v27_physical_composite.png"
fig.savefig(path, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", path, flush=True)
