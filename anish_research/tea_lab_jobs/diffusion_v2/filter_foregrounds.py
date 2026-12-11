from pathlib import Path
import numpy as np

base = Path("/blue/iruchkin/anish.mannem/spatial_comparison/diffusion_v2_foregrounds")

for name in ("train", "val"):
    with np.load(base / f"{name}.npz") as d:
        data = {k: d[k].copy() for k in d.files}

    rgb = data["sprites"].astype(np.int16)
    mask = data["masks"] > 0

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    # Detect yellow flag-like pixels within the extracted foreground.
    yellow = (
        (r > 100) &
        (g > 90) &
        (b < 110) &
        (r > b + 35) &
        (g > b + 30) &
        mask
    )

    contaminated = yellow.sum(axis=(1, 2)) >= 2
    keep = ~contaminated

    cleaned = {
        k: v[keep]
        for k, v in data.items()
    }

    out = base / f"{name}_filtered.npz"
    np.savez_compressed(out, **cleaned)

    print(
        f"{name}: original={len(keep)}, "
        f"removed={int(contaminated.sum())}, "
        f"retained={int(keep.sum())}, "
        f"saved={out}"
    )
