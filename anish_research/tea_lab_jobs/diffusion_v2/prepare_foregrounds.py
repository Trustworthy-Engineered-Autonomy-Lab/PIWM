import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.home() / "tea-lab-jobs"))
from v31_calibrated_composites import rgb8, mask_for_sprite, sprite

BASE = Path("/blue/iruchkin/anish.mannem/spatial_comparison")
DATA = Path("/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz")
SPLIT = BASE / "baseline_final_recovery_01/split_indices.npz"
OUT = BASE / "diffusion_v2_foregrounds"
OUT.mkdir(parents=True, exist_ok=True)

SIZE = 48

def prepare(name, frames, states, indices):
    sprites, masks, poses, accepted = [], [], [], []
    skipped = {"invalid_mask": 0, "oversized": 0}

    for idx in indices:
        im = rgb8(frames[int(idx)])
        mask = mask_for_sprite(im)

        if mask is None:
            skipped["invalid_mask"] += 1
            continue

        fg, alpha, cx, cy = sprite(im, mask)
        h, w = alpha.shape

        if h > SIZE or w > SIZE:
            skipped["oversized"] += 1
            continue

        canvas = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        alpha_canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)

        y0 = (SIZE - h) // 2
        x0 = (SIZE - w) // 2

        canvas[y0:y0+h, x0:x0+w] = fg
        alpha_canvas[y0:y0+h, x0:x0+w] = (
            alpha * 255
        ).astype(np.uint8)

        sprites.append(canvas)
        masks.append(alpha_canvas)
        poses.append(states[int(idx), :3])
        accepted.append(int(idx))

    if not sprites:
        raise RuntimeError(f"No valid {name} sprites")

    path = OUT / f"{name}.npz"

    np.savez_compressed(
        path,
        sprites=np.stack(sprites),
        masks=np.stack(masks),
        states=np.asarray(poses, dtype=np.float32),
        indices=np.asarray(accepted, dtype=np.int64),
    )

    print(
        f"{name}: accepted={len(accepted)}, "
        f"skipped={skipped}, saved={path}",
        flush=True,
    )

with np.load(SPLIT) as s:
    splits = {
        "train": s["train"].copy(),
        "val": s["val"].copy(),
    }

with np.load(DATA) as d:
    frames = d["frame"]
    states = d["state"]

    for name, indices in splits.items():
        prepare(name, frames, states, indices)
