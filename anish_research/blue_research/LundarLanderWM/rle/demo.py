"""Shared machinery for the demos: the zoom that makes a 20-pixel lander visible,
and a renderer that can put the simulator at an arbitrary angle on demand.

The lander spans ~20 px of a 192x128 frame, so every demo here zooms a fixed
window around it and upsamples nearest-neighbour: the model's own pixels at the
model's own resolution, only bigger.  Nothing is interpolated, and the window is
a function of *position*, which the intervention holds fixed -- a window that
chased the lander would hide exactly the thing being tested.

This is a display crop, drawn on the 128x192 frame, and has nothing to do with
the 96x96 native-resolution crop the encoder reads orientation off.  That one is
cut by `rle/render.py` and lives in the cache.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rle.models import RotEquivVAE

CROP = 56          # pixels of the source frame kept around the lander
INK = "#22262b"
MUTED = "#6b7280"
ZOOM_BOX = "#ffd166"


# --------------------------------------------------------------------------- #
# model / tensor plumbing
# --------------------------------------------------------------------------- #
def load_model(ckpt_path: str | Path, device):
    """Build the encoder a checkpoint describes and load it.

    A v1 checkpoint carries `to_centre` -- the localiser v2 deletes -- so the
    localiser branch is switched on by what is actually in the state dict rather
    than by a flag someone has to remember to pass.  That keeps the archived v1
    encoder loadable, which is what the v1-vs-v2 probes are read against.
    """
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    localise = cfg.get("localise", "to_centre.weight" in ckpt["model"])
    # .get for the keys added after some checkpoints were written; the defaults
    # match what those runs actually used
    model = RotEquivVAE(inv_dim=cfg["inv_dim"], rot_freqs=tuple(cfg["rot_freqs"]),
                        base=cfg.get("base", 32), depth=cfg["depth"], head_ch=cfg["head_ch"],
                        in_hw=tuple(cfg["in_hw"]), use_coords=cfg.get("use_coords", True),
                        mask_head=cfg["mask_head"], crop=cfg.get("crop", 96),
                        crop_base=cfg.get("crop_base", 32),
                        crop_depth=cfg.get("crop_depth", 4),
                        localise=localise).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def to_t(arr: np.ndarray, device) -> torch.Tensor:
    """[..., H, W, 3] uint8 -> [B, 3, H, W] float in [0, 1]."""
    a = np.ascontiguousarray(arr)
    if a.ndim == 3:
        a = a[None]
    return torch.from_numpy(a).permute(0, 3, 1, 2).float().div_(255.).to(device)


def wrap_rad(a):
    """Wrap to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def load_phase(ckpt_path: str | Path, n_blocks: int):
    """The per-block phase offset `evaluate.py` fitted on the *train* split.

    The rotation block is only pinned up to a global phase, so an absolute-angle
    readout needs one offset per block.  Fitting it here, on the frames being
    shown, would make the live readout self-confirming; reading it back from the
    report keeps it a readout of something fitted elsewhere.  Returns None if no
    report has been written, and the caller says so rather than faking it.
    """
    import json

    report = Path(ckpt_path).parent / "eval" / "report.json"
    if not report.exists():
        return None
    phase = json.load(open(report)).get("phase")
    return np.asarray(phase, np.float64) if phase and len(phase) == n_blocks else None


def code_angle(u_rot: np.ndarray, freqs, phase: np.ndarray) -> float:
    """The angle read off the rotation block, combining the frequency-1 blocks.

    Only frequency-1 blocks are unambiguous -- a block at frequency f folds the
    circle f times -- so the higher ones are precision, not an estimator, and
    are left out of the readout.  `phase` is the per-block offset fitted on the
    *train* split; the objective only ever saw a `dtheta`, so nothing here has
    been told an absolute angle.
    """
    v = np.asarray(u_rot).reshape(-1, 2)
    ones = [j for j, f in enumerate(freqs) if f == 1]
    if not ones:
        return float("nan")
    est = [wrap_rad(np.arctan2(v[j, 1], v[j, 0]) - phase[j]) for j in ones]
    return float(np.arctan2(np.sin(est).mean(), np.cos(est).mean()))


# --------------------------------------------------------------------------- #
# the crop
# --------------------------------------------------------------------------- #
def crop_box(centre_grid: np.ndarray, hw: tuple[int, int], size: int = CROP):
    """A `size`x`size` window centred on the lander, clamped inside the frame.

    `centre_grid` is the silhouette centroid in the [-1, 1] coordinates the
    localiser and `grid_sample` both use.
    """
    h, w = hw
    cx = (float(centre_grid[0]) + 1) / 2 * w
    cy = (float(centre_grid[1]) + 1) / 2 * h
    x0 = int(round(cx - size / 2)); y0 = int(round(cy - size / 2))
    x0 = min(max(x0, 0), w - size); y0 = min(max(y0, 0), h - size)
    return x0, y0, size


def cut(img: np.ndarray, box) -> np.ndarray:
    x0, y0, s = box
    return img[y0:y0 + s, x0:x0 + s]


def show(ax, img, box=None, zoom=False):
    """imshow with the axis furniture off; nearest, so no pixel is invented."""
    ax.imshow(np.asarray(img).clip(0, 1) if np.asarray(img).dtype != np.uint8 else img,
              interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d5d8dd"); side.set_linewidth(0.6)
    if box is not None:
        import matplotlib.patches as mp
        x0, y0, s = box
        ax.add_patch(mp.Rectangle((x0 - 0.5, y0 - 0.5), s, s, fill=False,
                                  ec=ZOOM_BOX, lw=1.1))
    if zoom:
        for side in ax.spines.values():
            side.set_color(ZOOM_BOX); side.set_linewidth(0.9)


def iou(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = np.asarray(pred, bool), np.asarray(true, bool)
    union = (p | t).sum()
    return float((p & t).sum() / union) if union else 1.0
