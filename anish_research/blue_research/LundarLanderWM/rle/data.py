"""Episode bookkeeping and silhouettes -- what both caches are built out of.

The trajectory manifest, the episode-level split, and the mask codec live here
because they are upstream of every cache: `build_traj.py` reads flights through
`read_manifest`, cuts them with `split_episodes`, and stores their silhouettes
through `pack_masks`.

The pairs cache itself -- `load_cache` and the two datasets over it -- lives at
the bottom of this file, because `build_pairs.py` writes it and `train.py`,
`evaluate.py` and the probes all read it.

`split_episodes` is the load-bearing one.  Terrain is regenerated from the
episode seed, so a *single* shared episode leaks an entire scene across the
split; splitting at the episode level is what keeps the world model's validation
flights ones the frozen encoder never saw either.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

STATE_KEYS = ["x", "y", "vx", "vy", "angle", "angular_vel", "leg1_contact", "leg2_contact"]
ANGLE_IDX = 4


# --------------------------------------------------------------------------- #
# raw trajectory manifest
# --------------------------------------------------------------------------- #
@dataclass
class TrajRecord:
    idx: int
    path: str
    policy: str
    seed: int
    length: int


def read_manifest(root: str | Path) -> list[TrajRecord]:
    root = Path(root)
    records = []
    with open(root / "manifest.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if (root / d["path"]).exists():
                records.append(TrajRecord(int(d["idx"]), d["path"], str(d.get("policy", "unknown")),
                                          int(d.get("seed", -1)), int(d.get("length", 0))))
    records.sort(key=lambda r: r.idx)
    return records


def split_episodes(records: list[TrajRecord], val_fraction: float, seed: int):
    """Disjoint at the episode level: terrain is regenerated from the episode
    seed, so a shared episode would leak the whole scene across the split."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    n_val = int(round(val_fraction * len(records)))
    val_ids = set(order[:n_val].tolist())
    train = [r for i, r in enumerate(records) if i not in val_ids]
    val = [r for i, r in enumerate(records) if i in val_ids]
    return train, val


# --------------------------------------------------------------------------- #
# cache io
# --------------------------------------------------------------------------- #
def pack_masks(masks: np.ndarray) -> np.ndarray:
    """[N, M, H, W] bool -> [N, M, ceil(H*W/8)] uint8 (8x smaller on disk and in RAM)."""
    n, m, h, w = masks.shape
    return np.packbits(masks.reshape(n * m, h * w), axis=-1).reshape(n, m, -1)


def unpack_masks(packed: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    n, m, _ = packed.shape
    bits = np.unpackbits(packed.reshape(n * m, -1), axis=-1, count=h * w)
    return bits.reshape(n, m, h, w).astype(bool)


def mask_centroids(packed: np.ndarray, hw: tuple[int, int], min_px: int = 20,
                   chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Silhouette centroid in grid_sample coords, plus a visibility flag.

    Streamed in chunks because unpacking every mask at once would cost ~0.6 GiB
    of bool for a 6000-scene cache and only two numbers per mask survive.  A
    lander that is off-screen or clipped to a sliver has no meaningful centre or
    angle, so it is flagged instead of being given a bogus target -- ~2% of
    variants at 192x128.
    """
    h, w = hw
    n, m, _ = packed.shape
    centre = np.zeros((n, m, 2), np.float32)
    visible = np.zeros((n, m), bool)
    ys = np.arange(h, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        bits = unpack_masks(packed[lo:hi], hw).astype(np.float32)      # [c, M, H, W]
        area = bits.sum((2, 3))
        cy = (bits.sum(3) @ ys) / np.maximum(area, 1.0)
        cx = (bits.sum(2) @ xs) / np.maximum(area, 1.0)
        centre[lo:hi, :, 0] = cx / w * 2 - 1
        centre[lo:hi, :, 1] = cy / h * 2 - 1
        visible[lo:hi] = area >= min_px
    return centre, visible


# --------------------------------------------------------------------------- #
# the intervention cache: scenes, their variants, and pairs over them
# --------------------------------------------------------------------------- #
def load_cache(path: str | Path, with_centroids: bool = True) -> dict:
    """Read one split of `build_pairs.py`'s output into RAM.

    Everything stays in the dtype it was written in -- `images` and `crops` are
    uint8, `masks` are packed bits -- because a 6000-scene split is 2.4 GiB as
    uint8 and would be ten times that as float.  Conversion happens per batch, on
    the way to the GPU.
    """
    path = Path(path)
    with np.load(path) as z:
        cache = {k: z[k] for k in z.files}
    cache["image_hw"] = tuple(int(v) for v in cache["images"].shape[2:4])
    cache["n_variants"] = int(cache["images"].shape[1])
    if with_centroids and "masks" in cache:
        # the centroid is no longer a training target -- v2 has no localiser --
        # but `visible` still is: a pair with no lander on screen carries no
        # information about rotation, and the equivariance term drops it
        cache["mask_centre"], cache["visible"] = mask_centroids(cache["masks"], cache["image_hw"])
    return cache


def visible_scenes(cache: dict, margin: float = 0.72) -> np.ndarray:
    """Scenes whose lander is on screen and clear of the border, in every variant.

    Only the figures use this.  A lander clipped by the frame edge trains fine but
    reads as a bug in a picture -- half a shape cannot look correctly rotated.
    """
    if "visible" not in cache:
        return np.arange(cache["images"].shape[0])
    ok = cache["visible"].all(1) & (np.abs(cache["mask_centre"]).max(-1) < margin).all(1)
    return np.flatnonzero(ok)


class VariantDataset(Dataset):
    """Every (scene, variant) as a flat sequence: the frame, its crop, its labels.

    This is the readout's dataset, not the objective's -- it hands out absolute
    angles, which `train.py` never sees.
    """

    def __init__(self, cache: dict):
        self.cache = cache
        self.n_scenes = int(cache["images"].shape[0])
        self.n_variants = int(cache["n_variants"])

    def __len__(self) -> int:
        return self.n_scenes * self.n_variants

    def __getitem__(self, i: int):
        s, v = divmod(i, self.n_variants)
        c = self.cache
        return (_frame(c["images"][s, v]), _frame(c["crops"][s, v]),
                torch.from_numpy(c["states"][s].copy()),
                torch.tensor(float(c["angles"][s, v])))


class PairDataset(Dataset):
    """Ordered pairs of variants of one scene -- the intervention, as a training item.

    An item is `(x_a, x_b)` plus the `dtheta` that carries one to the other: two
    renders of the *same* scene differing in exactly one factor.  Both orders of a
    pair appear across an epoch, so `x_b`'s frames get reconstructed in the steps
    where they play the `a` role and the third decoder pass is not needed.

    `deterministic` fixes one pair per scene for the validation curve, which
    should measure the model rather than a fresh draw of pairs.
    """

    def __init__(self, cache: dict, pairs_per_scene: int = 2, seed: int = 0,
                 deterministic: bool = False):
        self.cache = cache
        self.n_scenes = int(cache["images"].shape[0])
        self.n_variants = int(cache["n_variants"])
        if self.n_variants < 2:
            raise ValueError("a pairs cache needs at least 2 variants per scene")
        self.k = 1 if deterministic else pairs_per_scene
        self.deterministic = deterministic
        self.seed = seed
        self.hw = cache["image_hw"]

    def __len__(self) -> int:
        return self.n_scenes * self.k

    def _draw(self, i: int):
        """Which scene, and which two of its variants.

        Drawn from torch's RNG rather than a numpy one held on the dataset: with
        `num_workers > 0` the dataset is forked, so a numpy generator stored here
        would be *copied* and every worker would walk the same stream.  The
        DataLoader reseeds torch per worker and per epoch, which is the one
        source of randomness that is actually independent across them.
        """
        s, j = divmod(i, self.k)
        if self.deterministic:
            # variant 0 is the pose the physics produced; pairing it with 1 gives
            # every val scene the same, reproducible intervention
            return s, 0, 1
        m = self.n_variants
        a = int(torch.randint(m, ()))
        b = (a + 1 + int(torch.randint(m - 1, ()))) % m           # b != a, both orders reachable
        return s, a, b

    def __getitem__(self, i: int) -> dict:
        s, a, b = self._draw(i)
        c = self.cache
        masks = unpack_masks(c["masks"][s][None], self.hw)[0] if "masks" in c else None
        item = {
            "x_a": _frame(c["images"][s, a]), "x_b": _frame(c["images"][s, b]),
            "crop_a": _frame(c["crops"][s, a]), "crop_b": _frame(c["crops"][s, b]),
            "dtheta": torch.tensor(float(c["angles"][s, b] - c["angles"][s, a])),
        }
        if masks is not None:
            item["m_a"] = torch.from_numpy(masks[a][None].astype(np.float32))
            item["m_b"] = torch.from_numpy(masks[b][None].astype(np.float32))
        if "visible" in c:
            va, vb = float(c["visible"][s, a]), float(c["visible"][s, b])
            item["vis_a"], item["vis_b"] = torch.tensor(va), torch.tensor(vb)
            # the rotation contract needs *both* ends on screen to mean anything
            item["vis"] = torch.tensor(va * vb)
        return item


def _frame(arr: np.ndarray) -> torch.Tensor:
    """[H, W, 3] uint8 -> [3, H, W] float in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(255.0)
