"""Frame-level dataset built from the LunarLander trajectory shards.

The raw dataset stores one .npz per episode with an `image` array of shape
[T, 96, 128, 3] and a `state` array of shape [T, 8].  Training here happens on
individual frames, so `build_frames.py` samples a fixed set of (episode, t)
pairs once and caches them; everything downstream reads that cache.

Episodes are split disjointly between train and val.  The terrain is resampled
per episode seed, so sharing an episode across the split would leak both the
terrain layout and near-duplicate neighbouring frames.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

STATE_KEYS = ["x", "y", "vx", "vy", "angle", "angular_vel", "leg1_contact", "leg2_contact"]
CONTINUOUS_IDX = [0, 1, 2, 3, 4, 5]
BINARY_IDX = [6, 7]
IMAGE_HW = (96, 128)


# --------------------------------------------------------------------------- #
# manifest / raw trajectory access
# --------------------------------------------------------------------------- #
@dataclass
class TrajRecord:
    idx: int
    path: str
    policy: str
    seed: int
    length: int


def read_manifest(root: str | Path) -> list[TrajRecord]:
    """Read manifest.jsonl and keep only the entries whose .npz exists on disk."""
    root = Path(root)
    records = []
    with open(root / "manifest.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            p = root / d["path"]
            if p.exists():
                records.append(
                    TrajRecord(
                        idx=int(d["idx"]),
                        path=d["path"],
                        policy=str(d.get("policy", "unknown")),
                        seed=int(d.get("seed", -1)),
                        length=int(d.get("length", 0)),
                    )
                )
    records.sort(key=lambda r: r.idx)
    return records


def split_episodes(
    records: list[TrajRecord], val_fraction: float, seed: int
) -> tuple[list[TrajRecord], list[TrajRecord]]:
    """Disjoint episode-level split."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    n_val = int(round(val_fraction * len(records)))
    val_ids = set(order[:n_val].tolist())
    train = [r for i, r in enumerate(records) if i not in val_ids]
    val = [r for i, r in enumerate(records) if i in val_ids]
    return train, val


# --------------------------------------------------------------------------- #
# cached frame files
# --------------------------------------------------------------------------- #
def load_frame_cache(path: str | Path) -> dict:
    """Load a cache written by build_frames.py.

    Returns a dict with:
      images  uint8   [N, K, 96, 128, 3]  (K stacked frames, index -1 is "now")
      states  float32 [N, K, 8]
      actions int64   [N, K]              action taken at that frame (-1 if terminal)
      traj    int64   [N]                 source episode index
      t       int64   [N]                 timestep of the current frame
      policy  int64   [N]                 controller id (see policy_names)
    """
    with np.load(path, allow_pickle=True) as z:
        out = {k: z[k] for k in z.files}
    out["policy_names"] = [str(s) for s in out["policy_names"]]
    return out


class FrameDataset(Dataset):
    """Frames for stage 1 (VAE).

    `flatten_stack=True` treats each of the K stacked frames as an independent
    training image, which is free extra data for the unsupervised stage.  Stage 2
    always consumes the stack as a unit, so it uses `flatten_stack=False`.
    """

    def __init__(self, cache: dict, flatten_stack: bool = True, augment_hflip: bool = False):
        images = cache["images"]  # [N, K, H, W, 3] uint8
        self.n, self.k = images.shape[0], images.shape[1]
        if flatten_stack:
            self.images = images.reshape(-1, *images.shape[2:])
            self.states = cache["states"].reshape(-1, cache["states"].shape[-1])
        else:
            self.images = images[:, -1]
            self.states = cache["states"][:, -1]
        self.augment_hflip = augment_hflip

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, i: int):
        img = self.images[i]
        if self.augment_hflip and np.random.rand() < 0.5:
            img = img[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
        return x


class StackDataset(Dataset):
    """(stack of frames, state at the last frame) pairs for stage 2."""

    def __init__(self, cache: dict):
        self.images = cache["images"]  # [N, K, H, W, 3]
        self.states = cache["states"]  # [N, K, 8]

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, i: int):
        imgs = torch.from_numpy(np.ascontiguousarray(self.images[i]))  # [K,H,W,3]
        x = imgs.permute(0, 3, 1, 2).float().div_(255.0)  # [K,3,H,W]
        y = torch.from_numpy(self.states[i][-1].astype(np.float32))  # [8]
        return x, y


# --------------------------------------------------------------------------- #
# target normalisation
# --------------------------------------------------------------------------- #
class StateNormalizer:
    """Standardises the 6 continuous state dims; leaves the 2 contact flags alone."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)

    @classmethod
    def fit(cls, states: np.ndarray) -> "StateNormalizer":
        s = states[:, CONTINUOUS_IDX]
        return cls(s.mean(0), s.std(0))

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        """[..., 8] raw -> [..., 6] standardised continuous part."""
        m = torch.as_tensor(self.mean, device=states.device)
        s = torch.as_tensor(self.std, device=states.device)
        return (states[..., CONTINUOUS_IDX] - m) / s

    def decode(self, normed: torch.Tensor) -> torch.Tensor:
        """[..., 6] standardised -> raw units."""
        m = torch.as_tensor(self.mean, device=normed.device)
        s = torch.as_tensor(self.std, device=normed.device)
        return normed * s + m

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, d: dict) -> "StateNormalizer":
        return cls(np.array(d["mean"], np.float32), np.array(d["std"], np.float32))
