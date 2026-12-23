"""The trajectory cache: flights as sequences of frozen codes, and windows over them.

`build_traj.py` writes shards in a flat ragged layout -- every episode's frames
concatenated end to end, with `ep_start` and `ep_len` to cut them apart again.
That keeps the whole corpus as a handful of contiguous arrays, which is what
lets a 1.25M-frame cache be a slice rather than a file read.

`SequenceDataset` hands out fixed-length windows that never cross an episode
boundary.  Its horizon is settable because the training schedule grows it: a
window is `context + horizon` frames, and rebuilding the index when the horizon
changes is a couple of numpy ops, which is cheaper than dropping every episode
shorter than the longest window for the whole run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import unpack_masks

# what the model consumes, what evaluation consumes, and what neither needs
CODE_KEYS = ("u_rot", "mu_inv")
EVAL_KEYS = ("state", "lander_raw", "action", "reward", "area", "mask_centre", "visible")
EXTRA_KEYS = ("sigma_rot", "logvar_inv")

PER_EP = ("ep_start", "ep_len", "ep_idx", "ep_seed", "ep_policy", "ep_terminated",
          "ep_drift", "ep_nmask", "ep_mask_start")


def load_traj_cache(root: str | Path, split: str, with_masks: bool = False,
                    with_extra: bool = False, max_episodes: int = 0) -> dict:
    """Concatenate a split's shards into one flat cache.

    f16 on disk, f32 in RAM: half the file for a quantity whose relative error
    lands three orders of magnitude below the encoder's own, and full precision
    for everything the loss touches.
    """
    root = Path(root)
    shards = sorted((root / split).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards in {root / split} -- run build_traj.py")

    # a v1 cache still carries a `centre` column.  Nothing reads it any more, so
    # it is simply not loaded: ignoring it costs nothing and needs no rebuild,
    # which is what lets the latent-only world model be trained on the v1 cache
    # first and the encoder change be attributed on its own.
    keys = CODE_KEYS + EVAL_KEYS + (EXTRA_KEYS if with_extra else ())
    flat = {k: [] for k in keys}
    per_ep = {k: [] for k in PER_EP}
    masks, n_frames, n_masks, n_eps = [], 0, 0, 0

    for path in shards:
        with np.load(path) as z:
            n = len(z["ep_len"])
            take = n if not max_episodes else min(n, max_episodes - n_eps)
            if take <= 0:
                break
            cut = int(z["ep_start"][take - 1] + z["ep_len"][take - 1]) if take < n else None
            for k in keys:
                flat[k].append(z[k][:cut])
            for k in PER_EP:
                per_ep[k].append(z[k][:take])
            # offsets are shard-local; rebase them onto the growing flat arrays
            per_ep["ep_start"][-1] = per_ep["ep_start"][-1] + n_frames
            if with_masks and "masks" in z:
                mcut = int(per_ep["ep_nmask"][-1].sum())
                masks.append(z["masks"][:mcut])
                per_ep["ep_mask_start"][-1] = np.where(
                    per_ep["ep_nmask"][-1] > 0, per_ep["ep_mask_start"][-1] + n_masks, -1)
                n_masks += mcut
            else:
                per_ep["ep_nmask"][-1] = np.zeros_like(per_ep["ep_nmask"][-1])
                per_ep["ep_mask_start"][-1] = np.full_like(per_ep["ep_mask_start"][-1], -1)
            n_frames += int(per_ep["ep_len"][-1].sum())
            n_eps += take

    cache = {k: np.concatenate(v).astype(np.float32 if v[0].dtype == np.float16 else v[0].dtype)
             for k, v in flat.items()}
    cache.update({k: np.concatenate(v) for k, v in per_ep.items()})
    if masks:
        cache["masks"] = np.concatenate(masks)
    cache["n_frames"], cache["n_episodes"], cache["split"] = n_frames, n_eps, split
    return cache


def frame_episode(cache: dict) -> np.ndarray:
    """Flat frame index -> which episode it belongs to."""
    return np.repeat(np.arange(len(cache["ep_len"])), cache["ep_len"])


def frame_masks(cache: dict, idx: np.ndarray, hw: tuple[int, int],
                f2e: np.ndarray | None = None):
    """Silhouettes for arbitrary flat frame indices, plus which of them exist.

    Masks are stored for a subset of flights, so this returns a `have` flag
    rather than pretending: evaluation scores IoU on the frames it has and says
    how many those were.
    """
    if "masks" not in cache:
        return None, np.zeros(len(idx), bool)
    f2e = frame_episode(cache) if f2e is None else f2e
    e = f2e[idx]
    base = cache["ep_mask_start"][e]
    have = base >= 0
    off = base[have] + (idx[have] - cache["ep_start"][e[have]])
    out = np.zeros((len(idx), *hw), bool)
    if have.any():
        out[have] = unpack_masks(cache["masks"][off][:, None], hw)[:, 0]
    return out, have


class SequenceDataset(Dataset):
    """Fixed-length windows into the flat cache, never crossing an episode.

    An item is `context + horizon` frames.  `action[t]` is the action taken *at*
    frame t, so it is what carries frame t to frame t+1; the final frame of an
    episode has no action and is marked with -1, which is clamped to noop and
    flagged rather than dropped, because the frame itself is still a real
    observation.
    """

    def __init__(self, cache: dict, context: int = 5, horizon: int = 15,
                 stride: int = 1, seed: int = 0, visible_context: bool = True):
        self.cache = cache
        self.stride = stride
        self.visible_context = visible_context
        self.rng = np.random.default_rng(seed)
        self._vis_cum = np.concatenate([[0], np.cumsum(cache["visible"].astype(np.int64))])
        self.set_horizon(context, horizon)

    def set_horizon(self, context: int, horizon: int) -> None:
        """Rebuild the window index.  Called by the horizon curriculum every ramp."""
        self.context, self.horizon = context, horizon
        self.length = context + horizon
        starts = []
        for s, n in zip(self.cache["ep_start"], self.cache["ep_len"]):
            room = n - self.length + 1
            if room > 0:
                starts.append(np.arange(s, s + room, self.stride))
        if not starts:
            raise ValueError(f"no episode reaches {self.length} frames")
        starts = np.concatenate(starts)
        self.n_candidates = len(starts)
        if self.visible_context:
            # the task is "predict the future of a flight we can currently see".
            # A window whose context contains a frame with no lander in it starts
            # the model from a code whose angle is meaningless, which is a broken
            # question rather than a hard one.  Targets inside the horizon may
            # still go invisible -- those steps are masked from the loss, and the
            # model has to roll through them either way.
            seen = self._vis_cum[starts + context] - self._vis_cum[starts]
            starts = starts[seen == context]
        self.starts = starts

    def __len__(self) -> int:
        return len(self.starts)

    def batch_at(self, idxs) -> dict:
        """Gather a whole batch with one fancy index.

        The cache is already contiguous in RAM, so a batch is `[B, L]` integers
        into flat arrays -- assembling it item by item and stacking afterwards
        costs more Python than the model costs GPU.
        """
        s = self.starts[np.asarray(idxs)]
        idx = s[:, None] + np.arange(self.length)[None, :]
        c = self.cache
        act = c["action"][idx].astype(np.int64)
        return {"u_rot": torch.from_numpy(c["u_rot"][idx]),
                "z_inv": torch.from_numpy(c["mu_inv"][idx]),
                "action": torch.from_numpy(np.maximum(act, 0)),
                "terminal": torch.from_numpy((act < 0).astype(np.float32)),
                "reward": torch.from_numpy(c["reward"][idx]),
                "state": torch.from_numpy(c["state"][idx]),
                "visible": torch.from_numpy(c["visible"][idx].astype(np.float32)),
                "mask_centre": torch.from_numpy(c["mask_centre"][idx])}

    def __getitems__(self, idxs) -> dict:
        return self.batch_at(idxs)

    def __getitem__(self, i: int) -> dict:
        s = int(self.starts[i])
        e = s + self.length
        c = self.cache
        act = c["action"][s:e].astype(np.int64)
        item = {
            "u_rot": torch.from_numpy(c["u_rot"][s:e]),
            "z_inv": torch.from_numpy(c["mu_inv"][s:e]),
            "action": torch.from_numpy(np.maximum(act, 0)),
            "terminal": torch.from_numpy((act < 0).astype(np.float32)),
            "reward": torch.from_numpy(c["reward"][s:e]),
            "state": torch.from_numpy(c["state"][s:e]),
            # the loss is masked by this: on a frame where the lander is off
            # screen the crop tower reads noise and the code's angle is ~85 deg
            # wrong, so asking the model to predict it is asking for noise
            "visible": torch.from_numpy(c["visible"][s:e].astype(np.float32)),
            "mask_centre": torch.from_numpy(c["mask_centre"][s:e]),
        }
        return item


def collate(batch) -> dict:
    """Pass a `__getitems__` batch straight through; stack a list of items."""
    if isinstance(batch, dict):
        return batch
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


# --------------------------------------------------------------------------- #
# the absolute-angle readout's one fitted quantity
# --------------------------------------------------------------------------- #
def fit_phase(cache: dict, freqs, max_frames: int = 200_000, seed: int = 0) -> np.ndarray:
    """Per-block phase offset, fitted on the split handed in.

    The rotation code is `(cos(f*theta + phi), sin(f*theta + phi))` -- the encoder
    was only ever trained on `dtheta`, so it pins the angle up to one offset per
    block, and reading an *absolute* angle needs that offset supplied from
    somewhere.  It is the only fitted number anywhere in the readout.

    Fit it on **train** and never on the frames being scored, or the readout
    confirms itself.  Invisible frames are excluded: with no lander on screen the
    crop tower reads noise, and the ~5% of such frames carry an 85 deg angle error
    that would drag the offset with them.

    This is the same estimator `evaluate.py` applies to the pairs cache, pointed
    at the trajectory cache instead, which has two orders of magnitude more frames
    and needs no second dataset to exist.
    """
    vis = cache["visible"].astype(bool)
    idx = np.flatnonzero(vis)
    if len(idx) > max_frames:
        idx = np.random.default_rng(seed).choice(idx, max_frames, replace=False)

    g = len(freqs)
    v = cache["u_rot"][idx].reshape(-1, g, 2)
    code_ang = np.arctan2(v[..., 1], v[..., 0])                      # [N, G]
    theta = cache["state"][idx, 4]                                   # ANGLE_IDX
    d = code_ang - theta[:, None] * np.asarray(freqs)[None, :]
    d = (d + np.pi) % (2 * np.pi) - np.pi
    # circular mean: a phase is a direction, and averaging it as a number would
    # put an offset near +-pi in entirely the wrong place
    return np.arctan2(np.sin(d).mean(0), np.cos(d).mean(0))
