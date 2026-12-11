#!/usr/bin/env python
"""
vq.py -- Stage 1 of the extrinsic-discrete PIWM (Mao et al., Fig. 7)

Trains the vision encoder E_v, the codebook, and the vision decoder D_v as a VQ-VAE on raw
frames.  Stage 2 (extractor.py) freezes this model, encodes every frame to codebook indices
(the discrete latent z_t*) and trains the physical encoder E_p on top of them.

    python vq.py --inspect                              # print what is in the data dir and exit
    python vq.py --output_dir outputs/vq_lunar          # train (data_path defaults to train_v2)

Outputs (in --output_dir)
    best_model.pth / final_model.pth   weights + model_config + image_size + train/val/test split
    checkpoint_epoch_XXX.pth           periodic checkpoints
    train_log.csv                      per-epoch losses, perplexity, active codes, lr, resets
    recon_epoch_XXX.png                originals (top row) vs reconstructions (bottom row)

extractor.py imports load_data / make_split / load_vqvae / frames_to_tensor from this file,
so keep both scripts in the same directory.
"""

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

DEFAULT_DATA_PATH = '/blue/iruchkin/a.toshniwal/tea_lab/tea_lab/data/PIWM/dynamic/data/lunar/lunar_discrete/train'


# ============================================================================ data loading
# The loader is deliberately tolerant about the on-disk layout because train_v2 is a directory:
#   * a single .npz                                  -> keys are looked up by name
#   * a directory of .npz shards / episodes          -> concatenated per key, one episode id per file
#   * a directory of per-array .npy files            -> file stems are the keys
# Frames may be (N,H,W,C), (N,C,H,W) or (N,H,W); uint8 or float in [0,1] / [0,255].
# Override key names with --frame_key / --state_key / --action_key if auto-detection fails.

FRAME_KEYS = ('frame', 'frames', 'image', 'images', 'img', 'imgs', 'pixels', 'render', 'renders',
              'obs', 'observation', 'observations', 'x')
STATE_KEYS = ('state', 'states', 'physical_state', 'phys_state', 'gt_state', 'true_state',
              'obs', 'observation', 'observations', 'y')
ACTION_KEYS = ('action', 'actions', 'act', 'acts', 'a', 'u')
DONE_KEYS = ('done', 'dones', 'terminal', 'terminals', 'terminated', 'episode_end', 'ends')
EPISODE_KEYS = ('episode', 'episodes', 'episode_id', 'episode_ids', 'ep', 'ep_id',
                'traj', 'traj_id', 'trajectory')


def _natural_key(p):
    """episode_2 sorts before episode_10"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', p.name)]


def _find_data_files(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'{p} does not exist')
    if p.is_file():
        return [p]
    files = sorted(p.glob('*.npz'), key=_natural_key) + sorted(p.glob('*.npy'), key=_natural_key)
    if not files:
        files = sorted(p.rglob('*.npz'), key=_natural_key) + sorted(p.rglob('*.npy'), key=_natural_key)
    if not files:
        contents = [c.name for c in sorted(p.iterdir())][:40]
        raise FileNotFoundError(f'No .npz/.npy files under {p}. Directory contents: {contents}')
    return files


def _read_archive(f):
    """{name: array} for one .npz (all keys) or one .npy (file stem -> array)."""
    if f.suffix == '.npz':
        with np.load(f, allow_pickle=True) as d:
            return {k: d[k] for k in d.files}
    return {f.stem: np.load(f, allow_pickle=True)}


def load_raw_arrays(path):
    """Returns (arrays, shard_lengths). shard_lengths is {key: [len per shard]} when several .npz
    files were concatenated, otherwise None."""
    files = _find_data_files(path)
    npz = [f for f in files if f.suffix == '.npz']
    npy = [f for f in files if f.suffix == '.npy']
    if len(files) == 1:
        return _read_archive(files[0]), None
    if npz:
        if npy:
            print(f'[data] found both .npz and .npy files under {path}; '
                  f'using the {len(npz)} .npz files and ignoring the .npy files')
        shards = [_read_archive(f) for f in npz]
        keys = set(shards[0])
        for s in shards[1:]:
            keys &= set(s)
        arrays, lengths = {}, {}
        for k in sorted(keys):
            parts = [np.asarray(s[k]) for s in shards]
            if parts[0].dtype == object or parts[0].ndim == 0 or \
                    any(p.shape[1:] != parts[0].shape[1:] for p in parts):
                continue  # scalars / pickled objects / inconsistent shapes cannot be stacked
            arrays[k] = np.concatenate(parts, axis=0)
            lengths[k] = [len(p) for p in parts]
        names = [f.name for f in npz[:4]] + (['...'] if len(npz) > 4 else [])
        print(f'[data] concatenated {len(npz)} .npz shards {names}')
        return arrays, lengths
    arrays = {}
    for f in npy:
        arrays.update(_read_archive(f))
    return arrays, None


def describe_arrays(arrays):
    lines = []
    for k, v in arrays.items():
        v = np.asarray(v)
        line = f'  {k!r}: shape={tuple(v.shape)} dtype={v.dtype}'
        if v.dtype != object and v.size and np.issubdtype(v.dtype, np.number):
            line += f' min={float(v.min()):.4g} max={float(v.max()):.4g}'
        lines.append(line)
    return '\n'.join(lines) if lines else '  (no arrays)'


def _select_key(arrays, candidates, ndims, override, what, fallback_by_shape=False):
    if override is not None:
        if override not in arrays:
            raise KeyError(f'--{what}_key {override!r} not found. Available arrays:\n{describe_arrays(arrays)}')
        return override
    ok = {k for k, v in arrays.items() if np.asarray(v).dtype != object and np.asarray(v).ndim in ndims}
    for k in candidates:
        if k in ok:
            return k
    if fallback_by_shape and len(ok) == 1:
        return next(iter(ok))
    return None


def _frames_to_nchw_uint8(frames):
    frames = np.asarray(frames)
    if frames.ndim == 3:                                   # (N, H, W) grayscale
        frames = frames[:, None]
    elif frames.ndim == 4:
        if frames.shape[1] not in (1, 3, 4) and frames.shape[-1] in (1, 3, 4):
            frames = frames.transpose(0, 3, 1, 2)          # NHWC -> NCHW
        elif frames.shape[1] not in (1, 3, 4):
            raise ValueError(f'Cannot infer the channel axis of frames with shape {frames.shape}')
    else:
        raise ValueError(f'Expected frames with 3 or 4 dims, got shape {frames.shape}')
    if frames.shape[1] == 4:
        frames = frames[:, :3]                             # drop alpha
    if frames.dtype != np.uint8:
        fmax = float(frames.max())
        scale = 255.0 if fmax <= 1.0 + 1e-6 else 1.0
        print(f'[data] frames are {frames.dtype} (max {fmax:.3g}); converting to uint8 (x{scale:g})')
        frames = np.clip(np.rint(frames.astype(np.float32) * scale), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frames)


def _episode_ids(arrays, n, shard_lengths, frame_key):
    for k in EPISODE_KEYS:
        if k in arrays and np.asarray(arrays[k]).dtype != object and np.asarray(arrays[k]).size == n:
            return np.asarray(arrays[k]).reshape(n).astype(np.int64)
    for k in DONE_KEYS:
        if k in arrays and np.asarray(arrays[k]).dtype != object and np.asarray(arrays[k]).size == n:
            done = np.asarray(arrays[k]).reshape(n).astype(bool)
            return np.concatenate([[0], np.cumsum(done)[:-1]]).astype(np.int64)
    if shard_lengths is not None and frame_key in shard_lengths:
        lens = shard_lengths[frame_key]
        ids = np.repeat(np.arange(len(lens)), lens)
        return ids[:n].astype(np.int64)
    return None


class DataBundle:
    """frames: (N,C,H,W) uint8 | states: (N,D) float32 or None | actions: (N,A) float32 or None |
    episode_ids: (N,) int64 or None | info: dict"""

    def __init__(self, frames, states, actions, episode_ids, info):
        self.frames, self.states, self.actions, self.episode_ids, self.info = frames, states, actions, episode_ids, info

    def __len__(self):
        return len(self.frames)


def load_data(path, frame_key=None, state_key=None, action_key=None, need_states=False,
              max_samples=None, verbose=True):
    t0 = time.time()
    arrays, shard_lengths = load_raw_arrays(path)
    if not arrays:
        raise ValueError(f'No arrays found in {path}')

    fk = _select_key(arrays, FRAME_KEYS, (3, 4), frame_key, 'frame', fallback_by_shape=True)
    if fk is None:
        raise KeyError(f'Could not identify the frame array in {path}; pass --frame_key. '
                       f'Available arrays:\n{describe_arrays(arrays)}')
    frames = _frames_to_nchw_uint8(arrays[fk])
    n = len(frames)

    rest = {k: v for k, v in arrays.items() if k != fk}
    sk = _select_key(rest, STATE_KEYS, (1, 2), state_key, 'state')
    rest2 = {k: v for k, v in rest.items() if k != sk}
    ak = _select_key(rest2, ACTION_KEYS, (1, 2), action_key, 'action')

    states = None
    if sk is not None:
        states = np.asarray(arrays[sk], dtype=np.float32)
        if states.ndim == 1:
            states = states[:, None]
        if len(states) != n:
            m = min(len(states), n)
            print(f'[data] WARNING: {n} frames but {len(states)} states -> truncating both to {m}')
            frames, states, n = frames[:m], states[:m], m
    elif need_states:
        raise KeyError(f'Could not identify the state array in {path}; pass --state_key. '
                       f'Available arrays:\n{describe_arrays(arrays)}')

    actions = None
    if ak is not None:
        actions = np.asarray(arrays[ak], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[:, None]

    episode_ids = _episode_ids(arrays, n, shard_lengths, fk)

    if max_samples is not None and n > max_samples:
        frames, n = frames[:max_samples], max_samples
        states = states[:n] if states is not None else None
        actions = actions[:n] if actions is not None else None
        episode_ids = episode_ids[:n] if episode_ids is not None else None

    info = dict(path=str(path), frame_key=fk, state_key=sk, action_key=ak, n=n,
                frame_shape=tuple(int(s) for s in frames.shape[1:]))
    if verbose:
        print(f'[data] {n} frames from {path}  (key {fk!r}, CHW={info["frame_shape"]}, '
              f'{frames.nbytes / 1e9:.2f} GB in RAM, {time.time() - t0:.1f}s)')
        if states is not None:
            print(f'[data] states {states.shape} (key {sk!r})')
            for d in range(states.shape[1]):
                col = states[:, d]
                print(f'         dim {d}: mean {col.mean():+.4f}  std {col.std():.4f}  '
                      f'min {col.min():+.4f}  max {col.max():+.4f}')
        else:
            print('[data] no state array found')
        if actions is not None:
            print(f'[data] actions {actions.shape} (key {ak!r})')
        if episode_ids is not None:
            print(f'[data] {len(np.unique(episode_ids))} episodes')
    return DataBundle(frames, states, actions, episode_ids, info)


def _take_episodes(order, lengths, target_frames):
    """Take whole episodes from the front of `order` until the frame count is closest to target."""
    taken, total = [], 0
    for e in order:
        if total >= target_frames:
            break
        if taken and abs(total + lengths[e] - target_frames) > abs(total - target_frames):
            break
        taken.append(e)
        total += lengths[e]
    return taken


def make_split(n, train_ratio=0.9, val_ratio=0.1, mode='chrono', seed=42, episode_ids=None):
    """Shared train / val / test split (used identically by vq.py and extractor.py).

    With episode ids (per-episode shards, done flags or an episode array) the split is made of
    WHOLE episodes, because consecutive frames are near-duplicates and a frame-level val split
    would leak.  test = the last episodes ('chrono') or seeded random episodes ('random') covering
    ~(1 - train_ratio) of the frames; val = seeded random training episodes covering ~val_ratio of
    the remaining frames.  Without episode ids the same is done at frame level (test = last
    frames for 'chrono')."""
    rng = np.random.RandomState(seed)
    if episode_ids is not None:
        episode_ids = np.asarray(episode_ids)
        eps = list(dict.fromkeys(episode_ids.tolist()))               # order of first appearance
        lengths = {e: int((episode_ids == e).sum()) for e in eps}
        if len(eps) > 1:
            test_order = eps[::-1] if mode == 'chrono' else [eps[i] for i in rng.permutation(len(eps))]
            test_eps = _take_episodes(test_order, lengths, (1.0 - train_ratio) * n)
            if len(test_eps) >= len(eps):
                test_eps = test_eps[:-1]
            rest = [e for e in eps if e not in set(test_eps)]
            val_eps = []
            if val_ratio > 0 and len(rest) > 1:
                n_rest = sum(lengths[e] for e in rest)
                val_eps = _take_episodes([rest[i] for i in rng.permutation(len(rest))], lengths, val_ratio * n_rest)
                if len(val_eps) >= len(rest):
                    val_eps = val_eps[:-1]
            train_eps = [e for e in rest if e not in set(val_eps)]
            idx = {e: np.flatnonzero(episode_ids == e) for e in eps}
            cat = lambda es: np.sort(np.concatenate([idx[e] for e in es])).astype(np.int64) if es \
                else np.zeros(0, np.int64)
            return cat(train_eps), cat(val_eps), cat(test_eps)
    if mode == 'random':
        perm = rng.permutation(n)
        n_test = n - int(train_ratio * n)
        test_idx, trainval = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    else:
        cut = int(train_ratio * n)
        trainval, test_idx = np.arange(cut), np.arange(cut, n)
    n_val = int(round(val_ratio * len(trainval)))
    perm = rng.permutation(len(trainval))
    val_idx = np.sort(trainval[perm[:n_val]])
    train_idx = np.sort(trainval[perm[n_val:]])
    return train_idx.astype(np.int64), val_idx.astype(np.int64), test_idx.astype(np.int64)


def frames_to_tensor(frames_uint8, image_size=None, device='cpu'):
    """(B,C,H,W) uint8 numpy -> float tensor in [0,1], optionally resized to image_size=(H,W)."""
    x = torch.from_numpy(np.ascontiguousarray(frames_uint8)).to(device, non_blocking=True).float().div_(255.0)
    if image_size is not None and tuple(x.shape[-2:]) != tuple(image_size):
        x = F.interpolate(x, size=tuple(image_size), mode='bilinear', align_corners=False)
    return x


class FrameDataset(Dataset):
    def __init__(self, frames_uint8, indices, image_size=None):
        self.frames = frames_uint8
        self.indices = np.asarray(indices, dtype=np.int64)
        self.image_size = tuple(image_size) if image_size is not None else None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return frames_to_tensor(self.frames[self.indices[i]][None], self.image_size)[0]


def safe_torch_load(path, map_location='cpu'):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only kwarg
        return torch.load(path, map_location=map_location)


# ================================================================================= model

class VectorQuantizer(nn.Module):
    """Codebook.  Straight-through VQ with codebook + commitment losses (van den Oord et al.),
    optional data-dependent codebook init and dead-code restarts (usage tracked with an EMA)."""

    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25, codebook_init='data',
                 usage_decay=0.99):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.usage_decay = usage_decay
        self.embeddings = nn.Embedding(num_embeddings, embedding_dim)
        self.embeddings.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)
        self.register_buffer('usage', torch.zeros(num_embeddings))
        self.register_buffer('initialized', torch.tensor(0 if codebook_init == 'data' else 1, dtype=torch.uint8))

    @staticmethod
    def flatten(z):
        """(B,D,H,W) -> (B*H*W, D)"""
        return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])

    def nearest_codes(self, flat):
        d = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embeddings.weight.t()
             + self.embeddings.weight.pow(2).sum(1))
        return d.argmin(1)

    @torch.no_grad()
    def indices(self, z):
        """(B,D,H,W) -> (B,H,W) long codebook indices (the discrete latent z*)."""
        return self.nearest_codes(self.flatten(z)).view(z.shape[0], z.shape[2], z.shape[3])

    def embed(self, idx):
        """(B,H,W) long -> (B,D,H,W) quantized vectors."""
        return self.embeddings(idx).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def _data_init(self, flat):
        sel = torch.randint(0, flat.shape[0], (self.num_embeddings,), device=flat.device)
        self.embeddings.weight.data.copy_(flat[sel])
        self.initialized.fill_(1)

    @torch.no_grad()
    def reset_dead_codes(self, flat, threshold=1.0):
        """Re-initialise codes whose EMA usage (assignments per batch) fell below threshold to
        random encoder outputs of the current batch.  Returns the number of codes reset."""
        dead = self.usage < threshold
        n_dead = int(dead.sum())
        if n_dead == 0:
            return 0
        sel = torch.randint(0, flat.shape[0], (n_dead,), device=flat.device)
        self.embeddings.weight.data[dead] = flat[sel]
        self.usage[dead] = self.usage.mean()  # grace period before they can be counted dead again
        return n_dead

    def forward(self, z):
        B, D, H, W = z.shape
        flat = self.flatten(z)
        if self.training and not bool(self.initialized):
            self._data_init(flat.detach())
        idx = self.nearest_codes(flat.detach())
        z_q = self.embeddings(idx).view(B, H, W, D).permute(0, 3, 1, 2).contiguous()

        q_latent_loss = F.mse_loss(z_q, z.detach())          # move codebook toward encoder outputs
        e_latent_loss = F.mse_loss(z_q.detach(), z)          # commitment: keep encoder near codes
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        z_q_st = z + (z_q - z).detach()                      # straight-through estimator

        counts = torch.bincount(idx, minlength=self.num_embeddings).float()
        probs = counts / counts.sum()
        perplexity = torch.exp(-torch.sum(probs * torch.log(probs + 1e-10)))
        if self.training:
            with torch.no_grad():
                self.usage.mul_(self.usage_decay).add_(counts, alpha=1.0 - self.usage_decay)
        return z_q_st, loss, perplexity, idx.view(B, H, W)


class Encoder(nn.Module):
    """E_v: len(hidden_dims) stride-2 conv blocks (x2^n downsampling) followed by a linear
    (no BN / ReLU) projection to the codebook dimension so latents can match codes freely."""

    def __init__(self, in_channels=3, hidden_dims=(64, 128, 256), latent_dim=256):
        super().__init__()
        layers, c = [], in_channels
        for h in hidden_dims:
            layers += [nn.Conv2d(c, h, 4, stride=2, padding=1), nn.BatchNorm2d(h), nn.ReLU(inplace=True)]
            c = h
        layers += [nn.Conv2d(c, c, 3, stride=1, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                   nn.Conv2d(c, latent_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """D_v: mirror of the encoder, sigmoid output in [0,1]."""

    def __init__(self, latent_dim=256, hidden_dims=(256, 128, 64), out_channels=3):
        super().__init__()
        layers = [nn.Conv2d(latent_dim, hidden_dims[0], 3, stride=1, padding=1),
                  nn.BatchNorm2d(hidden_dims[0]), nn.ReLU(inplace=True)]
        for i in range(len(hidden_dims) - 1):
            layers += [nn.ConvTranspose2d(hidden_dims[i], hidden_dims[i + 1], 4, stride=2, padding=1),
                       nn.BatchNorm2d(hidden_dims[i + 1]), nn.ReLU(inplace=True)]
        layers += [nn.ConvTranspose2d(hidden_dims[-1], out_channels, 4, stride=2, padding=1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class VQVAE(nn.Module):
    """E_v -> codebook -> D_v.  Inputs of any size are zero-padded (bottom/right) to a multiple of
    the downsampling factor and reconstructions are cropped back, so the latent grid is
    ceil(H/2^n) x ceil(W/2^n)."""

    def __init__(self, in_channels=3, hidden_dims=(64, 128, 256), latent_dim=256, num_embeddings=512,
                 commitment_cost=0.25, codebook_init='data'):
        super().__init__()
        hidden_dims = list(hidden_dims)
        self.in_channels, self.hidden_dims, self.latent_dim = in_channels, hidden_dims, latent_dim
        self.num_embeddings, self.commitment_cost, self.codebook_init = num_embeddings, commitment_cost, codebook_init
        self.factor = 2 ** len(hidden_dims)
        self.encoder = Encoder(in_channels, hidden_dims, latent_dim)
        self.vq_layer = VectorQuantizer(num_embeddings, latent_dim, commitment_cost, codebook_init)
        self.decoder = Decoder(latent_dim, hidden_dims[::-1], in_channels)

    def config(self):
        return dict(in_channels=self.in_channels, hidden_dims=list(self.hidden_dims), latent_dim=self.latent_dim,
                    num_embeddings=self.num_embeddings, commitment_cost=self.commitment_cost,
                    codebook_init=self.codebook_init)

    @property
    def codebook(self):
        return self.vq_layer.embeddings.weight

    def latent_grid(self, hw):
        return math.ceil(hw[0] / self.factor), math.ceil(hw[1] / self.factor)

    def _pad(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.factor, (-W) % self.factor
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        return x, (H, W)

    def encode(self, x):
        """images -> continuous latent z_e (B,D,Hq,Wq)"""
        return self.encoder(self._pad(x)[0])

    @torch.no_grad()
    def encode_indices(self, x):
        """images -> discrete latent z* as (B,Hq,Wq) long codebook indices"""
        return self.vq_layer.indices(self.encode(x))

    def decode(self, z_q, out_hw=None):
        x = self.decoder(z_q)
        if out_hw is not None:
            x = x[..., :out_hw[0], :out_hw[1]]
        return x

    @torch.no_grad()
    def decode_indices(self, idx, out_hw=None):
        return self.decode(self.vq_layer.embed(idx), out_hw)

    def forward(self, x):
        x_p, hw = self._pad(x)
        z_e = self.encoder(x_p)
        z_q, vq_loss, perplexity, idx = self.vq_layer(z_e)
        x_recon = self.decode(z_q, hw)
        return x_recon, vq_loss, perplexity, idx, z_e


def load_vqvae(ckpt_path, device='cpu', freeze=True):
    """Rebuild a VQVAE from a checkpoint written by this script. Returns (model, checkpoint)."""
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    if 'model_config' not in ckpt:
        raise KeyError(f'{ckpt_path} has no model_config; it was not written by this version of vq.py')
    model = VQVAE(**ckpt['model_config'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    return model, ckpt


# ============================================================================== training

def save_image_grid(originals, recons, path, max_images=8):
    x = originals[:max_images].detach().float().cpu().clamp(0, 1)
    r = recons[:max_images].detach().float().cpu().clamp(0, 1)
    grid = torch.cat([torch.cat(list(x), dim=2), torch.cat(list(r), dim=2)], dim=1)  # (C, 2H, nW)
    arr = (grid.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = arr[..., 0]
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except Exception as e:  # PIL missing -> keep the raw array
        np.save(str(path).replace('.png', '.npy'), arr)


def train_epoch(model, loader, optimizer, device, recon_scale, args, state):
    model.train()
    K = model.num_embeddings
    sums = dict(loss=0.0, recon=0.0, vq=0.0, perp=0.0)
    hist = torch.zeros(K, dtype=torch.long, device=device)
    n_reset, n_batches = 0, 0
    pbar = tqdm(loader, desc='train', disable=None, leave=False)
    for x in pbar:
        x = x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        x_recon, vq_loss, perplexity, idx, z_e = model(x)
        recon_mse = F.mse_loss(x_recon, x)
        loss = recon_mse / recon_scale + vq_loss
        loss.backward()
        optimizer.step()
        state['step'] += 1
        n_batches += 1
        hist += torch.bincount(idx.flatten(), minlength=K)
        if args.dead_code_reset and state['step'] > args.reset_warmup and state['step'] % args.reset_interval == 0:
            n_reset += model.vq_layer.reset_dead_codes(model.vq_layer.flatten(z_e.detach()), args.dead_code_threshold)
        sums['loss'] += loss.item(); sums['recon'] += recon_mse.item()
        sums['vq'] += vq_loss.item(); sums['perp'] += perplexity.item()
        pbar.set_postfix(loss=f'{loss.item():.4f}', recon=f'{recon_mse.item():.5f}',
                         vq=f'{vq_loss.item():.4f}', perp=f'{perplexity.item():.1f}')
    out = {k: v / max(n_batches, 1) for k, v in sums.items()}
    out['active_codes'] = int((hist > 0).sum())
    out['n_reset'] = n_reset
    return out


@torch.no_grad()
def validate(model, loader, device, recon_scale):
    model.eval()
    K = model.num_embeddings
    sums = dict(loss=0.0, recon=0.0, vq=0.0, perp=0.0)
    hist = torch.zeros(K, dtype=torch.long, device=device)
    n_batches, sample = 0, None
    for x in tqdm(loader, desc='val', disable=None, leave=False):
        x = x.to(device, non_blocking=True)
        x_recon, vq_loss, perplexity, idx, _ = model(x)
        recon_mse = F.mse_loss(x_recon, x)
        loss = recon_mse / recon_scale + vq_loss
        n_batches += 1
        hist += torch.bincount(idx.flatten(), minlength=K)
        sums['loss'] += loss.item(); sums['recon'] += recon_mse.item()
        sums['vq'] += vq_loss.item(); sums['perp'] += perplexity.item()
        if sample is None:
            sample = (x[:8].cpu(), x_recon[:8].cpu())
    out = {k: v / max(n_batches, 1) for k, v in sums.items()}
    out['active_codes'] = int((hist > 0).sum())
    return out, sample


def main(args):
    if args.inspect:
        arrays, shard_lengths = load_raw_arrays(args.data_path)
        print(f'Arrays found in {args.data_path}:')
        print(describe_arrays(arrays))
        if shard_lengths:
            files = _find_data_files(args.data_path)
            k = next(iter(shard_lengths))
            print(f'{len(files)} shards (each becomes one episode), in this order:')
            for f, ln in zip(files, shard_lengths[k]):
                print(f'  {f.name}: {ln} samples')
        return

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- data + shared split
    data = load_data(args.data_path, frame_key=args.frame_key, state_key=args.state_key,
                     action_key=args.action_key, need_states=False, max_samples=args.max_samples)
    n = len(data)
    train_idx, val_idx, test_idx = make_split(n, args.train_ratio, args.val_ratio, args.split, args.seed,
                                              data.episode_ids)
    print(f'Split ({args.split}): train {len(train_idx)}  val {len(val_idx)}  test {len(test_idx)} frames'
          + (f'  (test = frames {test_idx.min()}..{test_idx.max()})' if len(test_idx) else ''))
    if data.episode_ids is not None:
        n_ep = lambda ix: len(np.unique(data.episode_ids[ix])) if len(ix) else 0
        print(f'  by whole episodes: train {n_ep(train_idx)}  val {n_ep(val_idx)}  test {n_ep(test_idx)} '
              f'of {len(np.unique(data.episode_ids))}')

    image_size = tuple(args.image_size) if args.image_size else None
    if len(train_idx) < args.batch_size:
        raise ValueError(f'only {len(train_idx)} training frames but --batch_size {args.batch_size}')
    pin = torch.cuda.is_available()
    train_loader = DataLoader(FrameDataset(data.frames, train_idx, image_size), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(FrameDataset(data.frames, val_idx, image_size), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    # ---- model
    in_channels = data.frames.shape[1]
    model = VQVAE(in_channels=in_channels, hidden_dims=args.hidden_dims, latent_dim=args.latent_dim,
                  num_embeddings=args.num_embeddings, commitment_cost=args.commitment_cost,
                  codebook_init=args.codebook_init).to(device)
    hw = image_size if image_size else tuple(data.frames.shape[-2:])
    grid = model.latent_grid(hw)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'\nVQ-VAE: hidden_dims={args.hidden_dims} latent_dim={args.latent_dim} K={args.num_embeddings} '
          f'commitment={args.commitment_cost} codebook_init={args.codebook_init}')
    print(f'Input {in_channels}x{hw[0]}x{hw[1]} -> latent grid {grid[0]}x{grid[1]} = {grid[0] * grid[1]} tokens '
          f'({n_params:,} parameters)')
    if grid[0] * grid[1] > 1024:
        print('WARNING: > 1024 tokens per frame; the stage-2 transformer will be slow. Consider adding a '
              'fourth entry to --hidden_dims (16x downsampling) or passing --image_size H W.')

    # ---- reconstruction loss scale (mse / data variance): keeps recon dominant on dark frames
    if args.recon_loss_scale == 'auto':
        sub = data.frames[train_idx[:: max(1, len(train_idx) // 512)]][:512]
        recon_scale = float(frames_to_tensor(sub, image_size).var().item())
        recon_scale = max(recon_scale, 1e-4)
        print(f'Recon loss scale (train pixel variance): {recon_scale:.5f}')
    else:
        recon_scale = float(args.recon_loss_scale)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    def checkpoint(path, epoch, extra):
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'model_config': model.config(),
            'image_size': list(image_size) if image_size else None,
            'recon_scale': recon_scale,
            'split': {'train': np.asarray(train_idx), 'val': np.asarray(val_idx),
                      'test': np.asarray(test_idx), 'mode': args.split, 'train_ratio': args.train_ratio,
                      'val_ratio': args.val_ratio, 'seed': args.seed, 'n_samples': n},
            'data': dict(data.info, max_samples=args.max_samples),
            'args': vars(args),
            **extra,
        }, path)

    log_path = output_dir / 'train_log.csv'
    fields = ['epoch', 'train_loss', 'train_recon', 'train_vq', 'train_perp', 'train_active_codes', 'n_reset',
              'val_loss', 'val_recon', 'val_vq', 'val_perp', 'val_active_codes', 'lr', 'seconds']
    with open(log_path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    best_val, state = float('inf'), {'step': 0}
    print('\nStarting training...\n')
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_epoch(model, train_loader, optimizer, device, recon_scale, args, state)
        va, sample = validate(model, val_loader, device, recon_scale)
        scheduler.step(va['loss'])
        lr = optimizer.param_groups[0]['lr']
        dt = time.time() - t0
        print(f'Epoch {epoch}/{args.epochs}  ({dt:.0f}s, lr {lr:.2e})')
        print(f'  train  loss {tr["loss"]:.4f}  recon(mse) {tr["recon"]:.5f}  vq {tr["vq"]:.4f}  '
              f'perp {tr["perp"]:.1f}  active codes {tr["active_codes"]}/{args.num_embeddings}  resets {tr["n_reset"]}')
        print(f'  val    loss {va["loss"]:.4f}  recon(mse) {va["recon"]:.5f}  vq {va["vq"]:.4f}  '
              f'perp {va["perp"]:.1f}  active codes {va["active_codes"]}/{args.num_embeddings}')
        with open(log_path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=fields).writerow(dict(
                epoch=epoch, train_loss=tr['loss'], train_recon=tr['recon'], train_vq=tr['vq'], train_perp=tr['perp'],
                train_active_codes=tr['active_codes'], n_reset=tr['n_reset'], val_loss=va['loss'],
                val_recon=va['recon'], val_vq=va['vq'], val_perp=va['perp'], val_active_codes=va['active_codes'],
                lr=lr, seconds=round(dt, 1)))
        if va['loss'] < best_val:
            best_val = va['loss']
            checkpoint(output_dir / 'best_model.pth', epoch, {'train_loss': tr['loss'], 'val_loss': va['loss']})
            print(f'  saved best model (val loss {best_val:.4f})')
        if epoch % args.save_interval == 0 or epoch == args.epochs:
            checkpoint(output_dir / f'checkpoint_epoch_{epoch:03d}.pth', epoch,
                       {'train_loss': tr['loss'], 'val_loss': va['loss']})
            if sample is not None:
                save_image_grid(sample[0], sample[1], output_dir / f'recon_epoch_{epoch:03d}.png')
        print()

    checkpoint(output_dir / 'final_model.pth', args.epochs, {'best_val_loss': best_val})
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump({'best_val_loss': best_val, 'latent_grid': list(grid), 'recon_scale': recon_scale,
                   'n_train': int(len(train_idx)), 'n_val': int(len(val_idx)), 'n_test': int(len(test_idx)),
                   'args': vars(args)}, f, indent=2)
    print(f'Training completed. Best val loss {best_val:.4f}. Models saved to {output_dir}')
    print(f'Next: python extractor.py --vq_checkpoint {output_dir / "best_model.pth"} --output_dir <dir>')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 1: train the VQ-VAE (E_v, codebook, D_v)')
    parser.add_argument('--data_path', type=str, default=DEFAULT_DATA_PATH,
                        help='.npz file, directory of .npz shards, or directory of per-array .npy files')
    parser.add_argument('--output_dir', type=str, default='./outputs/vq')
    parser.add_argument('--inspect', action='store_true', help='print the arrays found in --data_path and exit')
    parser.add_argument('--frame_key', type=str, default=None, help='array name of the frames (auto-detected)')
    parser.add_argument('--state_key', type=str, default=None, help='array name of the states (auto-detected)')
    parser.add_argument('--action_key', type=str, default=None, help='array name of the actions (auto-detected)')
    parser.add_argument('--max_samples', type=int, default=None, help='use only the first N frames (debugging)')

    parser.add_argument('--split', choices=['chrono', 'random'], default='chrono',
                        help='chrono: last (1-train_ratio) of the data is the held-out test set')
    parser.add_argument('--train_ratio', type=float, default=0.9)
    parser.add_argument('--val_ratio', type=float, default=0.1, help='fraction of the training part used as val')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--image_size', type=int, nargs=2, default=None, metavar=('H', 'W'),
                        help='resize frames before encoding (stage 2 reuses this automatically)')

    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[64, 128, 256],
                        help='one stride-2 conv per entry (3 entries = 8x downsampling)')
    parser.add_argument('--latent_dim', type=int, default=256, help='codebook vector dimension')
    parser.add_argument('--num_embeddings', type=int, default=512, help='codebook size K')
    parser.add_argument('--commitment_cost', type=float, default=0.25)
    parser.add_argument('--codebook_init', choices=['data', 'uniform'], default='data',
                        help='data: initialise codes from encoder outputs of the first batch')
    parser.add_argument('--recon_loss_scale', type=str, default='auto',
                        help="'auto' divides the recon MSE by the training pixel variance, or give a float")
    parser.add_argument('--dead_code_reset', dest='dead_code_reset', action='store_true', default=True)
    parser.add_argument('--no_dead_code_reset', dest='dead_code_reset', action='store_false')
    parser.add_argument('--dead_code_threshold', type=float, default=1.0,
                        help='codes with EMA usage below this many assignments/batch are re-initialised')
    parser.add_argument('--reset_interval', type=int, default=100, help='check for dead codes every N steps')
    parser.add_argument('--reset_warmup', type=int, default=500, help='no resets during the first N steps')

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_interval', type=int, default=10)
    main(parser.parse_args())
