#!/usr/bin/env python3
"""Render whole flights and freeze them into latents -- the world model's cache.

    python build_traj.py --ckpt runs/rotvae/model_best.pt

`build_pairs.py` samples *one* timestep from each of many episodes on purpose:
that is what keeps terrain and lander position decorrelated, and it is exactly
what makes the pairs cache useless for a world model.  There is not a single
consecutive-frame pair in it.  This builds the other cache: every step of an
episode, in order, with the action that carries each frame to the next.

Pixels are not stored -- neither the frames nor the 96x96 native crops the
encoder reads orientation off.  Both are rendered, both go into the encoder, and
both are thrown away in the same block.  Encoding is a deterministic function of
the frame, a 128x192x3 frame costs 330x what its code does, and 1.25M crops would
be 34 GB on disk for numbers that would come back byte-identical.  What is stored
is the encoder's full posterior per frame

    u_rot [8]   mu_inv [48]   logvar_inv [48]   sigma_rot [4]

plus the action, the reward, and the state read back from the *replay*.

Masks are the exception: they cost 3 KB a frame packed and are only needed to
score a decoded rollout against the truth, so they are rendered for the first
`--n-val-masks` validation episodes and nowhere else.  Rendering them means a
second background render per frame -- 9.1 ms rather than 2.5 ms -- so this is
the difference between minutes and an hour.

The split is `split_episodes(records, 0.2, 0)`, the same call with the same seed
`build_pairs.py` made.  It has to be: the world model's validation episodes must
come from the *encoder's* validation side, or the frozen encoder is being
evaluated on frames it was trained on and every number downstream is inflated.

Episodes are ragged, so a shard is a flat concatenation plus offsets:
`ep_start[e]` and `ep_len[e]` cut episode `e` out of the flat arrays.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from rle.data import mask_centroids, pack_masks, read_manifest, split_episodes
from rle.demo import load_model
from rle.render import NATIVE_CROP, make_env, rollout_episode
from rle.utils import Timer, get_device, save_json, set_seed

POLICY_NAMES = ["random", "very_noisy", "expert", "hoverer", "aggressive",
                "fast_descent", "expert_noisy", "sluggish", "tilted"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="lunar_discrete/train")
    p.add_argument("--out-dir", default=None, help="default: traj_<size>")
    p.add_argument("--ckpt", default="runs/rotvae/model_best.pt")
    p.add_argument("--size", default="192x128", help="WxH, as build_pairs.py spells it")
    p.add_argument("--crop", type=int, default=NATIVE_CROP,
                   help="side of the native-resolution window fed to the crop tower; "
                        "must match what the encoder was trained on")
    p.add_argument("--n-train", type=int, default=0, help="0 = every training episode")
    p.add_argument("--n-val", type=int, default=3000)
    p.add_argument("--n-val-masks", type=int, default=1500,
                   help="episodes to render silhouettes for; masks are eval-only")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-len", type=int, default=8, help="skip flights shorter than this")
    p.add_argument("--max-frames", type=int, default=0, help="0 = the whole episode")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--block", type=int, default=64, help="episodes rendered per GPU flush")
    p.add_argument("--shard-size", type=int, default=2000, help="episodes per output shard")
    p.add_argument("--batch", type=int, default=256, help="frames per encoder forward")
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true", help="keep shards already on disk")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# the worker: one process, one env, one episode at a time
# --------------------------------------------------------------------------- #
_ENV = None
_CFG: dict = {}


def _init_worker(env_id: str, root: str, hw: tuple[int, int], max_frames: int,
                 crop: int) -> None:
    global _ENV
    _CFG.update(root=Path(root), hw=hw, max_frames=max_frames or None, crop=crop)
    _ENV = make_env(env_id)


def _render_one(task: tuple[int, str, int, int, bool]):
    """Replay and render one flight.  Returns the frames and everything but the code.

    The silhouette is computed for *every* frame, because it is the only reliable
    way to know the lander is actually on screen: on the ~5% of frames where it is
    not, the crop tower reads noise and the angle comes off the code at 85 deg
    error against 0.7 deg everywhere else.  Nothing cheaper finds them -- `|x|<1`
    keeps 99.9% of frames and still admits every bad one, and `sigma_rot` sits
    pinned at its clamp on visible and invisible frames alike.

    What is *kept* is another matter.  Training needs only the area and the
    centroid, 10 bytes a frame; the packed silhouette costs 3 KB and is only ever
    read to score a decoded rollout, so it is stored for `keep_masks` episodes.
    """
    idx, path, seed, policy, keep_masks = task
    root, hw, mf, crop = _CFG["root"], _CFG["hw"], _CFG["max_frames"], _CFG["crop"]
    with np.load(root / path) as z:
        acts = z["action"]
        rep = int(z["action_repeat"])
        state = z["state"]
        reward = z["reward"]
        terminated = bool(z["terminated"])

    out = rollout_episode(_ENV, seed, acts, rep, hw, want_masks=True, max_frames=mf,
                          crop=crop)
    n = len(out["frames"])
    packed = pack_masks(out["masks"][:, None])
    mask_centre, visible = mask_centroids(packed, hw)
    # ran to the recorded end, and the recording ended by itself
    ended = terminated and out["n_actions"] == len(acts)

    action = np.full(n, -1, np.int8)
    action[: n - 1] = acts[: n - 1]
    rew = np.zeros(n, np.float32)
    rew[: n - 1] = reward[: n - 1]

    return {
        "frames": out["frames"],
        "crops": out["crops"],
        "masks": packed[:, 0] if keep_masks else None,
        "area": out["masks"].sum((1, 2)).astype(np.uint16),
        "mask_centre": mask_centre[:, 0],
        "visible": visible[:, 0],
        "state": out["obs"],
        "lander_raw": out["lander_raw"],
        "action": action,
        "reward": rew,
        "ep_idx": idx, "ep_seed": seed, "ep_policy": policy, "ep_terminated": ended,
        # labels come from the replay; this says how far the replay wandered
        "ep_drift": float(np.abs(out["obs"] - state[:n]).max()),
    }


# --------------------------------------------------------------------------- #
# the parent: encode and write
# --------------------------------------------------------------------------- #
class ShardWriter:
    """Accumulates episodes and flushes a flat shard every `shard_size` of them."""

    FLAT = ("u_rot", "sigma_rot", "mu_inv", "logvar_inv",
            "state", "lander_raw", "action", "reward",
            "area", "mask_centre", "visible", "masks")
    PER_EP = ("ep_idx", "ep_seed", "ep_policy", "ep_terminated", "ep_drift")

    def __init__(self, out_dir: Path, split: str, shard_size: int):
        self.dir = out_dir / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.split, self.shard_size = split, shard_size
        self.shard = 0
        self.n_frames = self.n_eps = 0
        self._reset()

    def _reset(self):
        self.buf = {k: [] for k in self.FLAT + self.PER_EP}
        self.buf["ep_len"] = []
        self.buf["ep_nmask"] = []
        self.n_buf = 0

    def path(self, shard: int) -> Path:
        return self.dir / f"shard_{shard:04d}.npz"

    def add(self, ep: dict) -> None:
        for k in self.FLAT:
            if ep.get(k) is not None:
                self.buf[k].append(ep[k])
        for k in self.PER_EP:
            self.buf[k].append(ep[k])
        self.buf["ep_len"].append(len(ep["state"]))
        # masks are rendered for a subset, so where an episode's silhouettes sit
        # in the flat mask array is recorded rather than inferred from ordering
        self.buf["ep_nmask"].append(0 if ep.get("masks") is None else len(ep["masks"]))
        self.n_buf += 1
        if self.n_buf >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.n_buf:
            return
        lens = np.asarray(self.buf["ep_len"], np.int64)
        nmask = np.asarray(self.buf["ep_nmask"], np.int64)
        mask_start = np.concatenate([[0], np.cumsum(nmask)[:-1]]).astype(np.int64)
        out = {"ep_len": lens,
               "ep_start": np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64),
               "ep_nmask": nmask,
               "ep_mask_start": np.where(nmask > 0, mask_start, -1)}
        for k in self.FLAT:
            if self.buf[k]:
                out[k] = np.concatenate(self.buf[k])
        for k in self.PER_EP:
            out[k] = np.asarray(self.buf[k])
        np.savez(self.path(self.shard), **out)          # uncompressed: latents are dense
        self.n_frames += int(lens.sum())
        self.n_eps += self.n_buf
        self.shard += 1
        self._reset()


@torch.no_grad()
def encode_block(model, results: list[dict], device, batch: int) -> None:
    """Replace each episode's two views with the frozen encoder's posterior.

    Both views go in -- the 128x192 frame and its 96x96 native crop -- and both
    are deleted on the way out.  This is the only place either exists.

    fp32 deliberately.  bf16 autocast buys 1.2x and costs precision on exactly the
    quantity the whole rotation branch is made of, for a cache that is written
    once and read by every run afterwards.
    """
    frames = np.concatenate([r["frames"] for r in results])
    crops = np.concatenate([r["crops"] for r in results])
    post = {k: [] for k in ("u_rot", "sigma_rot", "mu_inv", "logvar_inv")}
    for lo in range(0, len(frames), batch):
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)) \
                              .permute(0, 3, 1, 2).float().div_(255.).to(device)
        p = model.encode(to_t(frames[lo:lo + batch]), to_t(crops[lo:lo + batch]))
        for k in post:
            post[k].append(p[k].float().cpu().numpy())
    post = {k: np.concatenate(v) for k, v in post.items()}

    lo = 0
    for r in results:
        n = len(r["state"])
        r["u_rot"] = post["u_rot"][lo:lo + n].astype(np.float32)
        r["sigma_rot"] = post["sigma_rot"][lo:lo + n].astype(np.float16)
        r["mu_inv"] = post["mu_inv"][lo:lo + n].astype(np.float16)
        r["logvar_inv"] = post["logvar_inv"][lo:lo + n].astype(np.float16)
        del r["frames"], r["crops"]
        lo += n
    assert lo == len(frames)


def build_split(split: str, records, args, model, device, hw, n_masks: int) -> dict:
    writer = ShardWriter(Path(args.out_dir), split, args.shard_size)
    if args.resume and writer.path(0).exists():
        print(f"[{split}] shards present, skipping (drop --resume to rebuild)")
        return {}

    pol = {n: i for i, n in enumerate(POLICY_NAMES)}
    tasks = [(r.idx, r.path, r.seed, pol[r.policy], i < n_masks)
             for i, r in enumerate(records)]  # last field: keep the packed silhouettes

    t0 = time.time()
    seen = 0
    ctx = mp.get_context("fork")
    bounds = list(range(0, len(tasks), args.block))
    with ctx.Pool(args.workers, initializer=_init_worker,
                  initargs=(args.env_id, args.root, hw, args.max_frames, args.crop)) as pool:
        # one block in flight while the GPU encodes the last one: rendering and
        # encoding are both near-saturated alone, and strictly alternating them
        # halves the throughput of whichever is faster
        pending = pool.map_async(_render_one, tasks[bounds[0]:bounds[0] + args.block])
        for i, lo in enumerate(bounds):
            block = pending.get()
            if i + 1 < len(bounds):
                nxt = bounds[i + 1]
                pending = pool.map_async(_render_one, tasks[nxt:nxt + args.block])
            encode_block(model, block, device, args.batch)
            for ep in block:
                writer.add(ep)
            done = lo + len(block)
            seen += sum(len(b["state"]) for b in block)
            if done % (args.block * 8) == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"  [{split}] {done:6d}/{len(tasks)} episodes  "
                      f"{seen / max(el, 1e-9):6.0f} frames/s  "
                      f"eta {el / done * (len(tasks) - done) / 60:5.1f} min", flush=True)
    writer.flush()

    shards = [np.load(writer.path(s)) for s in range(writer.shard)]
    drift = np.concatenate([z["ep_drift"] for z in shards])
    vis = np.concatenate([z["visible"] for z in shards])
    rep = {"n_episodes": writer.n_eps, "n_frames": writer.n_frames, "n_shards": writer.shard,
           "n_mask_episodes": min(n_masks, len(records)),
           "replay_bit_exact": float((drift == 0).mean()),
           "replay_within_1e3": float((drift < 1e-3).mean()),
           "visible_fraction": float(vis.mean()),
           "seconds": round(time.time() - t0, 1)}
    print(f"[{split}] {rep['n_episodes']} episodes / {rep['n_frames']} frames "
          f"in {rep['n_shards']} shards, {rep['seconds'] / 60:.1f} min")
    print(f"    replay vs recording: bit-exact on {100 * rep['replay_bit_exact']:.1f}%, "
          f"<1e-3 on {100 * rep['replay_within_1e3']:.1f}%")
    print(f"    lander on screen: {100 * rep['visible_fraction']:.2f}% of frames")
    return rep


def main():
    args = parse_args()
    set_seed(args.seed)
    w, h = (int(v) for v in args.size.lower().split("x"))
    hw = (h, w)
    args.out_dir = args.out_dir or f"traj_{args.size}"
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    model, ckpt = load_model(args.ckpt, device)
    for p in model.parameters():
        p.requires_grad_(False)
    if tuple(ckpt["config"]["in_hw"]) != hw:
        raise SystemExit(f"checkpoint wants in_hw {ckpt['config']['in_hw']}, --size gives {hw}")
    if int(ckpt["config"].get("crop", args.crop)) != args.crop:
        raise SystemExit(f"checkpoint wants crop {ckpt['config']['crop']}, --crop gives "
                         f"{args.crop}; the crop tower's input size is not negotiable")
    if model.localise:
        raise SystemExit(f"{args.ckpt} is a v1 encoder (it carries a localiser). This builds "
                         "the v2 cache; the v1 cache it produced is already on disk.")

    records = read_manifest(args.root)
    records = [r for r in records if r.length >= args.min_len]
    train, val = split_episodes(records, args.val_fraction, args.seed)
    if args.n_train:
        train = train[: args.n_train]
    if args.n_val:
        val = val[: args.n_val]
    print(f"{len(records)} episodes >= {args.min_len} steps -> "
          f"{len(train)} train / {len(val)} val  (split seed {args.seed}, "
          f"val_fraction {args.val_fraction} -- the encoder's own split)")

    timer = Timer()
    rep = {"train": build_split("train", train, args, model, device, hw, 0),
           "val": build_split("val", val, args, model, device, hw, args.n_val_masks)}

    save_json(Path(args.out_dir) / "traj_meta.json", {
        "args": vars(args), "image_hw": list(hw), "ckpt": str(args.ckpt),
        "encoder_config": ckpt["config"], "encoder_epoch": ckpt.get("epoch"),
        "policy_names": POLICY_NAMES, "splits": rep,
        "build_seconds": round(timer.elapsed(), 1)})
    print(f"wrote {args.out_dir}/traj_meta.json  (total {timer.fmt()})")


if __name__ == "__main__":
    main()
