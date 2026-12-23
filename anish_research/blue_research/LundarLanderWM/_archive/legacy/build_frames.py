#!/usr/bin/env python3
"""Sample a fixed set of random frames from the trajectory shards.

Both stages train on the cached output of this script so the two stages see
exactly the same frames, and so epochs do not pay the cost of decompressing
30k .npz files.

Episodes are split disjointly first, then frames are sampled inside each split:
the terrain is regenerated per episode seed, so a shared episode would leak
terrain layout and near-duplicate frames across the split.

    python build_frames.py --n-train 3000 --n-val 3000

`--stack K` additionally stores the K-1 frames preceding each sampled frame
(clamped at the episode start).  Stage 1 ignores the ordering; stage 2 uses it
to recover the velocity dims, which a single static frame does not contain.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from lle.data import STATE_KEYS, TrajRecord, read_manifest, split_episodes


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="lunar_discrete/train", help="dir holding manifest.jsonl + shards")
    p.add_argument("--out-dir", default="data", help="where to write frames_{train,val}.npz")
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--n-val", type=int, default=3000)
    p.add_argument("--frames-per-traj", type=int, default=1,
                   help="frames sampled per visited episode; 1 maximises scene diversity")
    p.add_argument("--stack", type=int, default=1,
                   help="K: store each frame together with its K-1 predecessors")
    p.add_argument("--val-fraction", type=float, default=0.2, help="fraction of episodes reserved for val")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop-terminal", action="store_true",
                   help="skip the final frame of each episode (post-landing frames are near-duplicates)")
    p.add_argument("--compress", action="store_true", default=True)
    p.add_argument("--no-compress", dest="compress", action="store_false")
    return p.parse_args()


def sample_split(
    root: Path,
    records: list[TrajRecord],
    n_frames: int,
    frames_per_traj: int,
    stack: int,
    rng: np.random.Generator,
    drop_terminal: bool,
    desc: str,
) -> dict:
    n_traj_needed = int(np.ceil(n_frames / frames_per_traj))
    if n_traj_needed > len(records):
        raise SystemExit(
            f"{desc}: need {n_traj_needed} episodes for {n_frames} frames at "
            f"{frames_per_traj} frames/episode, but the split only has {len(records)}. "
            f"Raise --frames-per-traj or lower --n-{desc}."
        )
    order = rng.permutation(len(records))

    images, states, actions, traj_ids, ts, policies = [], [], [], [], [], []
    policy_names: list[str] = []
    policy_id: dict[str, int] = {}

    pbar = tqdm(total=n_frames, desc=f"sampling {desc}", unit="frame",
                disable=not sys.stderr.isatty())
    cursor = 0
    while len(images) < n_frames and cursor < len(order):
        rec = records[order[cursor]]
        cursor += 1
        with np.load(root / rec.path, allow_pickle=True) as z:
            img = z["image"]          # [T, H, W, 3] uint8
            st = z["state"]           # [T, 8] float32
            act = z["action"]         # [T-1]
        T = img.shape[0]
        hi = T - 1 if (drop_terminal and T > 1) else T
        if hi <= 0:
            continue

        take = min(frames_per_traj, hi, n_frames - len(images))
        # distinct timesteps within an episode, so a stack is never sampled twice
        chosen = rng.choice(hi, size=take, replace=False)
        if rec.policy not in policy_id:
            policy_id[rec.policy] = len(policy_names)
            policy_names.append(rec.policy)

        for t in chosen:
            t = int(t)
            # clamp at the episode start: a stack that would run off the front
            # repeats frame 0, which reads as "stationary" rather than as a jump
            idxs = np.clip(np.arange(t - stack + 1, t + 1), 0, T - 1)
            images.append(img[idxs])
            states.append(st[idxs])
            actions.append(np.array([act[i] if i < len(act) else -1 for i in idxs], dtype=np.int64))
            traj_ids.append(rec.idx)
            ts.append(t)
            policies.append(policy_id[rec.policy])
            pbar.update(1)
    pbar.close()

    if len(images) < n_frames:
        raise SystemExit(f"{desc}: only collected {len(images)}/{n_frames} frames; check the dataset.")

    return {
        "images": np.stack(images).astype(np.uint8),        # [N, K, H, W, 3]
        "states": np.stack(states).astype(np.float32),      # [N, K, 8]
        "actions": np.stack(actions).astype(np.int64),      # [N, K]
        "traj": np.array(traj_ids, np.int64),
        "t": np.array(ts, np.int64),
        "policy": np.array(policies, np.int64),
        "policy_names": np.array(policy_names),
        "state_keys": np.array(STATE_KEYS),
    }


def describe(name: str, d: dict) -> dict:
    cur = d["states"][:, -1]
    stats = {
        "n": int(d["images"].shape[0]),
        "stack": int(d["images"].shape[1]),
        "image_shape": list(d["images"].shape[2:]),
        "n_episodes": int(len(np.unique(d["traj"]))),
        "state_mean": cur.mean(0).round(4).tolist(),
        "state_std": cur.std(0).round(4).tolist(),
        "state_min": cur.min(0).round(4).tolist(),
        "state_max": cur.max(0).round(4).tolist(),
        "policy_counts": {n: int(c) for n, c in
                          zip(d["policy_names"], np.bincount(d["policy"], minlength=len(d["policy_names"])))},
    }
    print(f"\n[{name}] {stats['n']} frames from {stats['n_episodes']} episodes, stack={stats['stack']}")
    for k, key in enumerate(STATE_KEYS):
        print(f"    {key:<13} mean {stats['state_mean'][k]:>8.3f}  std {stats['state_std'][k]:>7.3f}"
              f"  range [{stats['state_min'][k]:>7.3f}, {stats['state_max'][k]:>7.3f}]")
    print("    policies:", dict(Counter(stats["policy_counts"]).most_common()))
    return stats


def main():
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = read_manifest(root)
    print(f"manifest: {len(records)} episodes with files on disk")
    train_recs, val_recs = split_episodes(records, args.val_fraction, args.seed)
    print(f"episode split: {len(train_recs)} train / {len(val_recs)} val (disjoint)")

    rng = np.random.default_rng(args.seed)
    save = np.savez_compressed if args.compress else np.savez
    summary = {"args": vars(args), "splits": {}}

    for name, recs, n in (("train", train_recs, args.n_train), ("val", val_recs, args.n_val)):
        d = sample_split(root, recs, n, args.frames_per_traj, args.stack, rng, args.drop_terminal, name)
        summary["splits"][name] = describe(name, d)
        path = out_dir / f"frames_{name}.npz"
        save(path, **d)
        print(f"    -> {path}  ({path.stat().st_size / 2**20:.1f} MiB)")

    tr, va = summary["splits"]["train"], summary["splits"]["val"]
    assert tr["n_episodes"] and va["n_episodes"]
    with open(out_dir / "frames_meta.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {out_dir/'frames_meta.json'}")


if __name__ == "__main__":
    main()
