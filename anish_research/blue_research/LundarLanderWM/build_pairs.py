#!/usr/bin/env python3
"""Build the rotation-intervention cache.

Each entry is one scene -- an (episode, timestep) pair -- rendered `--variants`
times with the lander rigidly rotated to a different absolute angle and nothing
else touched.  Variant 0 holds the angle the physics produced; the rest are
counterfactuals drawn from `--angle-range`.

    python build_pairs.py --size 192x128 --n-train 4000 --n-val 1000 --variants 4

Sampling one timestep from each of many distinct episodes (rather than many
timesteps from a few) is what keeps terrain and lander position decorrelated:
neighbouring frames of one episode are near-duplicates and share a terrain seed.

The angles cover the full circle by default.  In flight |angle| rarely exceeds
~0.5 rad, so the observational distribution alone would only ever exercise an
arc of the latent circle; the intervention is free, so it may as well span the
group it is meant to represent.

Each variant is stored twice: the 128x192 frame the trunk consumes, and a 96x96
window cut from the **native 400x600** render -- 1005 pixels on the lander
instead of 110, which is what the encoder reads orientation off.  The window is
fixed once per scene from the `dtheta = 0` silhouette and reused for every
variant, so the framing cannot encode the angle; `rle/render.py` explains why
that is not optional.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from rle.data import STATE_KEYS, TrajRecord, pack_masks, read_manifest, split_episodes
from rle.render import NATIVE_CROP, make_env, render_variants, replay_to


def parse_size(s: str) -> tuple[int, int]:
    """'192x128' -> (H=128, W=192), validated against the conv trunk's stride."""
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--size wants WxH (e.g. 192x128), got {s!r}")
    for name, v in (("width", w), ("height", h)):
        if v % 16:
            raise argparse.ArgumentTypeError(
                f"{s}: {name} {v} is not a multiple of 16, so a depth-4 trunk's "
                f"feature map would not tile the input exactly")
    return h, w


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="lunar_discrete/train")
    p.add_argument("--out-dir", default=None, help="default: pairs_<W>x<H>_v<variants>")
    p.add_argument("--size", type=parse_size, default=parse_size("192x128"),
                   help="the lander spans ~20 px at 192x128 and ~13 px at 128x96")
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-val", type=int, default=1000)
    p.add_argument("--variants", type=int, default=4,
                   help="renders per scene; gives V*(V-1) ordered pairs")
    p.add_argument("--angle-range", type=float, default=np.pi,
                   help="counterfactual angles are uniform on [-r, r] radians")
    p.add_argument("--crop", type=int, default=NATIVE_CROP,
                   help="side of the native-resolution window; 96 holds the whole lander "
                        "(worst-case bbox 69 px, worst-case reach from the anchor 37 px) "
                        "at full detail")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--drop-terminal", action="store_true",
                   help="skip each episode's final frame (post-landing near-duplicates)")
    p.add_argument("--no-masks", dest="masks", action="store_false", default=True,
                   help="skip the extra background render per scene; drops the exact "
                        "lander silhouette the loss uses to weight small-object pixels")
    p.add_argument("--min-exact", type=float, default=0.80,
                   help="abort below this fraction of bit-exact replays; a genuine env "
                        "mismatch collapses it to ~0, chaotic divergence costs ~10%%")
    return p.parse_args()


def select_scenes(root: Path, records: list[TrajRecord], n: int, rng, drop_terminal: bool,
                  desc: str) -> list[tuple[int, int]]:
    """One (record index, timestep) per episode, in a random episode order."""
    if n > len(records):
        raise SystemExit(f"{desc}: asked for {n} scenes but the split has {len(records)} episodes")
    order = rng.permutation(len(records))
    picks, cursor = [], 0
    while len(picks) < n and cursor < len(order):
        ri = int(order[cursor]); cursor += 1
        with np.load(root / records[ri].path) as z:
            T = int(z["state"].shape[0])
        hi = T - 1 if (drop_terminal and T > 1) else T
        if hi <= 0:
            continue
        picks.append((ri, int(rng.integers(hi))))
    if len(picks) < n:
        raise SystemExit(f"{desc}: only selected {len(picks)}/{n} scenes")
    return picks


def build_split(env, root: Path, records: list[TrajRecord], picks, args, rng, desc: str) -> dict:
    h, w = args.size
    n, m = len(picks), args.variants
    k = args.crop
    images = np.empty((n, m, h, w, 3), np.uint8)
    crops = np.empty((n, m, k, k, 3), np.uint8)
    masks = np.empty((n, m, h, w), bool) if args.masks else None
    angles = np.empty((n, m), np.float32)
    states = np.empty((n, 8), np.float32)
    traj = np.empty(n, np.int64)
    ts = np.empty(n, np.int64)
    seeds = np.empty(n, np.int64)
    policies = np.empty(n, np.int64)
    drift = np.empty(n, np.float32)
    policy_names: list[str] = []
    policy_id: dict[str, int] = {}

    pbar = tqdm(picks, desc=f"rendering {desc}", unit="scene", disable=not sys.stderr.isatty())
    for i, (ri, t) in enumerate(pbar):
        rec = records[ri]
        with np.load(root / rec.path) as z:
            acts, rec_state, repeat = z["action"], z["state"], int(z["action_repeat"])
        obs, reached = replay_to(env, rec.seed, acts, repeat, t)

        # counterfactual angles: variant 0 is the true pose, the rest are uniform
        theta = np.empty(m, np.float32)
        theta[0] = obs[4]
        theta[1:] = rng.uniform(-args.angle_range, args.angle_range, size=m - 1)
        frames, msk, crp, theta0 = render_variants(env, theta, (h, w), args.masks, args.crop)
        assert abs(theta0 - theta[0]) < 1e-6, "variant 0 must be the un-rotated scene"

        images[i] = frames
        crops[i] = crp
        if masks is not None:
            masks[i] = msk
        angles[i] = theta
        states[i] = obs                       # labels come from the replay, not the recording
        traj[i], ts[i], seeds[i] = rec.idx, reached, rec.seed
        if rec.policy not in policy_id:
            policy_id[rec.policy] = len(policy_names)
            policy_names.append(rec.policy)
        policies[i] = policy_id[rec.policy]
        drift[i] = (np.abs(obs - rec_state[reached]).max()
                    if reached < len(rec_state) else np.nan)
    pbar.close()

    out = {"images": images, "crops": crops,
           "angles": angles, "states": states, "traj": traj, "t": ts, "seed": seeds,
           "policy": policies, "replay_drift": drift,
           "policy_names": np.array(policy_names), "state_keys": np.array(STATE_KEYS)}
    if masks is not None:
        out["masks"] = pack_masks(masks)
        out["_mask_coverage"] = float(masks.mean())
    return out


def describe(name: str, d: dict) -> dict:
    n, m = d["images"].shape[:2]
    st, ang = d["states"], d["angles"]
    stats = {
        "n_scenes": int(n), "variants": int(m),
        "image_shape": list(d["images"].shape[2:]),
        "crop_shape": list(d["crops"].shape[2:]),
        "n_episodes": int(len(np.unique(d["traj"]))),
        "true_angle_std": float(st[:, 4].std()),
        "variant_angle_range": [float(ang.min()), float(ang.max())],
        "dtheta_abs_mean": float(np.abs(ang[:, :, None] - ang[:, None, :]).mean()),
        "state_mean": st.mean(0).round(4).tolist(),
        "state_std": st.std(0).round(4).tolist(),
        "policy_counts": {p: int(c) for p, c in
                          zip(d["policy_names"],
                              np.bincount(d["policy"], minlength=len(d["policy_names"])))},
    }
    if "_mask_coverage" in d:
        stats["lander_pixel_fraction"] = round(d.pop("_mask_coverage"), 5)
    print(f"\n[{name}] {n} scenes x {m} variants from {stats['n_episodes']} episodes, "
          f"image {stats['image_shape']} + native crop {stats['crop_shape']}")
    for k, key in enumerate(STATE_KEYS):
        print(f"    {key:<13} mean {stats['state_mean'][k]:>8.3f}  std {stats['state_std'][k]:>7.3f}")
    if "lander_pixel_fraction" in stats:
        print(f"    lander occupies {stats['lander_pixel_fraction']*100:.2f}% of pixels "
              f"-- this is why reconstruction alone loses it")
    print("    policies:", dict(Counter(stats["policy_counts"]).most_common()))
    return stats


def main():
    args = parse_args()
    h, w = args.size
    out_dir = Path(args.out_dir or f"pairs_{w}x{h}_c{args.crop}_v{args.variants}")
    out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(args.root)
    records = read_manifest(root)
    print(f"manifest: {len(records)} episodes on disk")
    train_recs, val_recs = split_episodes(records, args.val_fraction, args.seed)
    print(f"episode split: {len(train_recs)} train / {len(val_recs)} val (disjoint)")

    env = make_env(args.env_id)
    rng = np.random.default_rng(args.seed)
    summary = {"args": {**vars(args), "size": f"{w}x{h}"}, "splits": {}}

    for name, recs, n in (("train", train_recs, args.n_train), ("val", val_recs, args.n_val)):
        picks = select_scenes(root, recs, n, rng, args.drop_terminal, name)
        d = build_split(env, root, recs, picks, args, rng, name)
        drift = d["replay_drift"][~np.isnan(d["replay_drift"])]
        exact = float((drift == 0).mean()) if len(drift) else 1.0
        print(f"  [{name}] replay vs recording: bit-exact on {exact:.1%} of scenes, "
              f"<1e-3 on {(drift < 1e-3).mean():.1%}")
        if exact < args.min_exact:
            raise SystemExit(f"{name}: only {exact:.1%} replayed bit-exactly (< --min-exact "
                             f"{args.min_exact:.0%}); {args.env_id} likely is not the env "
                             f"this dataset was recorded with")
        summary["splits"][name] = describe(name, d)
        path = out_dir / f"pairs_{name}.npz"
        np.savez_compressed(path, **d)
        print(f"    -> {path}  ({path.stat().st_size / 2**20:.1f} MiB)")

    env.close()
    with open(out_dir / "pairs_meta.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {out_dir/'pairs_meta.json'}")


if __name__ == "__main__":
    main()
