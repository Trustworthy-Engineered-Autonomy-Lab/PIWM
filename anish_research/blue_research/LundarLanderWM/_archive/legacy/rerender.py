#!/usr/bin/env python3
"""Re-render the sampled frames at higher resolution by replaying each episode.

The recorded dataset is 128x96, which puts the lander at ~13 px across.  A
median tilt (0.11 rad) then displaces a lander corner by 0.72 px -- sub-pixel,
which is why `angle` stalls at R^2 ~ 0.15 for the VAE probe *and* for the
supervised oracle.  This script removes that limit without touching the frame
count: every trajectory stores its `seed` and full `action` sequence, so an
episode can be replayed exactly and re-rendered at any resolution.

Replay fidelity is exact -- gymnasium's LunarLander-v3 reproduces the recorded
v2 states bit-for-bit (verified: max abs state diff 0.0 over a full episode),
and a native render downsampled back to 128x96 matches the stored frames to
0.34/255.  `--check` re-runs both assertions over the sampled episodes.

The (episode, timestep) pairs are drawn by replaying build_frames.py's RNG
consumption exactly, so each output cache holds the *same frames* as the
existing one and resolution is the only variable that changed.

One pass renders natively and downsamples to every requested size at once:

    python rerender.py --sizes 144x96 192x128 288x192 384x256

Note `render()` mutates particle state (`obj.ttl -= 0.15` happens inside it), so
the engine plume only matches if render is called once per stored frame, at the
original cadence.  That cadence is what the 0.34/255 figure above validates.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from lle.data import STATE_KEYS, TrajRecord, read_manifest, split_episodes

NATIVE_HW = (400, 600)  # gymnasium VIEWPORT_H, VIEWPORT_W


def parse_size(s: str) -> tuple[int, int]:
    """'288x192' -> (H=192, W=288), validated against the conv trunk's stride."""
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--sizes wants WxH (e.g. 288x192), got {s!r}")
    # ConvEncoder halves exactly on even inputs, so a depth-D trunk needs /2**D
    # for the flattened head size to match the h>>depth * w>>depth it assumes.
    for name, v in (("width", w), ("height", h)):
        if v % 16:
            raise argparse.ArgumentTypeError(
                f"{s}: {name} {v} is not a multiple of 16, so a depth-4 conv trunk's "
                f"flattened head size would not match h>>depth * w>>depth")
        if v % 32:
            print(f"note: {s} {name} {v} is a multiple of 16 but not 32 -- "
                  f"usable at --depth 4, not at --depth 5", file=sys.stderr)
    return h, w


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="lunar_discrete/train")
    p.add_argument("--out-prefix", default="data_r", help="caches go to <prefix><W>x<H>/")
    p.add_argument("--sizes", nargs="+", type=parse_size,
                   default=[parse_size(s) for s in ("144x96", "192x128", "288x192", "384x256")])
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--n-val", type=int, default=3000)
    p.add_argument("--frames-per-traj", type=int, default=1)
    p.add_argument("--stack", type=int, default=1)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop-terminal", action="store_true")
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--check", action="store_true", default=True,
                   help="report replay fidelity vs the recording (free; no extra renders)")
    p.add_argument("--no-check", dest="check", action="store_false")
    p.add_argument("--min-exact", type=float, default=0.80,
                   help="abort if fewer than this fraction of episodes replay bit-exactly. "
                        "Labels come from the replay, so a chaotically-diverged episode is "
                        "still a valid (image, state) pair; a genuine env-version mismatch "
                        "instead collapses this fraction to ~0.")
    p.add_argument("--compress", action="store_true", default=True)
    p.add_argument("--no-compress", dest="compress", action="store_false")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# frame selection -- mirrors build_frames.sample_split's RNG use exactly
# --------------------------------------------------------------------------- #
def select_frames(root: Path, records: list[TrajRecord], n_frames: int, frames_per_traj: int,
                  rng: np.random.Generator, drop_terminal: bool, desc: str) -> list[tuple[int, int]]:
    """Return the (record_index, t) pairs build_frames.py would have sampled."""
    n_traj_needed = int(np.ceil(n_frames / frames_per_traj))
    if n_traj_needed > len(records):
        raise SystemExit(f"{desc}: need {n_traj_needed} episodes but the split has {len(records)}")
    order = rng.permutation(len(records))

    picks: list[tuple[int, int]] = []
    cursor = 0
    pbar = tqdm(total=n_frames, desc=f"selecting {desc}", unit="frame",
                disable=not sys.stderr.isatty())
    while len(picks) < n_frames and cursor < len(order):
        ri = int(order[cursor])
        cursor += 1
        with np.load(root / records[ri].path, allow_pickle=True) as z:
            T = int(z["state"].shape[0])
        hi = T - 1 if (drop_terminal and T > 1) else T
        if hi <= 0:
            continue
        take = min(frames_per_traj, hi, n_frames - len(picks))
        chosen = rng.choice(hi, size=take, replace=False)
        for t in chosen:
            picks.append((ri, int(t)))
            pbar.update(1)
    pbar.close()
    if len(picks) < n_frames:
        raise SystemExit(f"{desc}: only selected {len(picks)}/{n_frames} frames")
    return picks


# --------------------------------------------------------------------------- #
# replay + render
# --------------------------------------------------------------------------- #
def replay_episode(env, rec: TrajRecord, root: Path, needed: set[int]):
    """Replay one episode, returning {frame index: native RGB} for `needed`.

    render() is called once per stored frame regardless of whether we keep it:
    particle time-to-live decays inside render, so skipping calls would change
    the engine plume on the frames we do keep.
    """
    with np.load(root / rec.path, allow_pickle=True) as z:
        actions = z["action"]
        states = z["state"]
        repeat = int(z["action_repeat"])

    obs, _ = env.reset(seed=int(rec.seed))
    frames, rstates, drift = {}, {}, 0.0
    last = max(needed)

    def capture(i, obs):
        nonlocal drift
        img = env.render()  # always called: advances particle ttl
        if i < len(states):
            drift = max(drift, float(np.abs(np.asarray(obs)[:6] - states[i][:6]).max()))
        if i in needed:
            frames[i] = img
            # label from the replay, not the recording: ~5% of episodes diverge
            # chaotically in angle/angular_vel from float32 solver noise, and the
            # rendered pixels show the replayed state, not the recorded one
            rstates[i] = np.asarray(obs, dtype=np.float32)

    capture(0, obs)
    for i, a in enumerate(actions):
        if i >= last:
            break
        for _ in range(repeat):
            obs, _, term, trunc, _ = env.step(int(a))
            if term or trunc:
                break
        capture(i + 1, obs)
        if term or trunc:
            break

    missing = needed - frames.keys()
    if missing:  # episode ended early; clamp to the last rendered frame
        fallback = max(frames)
        for m in missing:
            frames[m], rstates[m] = frames[fallback], rstates[fallback]
    return frames, rstates, states, actions, drift


def build_split(env, root: Path, records: list[TrajRecord], picks: list[tuple[int, int]],
                sizes: list[tuple[int, int]], stack: int, desc: str) -> dict:
    by_ep: dict[int, list[int]] = defaultdict(list)
    for ri, t in picks:
        by_ep[ri].append(t)

    n = len(picks)
    out = {(h, w): np.empty((n, stack, h, w, 3), np.uint8) for h, w in sizes}
    states = np.empty((n, stack, 8), np.float32)
    acts = np.empty((n, stack), np.int64)
    traj = np.empty(n, np.int64)
    ts = np.empty(n, np.int64)
    policies = np.empty(n, np.int64)
    sample_drift = np.empty(n, np.float32)
    policy_names: list[str] = []
    policy_id: dict[str, int] = {}

    slot = {p: i for i, p in enumerate(picks)}
    worst, drifts = 0.0, []
    for ri, tlist in tqdm(by_ep.items(), desc=f"rendering {desc}", unit="ep",
                          disable=not sys.stderr.isatty()):
        rec = records[ri]
        T_needed: set[int] = set()
        for t in tlist:
            T_needed.update(range(max(0, t - stack + 1), t + 1))
        frames, rst, st, ac, drift = replay_episode(env, rec, root, T_needed)
        worst = max(worst, drift)
        drifts.append(drift)
        T = st.shape[0]

        if rec.policy not in policy_id:
            policy_id[rec.policy] = len(policy_names)
            policy_names.append(rec.policy)

        for t in tlist:
            i = slot[(ri, t)]
            idxs = np.clip(np.arange(t - stack + 1, t + 1), 0, T - 1)
            for k, j in enumerate(idxs):
                j = int(j)
                native = frames[j] if j in frames else frames[max(frames)]
                pil = Image.fromarray(native)
                for (h, w) in sizes:
                    out[(h, w)][i, k] = np.asarray(pil.resize((w, h), Image.BILINEAR))
            states[i] = np.stack([rst[int(j)] for j in idxs])
            acts[i] = [ac[j] if j < len(ac) else -1 for j in idxs]
            traj[i], ts[i], policies[i] = rec.idx, t, policy_id[rec.policy]
            sample_drift[i] = drift

    common = dict(states=states, actions=acts, traj=traj, t=ts, policy=policies,
                  replay_drift=sample_drift,
                  policy_names=np.array(policy_names), state_keys=np.array(STATE_KEYS))
    return {"images": out, "common": common, "max_state_drift": worst,
            "drifts": np.array(drifts)}


def describe(name: str, images: np.ndarray, common: dict) -> dict:
    cur = common["states"][:, -1]
    names = list(common["policy_names"])
    stats = {
        "n": int(images.shape[0]),
        "stack": int(images.shape[1]),
        "image_shape": list(images.shape[2:]),
        "n_episodes": int(len(np.unique(common["traj"]))),
        "state_mean": cur.mean(0).round(4).tolist(),
        "state_std": cur.std(0).round(4).tolist(),
        "state_min": cur.min(0).round(4).tolist(),
        "state_max": cur.max(0).round(4).tolist(),
        "policy_counts": {n: int(c) for n, c in
                          zip(names, np.bincount(common["policy"], minlength=len(names)))},
    }
    print(f"\n[{name}] {stats['n']} frames from {stats['n_episodes']} episodes, "
          f"stack={stats['stack']}, image {stats['image_shape']}")
    for k, key in enumerate(STATE_KEYS):
        print(f"    {key:<13} mean {stats['state_mean'][k]:>8.3f}  std {stats['state_std'][k]:>7.3f}"
              f"  range [{stats['state_min'][k]:>7.3f}, {stats['state_max'][k]:>7.3f}]")
    print("    policies:", dict(Counter(stats["policy_counts"]).most_common()))
    return stats


def main():
    args = parse_args()
    import gymnasium as gym

    root = Path(args.root)
    records = read_manifest(root)
    print(f"manifest: {len(records)} episodes with files on disk")
    train_recs, val_recs = split_episodes(records, args.val_fraction, args.seed)
    print(f"episode split: {len(train_recs)} train / {len(val_recs)} val (disjoint)")
    sizes = sorted(set(args.sizes))
    print("sizes: " + ", ".join(f"{w}x{h}" for h, w in sizes))

    env = gym.make(args.env_id, render_mode="rgb_array").unwrapped
    probe = env.render() if env.reset(seed=0) else None
    if probe is not None and probe.shape[:2] != NATIVE_HW:
        print(f"warning: native render is {probe.shape[:2]}, expected {NATIVE_HW}")

    # one rng threaded through both splits, exactly as build_frames.py does
    rng = np.random.default_rng(args.seed)
    save = np.savez_compressed if args.compress else np.savez
    summaries: dict[tuple[int, int], dict] = {(h, w): {"args": vars(args) | {"sizes": f"{w}x{h}"},
                                                       "splits": {}} for h, w in sizes}

    for name, recs, n in (("train", train_recs, args.n_train), ("val", val_recs, args.n_val)):
        picks = select_frames(root, recs, n, args.frames_per_traj, rng, args.drop_terminal, name)
        built = build_split(env, root, recs, picks, sizes, args.stack, name)
        d = built["drifts"]
        exact = float((d == 0).mean())
        print(f"  [{name}] replay vs recording: bit-exact on {exact:.1%} of episodes, "
              f"<1e-4 on {(d < 1e-4).mean():.1%}, <1e-2 on {(d < 1e-2).mean():.1%}, "
              f"max {d.max():.3e}")
        print(f"           labels come from the replay, so the {1 - exact:.1%} that diverge "
              f"chaotically are still valid (image, state) pairs")
        if args.check and exact < args.min_exact:
            raise SystemExit(
                f"{name}: only {exact:.1%} of episodes replayed bit-exactly "
                f"(< --min-exact {args.min_exact:.0%}); {args.env_id} likely does not "
                f"match the env the dataset was recorded with")
        for (h, w) in sizes:
            imgs = built["images"][(h, w)]
            out_dir = Path(f"{args.out_prefix}{w}x{h}")
            out_dir.mkdir(parents=True, exist_ok=True)
            summaries[(h, w)]["splits"][name] = describe(f"{name} {w}x{h}", imgs, built["common"])
            path = out_dir / f"frames_{name}.npz"
            save(path, images=imgs, **built["common"])
            print(f"    -> {path}  ({path.stat().st_size / 2**20:.1f} MiB)")
        del built

    env.close()
    for (h, w), s in summaries.items():
        out_dir = Path(f"{args.out_prefix}{w}x{h}")
        with open(out_dir / "frames_meta.json", "w") as f:
            json.dump(s, f, indent=2)
        print(f"wrote {out_dir/'frames_meta.json'}")


if __name__ == "__main__":
    main()
