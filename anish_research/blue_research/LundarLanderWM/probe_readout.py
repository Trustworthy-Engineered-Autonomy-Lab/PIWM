#!/usr/bin/env python3
"""What the encoder's two inputs are each good for, and what the resolution bought.

    python probe_readout.py --steps 2000 --out figures/readout_probe.png

Four supervised probes on the same cache, the same trunk family, the same
optimiser.  They differ only in what is predicted and what the network is allowed
to look at, which is enough to separate three different explanations of why the
encoder is shaped the way it is:

    xy_full      (x, y)         from the full 128x192 frame     -- easy
    angle_full   (cos t, sin t) from the full 128x192 frame     -- stuck at chance
    angle_crop48 (cos t, sin t) from a 48x48 window of that
                                frame, centred on the lander    -- v1's arm
    angle_crop96 (cos t, sin t) from the 96x96 window cut from
                                the NATIVE 400x600 render       -- v2's arm

The first two are the reason the encoder has a crop tower at all: position falls
out of a coarse feature map immediately and angle never does, because the
gradient for a 20 px object inside 24k pixels is too dilute for the trunk to
learn orientation-selective filters.

The last two are the reason v2 exists.  They see the same lander from the same
place and differ only in how many pixels of it there are -- 110 against 1005.
This probe is not a gate on anything; it is the measurement that *explains*
whatever the encoder run produces.  If v2's angle readout improves, this says the
resolution was why.  If it does not, this separates "the crop tower cannot use
the extra pixels" from "the crop is in the wrong place".

Every target is scaled so that predicting the training mean scores exactly 1.0,
which makes the four curves directly comparable.

This is a diagnostic, not part of training: it uses absolute angle labels, which
`train.py` never does.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rle.data import load_cache, unpack_masks
from rle.models import Encoder, crop_at
from rle.utils import get_device, save_json, set_seed

MODES = ("xy_full", "angle_full", "angle_crop48", "angle_crop96")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="pairs_192x128_c96_v4")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--scenes", type=int, default=1200, help="scenes to hold in memory")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--crop48", type=int, default=48,
                   help="side of the window cut out of the *trunk's* input, as v1 did")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--out", default="figures/readout_probe.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def load_tensors(data_dir: Path, n_scenes: int):
    """Frames, native crops, angles, positions and centroids; invisible landers dropped."""
    cache = load_cache(data_dir / "pairs_train.npz", with_centroids=False)
    n = min(n_scenes, cache["images"].shape[0])
    masks = unpack_masks(cache["masks"][:n], cache["image_hw"])
    h, w = cache["image_hw"]
    imgs, crops, ang, xy, cen = [], [], [], [], []
    for i in range(n):
        for v in range(masks.shape[1]):
            ys, xs = np.nonzero(masks[i, v])
            if len(ys) < 20:      # off-screen or clipped to a sliver: no angle to read
                continue
            imgs.append(cache["images"][i, v])
            crops.append(cache["crops"][i, v])
            ang.append(cache["angles"][i, v])
            xy.append(cache["states"][i, :2])
            cen.append([xs.mean() / w * 2 - 1, ys.mean() / h * 2 - 1])
    to_t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float().div_(255.0)
    a = torch.from_numpy(np.asarray(ang, np.float32))
    return {"x": to_t(imgs), "crop": to_t(crops),
            "angle": torch.stack([a.cos(), a.sin()], -1),
            "xy": torch.from_numpy(np.asarray(xy, np.float32)),
            "centre": torch.from_numpy(np.asarray(cen, np.float32)), "hw": (h, w)}


class Probe(nn.Module):
    """A trunk (or a tower) plus a two-number readout; one class, four wirings."""

    def __init__(self, mode: str, hw, crop48: int, crop96: int, depth: int = 4,
                 head_ch: int = 64):
        super().__init__()
        self.mode, self.crop48 = mode, crop48
        if mode.startswith("angle_crop"):
            # no global trunk at all: the window is handed over, which is exactly
            # what the encoder's crop tower gets
            side = crop48 if mode == "angle_crop48" else crop96
            self.tower = Encoder(3, 32, 3, head_ch, use_coords=True)
            flat = head_ch * (side >> 3) ** 2
        else:
            self.trunk = Encoder(3, 32, depth, head_ch, use_coords=True)
            flat = head_ch * (hw[0] >> depth) * (hw[1] >> depth)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(flat, 256), nn.SiLU(),
                                  nn.Linear(256, 2))

    def forward(self, x, crop, centre):
        if self.mode == "angle_crop48":
            return self.head(self.tower(crop_at(x, centre, self.crop48)))
        if self.mode == "angle_crop96":
            return self.head(self.tower(crop))
        return self.head(self.trunk(x))


def run(mode: str, data: dict, args, device) -> dict:
    set_seed(args.seed)
    n = len(data["x"])
    ntr = int(0.9 * n)
    target = data["xy"] if mode == "xy_full" else data["angle"]
    # scale so "predict the training mean" costs exactly 1.0 in every panel
    chance = float((target[ntr:] - target[:ntr].mean(0)).pow(2).sum(-1).mean())

    # the frames stay on the host and batches are moved as they are drawn: the
    # full set is 1.3 GiB on a 6 GB card, which is the difference between this
    # probe running beside a training job and not running at all
    x, crop = data["x"], data["crop"]
    y, centre = target.to(device), data["centre"].to(device)
    to_dev = lambda t, i: t[i].to(device, non_blocking=True)
    model = Probe(mode, data["hw"], args.crop48, crop.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr)

    hist = {"step": [], "val": []}
    t0 = time.time()
    for step in range(args.steps + 1):
        cpu_idx = torch.randint(0, ntr, (args.batch_size,))
        idx = cpu_idx.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(to_dev(x, cpu_idx), to_dev(crop, cpu_idx), centre[idx])
        loss = (pred.float() - y[idx]).pow(2).sum(-1).mean() / chance
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                tot = 0.0
                for lo in range(ntr, n, 256):
                    sl = slice(lo, min(lo + 256, n))
                    with torch.autocast(device.type, dtype=torch.bfloat16,
                                        enabled=device.type == "cuda"):
                        p = model(x[sl].to(device), crop[sl].to(device), centre[sl])
                    tot += float((p.float() - y[sl]).pow(2).sum(-1).sum())
                v = tot / (n - ntr) / chance
            model.train()
            hist["step"].append(step)
            hist["val"].append(v)
            print(f"  {mode:<13} step {step:5d}  val {v:.4f}  {time.time()-t0:.0f}s", flush=True)
    return hist


def plot(results: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label = {"xy_full": "(x, y) from the full frame",
             "angle_full": "angle from the full frame",
             "angle_crop48": "angle from a 48×48 crop of that frame  (v1: 110 px on the lander)",
             "angle_crop96": "angle from a 96×96 crop of the native render  (v2: 1005 px)"}
    colour = {"xy_full": "#4C78A8", "angle_full": "#E45756",
              "angle_crop48": "#54A24B", "angle_crop96": "#F58518"}

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.axhline(1.0, color="0.4", ls="--", lw=1)
    ax.text(0.99, 1.03, "predicting the mean", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=8, color="0.35")
    for mode, h in results.items():
        ax.plot(h["step"], h["val"], lw=1.9, color=colour[mode], label=label[mode])
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("held-out loss  (1.0 = predicting the mean)")
    ax.set_title("A 20 px lander gives up its position immediately and its angle never —\n"
                 "unless you crop to it first, and it helps to crop before downsampling",
                 fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    ax.grid(alpha=0.25, which="both")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    args = parse_args()
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True
    data = load_tensors(Path(args.data_dir), args.scenes)
    print(f"{len(data['x'])} frames with a visible lander, {data['hw'][1]}x{data['hw'][0]} px "
          f"+ {data['crop'].shape[-1]}x{data['crop'].shape[-1]} native crop")

    results = {}
    for mode in args.modes:
        print(f"[{mode}]")
        results[mode] = run(mode, data, args, device)

    out = Path(args.out)
    plot(results, out)
    save_json(out.with_suffix(".json"),
              {"args": vars(args), "final": {m: h["val"][-1] for m, h in results.items()},
               "curves": results})
    print("\nfinal held-out loss (1.0 = predicting the mean):")
    for m, h in results.items():
        print(f"  {m:<13} {h['val'][-1]:.4f}")
    if {"angle_crop48", "angle_crop96"} <= results.keys():
        a, b = results["angle_crop48"]["val"][-1], results["angle_crop96"]["val"][-1]
        print(f"\n  the resolution is worth {a / max(b, 1e-9):.1f}x on held-out loss "
              f"({a:.4f} -> {b:.4f})")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
