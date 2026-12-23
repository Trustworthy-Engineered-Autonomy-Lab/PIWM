#!/usr/bin/env python3
"""Why the encoder localises before it reads the angle.

Four supervised probes on the same cache, same trunk family, same optimiser.
They differ only in what is predicted and what the network is allowed to look
at, which is enough to show that the problem is not capacity or the readout but
*where the gradient comes from*:

    xy_full     (x, y)          from the full frame       -- easy
    angle_full  (cos t, sin t)  from the full frame       -- stuck at chance
    angle_crop  (cos t, sin t)  from a 48x48 crop centred
                                on the true lander        -- easy
    angle_loc   (cos t, sin t)  from a crop the network
                                places itself             -- easy, and is what
                                                             the model does

Every target is scaled so that predicting the training mean scores 1.0, which
makes the four curves directly comparable.

    python probe_readout.py --steps 2000 --out figures/readout_probe.png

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
import torch.nn.functional as F

from rle.data import load_cache, unpack_masks
from rle.models import Encoder, crop_at
from rle.utils import get_device, save_json, set_seed

MODES = ("xy_full", "angle_full", "angle_crop", "angle_loc")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="pairs_192x128_v4")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--scenes", type=int, default=1500, help="scenes to hold in memory")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--crop", type=int, default=48)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--out", default="figures/readout_probe.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def load_tensors(data_dir: Path, n_scenes: int):
    """Frames, angles, positions and silhouette centroids, invisible landers dropped."""
    cache = load_cache(data_dir / "pairs_train.npz", with_centroids=False)
    n = min(n_scenes, cache["images"].shape[0])
    masks = unpack_masks(cache["masks"][:n], cache["image_hw"])
    h, w = cache["image_hw"]
    imgs, ang, xy, cen = [], [], [], []
    for i in range(n):
        for v in range(masks.shape[1]):
            ys, xs = np.nonzero(masks[i, v])
            if len(ys) < 20:      # off-screen or clipped to a sliver: no angle to read
                continue
            imgs.append(cache["images"][i, v])
            ang.append(cache["angles"][i, v])
            xy.append(cache["states"][i, :2])
            cen.append([xs.mean() / w * 2 - 1, ys.mean() / h * 2 - 1])
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div_(255.0)
    a = torch.from_numpy(np.asarray(ang, np.float32))
    return {"x": x, "angle": torch.stack([a.cos(), a.sin()], -1),
            "xy": torch.from_numpy(np.asarray(xy, np.float32)),
            "centre": torch.from_numpy(np.asarray(cen, np.float32)), "hw": (h, w)}


class Probe(nn.Module):
    """Encoder trunk plus a readout; `angle_loc` adds a localiser and a crop tower."""

    def __init__(self, mode: str, hw, crop: int, depth: int = 4, head_ch: int = 64):
        super().__init__()
        self.mode, self.crop = mode, crop
        fh, fw = hw[0] >> depth, hw[1] >> depth
        self.trunk = Encoder(3, 32, depth, head_ch, use_coords=True)
        flat = head_ch * fh * fw
        if mode == "angle_crop":
            # the crop is handed to it; no global trunk is involved at all
            self.trunk = None
            self.tower = Encoder(3, 32, 3, head_ch, use_coords=True)
            f = crop >> 3
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(head_ch * f * f, 256),
                                      nn.SiLU(), nn.Linear(256, 2))
        elif mode == "angle_loc":
            self.loc = nn.Sequential(nn.Flatten(), nn.Linear(flat, 256), nn.SiLU(),
                                     nn.Linear(256, 2))
            self.tower = Encoder(3, 32, 3, head_ch, use_coords=True)
            f = crop >> 3
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(head_ch * f * f, 256),
                                      nn.SiLU(), nn.Linear(256, 2))
        else:
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(flat, 256), nn.SiLU(),
                                      nn.Linear(256, 2))

    def forward(self, x, crop_centre=None):
        if self.mode == "angle_crop":
            return self.head(self.tower(crop_at(x, crop_centre, self.crop))), None
        h = self.trunk(x)
        if self.mode != "angle_loc":
            return self.head(h), None
        centre = torch.tanh(self.loc(h))
        patch = crop_at(x, centre.detach(), self.crop)
        return self.head(self.tower(patch)), centre


def run(mode: str, data: dict, args, device) -> dict:
    set_seed(args.seed)
    n = len(data["x"])
    ntr = int(0.9 * n)
    target = data["xy"] if mode == "xy_full" else data["angle"]
    # scale so "predict the training mean" costs exactly 1.0 in every panel
    chance = float((target[ntr:] - target[:ntr].mean(0)).pow(2).sum(-1).mean())

    x, y = data["x"].to(device), target.to(device)
    centre = data["centre"].to(device)
    model = Probe(mode, data["hw"], args.crop).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr)

    hist = {"step": [], "val": []}
    t0 = time.time()
    for step in range(args.steps + 1):
        idx = torch.randint(0, ntr, (args.batch_size,), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, c = model(x[idx], centre[idx])
        loss = (pred.float() - y[idx]).pow(2).sum(-1).mean() / chance
        if c is not None:
            loss = loss + 20.0 * (c - centre[idx]).pow(2).mean()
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
                        p, _ = model(x[sl], centre[sl])
                    tot += float((p.float() - y[sl]).pow(2).sum(-1).sum())
                v = tot / (n - ntr) / chance
            model.train()
            hist["step"].append(step)
            hist["val"].append(v)
            print(f"  {mode:<11} step {step:5d}  val {v:.4f}  {time.time()-t0:.0f}s", flush=True)
    return hist


def plot(results: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label = {"xy_full": "(x, y) from the full frame",
             "angle_full": "angle from the full frame",
             "angle_crop": "angle from a lander-centred crop",
             "angle_loc": "angle from a crop the net places itself"}
    colour = {"xy_full": "#4C78A8", "angle_full": "#E45756",
              "angle_crop": "#54A24B", "angle_loc": "#F58518"}

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.axhline(1.0, color="0.4", ls="--", lw=1)
    ax.text(0.99, 1.03, "predicting the mean", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=8, color="0.35")
    for mode, h in results.items():
        ax.plot(h["step"], h["val"], lw=1.9, color=colour[mode], label=label[mode])
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("held-out loss  (1.0 = predicting the mean)")
    ax.set_title("A 20 px lander gives up its position immediately and its angle never —\n"
                 "unless you crop to it first", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    args = parse_args()
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True
    data = load_tensors(Path(args.data_dir), args.scenes)
    print(f"{len(data['x'])} frames with a visible lander, {data['hw'][1]}x{data['hw'][0]} px")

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
        print(f"  {m:<11} {h['val'][-1]:.4f}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
