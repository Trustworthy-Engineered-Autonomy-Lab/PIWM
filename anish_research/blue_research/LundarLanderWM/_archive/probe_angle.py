#!/usr/bin/env python3
"""Is the angle in `z_rot` at all -- regardless of whether it is there *linearly*?

`rle.eval.angle_readout` scores the circular hypothesis: block g sits at
`f_g * theta + phi_g`, one phase per block.  That is the right question for a
model trained under the rotation contract and the wrong one for a model trained
without it, where the crop branch is free to encode the angle any way it likes.

So this fits a small MLP `z -> (cos theta, sin theta)` on the train split and
scores it on val.  It is a capacity-generous readout: if this cannot find the
angle, the angle is not in the code.

    python probe_angle.py runs/ablation_nocontract/model_best.pt
    python probe_angle.py runs/rotvae/model_best.pt          # baseline

`--source` picks which half of the latent to probe: `rot` (default), `inv`
(does the invariant block leak the angle?), or `both`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from rle.data import VariantDataset, load_cache
from rle.eval import encode_variants, wrap
from rle.models import RotEquivVAE
from rle.utils import get_device, set_seed


def build_model(ckpt: dict, device) -> RotEquivVAE:
    cfg = ckpt.get("config", {})
    model = RotEquivVAE(
        inv_dim=cfg.get("inv_dim", 48),
        rot_freqs=tuple(cfg.get("rot_freqs", (1, 1, 2, 2))),
        base=cfg.get("base_channels", 32),
        depth=cfg.get("depth", 4),
        head_ch=cfg.get("head_ch", 64),
        in_ch=3,
        use_coords=cfg.get("coords", True),
        mask_head=cfg.get("mask_head", True),
        crop=cfg.get("crop", 48),
        crop_base=cfg.get("crop_base", 32),
        crop_depth=cfg.get("crop_depth", 3),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def features(enc: dict, source: str) -> np.ndarray:
    if source == "rot":
        return enc["u_rot"]
    if source == "inv":
        return enc["mu_inv"]
    return np.concatenate([enc["u_rot"], enc["mu_inv"]], axis=1)


def fit_probe(ztr, ttr, zva, tva, device, hidden=256, steps=4000, lr=1e-3, seed=0):
    """MLP -> (cos, sin), normalised then read back as an angle."""
    set_seed(seed)
    mu, sd = ztr.mean(0, keepdims=True), ztr.std(0, keepdims=True) + 1e-6
    xtr = torch.tensor((ztr - mu) / sd, dtype=torch.float32, device=device)
    xva = torch.tensor((zva - mu) / sd, dtype=torch.float32, device=device)
    ytr = torch.tensor(np.stack([np.cos(ttr), np.sin(ttr)], 1), dtype=torch.float32, device=device)

    net = nn.Sequential(nn.Linear(xtr.shape[1], hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden), nn.SiLU(),
                        nn.Linear(hidden, 2)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(xtr)
    for i in range(steps):
        idx = torch.randint(0, n, (512,), device=device)
        pred = net(xtr[idx])
        pred = pred / pred.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        loss = (1.0 - (pred * ytr[idx]).sum(-1)).mean()      # 1 - cos(err)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        p = net(xva).cpu().numpy()
    est = np.arctan2(p[:, 1], p[:, 0])
    err = wrap(tva - est)
    return {"est": est, "err": err,
            "mae_rad": float(np.abs(err).mean()),
            "mae_deg": float(np.degrees(np.abs(err).mean())),
            "median_deg": float(np.degrees(np.median(np.abs(err)))),
            "within_5deg": float((np.abs(err) < np.radians(5)).mean()),
            "within_15deg": float((np.abs(err) < np.radians(15)).mean())}


def chance(ttr, tva):
    """Best constant prediction: the circular mean of train."""
    m = np.arctan2(np.sin(ttr).mean(), np.cos(ttr).mean())
    err = wrap(tva - m)
    return {"mae_deg": float(np.degrees(np.abs(err).mean()))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--data-dir", type=Path, default=Path("pairs_192x128_v4"))
    p.add_argument("--source", choices=["rot", "inv", "both"], default="rot")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()

    device = get_device("auto")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ckpt, device)

    out = {}
    for split in ("train", "val"):
        cache = load_cache(args.data_dir / f"pairs_{split}.npz", with_centroids=False)
        ld = DataLoader(VariantDataset(cache), batch_size=args.batch_size,
                        shuffle=False, num_workers=2)
        out[split] = encode_variants(model, ld, device)

    ztr, ttr = features(out["train"], args.source), out["train"]["theta"]
    zva, tva = features(out["val"], args.source), out["val"]["theta"]

    res = fit_probe(ztr, ttr, zva, tva, device, steps=args.steps)
    ch = chance(ttr, tva)
    print(f"\ncheckpoint : {args.ckpt}")
    print(f"source     : {args.source}  ({ztr.shape[1]} dims)   n_train {len(ztr)}  n_val {len(zva)}")
    print(f"chance MAE : {ch['mae_deg']:6.2f} deg   (best constant angle)")
    print(f"probe  MAE : {res['mae_deg']:6.2f} deg   median {res['median_deg']:6.2f} deg")
    print(f"within 5   : {res['within_5deg']*100:5.1f} %      within 15 : {res['within_15deg']*100:5.1f} %")


if __name__ == "__main__":
    main()
