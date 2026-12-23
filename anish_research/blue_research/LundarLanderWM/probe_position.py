#!/usr/bin/env python3
"""Fit `z_inv -> (x, y)` and report how well position survives in the invariant block.

    python probe_position.py --data-dir traj_192x128_v2 --out runs/probe_pos_v2.pt

This exists because of a specific risk v2 takes on.  v1's encoder had a localiser
trained against the silhouette centroid, and it was accurate to 0.13 px -- an
axis-aligned, linearly readable position channel.  v2 deletes it, and with it the
only pressure on the trunk to keep position linearly readable at all.  Position
has to be *somewhere* in `z_inv`, because reconstruction cannot place the lander
otherwise, but "somewhere" is the whole question:

    ridge   z_inv -> x   R^2 = -0.02     entangled beyond a linear readout
    MLP     z_inv -> x   R^2 =  0.84     but recoverable

So both are fitted, on **train**, and reported on **val**.  Run it on the v1 and
the v2 cache and compare: if v2's `z_inv` probes worse, that is a real cost of
removing the localiser and belongs in the write-up rather than in a footnote.

The probe is also saved, because `eval_wm.py --pos-probe` freezes it and applies
it along a rollout.  That measures how much position information the *imagined*
code still carries -- which needs a probe fitted elsewhere, or it would simply
refit itself to whatever the rollout produced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rle.traj import load_traj_cache
from rle.utils import Timer, get_device, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="traj_192x128")
    p.add_argument("--out", default=None, help="default: <data-dir>/probe_pos.pt")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-train-episodes", type=int, default=6000)
    p.add_argument("--max-val-episodes", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


class PositionProbe(nn.Module):
    """A plain MLP, kept small on purpose.

    The question is whether the information is *there*, not how much capacity can
    be thrown at extracting it, so the probe stays two hidden layers wide and is
    reported against a ridge fit on the same data.  Inputs are standardised with
    statistics frozen into the module, so the saved probe is applicable to any
    code from the same encoder without carrying the cache around.
    """

    def __init__(self, dim: int, hidden: int, layers: int, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp(min=1e-6))
        sizes = [dim] + [hidden] * layers
        body: list[nn.Module] = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            body += [nn.Linear(a, b), nn.SiLU()]
        self.net = nn.Sequential(*body, nn.Linear(sizes[-1], 2))

    def forward(self, z):
        return self.net((z - self.mean) / self.std)


def load_probe(path: str | Path, device):
    """Read a saved probe back, frozen and in eval mode."""
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    probe = PositionProbe(ck["dim"], ck["hidden"], ck["layers"],
                          ck["mean"], ck["std"]).to(device)
    probe.load_state_dict(ck["model"])
    probe.eval()
    for p in probe.parameters():
        p.requires_grad_(False)
    return probe


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    """Coefficient of determination over both coordinates jointly."""
    sse = ((pred - true) ** 2).sum(-1).mean()
    var = ((true - true.mean(0)) ** 2).sum(-1).mean()
    return float(1.0 - sse / max(var, 1e-9))


def ridge_r2(ztr, ytr, zva, yva, lam: float = 1.0) -> float:
    """The linear baseline, in closed form.  It is the number the MLP has to beat."""
    z = np.concatenate([ztr, np.ones((len(ztr), 1), np.float32)], 1)
    a = z.T @ z + lam * np.eye(z.shape[1], dtype=np.float32)
    w = np.linalg.solve(a, z.T @ ytr)
    zv = np.concatenate([zva, np.ones((len(zva), 1), np.float32)], 1)
    return r2(zv @ w, yva)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out = Path(args.out or Path(args.data_dir) / "probe_pos.pt")
    out.parent.mkdir(parents=True, exist_ok=True)

    tr = load_traj_cache(args.data_dir, "train", max_episodes=args.max_train_episodes)
    va = load_traj_cache(args.data_dir, "val", max_episodes=args.max_val_episodes)
    ztr, ytr = tr["mu_inv"], tr["state"][:, :2]
    zva, yva = va["mu_inv"], va["state"][:, :2]
    print(f"{args.data_dir}: {len(ztr)} train / {len(zva)} val frames, z_inv dim {ztr.shape[1]}")

    lin = ridge_r2(ztr, ytr, zva, yva)
    print(f"  ridge   z_inv -> (x, y)   val R2 {lin:+.4f}")

    probe = PositionProbe(ztr.shape[1], args.hidden, args.layers,
                          ztr.mean(0), ztr.std(0)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    Ztr = torch.from_numpy(ztr).to(device); Ytr = torch.from_numpy(ytr).to(device)
    Zva = torch.from_numpy(zva).to(device); Yva = torch.from_numpy(yva).to(device)

    timer, best, hist = Timer(), -np.inf, []
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(Ztr), (args.batch_size,), device=device)
        loss = (probe(Ztr[idx]) - Ytr[idx]).pow(2).sum(-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            probe.eval()
            with torch.no_grad():
                pv = torch.cat([probe(Zva[lo:lo + 65536]) for lo in range(0, len(Zva), 65536)])
            v = r2(pv.cpu().numpy(), yva)
            probe.train()
            hist.append({"step": step, "val_r2": v})
            print(f"  step {step:5d}  val R2 {v:+.4f}  {timer.fmt()}", flush=True)
            if v > best:
                best = v
                torch.save({"model": probe.state_dict(), "dim": int(ztr.shape[1]),
                            "hidden": args.hidden, "layers": args.layers,
                            "mean": ztr.mean(0), "std": ztr.std(0),
                            "val_r2": v, "ridge_r2": lin, "data_dir": str(args.data_dir)}, out)

    # per-axis, because x and y are not equally hard: y correlates with the
    # terrain silhouette the trunk has to encode anyway, x does not
    probe.eval()
    with torch.no_grad():
        pv = torch.cat([probe(Zva[lo:lo + 65536]) for lo in range(0, len(Zva), 65536)]).cpu().numpy()
    per_axis = {k: float(1.0 - ((pv[:, j] - yva[:, j]) ** 2).mean()
                         / max(yva[:, j].var(), 1e-9)) for j, k in enumerate("xy")}

    rep = {"data_dir": str(args.data_dir), "mlp_r2": best, "ridge_r2": lin,
           "mlp_r2_per_axis": per_axis, "n_train": int(len(ztr)), "n_val": int(len(zva)),
           "args": vars(args), "curve": hist}
    save_json(out.with_suffix(".json"), rep)
    print(f"\n  MLP  R2 {best:+.4f}   (x {per_axis['x']:+.3f}, y {per_axis['y']:+.3f})")
    print(f"  ridge R2 {lin:+.4f}   -- the gap is how entangled position is")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
