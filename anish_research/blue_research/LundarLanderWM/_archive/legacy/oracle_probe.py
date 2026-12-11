#!/usr/bin/env python3
"""Supervised upper bound: predict the state straight from pixels, end to end.

This is a diagnostic, not part of the two-stage pipeline. It trains the same
convolutional trunk used by stage 1, but with the state loss attached directly,
so it measures how much of each state dimension is extractable from these frames
at all. The gap to a stage-2 probe is what the unsupervised objective threw away.

    python oracle_probe.py --data-dir data --epochs 100

Read it as: dims where the oracle is also near zero are missing from the images
(or from this many frames); dims where the oracle is high and stage 2 is low are
the ones the VAE failed to encode.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from lle.data import BINARY_IDX, CONTINUOUS_IDX, StackDataset, StateNormalizer, load_frame_cache
from lle.eval import metrics, plot_scatter, print_table
from lle.models import ConvEncoder, probe_loss
from lle.utils import (
    CSVLogger, Timer, cosine_warmup_lambda, count_params, env_summary,
    get_device, save_checkpoint, save_json, set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=None, help="default: runs/oracle_<data-dir>")
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--contact-weight", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


class OracleCNN(nn.Module):
    """ConvEncoder over the concatenated frame stack, then a small head."""

    def __init__(self, n_frames: int, hw: tuple[int, int], base: int, depth: int,
                 hidden: int, dropout: float):
        super().__init__()
        self.trunk = ConvEncoder(3 * n_frames, base, depth)
        h, w = hw[0] >> depth, hw[1] >> depth
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(self.trunk.out_ch * h * w, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, 8),
        )

    def forward(self, x: torch.Tensor):
        # x: [B, K, 3, H, W] -> stack along channels so the trunk sees all frames
        out = self.head(self.trunk(x.flatten(1, 2)))
        return out[:, :6], out[:, 6:]


@torch.no_grad()
def evaluate(model, loader, norm, device, contact_weight, pos_weight):
    model.eval()
    preds, probs, tgts, tot, n = [], [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        cont, logits = model(x)
        terms = probe_loss(cont, logits, norm.encode(y), y[:, BINARY_IDX], contact_weight, pos_weight)
        tot += float(terms["loss"]) * len(x)
        n += len(x)
        preds.append(norm.decode(cont).cpu())
        probs.append(torch.sigmoid(logits).cpu())
        tgts.append(y.cpu())
    pred, prob, tgt = (torch.cat(v).numpy() for v in (preds, probs, tgts))
    return tot / n, metrics(pred, tgt[:, CONTINUOUS_IDX], prob, tgt[:, BINARY_IDX]), pred, tgt


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = Path(args.out_dir or f"runs/oracle_{Path(args.data_dir).name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(env_summary(device))

    train_cache = load_frame_cache(Path(args.data_dir) / "frames_train.npz")
    val_cache = load_frame_cache(Path(args.data_dir) / "frames_val.npz")
    n_frames, h, w = train_cache["images"].shape[1], *train_cache["images"].shape[2:4]

    train_ds, val_ds = StackDataset(train_cache), StackDataset(val_cache)
    pin = device.type == "cuda"
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.num_workers, pin_memory=pin)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.num_workers, pin_memory=pin)

    norm = StateNormalizer.fit(train_cache["states"][:, -1])
    model = OracleCNN(n_frames, (h, w), args.base_channels, args.depth, args.hidden, args.dropout).to(device)
    print(f"OracleCNN: {count_params(model)/1e6:.2f}M params, {n_frames}x{h}x{w} -> state")

    pos = torch.as_tensor(train_cache["states"][:, -1][:, BINARY_IDX].mean(0)).clamp(1e-3, 1 - 1e-3)
    pos_weight = ((1 - pos) / pos).float().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, len(train_ld))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_warmup_lambda(args.epochs * steps, args.warmup_epochs * steps))

    logger = CSVLogger(out_dir / "log.csv")
    save_json(out_dir / "config.json", vars(args))
    best, best_epoch, best_m = -float("inf"), 0, None
    timer = Timer()

    for epoch in range(1, args.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for x, y in tqdm(train_ld, desc=f"epoch {epoch}/{args.epochs}", leave=False,
                         disable=not sys.stderr.isatty()):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            cont, logits = model(x)
            terms = probe_loss(cont, logits, norm.encode(y), y[:, BINARY_IDX],
                               args.contact_weight, pos_weight)
            opt.zero_grad(set_to_none=True)
            terms["loss"].backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            run += terms["loss"].detach().item() * len(x)
            n += len(x)

        val_loss, m, pred, tgt = evaluate(model, val_ld, norm, device, args.contact_weight, pos_weight)
        logger.log({"epoch": epoch, "train_loss": run / n, "val_loss": val_loss,
                    "val_mean_r2": m["_summary"]["mean_r2"],
                    "val_contact_acc": m["_summary"]["contact_accuracy"]})
        if m["_summary"]["mean_r2"] > best:
            best, best_epoch, best_m = m["_summary"]["mean_r2"], epoch, m
            save_checkpoint(out_dir / "oracle_best.pt", model,
                            {"n_frames": n_frames, "base_channels": args.base_channels,
                             "depth": args.depth, "hidden": args.hidden},
                            {"epoch": epoch, "metrics": m, "state_norm": norm.state_dict()})
            plot_scatter(pred, tgt, m, out_dir / "pred_vs_true.png",
                         "supervised oracle: state straight from pixels (val)")
        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"epoch {epoch:4d} | train {run/n:.4f} val {val_loss:.4f} | "
                  f"R² {m['_summary']['mean_r2']:.3f} | contact "
                  f"{m['_summary']['contact_accuracy']:.3f} | {timer.fmt()}")

    save_json(out_dir / "final_metrics.json",
              {"best_epoch": best_epoch, "best_mean_r2": best, "metrics": best_m,
               "n_frames": n_frames, "wall_clock": timer.fmt()})
    print(f"\nbest epoch {best_epoch} ({timer.fmt()})")
    print_table(best_m)


if __name__ == "__main__":
    main()
