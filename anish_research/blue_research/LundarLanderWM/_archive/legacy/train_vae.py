#!/usr/bin/env python3
"""Stage 1: train a plain VAE on LunarLander frames. No state supervision.

The VAE never sees the physical state -- states are carried in the frame cache
only so stage 2 and the diagnostics can use them.

    python build_frames.py
    python train_vae.py --epochs 200 --latent-dim 64 --beta 1.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lle.data import FrameDataset, load_frame_cache
from lle.models import ConvVAE, vae_loss
from lle.utils import (
    CSVLogger, Timer, cosine_warmup_lambda, count_params, env_summary,
    get_device, save_checkpoint, save_json, set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs/vae")
    # model
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=4, help="number of stride-2 stages")
    # objective
    p.add_argument("--beta", type=float, default=1.0, help="KL weight (recon is summed over pixels)")
    p.add_argument("--beta-warmup-epochs", type=int, default=10,
                   help="linearly ramp beta from 0; prevents early posterior collapse")
    p.add_argument("--free-bits", type=float, default=0.5,
                   help="per-latent-dim KL floor in nats; 0 disables")
    p.add_argument("--fg-weight", type=float, default=0.0,
                   help="OPTIONAL prior: extra reconstruction weight on non-greyscale (coloured) "
                        "pixels, which is where the lander and flags are. 0 keeps the objective "
                        "fully generic; try 4-8 if the latents ignore the lander.")
    # optimisation
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--hflip", action="store_true",
                   help="augment with horizontal flips (valid for stage 1, but it destroys the "
                        "sign of x/vx/angle, so leave it off if stage 2 uses these latents)")
    p.add_argument("--current-frame-only", action="store_true",
                   help="with --stack K>1, train on the current frame only instead of all K")
    # bookkeeping
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--sample-every", type=int, default=20, help="epochs between reconstruction grids")
    return p.parse_args()


def foreground_weight(x: torch.Tensor, strength: float) -> torch.Tensor | None:
    """Upweight coloured (non-grey) pixels.

    Terrain is white, space is black, the lander/flags/plume are coloured, so
    max-min across the channel axis separates them without touching the state.
    """
    if strength <= 0:
        return None
    chroma = x.amax(1, keepdim=True) - x.amin(1, keepdim=True)  # [B,1,H,W] in [0,1]
    return 1.0 + strength * chroma


@torch.no_grad()
def evaluate(model, loader, device, beta, free_bits, fg_weight, amp_dtype):
    model.eval()
    tot = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "mse_per_pixel": 0.0}
    kl_dims = torch.zeros(model.latent_dim, device=device)
    n = 0
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
            terms = vae_loss(out["logits"].float(), x, out["mu"].float(), out["logvar"].float(),
                             beta, free_bits, foreground_weight(x, fg_weight))
        b = x.shape[0]
        for k in tot:
            tot[k] += float(terms[k]) * b
        kl_dims += terms["kl_per_dim"] * b
        n += b
    kl_dims /= n
    stats = {k: v / n for k, v in tot.items()}
    # a dimension carrying <0.01 nats is indistinguishable from the prior
    stats["active_dims"] = int((kl_dims > 0.01).sum())
    stats["kl_dims"] = kl_dims.cpu().numpy()
    return stats


def save_recon_grid(model, dataset, device, path: Path, n: int = 8, seed: int = 0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    x = torch.stack([dataset[int(i)] for i in idx]).to(device)
    model.eval()
    with torch.no_grad():
        recon = model.reconstruct(x)
    x, recon = x.cpu().numpy(), recon.cpu().numpy()
    err = np.abs(x - recon).mean(1)

    fig, axes = plt.subplots(3, len(idx), figsize=(1.9 * len(idx), 5.0))
    axes = np.atleast_2d(axes)
    for j in range(len(idx)):
        axes[0, j].imshow(x[j].transpose(1, 2, 0))
        axes[1, j].imshow(recon[j].transpose(1, 2, 0).clip(0, 1))
        axes[2, j].imshow(err[j], cmap="inferno", vmin=0, vmax=max(err[j].max(), 1e-6))
        for r in range(3):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
    for r, lab in enumerate(["input", "recon", "|error|"]):
        axes[r, 0].set_ylabel(lab, fontsize=9)
    fig.suptitle(path.stem, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(env_summary(device))

    data_dir = Path(args.data_dir)
    if not (data_dir / "frames_train.npz").exists():
        raise SystemExit(f"no frame cache in {data_dir}; run build_frames.py first")
    train_cache = load_frame_cache(data_dir / "frames_train.npz")
    val_cache = load_frame_cache(data_dir / "frames_val.npz")

    flatten = not args.current_frame_only
    train_ds = FrameDataset(train_cache, flatten_stack=flatten, augment_hflip=args.hflip)
    val_ds = FrameDataset(val_cache, flatten_stack=flatten, augment_hflip=False)
    print(f"stage 1 data: {len(train_ds)} train / {len(val_ds)} val images "
          f"(stack={train_cache['images'].shape[1]}, flatten={flatten})")

    pin = device.type == "cuda"
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.num_workers, pin_memory=pin,
                          persistent_workers=args.num_workers > 0)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.num_workers, pin_memory=pin,
                        persistent_workers=args.num_workers > 0)

    h, w = train_cache["images"].shape[2:4]
    model = ConvVAE(args.latent_dim, args.base_channels, args.depth, in_hw=(h, w)).to(device)
    print(f"ConvVAE: {count_params(model)/1e6:.2f}M params, "
          f"{h}x{w} -> {model.feat_hw[0]}x{model.feat_hw[1]} -> z{args.latent_dim}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.999))
    steps_per_epoch = max(1, len(train_ld))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_warmup_lambda(args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch))
    amp_dtype = torch.float16 if (args.amp and device.type == "cuda") else None
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    logger = CSVLogger(out_dir / "log.csv")
    save_json(out_dir / "config.json", vars(args))
    best = float("inf")
    timer = Timer()

    for epoch in range(1, args.epochs + 1):
        beta = args.beta * min(1.0, epoch / max(1, args.beta_warmup_epochs))
        model.train()
        run = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
        n = 0
        # bars only when attached to a terminal; they are noise in a redirected log
        pbar = tqdm(train_ld, desc=f"epoch {epoch}/{args.epochs}", leave=False,
                    disable=not sys.stderr.isatty())
        for x in pbar:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(x)
            terms = vae_loss(out["logits"].float(), x, out["mu"].float(), out["logvar"].float(),
                             beta, args.free_bits, foreground_weight(x, args.fg_weight))
            opt.zero_grad(set_to_none=True)
            scaler.scale(terms["loss"]).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            b = x.shape[0]
            for k in run:
                run[k] += terms[k].detach().item() * b
            n += b
            pbar.set_postfix(recon=f"{run['recon']/n:.1f}", kl=f"{run['kl']/n:.2f}")
        train_stats = {k: v / n for k, v in run.items()}

        row = {"epoch": epoch, "beta": beta, "lr": sched.get_last_lr()[0],
               "train_loss": train_stats["loss"], "train_recon": train_stats["recon"],
               "train_kl": train_stats["kl"]}

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            v = evaluate(model, val_ld, device, beta, args.free_bits, args.fg_weight, amp_dtype)
            row.update({"val_loss": v["loss"], "val_recon": v["recon"], "val_kl": v["kl"],
                        "val_mse_per_pixel": v["mse_per_pixel"], "active_dims": v["active_dims"]})
            print(f"epoch {epoch:4d} | train recon {train_stats['recon']:8.2f} kl {train_stats['kl']:6.2f} "
                  f"| val recon {v['recon']:8.2f} kl {v['kl']:6.2f} "
                  f"| px-mse {v['mse_per_pixel']:.5f} | active {v['active_dims']}/{args.latent_dim} "
                  f"| beta {beta:.3f} | {timer.fmt()}")
            # select on reconstruction: it is the part stage 2 actually consumes
            if v["recon"] < best:
                best = v["recon"]
                save_checkpoint(out_dir / "vae_best.pt", model,
                                {"latent_dim": args.latent_dim, "base_channels": args.base_channels,
                                 "depth": args.depth, "in_hw": [h, w]},
                                {"epoch": epoch, "val_recon": best,
                                 "kl_per_dim": v["kl_dims"].tolist()})
        logger.log(row)

        if args.sample_every and (epoch % args.sample_every == 0 or epoch == args.epochs):
            save_recon_grid(model, val_ds, device, out_dir / "samples" / f"recon_epoch{epoch:04d}.png")

    save_checkpoint(out_dir / "vae_last.pt", model,
                    {"latent_dim": args.latent_dim, "base_channels": args.base_channels,
                     "depth": args.depth, "in_hw": [h, w]}, {"epoch": args.epochs})
    final = evaluate(model, val_ld, device, args.beta, args.free_bits, args.fg_weight, amp_dtype)
    save_json(out_dir / "final_metrics.json",
              {"val_recon": final["recon"], "val_kl": final["kl"],
               "val_mse_per_pixel": final["mse_per_pixel"], "active_dims": final["active_dims"],
               "kl_per_dim": final["kl_dims"].tolist(), "best_val_recon": best,
               "wall_clock": timer.fmt()})
    print(f"\ndone in {timer.fmt()} | best val recon {best:.2f} | "
          f"active dims {final['active_dims']}/{args.latent_dim}")
    print(f"checkpoints: {out_dir/'vae_best.pt'}, {out_dir/'vae_last.pt'}")


if __name__ == "__main__":
    main()
