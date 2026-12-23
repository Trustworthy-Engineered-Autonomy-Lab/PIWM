#!/usr/bin/env python3
"""Stage 2: read the physical state off the frozen stage-1 latents.

The VAE is loaded, frozen, and used only to produce mu for every cached frame.
Those latents are precomputed once (the encoder is deterministic at eval time),
then a probe maps them to the 8-dim LunarLander state.

    python train_probe.py --vae runs/vae/vae_best.pt --arch transformer
    python train_probe.py --vae runs/vae/vae_best.pt --arch linear   # decodability baseline

A single frame does not contain velocity, so vx / vy / angular_vel are only
recoverable when the frame cache was built with --stack K>1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from lle.data import (
    BINARY_IDX, CONTINUOUS_IDX, STATE_KEYS, StackDataset, StateNormalizer, load_frame_cache,
)
from lle.eval import metrics, plot_scatter, print_table
from lle.models import ConvVAE, build_probe, probe_loss
from lle.utils import (
    CSVLogger, Timer, cosine_warmup_lambda, count_params, env_summary,
    get_device, save_checkpoint, save_json, set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--vae", default="runs/vae/vae_best.pt")
    p.add_argument("--out-dir", default=None, help="default: runs/probe_<arch>")
    # model
    p.add_argument("--arch", choices=["transformer", "mlp", "linear"], default="transformer")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-groups", type=int, default=8, help="latent chunks per frame -> tokens")
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--hidden", type=int, default=512, help="MLP baseline width")
    p.add_argument("--dropout", type=float, default=0.1)
    # latents
    p.add_argument("--latent-noise", type=float, default=0.0,
                   help="std of Gaussian noise added to standardised latents during training; "
                        "a cheap regulariser given only a few thousand samples")
    p.add_argument("--use-sampled-z", action="store_true",
                   help="sample z ~ q(z|x) each epoch instead of using mu (stronger augmentation)")
    # objective
    p.add_argument("--contact-weight", type=float, default=1.0)
    p.add_argument("--balance-contacts", action="store_true", default=True,
                   help="pos_weight on the contact BCE (contacts are ~19%% of frames)")
    p.add_argument("--no-balance-contacts", dest="balance_contacts", action="store_false")
    # optimisation
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=2)
    # bookkeeping
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--encode-batch-size", type=int, default=128)
    return p.parse_args()


def load_vae(path: str | Path, device: torch.device) -> ConvVAE:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    c = ckpt["config"]
    model = ConvVAE(c["latent_dim"], c["base_channels"], c["depth"], in_hw=tuple(c["in_hw"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"loaded frozen VAE from {path} (epoch {ckpt.get('epoch', '?')}, "
          f"val_recon {ckpt.get('val_recon', float('nan')):.2f}, z={c['latent_dim']})")
    return model


@torch.no_grad()
def encode_split(vae: ConvVAE, cache: dict, device: torch.device, bs: int, desc: str):
    """Run the frozen encoder over every frame of every stack.

    Returns mu [N, K, D], logvar [N, K, D] and the target state [N, 8].
    """
    ds = StackDataset(cache)
    ld = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    mus, lvs, ys = [], [], []
    for x, y in tqdm(ld, desc=f"encoding {desc}", leave=False, disable=not sys.stderr.isatty()):
        b, k = x.shape[:2]
        mu, logvar = vae.encode(x.flatten(0, 1).to(device, non_blocking=True))
        mus.append(mu.view(b, k, -1).cpu())
        lvs.append(logvar.view(b, k, -1).cpu())
        ys.append(y)
    return torch.cat(mus), torch.cat(lvs), torch.cat(ys)



@torch.no_grad()
def evaluate(probe, loader, norm, device, contact_weight, pos_weight):
    probe.eval()
    preds, contacts, targets = [], [], []
    tot, n = 0.0, 0
    for z, y in loader:
        z, y = z.to(device), y.to(device)
        cont, logits = probe(z)
        terms = probe_loss(cont, logits, norm.encode(y), y[:, BINARY_IDX], contact_weight, pos_weight)
        tot += float(terms["loss"]) * len(z)
        n += len(z)
        preds.append(norm.decode(cont).cpu())
        contacts.append(torch.sigmoid(logits).cpu())
        targets.append(y.cpu())
    pred = torch.cat(preds).numpy()
    prob = torch.cat(contacts).numpy()
    tgt = torch.cat(targets).numpy()
    m = metrics(pred, tgt[:, CONTINUOUS_IDX], prob, tgt[:, BINARY_IDX])
    return tot / n, m, pred, prob, tgt



def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = Path(args.out_dir or f"runs/probe_{args.arch}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(env_summary(device))

    data_dir = Path(args.data_dir)
    train_cache = load_frame_cache(data_dir / "frames_train.npz")
    val_cache = load_frame_cache(data_dir / "frames_val.npz")

    vae = load_vae(args.vae, device)
    mu_tr, lv_tr, y_tr = encode_split(vae, train_cache, device, args.encode_batch_size, "train")
    mu_va, lv_va, y_va = encode_split(vae, val_cache, device, args.encode_batch_size, "val")
    n_frames, latent_dim = mu_tr.shape[1], mu_tr.shape[2]
    print(f"latents: train {tuple(mu_tr.shape)}  val {tuple(mu_va.shape)}")
    if n_frames == 1:
        print("NOTE: stack=1 -> a single static frame. vx / vy / angular_vel are not observable "
              "from one frame; expect near-zero R² on those. Rebuild with --stack 4 to fix.")

    # standardise latents with train statistics so the probe sees unit-scale inputs
    z_mean, z_std = mu_tr.mean((0, 1)), mu_tr.std((0, 1)).clamp_min(1e-6)
    zn_tr, zn_va = (mu_tr - z_mean) / z_std, (mu_va - z_mean) / z_std
    norm = StateNormalizer.fit(y_tr.numpy())

    # posterior std, carried per-sample so it survives shuffling (used by --use-sampled-z)
    std_tr = ((lv_tr * 0.5).exp() / z_std) if args.use_sampled_z else torch.zeros_like(zn_tr)
    train_ds = TensorDataset(zn_tr, std_tr, y_tr)
    val_ds = TensorDataset(zn_va, y_va)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.num_workers)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size * 4, shuffle=False, num_workers=0)

    kw = dict(n_groups=args.n_groups, d_model=args.d_model, depth=args.depth, n_heads=args.n_heads,
              mlp_ratio=args.mlp_ratio, dropout=args.dropout, hidden=args.hidden)
    probe = build_probe(args.arch, latent_dim, n_frames, **kw).to(device)
    print(f"probe [{args.arch}]: {count_params(probe)/1e6:.2f}M params, "
          f"input {n_frames}x{latent_dim}"
          + (f", {n_frames * args.n_groups + 1} tokens" if args.arch == "transformer" else ""))

    pos_weight = None
    if args.balance_contacts:
        pos = y_tr[:, BINARY_IDX].mean(0).clamp(1e-3, 1 - 1e-3)
        pos_weight = ((1 - pos) / pos).to(device)
        print(f"contact pos_weight: {pos_weight.cpu().numpy().round(2).tolist()}")

    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, len(train_ld))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_warmup_lambda(args.epochs * steps, args.warmup_epochs * steps))

    logger = CSVLogger(out_dir / "log.csv")
    save_json(out_dir / "config.json", vars(args))
    best, best_epoch = -float("inf"), 0
    timer = Timer()

    for epoch in range(1, args.epochs + 1):
        probe.train()
        run, n = 0.0, 0
        for z, zstd, y in train_ld:
            z, zstd, y = z.to(device), zstd.to(device), y.to(device)
            if args.use_sampled_z:
                # re-sample from q(z|x); the encoder posterior width is free augmentation
                z = z + torch.randn_like(z) * zstd
            if args.latent_noise > 0:
                z = z + torch.randn_like(z) * args.latent_noise
            cont, logits = probe(z)
            terms = probe_loss(cont, logits, norm.encode(y), y[:, BINARY_IDX],
                               args.contact_weight, pos_weight)
            opt.zero_grad(set_to_none=True)
            terms["loss"].backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(probe.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            run += terms["loss"].detach().item() * len(z)
            n += len(z)

        val_loss, m, pred, prob, tgt = evaluate(probe, val_ld, norm, device,
                                                args.contact_weight, pos_weight)
        row = {"epoch": epoch, "lr": sched.get_last_lr()[0], "train_loss": run / n,
               "val_loss": val_loss, "val_mean_r2": m["_summary"]["mean_r2"],
               "val_contact_acc": m["_summary"]["contact_accuracy"]}
        row.update({f"r2_{STATE_KEYS[k]}": m[STATE_KEYS[k]]["r2"] for k in CONTINUOUS_IDX})
        logger.log(row)

        if m["_summary"]["mean_r2"] > best:
            best, best_epoch = m["_summary"]["mean_r2"], epoch
            save_checkpoint(out_dir / "probe_best.pt", probe,
                            {"arch": args.arch, "latent_dim": latent_dim, "n_frames": n_frames, **kw},
                            {"epoch": epoch, "metrics": m,
                             "state_norm": norm.state_dict(),
                             "latent_norm": {"mean": z_mean.tolist(), "std": z_std.tolist()},
                             "vae_path": str(args.vae)})
            plot_scatter(pred, tgt, m, out_dir / "pred_vs_true.png",
                         f"stage 2 [{args.arch}]: state read off frozen VAE latents (val)")

        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            per_dim = "  ".join(f"{STATE_KEYS[k][:5]} {m[STATE_KEYS[k]]['r2']:5.2f}" for k in CONTINUOUS_IDX)
            print(f"epoch {epoch:4d} | train {run/n:.4f} val {val_loss:.4f} | "
                  f"R² {m['_summary']['mean_r2']:.3f} | contact {m['_summary']['contact_accuracy']:.3f} | "
                  f"{per_dim} | {timer.fmt()}")

    ckpt = torch.load(out_dir / "probe_best.pt", map_location="cpu", weights_only=False)
    m = ckpt["metrics"]
    save_json(out_dir / "final_metrics.json",
              {"best_epoch": best_epoch, "best_mean_r2": best, "metrics": m,
               "arch": args.arch, "n_frames": n_frames, "latent_dim": latent_dim,
               "wall_clock": timer.fmt()})

    print(f"\nbest epoch {best_epoch} ({timer.fmt()})")
    print_table(m)
    print(f"\nsaved {out_dir/'probe_best.pt'}, {out_dir/'pred_vs_true.png'}, "
          f"{out_dir/'final_metrics.json'}")


if __name__ == "__main__":
    main()
