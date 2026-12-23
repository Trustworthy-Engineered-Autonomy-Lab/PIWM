#!/usr/bin/env python3
"""Train the rotation-equivariant VAE on the intervention cache.

    python build_pairs.py --size 192x128 --n-train 4000 --n-val 1000 --variants 4
    python train.py --data-dir pairs_192x128_v4 --epochs 200

The objective is a beta-VAE plus the two halves of the rotation contract; see
`rle/losses.py` for what each weight means and why the latent terms carry larger
numbers than the pixel ones.  `--w-cross 0 --w-equiv-rot 0 --w-equiv-inv 0`
falls back to an ordinary VAE on the same frames, which is the ablation to
compare against.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from rle.data import PairDataset, VariantDataset, load_cache
from rle.eval import (angle_readout, counterfactual_figure, cross_decode_report, encode_variants,
                      fit_phase, invariance_report, print_report, sweep_figure)
from rle.losses import pair_loss
from rle.models import RotEquivVAE
from rle.utils import (CSVLogger, Timer, cosine_warmup_lambda, count_params, env_summary,
                       get_device, save_checkpoint, save_json, set_seed)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="pairs_192x128_v4")
    p.add_argument("--out-dir", default="runs/rotvae")
    p.add_argument("--resume", action="store_true",
                   help="continue from <out-dir>/state_last.pt: weights, optimiser moments, "
                        "schedule position and epoch counter, so the cosine decay lands where "
                        "it was going to")
    p.add_argument("--init-from", default=None, metavar="CKPT",
                   help="warm start from a checkpoint's weights with a fresh optimiser and a "
                        "fresh schedule. Unlike --resume this restarts the cosine decay, so "
                        "say what you mean: it is a new run seeded by an old one")
    # latent
    p.add_argument("--inv-dim", type=int, default=48, help="size of the rotation-invariant block")
    p.add_argument("--rot-freqs", type=int, nargs="+", default=[1, 1, 2, 2],
                   help="one SO(2) frequency per circle block; frequency-1 blocks are the "
                        "only ones that pin the angle unambiguously, higher ones add precision")
    # trunk
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=4, help="stride-2 stages after the full-res stem")
    p.add_argument("--head-ch", type=int, default=64, help="channels at the flattened bottleneck")
    p.add_argument("--crop", type=int, default=48,
                   help="side of the full-resolution window the rotation block is read from. "
                        "The lander spans ~20 px and a large rotation sweeps its legs out to "
                        "~34 px, so 48 covers the assembly at any angle")
    p.add_argument("--crop-base", type=int, default=32)
    p.add_argument("--crop-depth", type=int, default=3)
    p.add_argument("--no-coords", dest="coords", action="store_false", default=True)
    p.add_argument("--no-mask-head", dest="mask_head", action="store_false", default=True)
    p.add_argument("--grad-checkpoint", action="store_true", default=False,
                   help="recompute the conv stages in the backward pass. A step is two "
                        "encodes and two decodes at full resolution, so activations "
                        "dominate; this trades ~15%% step time for ~1.6x the batch size")
    p.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    # objective
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--beta-warmup-epochs", type=int, default=10)
    p.add_argument("--free-bits", type=float, default=0.5)
    p.add_argument("--fg-weight", type=float, default=40.0,
                   help="extra reconstruction weight on lander pixels; 40 lifts its share of "
                        "the loss from 0.5%% to ~17%%")
    p.add_argument("--w-mask", type=float, default=1.0, help="silhouette BCE weight")
    p.add_argument("--w-cross", type=float, default=1.0,
                   help="counterfactual decode; 1.0 puts it level with ordinary reconstruction")
    p.add_argument("--w-equiv-rot", type=float, default=500.0,
                   help="the term that has to bootstrap everything else: until z_rot\n                        tracks the angle, the counterfactual decode has nothing to use")
    p.add_argument("--w-equiv-inv", type=float, default=200.0)
    p.add_argument("--w-centre", type=float, default=20.0,
                   help="localiser weight, applied to the squared pixel error of the crop "
                        "centre. The rotation block reads whatever window this points at, so "
                        "it has to converge first -- and it is competing with a "
                        "reconstruction summed over 74k pixels")
    p.add_argument("--equiv-warmup-epochs", type=int, default=10,
                   help="ramp the latent terms in. Until the localiser is accurate the "
                        "rotation block is reading an arbitrary window, so asking it for "
                        "equivariance early is asking it to fit noise")
    p.add_argument("--mask-dilate", type=int, default=2)
    p.add_argument("--recon-both", action="store_true",
                   help="also decode x_b each step; pairs already appear in both orders "
                        "across an epoch, so this costs ~35%% per step for a tighter estimate")
    # optimisation
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--pairs-per-scene", type=int, default=2, help="pairs drawn per scene per epoch")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16"], default="auto",
                   help="bf16 where the GPU has it. The objective sums ~74k weighted pixels "
                        "twice, so a loss of ~1e5 is normal and fp16 gradient scaling "
                        "overflows on it until the scaler backs off; bf16 has fp32 range "
                        "and sidesteps that entirely")
    p.add_argument("--num-workers", type=int, default=4)
    # bookkeeping
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--figure-every", type=int, default=20)
    p.add_argument("--probe-every", type=int, default=20,
                   help="epochs between the (slower) angle-readout and IoU diagnostics")
    return p.parse_args()


def amp_dtype_for(args, device) -> torch.dtype | None:
    if not args.amp or device.type != "cuda":
        return None
    if args.amp_dtype == "fp16":
        return torch.float16
    if args.amp_dtype == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def weights(args) -> dict:
    return {"fg": args.fg_weight, "mask": args.w_mask, "cross": args.w_cross,
            "equiv_rot": args.w_equiv_rot, "equiv_inv": args.w_equiv_inv,
            "centre": args.w_centre}


SCALARS = ("loss", "recon", "recon_rgb", "recon_mask", "cross", "cross_rgb", "kl",
           "equiv_rot", "equiv_inv", "equiv_inv_raw", "equiv_angle_err", "centre", "centre_px",
           "px_mse", "lander_mse", "cross_lander_mse")


def run_epoch(model, loader, device, beta, w, args, opt=None, sched=None, scaler=None, desc=""):
    train = opt is not None
    model.train(train)
    tot = {k: 0.0 for k in SCALARS}
    n = 0
    amp_dtype = amp_dtype_for(args, device)
    pbar = tqdm(loader, desc=desc, leave=False, disable=not sys.stderr.isatty())
    for batch in pbar:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                terms = pair_loss(model, batch, beta, w, args.free_bits, args.mask_dilate,
                                  args.recon_both)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(terms["loss"]).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
        b = batch["x_a"].shape[0]
        for k in tot:
            tot[k] += float(terms[k].detach()) * b
        n += b
        if train:
            pbar.set_postfix(recon=f"{tot['recon']/n:.0f}", eq=f"{tot['equiv_rot']/n:.3f}",
                             ang=f"{np.degrees(tot['equiv_angle_err']/n):.1f}deg",
                             px=f"{tot['centre_px']/n:.1f}")
    pbar.close()
    return {k: v / max(n, 1) for k, v in tot.items()}


@torch.no_grad()
def diagnostics(model, val_cache, val_variants, train_variants, device, args, n_phase=4000):
    """Angle readout, invariance and counterfactual IoU on the val split.

    The train split appears only to fit the readout's phase offsets -- four
    numbers -- so a subsample is plenty and keeps the mid-training diagnostic
    from costing a second forward pass over everything.
    """
    ld = lambda ds: DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    phase_ds = train_variants
    if len(phase_ds) > n_phase:
        phase_ds = Subset(phase_ds, range(0, len(phase_ds), len(phase_ds) // n_phase))
    tr = encode_variants(model, ld(phase_ds), device)
    va = encode_variants(model, ld(val_variants), device)
    freqs = model.action.freqs
    phase = fit_phase(tr["u_rot"], tr["theta"], freqs)          # fitted on train only
    ang = angle_readout(va["u_rot"], va["theta"], freqs, phase)
    inv = invariance_report(va["mu_inv"], val_variants.n_variants)
    cd = cross_decode_report(model, val_cache, device)
    return {"angle": ang, "invariance": inv, "cross_decode": cd, "phase": phase.tolist(),
            "_val": va}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True  # fixed shapes throughout
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(env_summary(device))

    data_dir = Path(args.data_dir)
    if not (data_dir / "pairs_train.npz").exists():
        raise SystemExit(f"no intervention cache in {data_dir}; run build_pairs.py first")
    train_cache = load_cache(data_dir / "pairs_train.npz")
    val_cache = load_cache(data_dir / "pairs_val.npz")
    if "masks" not in train_cache and (args.mask_head or args.fg_weight > 0 or args.w_centre > 0):
        raise SystemExit("this cache was built with --no-masks. The silhouette loss, the mask "
                         "head and the localiser all read that mask, and without the localiser "
                         "the rotation block has no window to read -- rebuild the cache, or "
                         "pass --no-mask-head --fg-weight 0 --w-centre 0 and expect the "
                         "rotation contract not to train.")

    train_ds = PairDataset(train_cache, args.pairs_per_scene, seed=args.seed)
    # one fixed pair per val scene: the val curve should measure the model, not
    # a fresh draw of pairs, and a second pass costs epoch time for nothing
    val_ds = PairDataset(val_cache, 1, deterministic=True)
    hw = train_cache["image_hw"]
    print(f"data: {train_ds.n_scenes} train / {val_ds.n_scenes} val scenes x "
          f"{train_ds.n_variants} variants, {hw[1]}x{hw[0]} px, "
          f"{len(train_ds)} pairs per epoch")

    pin = device.type == "cuda"
    # The cache is >1 GiB of read-only uint8 held on the dataset.  Python 3.14
    # starts workers with `forkserver` by default, which pickles all of it to
    # every worker and dies on the way; `fork` shares the same pages copy-on-
    # write instead.
    ctx = "fork" if (args.num_workers > 0 and "fork" in mp.get_all_start_methods()) else None
    common = dict(num_workers=args.num_workers, pin_memory=pin,
                  persistent_workers=args.num_workers > 0,
                  **({"multiprocessing_context": ctx} if ctx else {}))
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          **common)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, **common)

    model = RotEquivVAE(inv_dim=args.inv_dim, rot_freqs=tuple(args.rot_freqs),
                        base=args.base_channels, depth=args.depth, head_ch=args.head_ch,
                        in_hw=hw, use_coords=args.coords, mask_head=args.mask_head,
                        grad_checkpoint=args.grad_checkpoint, crop=args.crop,
                        crop_base=args.crop_base, crop_depth=args.crop_depth).to(device)
    print(f"RotEquivVAE: {count_params(model)/1e6:.2f}M params | latent {model.latent_dim} "
          f"= {model.rot_dim} rot (freqs {list(model.action.freqs)}) + {args.inv_dim} inv | "
          f"{hw[0]}x{hw[1]} -> {model.feat_hw[0]}x{model.feat_hw[1]}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, len(train_ld))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_warmup_lambda(args.epochs * steps, args.warmup_epochs * steps))
    amp_dtype = amp_dtype_for(args, device)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    print(f"autocast: {amp_dtype if amp_dtype else 'off (fp32)'}")

    train_variants = VariantDataset(train_cache)
    val_variants = VariantDataset(val_cache)
    start_epoch, best = 1, float("inf")
    state_path = out_dir / "state_last.pt"
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, best = st["epoch"] + 1, st["best"]
        print(f"resumed from {state_path} at epoch {st['epoch']} (best {best:.1f})")
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"warm start from {args.init_from} (was epoch {ck.get('epoch')}); "
              f"optimiser and schedule start fresh")

    # appending keeps a resumed run's history in one file
    logger = CSVLogger(out_dir / "log.csv", append=start_epoch > 1)
    save_json(out_dir / "config.json", vars(args))
    timer = Timer()

    for epoch in range(start_epoch, args.epochs + 1):
        beta = args.beta * min(1.0, epoch / max(1, args.beta_warmup_epochs))
        ramp = min(1.0, epoch / max(1, args.equiv_warmup_epochs))
        w = weights(args)
        w["equiv_rot"] *= ramp
        w["equiv_inv"] *= ramp
        w["cross"] *= ramp

        tr = run_epoch(model, train_ld, device, beta, w, args, opt, sched, scaler,
                       desc=f"epoch {epoch}/{args.epochs}")
        row = {"epoch": epoch, "beta": beta, "equiv_ramp": ramp, "lr": sched.get_last_lr()[0],
               **{f"train_{k}": v for k, v in tr.items()}}

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            va = run_epoch(model, val_ld, device, beta, weights(args), args, desc="val")
            row.update({f"val_{k}": v for k, v in va.items()})
            print(f"epoch {epoch:4d} | recon {va['recon']:8.1f} kl {va['kl']:6.2f} "
                  f"| cross {va['cross']:8.1f} | equiv {va['equiv_rot']:.4f} "
                  f"({np.degrees(va['equiv_angle_err']):5.2f}°) inv {va['equiv_inv']:.4f} "
                  f"| centre {va['centre_px']:.2f}px | lander-mse {va['lander_mse']:.4f} "
                  f"| {timer.fmt()}")
            # selection tracks the counterfactual decode: it is the term that carries
            # both halves of the contract, and it is what the model is *for*
            score = va["cross"] + va["recon"]
            if score < best:
                best = score
                save_checkpoint(out_dir / "model_best.pt", model, model.config(),
                                {"epoch": epoch, "val": va})

        if args.probe_every and (epoch % args.probe_every == 0 or epoch == args.epochs):
            rep = diagnostics(model, val_cache, val_variants, train_variants, device, args)
            print_report({**rep, "equivariance": {"angle_err_rad": row.get("val_equiv_angle_err", 0.0)}})
            row.update({
                "angle_mae_deg": rep["angle"]["_combined_f1"]["mae_deg"],
                "angle_within_5deg": rep["angle"]["_combined_f1"]["within_5deg"],
                "inv_ratio": rep["invariance"]["ratio"],
                "cross_iou": rep["cross_decode"]["cross_iou"],
                "recon_iou": rep["cross_decode"]["recon_iou"],
                "no_rotate_iou": rep["cross_decode"]["no_rotate_iou"],
            })

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "config": model.config()}, state_path)

        if args.figure_every and (epoch % args.figure_every == 0 or epoch == args.epochs):
            counterfactual_figure(model, val_cache, device,
                                  out_dir / "figures" / f"counterfactual_e{epoch:04d}.png")
            sweep_figure(model, val_cache, device,
                         out_dir / "figures" / f"sweep_e{epoch:04d}.png")
        logger.log(row)

    save_checkpoint(out_dir / "model_last.pt", model, model.config(), {"epoch": args.epochs})
    rep = diagnostics(model, val_cache, val_variants, train_variants, device, args)
    rep.pop("_val", None)
    final = run_epoch(model, val_ld, device, args.beta, weights(args), args, desc="final")
    save_json(out_dir / "final_metrics.json",
              {"val": final, **rep, "best_score": best, "wall_clock": timer.fmt()})
    print(f"\ndone in {timer.fmt()} | checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
