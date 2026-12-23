#!/usr/bin/env python3
"""Train the latent world model on the frozen trajectory cache.

    python build_traj.py
    python train_wm.py --transition equiv --epochs 40

The encoder never appears here.  `build_traj.py` already ran it over every frame
of every flight and wrote the codes down, so a step of this is a GRU over 56
numbers -- `[u_rot | z_inv]`, the latent and nothing else -- and the whole model
is half a megabyte of parameters.  The expensive half of this project was the
data build.

Two things in the schedule are load-bearing rather than cosmetic:

* **The horizon ramps.**  Fifteen steps of imagination from a randomly
  initialised recurrent model is fifteen steps of compounding nonsense, and the
  gradient that comes back says little about the first one.  `--horizon-start`
  to `--horizon` over `--ramp-frac` of the run trains the one-step transition
  first and lengthens the rollout under it.  Windows are re-indexed at each ramp,
  which also means short flights take part while the horizon is short instead of
  being dropped from the run entirely.
* **Losses are quoted in units of holding the code still.**  1.0 on any term
  means the model has achieved exactly nothing over freezing the latent, so the
  numbers in the log are readable without a baseline column beside them.

`rot` and `inv` are logged apart and never summed into one headline number.  The
`physics` tier asserts something different about each -- that rotation is
second-order, and that a *nonlinear embedding* of a second-order system still is
-- and the second claim is the shaky one.  "Wins on rotation, loses on z_inv" is
the informative outcome and a single column would hide it.

`--transition {mlp,equiv,physics}` is the ablation ladder; everything else is
held fixed across the three.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rle.traj import SequenceDataset, collate, load_traj_cache
from rle.utils import (CSVLogger, Timer, cosine_warmup_lambda, count_params, env_summary,
                       get_device, save_checkpoint, save_json, set_seed)
from rle.wm import TRANSITIONS, WorldModel, hold_scales, rollout_loss


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="traj_192x128")
    p.add_argument("--out-dir", default=None, help="default: runs/wm_<transition>")
    p.add_argument("--transition", default="equiv", choices=TRANSITIONS)

    p.add_argument("--context", type=int, default=5, help="frames observed before imagining")
    p.add_argument("--horizon", type=int, default=15, help="frames imagined")
    p.add_argument("--horizon-start", type=int, default=3)
    p.add_argument("--ramp-frac", type=float, default=0.35,
                   help="fraction of the run over which the horizon reaches --horizon")
    p.add_argument("--stride", type=int, default=1, help="window stride into each flight")

    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--embed", type=int, default=128)
    p.add_argument("--act-embed", type=int, default=32)
    p.add_argument("--head", type=int, default=128)

    p.add_argument("--w-rot", type=float, default=1.0)
    p.add_argument("--w-inv", type=float, default=1.0)
    p.add_argument("--w-done", type=float, default=0.1)
    p.add_argument("--w-rew", type=float, default=0.0)

    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--steps-per-epoch", type=int, default=600,
                   help="windows are plentiful; an epoch is a fixed number of steps")

    p.add_argument("--max-train-episodes", type=int, default=0, help="0 = all")
    p.add_argument("--max-val-episodes", type=int, default=1000)
    p.add_argument("--overfit", type=int, default=0,
                   help="train and validate on this many episodes -- a wiring check")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def horizon_at(epoch: int, args) -> int:
    """Linear ramp, then flat.  Epoch-granular so the window index is rebuilt rarely."""
    span = max(1.0, args.ramp_frac * args.epochs)
    f = min(1.0, (epoch - 1) / span)
    return int(round(args.horizon_start + f * (args.horizon - args.horizon_start)))


def run_epoch(model, loader, device, args, scales, horizon, opt=None, sched=None,
              max_steps: int | None = None) -> dict:
    train = opt is not None
    model.train(train)
    totals, n = {}, 0
    with torch.set_grad_enabled(train):
        for i, batch in enumerate(loader):
            if max_steps and i >= max_steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            pred = model(batch, args.context, horizon)
            loss, logs = rollout_loss(pred, batch, args.context, scales,
                                      args.w_rot, args.w_inv, args.w_done, args.w_rew)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                sched.step()
            b = batch["u_rot"].shape[0]
            for k, v in logs.items():
                totals[k] = totals.get(k, 0.0) + float(v) * b
            n += b
    return {k: v / max(n, 1) for k, v in totals.items()}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    args.out_dir = args.out_dir or f"runs/wm_{args.transition}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(env_summary(device))

    meta = json.loads((Path(args.data_dir) / "traj_meta.json").read_text())
    enc = meta["encoder_config"]          # the frozen encoder's own geometry
    n_train = args.overfit or args.max_train_episodes
    train_cache = load_traj_cache(args.data_dir, "train", max_episodes=n_train)
    val_cache = (train_cache if args.overfit else
                 load_traj_cache(args.data_dir, "val", max_episodes=args.max_val_episodes))
    print(f"train {train_cache['n_episodes']} flights / {train_cache['n_frames']} frames | "
          f"val {val_cache['n_episodes']} / {val_cache['n_frames']}")

    # the unit every loss term is quoted in, fitted on train at the full horizon
    sc = hold_scales(train_cache, horizon=args.horizon)
    scales = {**sc, "inv_std": torch.from_numpy(sc["inv_std"]).to(device)}
    print(f"hold baseline over k=1..{args.horizon}: rot {sc['rot']:.4f} "
          f"({np.degrees(np.arccos(1 - sc['rot'])):.1f} deg) inv {sc['inv']:.4f}"
          "  -- a loss term of 1.0 means no better than freezing the code")

    train_ds = SequenceDataset(train_cache, args.context, args.horizon_start, args.stride,
                               seed=args.seed)
    val_ds = SequenceDataset(val_cache, args.context, args.horizon, args.stride, seed=args.seed)
    ctx = "fork" if (args.num_workers > 0 and "fork" in mp.get_all_start_methods()) else None
    common = dict(num_workers=args.num_workers, collate_fn=collate,
                  pin_memory=device.type == "cuda", drop_last=False,
                  multiprocessing_context=ctx, persistent_workers=args.num_workers > 0)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, **common)

    model = WorldModel(rot_freqs=tuple(enc["rot_freqs"]),
                       inv_dim=enc["inv_dim"], hidden=args.hidden,
                       embed=args.embed, act_embed=args.act_embed, head=args.head,
                       transition=args.transition,
                       predict_done=args.w_done > 0, predict_reward=args.w_rew > 0).to(device)
    print(f"WorldModel[{args.transition}]: {count_params(model)/1e3:.0f}k params | "
          f"obs {model.obs_dim} -> h {args.hidden} | context {args.context} "
          f"horizon {args.horizon_start}->{args.horizon}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_warmup_lambda(total, int(args.warmup_epochs * args.steps_per_epoch)))

    start_epoch, best = 1, float("inf")
    state_path = out_dir / "state_last.pt"
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_epoch, best = st["epoch"] + 1, st["best"]
        print(f"resumed from {state_path} at epoch {st['epoch']} (best {best:.4f})")

    logger = CSVLogger(out_dir / "log.csv", append=start_epoch > 1)
    save_json(out_dir / "config.json", {**vars(args), "encoder_config": enc,
                                       "encoder_ckpt": meta["ckpt"]})
    save_json(out_dir / "scales.json",
              {k: v for k, v in sc.items() if not isinstance(v, np.ndarray)})
    timer = Timer()
    hz = None

    for epoch in range(start_epoch, args.epochs + 1):
        h = horizon_at(epoch, args)
        if h != hz:
            train_ds.set_horizon(args.context, h)
            hz = h
            train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **common)
            print(f"  horizon -> {h}  ({len(train_ds)} windows of "
                  f"{args.context}+{h}, {100*len(train_ds)/train_ds.n_candidates:.0f}% "
                  "with a fully-visible context)")

        tr = run_epoch(model, train_ld, device, args, scales, h, opt, sched,
                       max_steps=args.steps_per_epoch)
        row = {"epoch": epoch, "horizon": h, "lr": sched.get_last_lr()[0],
               **{f"train_{k}": v for k, v in tr.items()}}

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            # always at the full horizon, so the column means the same thing all run
            va = run_epoch(model, val_ld, device, args, scales, args.horizon)
            row.update({f"val_{k}": v for k, v in va.items()})
            print(f"epoch {epoch:4d} | H {h:2d} | val loss {va['loss']:6.3f} "
                  f"| rot {va['rot']:.3f} ({va['rot_deg']:5.2f}deg) "
                  f"inv {va['inv']:.3f} | {timer.fmt()}", flush=True)
            if va["loss"] < best:
                best = va["loss"]
                save_checkpoint(out_dir / "model_best.pt", model, model.config(),
                                {"epoch": epoch, "val": va, "scales": sc, "args": vars(args)})
        logger.log(row)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "best": best,
                    "config": model.config()}, state_path)

    save_checkpoint(out_dir / "model_last.pt", model, model.config(),
                    {"epoch": args.epochs, "scales": sc, "args": vars(args)})
    print(f"done in {timer.fmt()}; best val loss {best:.4f} -> {out_dir}/model_best.pt")


if __name__ == "__main__":
    main()
