#!/usr/bin/env python3
"""Score a trained checkpoint against the rotation contract and draw the figures.

    python evaluate.py --ckpt runs/rotvae_v2/model_best.pt --data-dir pairs_192x128_c96_v4

`--truth-sweep` additionally replays a handful of val episodes and re-renders
them at a dense ladder of angles, so the decoded sweep can be put next to the
frames the simulator would actually have produced.  That is the strongest form
of the claim -- the cached variants only cover four angles per scene, and a
model can look right on those while interpolating badly between them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rle.data import VariantDataset, load_cache
from rle.eval import (angle_figure, angle_readout, counterfactual_figure, cross_decode_report,
                      encode_variants, fit_phase, invariance_report, print_report, sweep_figure,
                      wrap)
from rle.demo import load_model
from rle.utils import get_device, save_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/rotvae_v2/model_best.pt")
    p.add_argument("--data-dir", default="pairs_192x128_c96_v4")
    p.add_argument("--out-dir", default=None, help="default: <ckpt dir>/eval")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-scenes", type=int, default=512, help="scenes for the IoU report")
    p.add_argument("--truth-sweep", action="store_true",
                   help="re-render a dense angle ladder from the simulator for side-by-side")
    p.add_argument("--sweep-scenes", type=int, default=4)
    p.add_argument("--sweep-steps", type=int, default=9)
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# ground-truth sweep
# --------------------------------------------------------------------------- #
@torch.no_grad()
def truth_sweep_figure(model, cache, device, path: Path, n: int, steps: int, env_id: str,
                       root: Path, seed: int = 0):
    """Decoded latent sweep above the simulator's own render of the same angles.

    Both rows start from the same encoded frame; the top row rotates the latent,
    the bottom re-runs the renderer.  A model that has the contract shows the
    same lander turning through the same poses over a scene that does not move.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rle.data import read_manifest
    from rle.eval import pick_scenes
    from rle.render import make_env, render_variants, replay_to

    records = {r.idx: r for r in read_manifest(root)}
    rng = np.random.default_rng(seed)
    idx = pick_scenes(cache, rng, n)
    n = len(idx)
    hw = cache["image_hw"]
    deltas = np.linspace(-np.pi, np.pi, steps)

    env = make_env(env_id)
    fig, axes = plt.subplots(2 * n, steps, figsize=(1.5 * steps, 1.05 * 2 * n), squeeze=False)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])

    for r, i in enumerate(idx):
        rec = records[int(cache["traj"][i])]
        with np.load(root / rec.path) as z:
            acts, repeat = z["action"], int(z["action_repeat"])
        replay_to(env, int(cache["seed"][i]), acts, repeat, int(cache["t"][i]))
        theta0 = float(cache["angles"][i, 0])
        true_frames, _, _, _ = render_variants(env, theta0 + deltas, hw, want_masks=False)

        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)[None]) \
            .permute(0, 3, 1, 2).float().div_(255.).to(device)
        x = to_t(cache["images"][i, 0])
        z_code = model.mean_code(model.encode(x, to_t(cache["crops"][i, 0])))
        dec = []
        for dv in deltas:
            d = torch.full((1,), float(dv), device=device)
            img = torch.sigmoid(model.decode(model.rotate_code(z_code, d))["rgb_logits"])
            dec.append(img[0].cpu().numpy().transpose(1, 2, 0))

        for c in range(steps):
            axes[2 * r, c].imshow(np.clip(dec[c], 0, 1))
            axes[2 * r + 1, c].imshow(true_frames[c])
            if r == 0:
                axes[0, c].set_title(f"Δ={deltas[c]:+.2f}", fontsize=7)
        axes[2 * r, 0].set_ylabel("decoded", fontsize=7)
        axes[2 * r + 1, 0].set_ylabel("rendered", fontsize=7)
    env.close()
    fig.suptitle("latent rotation vs. the simulator, same scene and same angles", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# position readout: does z_inv keep what z_rot must not take
# --------------------------------------------------------------------------- #
def position_readout(mu_inv: np.ndarray, states: np.ndarray, device=None) -> dict:
    """Read `(x, y)` back out of the invariant block, linearly and non-linearly.

    This is the other end of the check `invariance_report` starts: an invariant
    block that satisfied its term by collapsing would fail here.  Both readouts
    are reported because they answer different questions -- ridge asks whether
    position is laid out along latent axes, the MLP asks only whether it is
    present at all, and a large gap between them means "encoded, but tangled".

    Fit on the first half of the scenes, scored on the second.
    """
    xy = states[:, :2].astype(np.float32)
    n = len(mu_inv) // 2
    fit, sc = slice(0, n), slice(n, None)
    X, Y = mu_inv[fit], xy[fit]
    out = {}

    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    w = np.linalg.solve(Xc.T @ Xc + 1e-3 * np.eye(X.shape[1]), Xc.T @ Yc)
    pred = (mu_inv[sc] - X.mean(0)) @ w + Y.mean(0)
    out["ridge"] = _r2(pred, xy[sc])

    dev = device or torch.device("cpu")
    mu = torch.as_tensor(X, device=dev)
    mean, std = mu.mean(0), mu.std(0).clamp(min=1e-6)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(),
                              torch.nn.Linear(256, 256), torch.nn.GELU(),
                              torch.nn.Linear(256, 2)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    tx, ty = (mu - mean) / std, torch.as_tensor(Y, device=dev)
    for _ in range(1500):
        idx = torch.randint(0, len(tx), (256,), device=dev)
        loss = torch.nn.functional.mse_loss(net(tx[idx]), ty[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        vx = (torch.as_tensor(mu_inv[sc], device=dev) - mean) / std
        out["mlp"] = _r2(net(vx).cpu().numpy(), xy[sc])
    return out


def _r2(pred: np.ndarray, true: np.ndarray) -> dict:
    err = pred - true
    var = true.var(0)
    return {"r2_x": float(1 - (err[:, 0] ** 2).mean() / var[0]),
            "r2_y": float(1 - (err[:, 1] ** 2).mean() / var[1]),
            "mae_x": float(np.abs(err[:, 0]).mean()),
            "mae_y": float(np.abs(err[:, 1]).mean())}


def main():
    args = parse_args()
    device = get_device(args.device)
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model(ckpt_path, device)
    print(f"loaded {ckpt_path} (epoch {ckpt.get('epoch')}) | latent {model.latent_dim} "
          f"= {model.rot_dim} rot {list(model.action.freqs)} + {model.inv_dim} inv | "
          f"crop {model.crop}x{model.crop}"
          + ("  [v1: places its own crop with a localiser]" if model.localise else ""))

    data_dir = Path(args.data_dir)
    train_cache = load_cache(data_dir / "pairs_train.npz")
    val_cache = load_cache(data_dir / "pairs_val.npz")
    tr_ds, va_ds = VariantDataset(train_cache), VariantDataset(val_cache)
    ld = lambda ds: DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    tr = encode_variants(model, ld(tr_ds), device)
    va = encode_variants(model, ld(va_ds), device)
    freqs = model.action.freqs
    phase = fit_phase(tr["u_rot"], tr["theta"], freqs)
    ang = angle_readout(va["u_rot"], va["theta"], freqs, phase)
    inv = invariance_report(va["mu_inv"], va_ds.n_variants)
    pos = position_readout(va["mu_inv"], va["state"], device)
    cd = cross_decode_report(model, val_cache, device, n_scenes=args.n_scenes, seed=args.seed)

    # the guarantee the unit-circle constraint buys, restated on this model's frequencies
    d = torch.linspace(-np.pi, np.pi, 7)
    disp = model.action.displacement(d.to(device)).cpu().numpy()

    # where the angle error lives.  The readout's mean is pulled by a tail, and
    # the tail has a candidate explanation: a lander that is off screen or clipped
    # to a sliver leaves the crop tower reading mostly sky, and no readout can
    # recover an angle that is not in the picture.  Splitting on `visible` says
    # whether that is the whole story or only part of it.
    vis = None
    if "visible" in val_cache and "_pred" in ang:
        vis = val_cache["visible"].reshape(-1).astype(bool)
        err = np.abs(wrap(va["theta"] - ang["_pred"]))
        ang["by_visibility"] = {
            k: {"n": int(m.sum()), "fraction": float(m.mean()),
                "mae_deg": float(np.degrees(err[m].mean())),
                "median_deg": float(np.degrees(np.median(err[m]))),
                "within_5deg": float((err[m] < np.radians(5)).mean())}
            for k, m in (("visible", vis), ("not_visible", ~vis)) if m.any()}
        ang["_combined_f1"]["median_deg"] = float(np.degrees(np.median(err)))

    print_report({"angle": ang, "invariance": inv, "cross_decode": cd})
    if vis is not None:
        print("  the readout's error, split on whether the lander is on screen:")
        for k, rep in ang["by_visibility"].items():
            print(f"    {k:<12} {rep['fraction']:6.1%} of variants   "
                  f"MAE {rep['mae_deg']:6.2f}°   median {rep['median_deg']:5.2f}°   "
                  f"within 5° {rep['within_5deg']:.1%}")
    print(f"  (x, y) read off z_inv    ridge R² x {pos['ridge']['r2_x']:.3f} "
          f"y {pos['ridge']['r2_y']:.3f}  |  MLP R² x {pos['mlp']['r2_x']:.3f} "
          f"y {pos['mlp']['r2_y']:.3f}")
    print("\n  guaranteed latent displacement per block, ||R(Δ)u - u||:")
    print("    Δ (rad)   " + "  ".join(f"{v:+6.2f}" for v in d.numpy()))
    for j, f in enumerate(freqs):
        print(f"    block{j} f={f}" + "  ".join(f"{v:6.3f}" for v in disp[:, j]))

    counterfactual_figure(model, val_cache, device, out_dir / "counterfactual.png", seed=args.seed)
    sweep_figure(model, val_cache, device, out_dir / "sweep.png", n=args.sweep_scenes,
                 steps=args.sweep_steps, seed=args.seed)
    if "_pred" in ang:
        angle_figure(va["theta"], ang["_pred"], out_dir / "angle_readout.png",
                     "angle read off the rotation block (phase fitted on train)")
    if args.truth_sweep:
        truth_sweep_figure(model, val_cache, device, out_dir / "sweep_vs_truth.png",
                           args.sweep_scenes, args.sweep_steps, args.env_id,
                           Path("lunar_discrete/train"), seed=args.seed)

    # the per-sample errors, so the readout's distribution can be drawn rather
    # than summarised down to a mean
    np.savez_compressed(out_dir / "angle_errors.npz",
                        theta=va["theta"], pred=ang.get("_pred", np.zeros(0)),
                        err=wrap(va["theta"] - ang["_pred"]) if "_pred" in ang else np.zeros(0),
                        per_block_err=ang["_per_block_err"],
                        freqs=np.array(freqs))
    ang.pop("_pred", None); ang.pop("_per_block_err", None)
    save_json(out_dir / "report.json",
              {"ckpt": str(ckpt_path), "epoch": ckpt.get("epoch"), "angle": ang,
               "invariance": inv, "position_readout": pos, "cross_decode": cd,
               "phase": phase.tolist()})
    print(f"\nfigures and report -> {out_dir}")


if __name__ == "__main__":
    main()
