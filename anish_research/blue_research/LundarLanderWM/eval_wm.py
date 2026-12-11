#!/usr/bin/env python3
"""Score the world model against the horizon, in latents, in physics, and in pixels.

    python eval_wm.py --ckpt runs/wm_equiv/model_best.pt --pixels

Everything here is a curve against `k`, the number of steps imagined, because a
single number for a rollout hides the only interesting thing about it -- where it
stops working.  Three views of the same rollout:

**Latents.**  The chordal distance the objective actually minimised, and `z_inv`
in units of its own spread.

**Physics, as a readout.**  The angle is read off the predicted code with the
per-block phases `evaluate.py` fitted on *train*, and compared against the
simulator's own angle.  Nothing in either training run was ever shown an absolute
angle, so this stays a readout rather than a fit -- and the same readout applied
to the *true* code of the same frame is the encoder's own error, which is the
floor no world model on top of it can beat.  It is drawn on the plot.

**Pixels.**  The predicted code goes through the frozen decoder and its
silhouette is scored against the simulator's.  Raw IoU on a 130-pixel lander is
dominated by position, so it is quoted between the two anchors `evaluate.py`
already established for the counterfactual:

    hold_iou   decode the last observed code, unchanged -- what doing nothing scores
    recon_iou  decode the *true* code of the target frame -- the decoder's ceiling

and `rollout_credit` is the fraction of that span the imagined rollout closes.
The *centroid* of that same predicted silhouette, against the true one, is where
position is measured.  This replaces v1's `centre`-vs-silhouette error and is
better than what it replaces: the encoder no longer has a localiser, and a number
read off the decoder measures what the model actually produces rather than a side
channel that bypassed it.

Baselines on the identical windows: `hold`, and `const-vel`, which reads one
angular velocity and one `z_inv` finite difference off the context window and
extrapolates them -- the median over the context, because a frame clipping the
screen edge can throw a single difference badly.  Const-vel is the one that
matters: a lander in flight is mostly coasting, so a model that cannot beat it
has not learned any dynamics at all.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rle.demo import load_model, load_phase
from rle.traj import (SequenceDataset, collate, fit_phase, frame_episode, frame_masks,
                      load_traj_cache)
from rle.utils import get_device, save_json, set_seed
from rle.wm import WorldModel, hold_scales

METHODS = ("rollout", "hold", "constvel")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/wm_equiv/model_best.pt")
    p.add_argument("--enc-ckpt", default="runs/rotvae/model_best.pt")
    p.add_argument("--data-dir", default="traj_192x128")
    p.add_argument("--split", default="val")
    p.add_argument("--out", default=None, help="default: <ckpt dir>/eval")
    p.add_argument("--context", type=int, default=0, help="0 = whatever the run trained with")
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--n-windows", type=int, default=20000, help="windows for the latent curves")
    p.add_argument("--n-pixel-windows", type=int, default=512)
    p.add_argument("--decode-chunk", type=int, default=96,
                   help="frames per decoder forward; the decoder is the memory bound here")
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument("--phase-episodes", type=int, default=4000,
                   help="train flights used to fit the readout phase, if not already fitted")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--pixels", action="store_true", help="decode the rollout and score IoU")
    p.add_argument("--pos-probe", default=None, metavar="PT",
                   help="a frozen z_inv -> (x, y) MLP from probe_position.py; adds the "
                        "R²-vs-k curve. Position is entangled across z_inv's 48 dimensions "
                        "now that there is no localiser, so this is how it is read")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# readouts
# --------------------------------------------------------------------------- #
def read_angle(u: np.ndarray, freqs, phase: np.ndarray) -> np.ndarray:
    """`rle.demo.code_angle`, vectorised over leading axes.

    Frequency-1 blocks only: a block at frequency f folds the circle f times, so
    the higher ones carry precision but not an unambiguous angle.
    """
    v = u.reshape(*u.shape[:-1], -1, 2)
    ones = [j for j, f in enumerate(freqs) if f == 1]
    est = np.arctan2(v[..., ones, 1], v[..., ones, 0]) - np.asarray(phase)[ones]
    return np.arctan2(np.sin(est).mean(-1), np.cos(est).mean(-1))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------------- #
# baselines, in the same shape the model returns
# --------------------------------------------------------------------------- #
@torch.no_grad()
def baseline_preds(model, batch, context: int, horizon: int) -> dict:
    u, z = batch["u_rot"], batch["z_inv"]
    u0, z0 = u[:, context - 1], z[:, context - 1]
    ks = torch.arange(1, horizon + 1, device=u.device, dtype=u.dtype)

    hold = {"u_rot": u0[:, None].expand(-1, horizon, -1),
            "z_inv": z0[:, None].expand(-1, horizon, -1)}

    # one velocity read off the context.  The median, not the mean: a frame where
    # the lander clips the edge of the screen can throw a single difference by
    # most of a radian, and with four differences the median simply steps over it.
    # With `centre` gone, const-vel extrapolates `z_inv` too -- v1's version froze
    # it, which made the baseline weaker than it needed to be.
    dth = model.phase_delta(u[:, :context - 1], u[:, 1:context]).median(1).values      # [B]
    dz = (z[:, 1:context] - z[:, :context - 1]).median(1).values                       # [B, D]
    cv = {"u_rot": torch.stack([model.action(u0, dth * k) for k in ks], 1),
          "z_inv": z0[:, None] + ks[None, :, None] * dz[:, None, :]}
    return {"hold": hold, "constvel": cv}


# --------------------------------------------------------------------------- #
# the latent / physical curves
# --------------------------------------------------------------------------- #
@torch.no_grad()
def latent_report(model, cache, ds, device, args, scales, freqs, phase) -> dict:
    from torch.utils.data import DataLoader

    sel = np.arange(len(ds))
    if args.n_windows and len(sel) > args.n_windows:
        sel = np.random.default_rng(args.seed).choice(sel, args.n_windows, replace=False)
    ld = DataLoader(torch.utils.data.Subset(ds, sel.tolist()), batch_size=args.batch_size,
                    shuffle=False, collate_fn=collate)

    H, C = args.horizon, args.context
    acc = {m: {k: np.zeros(H) for k in ("rot", "inv", "angle_deg")} for m in METHODS}
    floor = {"angle_deg": np.zeros(H)}
    n_vis = np.zeros(H)
    n = 0

    for batch in ld:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = {"rollout": model(batch, C, H), **baseline_preds(model, batch, C, H)}
        sl = slice(C, C + H)
        tu = batch["u_rot"][:, sl].cpu().numpy()
        tz = batch["z_inv"][:, sl]
        t_ang = batch["state"][:, sl, 4].cpu().numpy()
        vis = batch["visible"][:, sl].cpu().numpy()
        b = tu.shape[0]

        # the same readout applied to the *true* code of the same frame: the
        # encoder's own error, and the floor nothing built on it can beat
        floor["angle_deg"] += (np.abs(np.degrees(
            wrap(read_angle(tu, freqs, phase) - t_ang))) * vis).sum(0)
        n_vis += vis.sum(0)

        for m, p in preds.items():
            pu = p["u_rot"].cpu().numpy()
            g = tu.shape[-1] // 2
            dot = (pu.reshape(b, H, g, 2) * tu.reshape(b, H, g, 2)).sum(-1).mean(-1)
            acc[m]["rot"] += ((1.0 - dot) * vis).sum(0)
            acc[m]["inv"] += (((p["z_inv"] - tz) / scales["inv_std"]) ** 2
                              ).mean(-1).cpu().numpy().sum(0)
            acc[m]["angle_deg"] += (np.abs(np.degrees(
                wrap(read_angle(pu, freqs, phase) - t_ang))) * vis).sum(0)
        n += b

    out = {"n_windows": int(n), "visible_fraction": (n_vis / max(n, 1)).tolist(),
           "encoder_floor": {k: (v / np.maximum(n_vis, 1)).tolist() for k, v in floor.items()}}
    for m in METHODS:
        d = {k: (v / (n if k == "inv" else np.maximum(n_vis, 1))).tolist()
             for k, v in acc[m].items()}
        d["rot_deg"] = np.degrees(np.arccos(np.clip(1 - np.asarray(d["rot"]), -1, 1))).tolist()
        out[m] = d
    return out


# --------------------------------------------------------------------------- #
# pixels
# --------------------------------------------------------------------------- #
@torch.no_grad()
def pixel_report(model, enc, cache, ds, device, args, hw) -> dict:
    """Decode the rollout: silhouette IoU, and the centroid of that silhouette.

    Two numbers off one set of decodes.  IoU says whether the predicted lander
    overlaps the true one; the centroid says where the predicted lander *is*, in
    pixels, which is the only place position is measured now that the encoder has
    no localiser to read it off.  A predicted silhouette can be empty -- the
    decoder painting no lander at all is a real failure mode at long horizons --
    so those frames are counted separately rather than scored as a centroid at
    the origin.
    """
    from torch.utils.data import DataLoader

    f2e = frame_episode(cache)
    has = cache["ep_mask_start"][f2e[ds.starts]] >= 0
    sel = np.flatnonzero(has)
    if not len(sel):
        return {"note": "no silhouettes in this split -- rebuild with --n-val-masks"}
    rng = np.random.default_rng(args.seed)
    if len(sel) > args.n_pixel_windows:
        sel = rng.choice(sel, args.n_pixel_windows, replace=False)
    starts = ds.starts[sel]

    H, C = args.horizon, args.context
    ld = DataLoader(torch.utils.data.Subset(ds, sel.tolist()), batch_size=32,
                    shuffle=False, collate_fn=collate)

    NAMES = ("rollout", "hold", "constvel", "recon")
    inter = {m: np.zeros(H) for m in NAMES}
    union = {m: np.zeros(H) for m in NAMES}
    cen_err = {m: np.zeros(H) for m in NAMES}
    cen_n = {m: np.zeros(H) for m in NAMES}
    empty = {m: np.zeros(H) for m in NAMES}
    cnt = np.zeros(H)
    off = 0

    h, w = hw
    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)

    def centroid(sil: torch.Tensor):
        """[N, H, W] bool -> ([N, 2] pixel centroid, [N] bool 'there was something')."""
        f = sil.float()
        area = f.sum((-1, -2))
        cx = (f.sum(-2) @ xs) / area.clamp(min=1.0)
        cy = (f.sum(-1) @ ys) / area.clamp(min=1.0)
        return torch.stack([cx, cy], -1), area >= 8

    for batch in ld:
        batch = {k: v.to(device) for k, v in batch.items()}
        b = batch["u_rot"].shape[0]
        preds = {"rollout": model(batch, C, H), **baseline_preds(model, batch, C, H)}
        preds["recon"] = {"u_rot": batch["u_rot"][:, C:C + H],       # the decoder's ceiling
                          "z_inv": batch["z_inv"][:, C:C + H]}

        idx = (starts[off:off + b, None] + np.arange(C, C + H)[None, :]).ravel()
        truth, have = frame_masks(cache, idx, hw, f2e)
        truth = torch.from_numpy(truth.reshape(b * H, *hw)).to(device)
        have_t = torch.from_numpy(have.reshape(b, H)).to(device)
        t_cen, t_ok = centroid(truth)

        for m, p in preds.items():
            z = torch.cat([p["u_rot"], p["z_inv"]], -1).reshape(b * H, -1)
            # a full window's worth of decodes at 128x192 is the memory bound of
            # this whole script, so the silhouettes are reduced to a few counts per
            # frame as they come out rather than held
            sil = torch.empty(b * H, *hw, dtype=torch.bool, device=z.device)
            for lo in range(0, len(z), args.decode_chunk):
                out = enc.decode(z[lo:lo + args.decode_chunk])["mask_logits"]
                sil[lo:lo + args.decode_chunk] = torch.sigmoid(out)[:, 0] > 0.5
            i_ = (sil & truth).sum((-1, -2)).float().reshape(b, H) * have_t
            u_ = (sil | truth).sum((-1, -2)).float().reshape(b, H) * have_t
            inter[m] += i_.sum(0).cpu().numpy()
            union[m] += u_.sum(0).cpu().numpy()

            p_cen, p_ok = centroid(sil)
            ok = (p_ok & t_ok).reshape(b, H) & have_t
            err = (p_cen - t_cen).norm(dim=-1).reshape(b, H) * ok
            cen_err[m] += err.sum(0).cpu().numpy()
            cen_n[m] += ok.sum(0).float().cpu().numpy()
            empty[m] += (~p_ok).reshape(b, H).float().mul(have_t).sum(0).cpu().numpy()
            del sil
        cnt += have_t.sum(0).cpu().numpy()
        off += b

    iou = {m: (inter[m] / np.maximum(union[m], 1)) for m in NAMES}
    span = np.maximum(iou["recon"] - iou["hold"], 1e-6)
    return {"n_windows": int(off), "n_scored": cnt.tolist(),
            **{f"{m}_iou": iou[m].tolist() for m in NAMES},
            **{f"{m}_centroid_px": (cen_err[m] / np.maximum(cen_n[m], 1)).tolist()
               for m in NAMES},
            **{f"{m}_empty_frac": (empty[m] / np.maximum(cnt, 1)).tolist() for m in NAMES},
            "rollout_credit": ((iou["rollout"] - iou["hold"]) / span).tolist(),
            "constvel_credit": ((iou["constvel"] - iou["hold"]) / span).tolist()}


# --------------------------------------------------------------------------- #
def figures(rep: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, GRID = "#1b1e23", "#d7d9dc"
    col = {"rollout": "#2a78d6", "constvel": "#eb6834", "hold": "#9aa0a8"}
    lat = rep["latent"]
    k = np.arange(1, len(lat["rollout"]["rot"]) + 1)
    pix = rep.get("pixels") or {}
    has_pix = "rollout_iou" in pix
    pos = rep.get("position") or {}

    panels = 4 + (2 if has_pix else 0) + (1 if pos.get("rollout") else 0)
    ncol = 3 if panels > 4 else 2
    nrow = int(np.ceil(panels / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 3.0 * nrow), squeeze=False)
    axes = axes.ravel()

    def style(ax, ylab, xlab="steps imagined"):
        ax.set_xlabel(xlab, fontsize=8); ax.set_ylabel(ylab, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    a = 0
    for key, ylab in (("rot_deg", "latent rotation error (deg)"),
                      ("inv", "z_inv error / spread"),
                      ("angle_deg", "angle vs simulator (deg)")):
        for m in METHODS:
            axes[a].plot(k, lat[m][key], color=col[m], lw=1.6, label=m)
        if key in lat["encoder_floor"]:
            axes[a].axhline(np.mean(lat["encoder_floor"][key]), color=INK, ls="--", lw=1.0,
                            label="encoder's own error")
        style(axes[a], ylab)
        a += 1
    axes[0].legend(fontsize=7, frameon=False)

    # decoded-centroid position error: what replaced v1's localiser readout
    if has_pix and "rollout_centroid_px" in pix:
        for m in METHODS:
            axes[a].plot(k, pix[f"{m}_centroid_px"], color=col[m], lw=1.6, label=m)
        axes[a].plot(k, pix["recon_centroid_px"], color=INK, ls="--", lw=1.0,
                     label="decoder ceiling")
        style(axes[a], "decoded centroid vs truth (px)")
        axes[a].legend(fontsize=7, frameon=False)
    else:
        axes[a].axis("off")
    a += 1

    if has_pix:
        for m in METHODS:
            axes[a].plot(k, pix[f"{m}_iou"], color=col[m], lw=1.6, label=m)
        axes[a].plot(k, pix["recon_iou"], color=INK, ls="--", lw=1.0, label="decoder ceiling")
        style(axes[a], "silhouette IoU")
        axes[a].legend(fontsize=7, frameon=False)
        a += 1
        axes[a].plot(k, pix["rollout_credit"], color=col["rollout"], lw=1.6, label="rollout")
        axes[a].plot(k, pix["constvel_credit"], color=col["constvel"], lw=1.6, label="const-vel")
        axes[a].axhline(0, color=col["hold"], lw=1.0)
        style(axes[a], "credit: span from hold to ceiling")
        axes[a].legend(fontsize=7, frameon=False)
        a += 1

    if pos.get("rollout"):
        for m in METHODS:
            axes[a].plot(k, pos[m], color=col[m], lw=1.6, label=m)
        if "encoder_floor" in pos:
            axes[a].axhline(np.mean(pos["encoder_floor"]), color=INK, ls="--", lw=1.0,
                            label="probe on the true code")
        style(axes[a], "MLP probe z_inv -> (x, y):  R²")
        axes[a].legend(fontsize=7, frameon=False)
        a += 1

    for rest in range(a, len(axes)):
        axes[rest].axis("off")
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_report(rep: dict) -> None:
    lat, pix = rep["latent"], rep.get("pixels") or {}
    pos = rep.get("position") or {}
    ks = [k for k in (0, 4, 9, 14) if k < len(lat["rollout"]["rot"])]
    head = "  ".join(f"k={k+1:<2d}" for k in ks)
    print(f"\n{'':28s}{head}")
    for key, name, fmt in (("angle_deg", "angle vs simulator (deg)", "6.2f"),
                           ("inv", "z_inv err / spread", "6.3f")):
        print(f"  {name}")
        for m in METHODS:
            print(f"    {m:<24s}" + "  ".join(f"{lat[m][key][k]:{fmt}}" for k in ks))
        if key in lat["encoder_floor"]:
            print(f"    {'encoder floor':<24s}"
                  + "  ".join(f"{lat['encoder_floor'][key][k]:{fmt}}" for k in ks))
    if "rollout_centroid_px" in pix:
        print("  decoded centroid vs truth (px)")
        for m in ("rollout", "constvel", "hold", "recon"):
            print(f"    {m:<24s}" + "  ".join(f"{pix[f'{m}_centroid_px'][k]:6.2f}" for k in ks))
    if "rollout_iou" in pix:
        print("  silhouette IoU")
        for m in ("rollout", "constvel", "hold", "recon"):
            print(f"    {m:<24s}" + "  ".join(f"{pix[f'{m}_iou'][k]:6.3f}" for k in ks))
        print(f"    {'rollout_credit':<24s}"
              + "  ".join(f"{pix['rollout_credit'][k]:6.3f}" for k in ks))
    if pos.get("rollout"):
        print("  MLP probe z_inv -> (x, y), R²")
        for m in METHODS:
            print(f"    {m:<24s}" + "  ".join(f"{pos[m][k]:6.3f}" for k in ks))
        print(f"    {'on the true code':<24s}"
              + "  ".join(f"{pos['encoder_floor'][k]:6.3f}" for k in ks))


# --------------------------------------------------------------------------- #
# position, as a probe rather than a channel
# --------------------------------------------------------------------------- #
@torch.no_grad()
def position_report(model, probe, ds, device, args) -> dict:
    """R² of a frozen MLP probe `z_inv -> (x, y)`, against the horizon.

    The probe is fitted once by `probe_position.py`, on the *train* split, and is
    frozen here -- so this measures how much of the position information the
    rollout's `z_inv` still carries, not how well a fresh probe can be fitted to
    whatever the rollout produced.  Applied to the true code of the same frame it
    is the encoder's own number, drawn as the floor.
    """
    from torch.utils.data import DataLoader

    sel = np.arange(len(ds))
    if args.n_windows and len(sel) > args.n_windows:
        sel = np.random.default_rng(args.seed).choice(sel, args.n_windows, replace=False)
    ld = DataLoader(torch.utils.data.Subset(ds, sel.tolist()), batch_size=args.batch_size,
                    shuffle=False, collate_fn=collate)

    H, C = args.horizon, args.context
    names = list(METHODS) + ["encoder_floor"]
    sse = {m: np.zeros(H) for m in names}
    tot, n = [], 0
    for batch in ld:
        batch = {k: v.to(device) for k, v in batch.items()}
        sl = slice(C, C + H)
        xy = batch["state"][:, sl, :2]
        preds = {"rollout": model(batch, C, H), **baseline_preds(model, batch, C, H),
                 "encoder_floor": {"z_inv": batch["z_inv"][:, sl]}}
        for m, p in preds.items():
            e = (probe(p["z_inv"]) - xy).pow(2).sum(-1)              # [B, H]
            sse[m] += e.sum(0).cpu().numpy()
        tot.append(xy.reshape(-1, 2).cpu().numpy())
        n += xy.shape[0]

    tot = np.concatenate(tot)
    var = float(((tot - tot.mean(0)) ** 2).sum(-1).mean())           # the R² denominator
    return {m: (1.0 - sse[m] / max(n, 1) / max(var, 1e-9)).tolist() for m in names}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg, tr_args = ck["config"], ck.get("args", {})
    args.context = args.context or tr_args.get("context", 5)
    args.horizon = args.horizon or tr_args.get("horizon", 15)
    out = Path(args.out or Path(args.ckpt).parent / "eval")
    out.mkdir(parents=True, exist_ok=True)

    model = WorldModel(rot_freqs=tuple(cfg["rot_freqs"]), inv_dim=cfg["inv_dim"],
                       hidden=cfg["hidden"], transition=cfg["transition"], dt=cfg["dt"],
                       predict_done=cfg["predict_done"],
                       predict_reward=cfg["predict_reward"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    enc, enc_ck = load_model(args.enc_ckpt, device)
    freqs = enc_ck["config"]["rot_freqs"]
    hw = tuple(enc_ck["config"]["in_hw"])
    phase = load_phase(args.enc_ckpt, len(freqs))
    if phase is None:
        # No encoder report beside the checkpoint, so fit the offsets here -- on
        # the *train* split, which is the whole discipline of the thing: fitting
        # them on the frames about to be scored would make the readout confirm
        # itself.  This is why the world model needs no second dataset to exist.
        print("no eval/report.json beside the encoder -- fitting phase on the train split")
        phase = fit_phase(load_traj_cache(args.data_dir, "train",
                                          max_episodes=args.phase_episodes), freqs)
        print("  phase = [" + ", ".join(f"{p:.4f}" for p in phase) + "]")

    cache = load_traj_cache(args.data_dir, args.split, with_masks=args.pixels,
                            max_episodes=args.max_episodes)
    ds = SequenceDataset(cache, args.context, args.horizon, args.stride, seed=args.seed)
    print(f"{cache['n_episodes']} held-out flights / {cache['n_frames']} frames -> "
          f"{len(ds)} windows of {args.context}+{args.horizon}")

    sc = ck.get("scales") or hold_scales(cache, horizon=args.horizon)
    scales = {"inv_std": torch.as_tensor(np.asarray(sc["inv_std"]), device=device)}

    rep = {"ckpt": str(args.ckpt), "transition": cfg["transition"],
           "epoch": ck.get("epoch"), "context": args.context, "horizon": args.horizon,
           "split": args.split,
           "latent": latent_report(model, cache, ds, device, args, scales, freqs, phase)}
    if args.pixels:
        rep["pixels"] = pixel_report(model, enc, cache, ds, device, args, hw)
    if args.pos_probe:
        from probe_position import load_probe

        probe = load_probe(args.pos_probe, device)
        rep["position"] = position_report(model, probe, ds, device, args)

    save_json(out / "report.json", rep)
    print_report(rep)
    if not args.no_figures:
        figures(rep, out / "horizon.png",
                f"world model [{cfg['transition']}] -- {args.split}, "
                f"{args.context} observed then {args.horizon} imagined")
        print(f"\nwrote {out}/report.json and {out}/horizon.png")


if __name__ == "__main__":
    main()
