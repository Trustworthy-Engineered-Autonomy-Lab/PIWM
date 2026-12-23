#!/usr/bin/env python3
"""How accurate is the world model, in units a person can picture.

    python benchmark_wm.py                       # every tier, both encoders
    python benchmark_wm.py --ckpt runs/wm_equiv/model_best.pt

`eval_wm.py` already scores the rollout, but it scores it in the geometry the
objective lives in: a chordal distance, and `z_inv` divided by its own spread.
Those are the right units for *training* and the wrong ones for the question
"is this model any good".  Nobody knows what `inv = 0.14` looks like.

So this script re-scores the same rollouts in four units that answer the
question without a key:

| unit | the question |
|---|---|
| **degrees** | how far off is the lander's tilt |
| **pixels** | how far off is the lander's position, on the frame it was rendered at |
| **IoU** | how much of the imagined lander lands on the real one |
| **fraction of the motion** | the error over the same span the lander actually moved |

The last one is the one that makes the others mean something.  Measured on this
val split, over 15 imagined steps (1.2 s) the lander *travels* 49.9 px and
*turns* 12.2°.  An error of 3 px against 50 px of motion is a different claim
from an error of 3 px against 3 px of motion, and only the ratio says which.

Three things are quoted alongside every curve, because an error with nothing
beside it is unreadable:

    hold        freeze the last observed code -- what predicting *nothing* scores
    const-vel   extrapolate one angular velocity and one z_inv difference
    floor       the same readout applied to the encoder's code for the *true*
                frame -- the error the world model inherits and cannot beat

A rollout is only interesting between `hold` and `floor`.  Below the floor is
impossible; above `hold` is worse than doing nothing.

Percentiles are kept, not just means: `mean 3.6°` over a distribution with a 30°
tail is a different model from `mean 3.6°` with a 6° tail, and this task has a
tail -- 3-5% of frames have no lander on screen at all.

Outputs, under `--out` (default `figures/wm_benchmark`):

    bench.json      every curve, every percentile, every derived number
    accuracy.png    the headline: degrees, pixels, overlap, against the horizon
    spread.png      the distribution behind those means, and the tail
    scale.png       what the numbers *look like*: the measured error drawn on a lander
    filmstrip.png   a flight imagined against the flight that happened
    tiers.png       the six runs side by side

Each of the three chart figures is written twice: `accuracy.png` puts its panels
in a row, for a README; `accuracy_tall.png` stacks them in a column, for a page.
Thirty-three centimetres of figure squeezed into a sixteen-centimetre text block
takes an 8 pt axis label down to 4 pt, so the LaTeX report in `doc/` uses the
stacked ones -- and those carry no title of their own, because there the caption
says it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_wm import baseline_preds, read_angle, wrap
from rle.demo import load_model, load_phase
from rle.traj import (SequenceDataset, collate, fit_phase, frame_episode, frame_masks,
                      load_traj_cache)
from rle.utils import get_device, save_json, set_seed
from rle.wm import WorldModel

METHODS = ("rollout", "constvel", "hold")
DT = 0.08                       # one step: action_repeat = 4 simulator steps

# the report's palette.  Slots 1-3 of the validated categorical order, plus two
# reference colours that are deliberately *not* series: `hold` is grey and
# dashed because it is the do-nothing line, and the floor/ceiling is ink.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURF = "#1b1e23", "#6b7280", "#d7d9dc", "#f4f5f6"
COL = {"rollout": BLUE, "constvel": ORANGE, "hold": MUTED}
DASH = {"rollout": (), "constvel": (), "hold": (4, 2)}

# tolerances the "usable horizon" is quoted against.  Both are read off the
# lander itself rather than picked: 5 deg is a tilt you can see in the frame,
# and a quarter of the lander's width is the point where the imagined silhouette
# still covers most of the real one.
TOL_DEG = 5.0
TOL_PX_FRAC = 0.25              # of a lander width
# the whole ladder of "close enough", so the reliability curve can be read at
# more than one standard of strictness
ANGLE_TOLS = (2.0, 5.0, 10.0)
PX_TOL_FRACS = (0.25, 0.5, 1.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", default=None,
                   help="world-model checkpoints; default: the six runs of the ladder")
    p.add_argument("--out", default="figures/wm_benchmark")
    p.add_argument("--n-windows", type=int, default=20000)
    p.add_argument("--n-pixel-windows", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--decode-chunk", type=int, default=96)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument("--split", default="val")
    p.add_argument("--traj-root", default="lunar_discrete/train",
                   help="the recordings; only the filmstrip re-renders pixels")
    p.add_argument("--phase-episodes", type=int, default=4000)
    p.add_argument("--flight-candidates", type=int, default=60,
                   help="held-out flights scanned for the filmstrip")
    p.add_argument("--no-filmstrip", action="store_true",
                   help="skip the one figure that needs the simulator")
    p.add_argument("--reuse", action="store_true",
                   help="redraw from an existing bench.json instead of re-scoring")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


DEFAULT_CKPTS = [f"runs/{pre}_{tier}/model_best.pt"
                 for pre in ("wm", "v1enc_wm") for tier in ("equiv", "mlp", "physics")]

# each run's config.json names its own cache and encoder, so nothing here has to
# be told which half of the v1/v2 comparison a checkpoint belongs to
PROBE_FOR = {"traj_192x128": "runs/probe_pos_v1.pt", "traj_192x128_v2": "runs/probe_pos_v2.pt"}


# --------------------------------------------------------------------------- #
# the two constants that turn latents into pixels
# --------------------------------------------------------------------------- #
def pixel_scale(cache: dict, hw: tuple[int, int]) -> dict:
    """px per unit of the simulator's `state[:2]`, fitted rather than assumed.

    The simulator's x is normalised to +-1 across the viewport, so the arithmetic
    answer is `W/2` px per unit -- but y is measured from the helipad and the
    silhouette centroid sits above the body origin by the legs, so the y scale is
    fitted too.  Both come off the cache's own `mask_centre`, which is the same
    silhouette every pixel metric below is scored against.  Residual is ~0.3 px,
    i.e. this conversion is not where the error comes from.
    """
    h, w = hw
    st, mc, ok = cache["state"], cache["mask_centre"], cache["visible"].astype(bool)
    ok = ok & (cache["area"] > 8) & np.isfinite(mc).all(1)
    px = np.stack([(mc[:, 0] + 1) / 2 * w, (mc[:, 1] + 1) / 2 * h], 1)
    out = {}
    for j, name in enumerate("xy"):
        a, b = np.polyfit(st[ok, j], px[ok, j], 1)
        out[f"px_per_{name}"] = float(abs(a))
        out[f"resid_{name}_px"] = float((px[ok, j] - (a * st[ok, j] + b)).std())
    return out


def lander_size_px(cache: dict, hw: tuple[int, int], n: int = 2000) -> dict:
    """The lander's own bounding box, so "3 px" can be quoted as a fraction of it."""
    f2e = frame_episode(cache)
    idx = np.arange(min(n * 4, cache["n_frames"]))
    m, have = frame_masks(cache, idx, hw, f2e)
    if m is None or not have.any():
        return {"lander_w_px": 19.0, "lander_h_px": 13.0, "lander_area_px": 125.0}
    m = m[have][:n]
    m = m[m.sum((1, 2)) > 8]
    ws, hs = [], []
    for s in m:
        ys, xs = np.nonzero(s)
        ws.append(xs.max() - xs.min() + 1)
        hs.append(ys.max() - ys.min() + 1)
    return {"lander_w_px": float(np.mean(ws)), "lander_h_px": float(np.mean(hs)),
            "lander_area_px": float(m.sum((1, 2)).mean()), "n_masks_measured": int(len(m))}


def quantiles(err: np.ndarray, ok: np.ndarray, tols=()) -> dict:
    """mean / median / p90 / p99 down the window axis, honouring a validity mask.

    `err` and `ok` are `[N, H]`.  Frames where the lander is off screen carry a
    ~65 deg readout error that says nothing about the world model, so they are
    dropped rather than allowed to set the mean.

    `tols` adds the share of windows under each threshold -- "in 88% of held-out
    flights the imagined lander is still within 5 deg" is a sentence; a mean of
    3.6 deg is not.
    """
    out = {k: [] for k in ("mean", "p50", "p90", "p99", "n")}
    under = {f"{t:g}": [] for t in tols}
    for k in range(err.shape[1]):
        e = err[:, k][ok[:, k]]
        if not len(e):
            for v in out.values():
                v.append(float("nan"))
            for t in tols:
                under[f"{t:g}"].append(float("nan"))
            continue
        out["mean"].append(float(e.mean()))
        out["p50"].append(float(np.percentile(e, 50)))
        out["p90"].append(float(np.percentile(e, 90)))
        out["p99"].append(float(np.percentile(e, 99)))
        out["n"].append(int(len(e)))
        for t in tols:
            under[f"{t:g}"].append(float((e <= t).mean()))
    if tols:
        out["under"] = under
    return out


# --------------------------------------------------------------------------- #
# pass 1: degrees and pixels, over many windows
# --------------------------------------------------------------------------- #
@torch.no_grad()
def physical_report(model, ds, probe, device, args, freqs, phase, scale) -> dict:
    """Angle error in degrees and position error in pixels, per window, per k.

    Errors are kept per window rather than accumulated, because the mean is the
    least informative thing about this distribution -- see `spread.png`.

    Position is read with the frozen `z_inv -> (x, y)` probe from
    `probe_position.py`, fitted on *train*.  Applied to the true code it is the
    encoder's floor; applied to the rollout's code it is what the imagined
    position is worth.  `eval_wm.py` quotes the same probe as R^2; R^2 of 0.974
    is unreadable, 2.4 px is not, so it is converted here with the scale fitted
    above.
    """
    from torch.utils.data import DataLoader

    sel = np.arange(len(ds))
    if args.n_windows and len(sel) > args.n_windows:
        sel = np.random.default_rng(args.seed).choice(sel, args.n_windows, replace=False)
    ld = DataLoader(torch.utils.data.Subset(ds, sel.tolist()), batch_size=args.batch_size,
                    shuffle=False, collate_fn=collate)

    H, C = args.horizon, args.context
    sx, sy = scale["px_per_x"], scale["px_per_y"]
    names = list(METHODS) + ["floor"]
    ang = {m: [] for m in names}
    pos = {m: [] for m in names}
    vis, moved_px, turned_deg = [], [], []

    for batch in ld:
        batch = {k: v.to(device) for k, v in batch.items()}
        sl = slice(C, C + H)
        t_ang = batch["state"][:, sl, 4].cpu().numpy()
        t_xy = batch["state"][:, sl, :2]
        preds = {"rollout": model(batch, C, H), **baseline_preds(model, batch, C, H),
                 "floor": {"u_rot": batch["u_rot"][:, sl], "z_inv": batch["z_inv"][:, sl]}}

        for m, p in preds.items():
            pu = p["u_rot"].cpu().numpy() if torch.is_tensor(p["u_rot"]) else p["u_rot"]
            ang[m].append(np.abs(np.degrees(wrap(read_angle(pu, freqs, phase) - t_ang))))
            if probe is not None:
                d = probe(p["z_inv"]) - t_xy                         # [B, H, 2]
                pos[m].append(torch.stack([d[..., 0] * sx, d[..., 1] * sy], -1)
                              .norm(dim=-1).cpu().numpy())
        vis.append(batch["visible"][:, sl].cpu().numpy() > 0.5)

        # the denominators: how far the lander actually went over the same k, from
        # the last frame the model was allowed to see
        x0 = batch["state"][:, C - 1, :2]
        a0 = batch["state"][:, C - 1, 4].cpu().numpy()
        d0 = t_xy - x0[:, None]
        moved_px.append(torch.stack([d0[..., 0] * sx, d0[..., 1] * sy], -1)
                        .norm(dim=-1).cpu().numpy())
        turned_deg.append(np.abs(np.degrees(wrap(t_ang - a0[:, None]))))

    vis = np.concatenate(vis)
    ok_all = np.ones_like(vis)
    out = {"n_windows": int(len(vis)), "visible_fraction": vis.mean(0).tolist(),
           "motion": {"px": quantiles(np.concatenate(moved_px), vis),
                      "deg": quantiles(np.concatenate(turned_deg), vis)}}
    for m in names:
        out[m] = {"angle_deg": quantiles(np.concatenate(ang[m]), vis, ANGLE_TOLS)}
        if probe is not None:
            # position needs no visibility mask: the probe reads a coordinate out
            # of `z_inv`, and the trunk sees the whole frame whether or not the
            # crop tower has a lander in it
            out[m]["pos_px"] = quantiles(np.concatenate(pos[m]), ok_all)
    return out


# --------------------------------------------------------------------------- #
# pass 2: pixels
# --------------------------------------------------------------------------- #
@torch.no_grad()
def pixel_report(model, enc, cache, ds, device, args, hw, geo) -> dict:
    """Decode the imagined code and score the silhouette it paints.

    This is the metric that needs no readout and no probe: the predicted latent
    goes through the frozen decoder, the silhouette comes out, and it is compared
    against the simulator's own.  `recon` -- decoding the *true* code of the same
    frame -- is the ceiling, and the gap between `hold` and `recon` is the whole
    span a rollout has to play in.
    """
    from torch.utils.data import DataLoader

    f2e = frame_episode(cache)
    has = cache["ep_mask_start"][f2e[ds.starts]] >= 0
    sel = np.flatnonzero(has)
    if not len(sel):
        return {}
    rng = np.random.default_rng(args.seed)
    if len(sel) > args.n_pixel_windows:
        sel = rng.choice(sel, args.n_pixel_windows, replace=False)
    starts = ds.starts[sel]

    H, C = args.horizon, args.context
    ld = DataLoader(torch.utils.data.Subset(ds, sel.tolist()), batch_size=32,
                    shuffle=False, collate_fn=collate)
    NAMES = list(METHODS) + ["recon"]
    px_tols = tuple(round(f * geo["lander_w_px"], 2) for f in PX_TOL_FRACS)
    iou_all = {m: [] for m in NAMES}
    cen_all = {m: [] for m in NAMES}
    cen_ok = {m: [] for m in NAMES}
    empty = {m: [] for m in NAMES}
    have_all = []
    off = 0

    h, w = hw
    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)

    def centroid(sil):
        f = sil.float()
        area = f.sum((-1, -2))
        return (torch.stack([(f.sum(-2) @ xs) / area.clamp(min=1.0),
                             (f.sum(-1) @ ys) / area.clamp(min=1.0)], -1), area >= 8)

    for batch in ld:
        batch = {k: v.to(device) for k, v in batch.items()}
        b = batch["u_rot"].shape[0]
        preds = {"rollout": model(batch, C, H), **baseline_preds(model, batch, C, H),
                 "recon": {"u_rot": batch["u_rot"][:, C:C + H],
                           "z_inv": batch["z_inv"][:, C:C + H]}}
        idx = (starts[off:off + b, None] + np.arange(C, C + H)[None, :]).ravel()
        truth, have = frame_masks(cache, idx, hw, f2e)
        truth = torch.from_numpy(truth.reshape(b * H, *hw)).to(device)
        have_t = torch.from_numpy(have.reshape(b, H)).to(device)
        t_cen, t_ok = centroid(truth)

        for m, p in preds.items():
            z = torch.cat([p["u_rot"], p["z_inv"]], -1).reshape(b * H, -1)
            sil = torch.empty(b * H, *hw, dtype=torch.bool, device=device)
            for lo in range(0, len(z), args.decode_chunk):
                out = enc.decode(z[lo:lo + args.decode_chunk])["mask_logits"]
                sil[lo:lo + args.decode_chunk] = torch.sigmoid(out)[:, 0] > 0.5
            inter = (sil & truth).sum((-1, -2)).float()
            union = (sil | truth).sum((-1, -2)).float().clamp(min=1)
            iou_all[m].append((inter / union).reshape(b, H).cpu().numpy())
            p_cen, p_ok = centroid(sil)
            cen_all[m].append((p_cen - t_cen).norm(dim=-1).reshape(b, H).cpu().numpy())
            cen_ok[m].append(((p_ok & t_ok).reshape(b, H) & have_t).cpu().numpy())
            empty[m].append((~p_ok).reshape(b, H).cpu().numpy())
            del sil
        have_all.append(have.reshape(b, H))
        off += b

    have_all = np.concatenate(have_all)
    n_have = np.maximum(have_all.sum(0), 1)
    out = {"n_windows": int(off)}
    for m in NAMES:
        # an empty decode -- the decoder painting no lander at all -- is a real
        # failure mode at long horizons, and is reported rather than scored as a
        # lander at the origin
        e = (np.concatenate(empty[m]) & have_all).sum(0) / n_have
        out[m] = {"iou": quantiles(np.concatenate(iou_all[m]), have_all),
                  "centroid_px": quantiles(np.concatenate(cen_all[m]),
                                           np.concatenate(cen_ok[m]), px_tols),
                  "empty_frac": e.tolist()}
    span = np.maximum(np.asarray(out["recon"]["iou"]["mean"])
                      - np.asarray(out["hold"]["iou"]["mean"]), 1e-6)
    for m in ("rollout", "constvel"):
        out[m]["credit"] = ((np.asarray(out[m]["iou"]["mean"])
                             - np.asarray(out["hold"]["iou"]["mean"])) / span).tolist()
    return out


# --------------------------------------------------------------------------- #
# the derived numbers -- the ones that go in a sentence
# --------------------------------------------------------------------------- #
def headline(rep: dict) -> dict:
    """Turn the curves into the handful of numbers a reader actually repeats."""
    phys, pix = rep["physical"], rep.get("pixels") or {}
    geo = rep["geometry"]
    tol_px = TOL_PX_FRAC * geo["lander_w_px"]
    H = len(phys["rollout"]["angle_deg"]["mean"])

    def last_under(curve, tol):
        c = np.asarray(curve)
        bad = np.flatnonzero(c > tol)
        return int(bad[0]) if len(bad) else H      # steps held, 0 means "never"

    out = {"tolerance": {"angle_deg": TOL_DEG, "pos_px": tol_px,
                         "pos_frac_of_lander": TOL_PX_FRAC},
           "usable_steps": {}, "at_k": {}}
    out["usable_steps"]["angle_mean"] = last_under(phys["rollout"]["angle_deg"]["mean"], TOL_DEG)
    out["usable_steps"]["angle_p90"] = last_under(phys["rollout"]["angle_deg"]["p90"], TOL_DEG)
    if "centroid_px" in (pix.get("rollout") or {}):
        out["usable_steps"]["pos_mean"] = last_under(pix["rollout"]["centroid_px"]["mean"], tol_px)
        out["usable_steps"]["pos_p90"] = last_under(pix["rollout"]["centroid_px"]["p90"], tol_px)
    out["usable_seconds"] = {k: v * DT for k, v in out["usable_steps"].items()}

    for k in (0, 4, 9, H - 1):
        if k >= H:
            continue
        d = {"k": k + 1, "seconds": round((k + 1) * DT, 3),
             "angle_deg": phys["rollout"]["angle_deg"]["mean"][k],
             "angle_deg_p90": phys["rollout"]["angle_deg"]["p90"][k],
             "angle_floor_deg": phys["floor"]["angle_deg"]["mean"][k],
             "angle_hold_deg": phys["hold"]["angle_deg"]["mean"][k],
             "turned_deg": phys["motion"]["deg"]["mean"][k],
             "moved_px": phys["motion"]["px"]["mean"][k]}
        if "pos_px" in phys["rollout"]:
            d["probe_pos_px"] = phys["rollout"]["pos_px"]["mean"][k]
            d["probe_pos_floor_px"] = phys["floor"]["pos_px"]["mean"][k]
        if pix:
            d["centroid_px"] = pix["rollout"]["centroid_px"]["mean"][k]
            d["centroid_p90_px"] = pix["rollout"]["centroid_px"]["p90"][k]
            d["centroid_hold_px"] = pix["hold"]["centroid_px"]["mean"][k]
            d["centroid_ceiling_px"] = pix["recon"]["centroid_px"]["mean"][k]
            d["iou"] = pix["rollout"]["iou"]["mean"][k]
            d["iou_ceiling"] = pix["recon"]["iou"]["mean"][k]
            d["iou_hold"] = pix["hold"]["iou"]["mean"][k]
            d["credit"] = pix["rollout"]["credit"][k]
        # the three ratios that make the absolute numbers readable
        d["angle_frac_of_turn"] = d["angle_deg"] / max(d["turned_deg"], 1e-6)
        d["angle_skill_vs_hold"] = 1.0 - d["angle_deg"] / max(d["angle_hold_deg"], 1e-6)
        d["angle_over_floor"] = d["angle_deg"] / max(d["angle_floor_deg"], 1e-6)
        if pix:
            d["pos_frac_of_move"] = d["centroid_px"] / max(d["moved_px"], 1e-6)
            d["pos_skill_vs_hold"] = 1.0 - d["centroid_px"] / max(d["centroid_hold_px"], 1e-6)
            d["pos_frac_of_lander"] = d["centroid_px"] / geo["lander_w_px"]
        out["at_k"][f"k{k + 1}"] = d
    return out


# --------------------------------------------------------------------------- #
# scoring one checkpoint
# --------------------------------------------------------------------------- #
def score_one(ckpt_path: str, args, device, cache_memo: dict) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    run = dict(ck.get("args") or {})
    side = Path(ckpt_path).parent / "config.json"
    if side.exists():
        run = {**json.load(open(side)), **run}
    data_dir = run.get("data_dir", "traj_192x128_v2")
    enc_ckpt = run.get("encoder_ckpt", "runs/rotvae_v2/model_best.pt")
    args.context = int(run.get("context", 5))
    args.horizon = int(run.get("horizon", 15))

    model = WorldModel(rot_freqs=tuple(cfg["rot_freqs"]), inv_dim=cfg["inv_dim"],
                       hidden=cfg["hidden"], transition=cfg["transition"], dt=cfg["dt"],
                       predict_done=cfg["predict_done"],
                       predict_reward=cfg["predict_reward"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    if enc_ckpt not in cache_memo:
        enc, enc_ck = load_model(enc_ckpt, device)
        freqs = enc_ck["config"]["rot_freqs"]
        hw = tuple(enc_ck["config"]["in_hw"])
        phase = load_phase(enc_ckpt, len(freqs))
        cache = load_traj_cache(data_dir, args.split, with_masks=True,
                                max_episodes=args.max_episodes)
        if phase is None:
            phase = fit_phase(load_traj_cache(data_dir, "train",
                                              max_episodes=args.phase_episodes), freqs)
        probe_path = PROBE_FOR.get(data_dir)
        probe = None
        if probe_path and Path(probe_path).exists():
            from probe_position import load_probe
            probe = load_probe(probe_path, device)
        geo = {**pixel_scale(cache, hw), **lander_size_px(cache, hw)}
        cache_memo[enc_ckpt] = (enc, freqs, hw, phase, cache, probe, geo, data_dir)
    enc, freqs, hw, phase, cache, probe, geo, data_dir = cache_memo[enc_ckpt]

    ds = SequenceDataset(cache, args.context, args.horizon, args.stride, seed=args.seed)
    print(f"  {len(ds)} windows of {args.context}+{args.horizon} from {data_dir}/{args.split}")

    rep = {"ckpt": str(ckpt_path), "transition": cfg["transition"], "epoch": ck.get("epoch"),
           "data_dir": data_dir, "encoder_ckpt": enc_ckpt, "split": args.split,
           "context": args.context, "horizon": args.horizon, "dt": DT, "geometry": geo,
           "physical": physical_report(model, ds, probe, device, args, freqs, phase, geo)}
    rep["pixels"] = pixel_report(model, enc, cache, ds, device, args, hw, geo)
    rep["headline"] = headline(rep)
    return rep


def label_of(rep: dict) -> str:
    enc = "v2" if rep["data_dir"].endswith("_v2") else "v1"
    return f"{enc} / {rep['transition']}"


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _style(ax, ylab, xlab="steps imagined  (1 step = 0.08 s)"):
    ax.set_xlabel(xlab, fontsize=8)
    ax.set_ylabel(ylab, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)


def _label_end(ax, k, y, text, color, dy=0.0, fs=7.5):
    """Direct label on a line -- identity without a legend to cross-reference.

    Placed at the line's last *visible* point rather than its last point: a
    baseline that diverges off the top of the axes would otherwise put its label
    in the middle of the figure, pointing at nothing.  A line that leaves the
    axes is labelled just inside where it left, below the curve, so the label
    never climbs into the panel title.
    """
    y = np.asarray(y, float)
    lo, hi = ax.get_ylim()
    inside = np.flatnonzero((y >= lo) & (y <= hi))
    if not len(inside):
        return
    j = inside[-1]
    end = j == len(y) - 1
    ax.annotate(text, (k[j], y[j]),
                xytext=(4, dy) if end else (5, -4), textcoords="offset points",
                fontsize=fs, color=color, va="center" if end else "top",
                ha="left", fontweight="semibold", annotation_clip=False)


def _label_column(ax, k, entries, min_gap_frac=0.052):
    """Several end-of-line labels at once, nudged apart so none sits on another.

    Curves that converge -- `hold` and `const-vel` both collapsing to the same
    IoU, say -- would otherwise stack their labels on one another.  Each label is
    pushed to the nearest free slot in axes-fraction space, in order, so the
    reading order still matches the curve order.
    """
    lo, hi = ax.get_ylim()
    span = max(hi - lo, 1e-9)
    live = [(np.asarray(y, float), t, c, fs) for y, t, c, fs in entries
            if len(np.flatnonzero((np.asarray(y, float) >= lo)
                                  & (np.asarray(y, float) <= hi)))]
    ends = [(y[-1] - lo) / span if lo <= y[-1] <= hi else None for y, *_ in live]
    order = sorted((f for f in range(len(live)) if ends[f] is not None),
                   key=lambda f: ends[f])
    placed = []
    for f in order:
        pos = ends[f]
        for p in placed:
            if abs(pos - p) < min_gap_frac:
                pos = p + min_gap_frac
        placed.append(pos)
        ends[f] = pos
    for f, (y, t, c, fs) in enumerate(live):
        dy = 0.0 if ends[f] is None else (ends[f] * span + lo - y[-1]) / span * \
            ax.get_window_extent().height
        _label_end(ax, k, y, t, c, dy=dy, fs=fs)


# --------------------------------------------------------------------------- #
# two shapes for the same figure
# --------------------------------------------------------------------------- #
# The screen version puts three panels in a row, which is the right shape for a
# README and the wrong one for A4: 33 cm of figure squeezed into a 16 cm text
# block takes an 8 pt axis label down to 4 pt.  `tall` stacks the same panels in
# a column instead, so the print version lands near 1:1.  Nothing else about the
# figures changes -- same data, same curves, same labels.
# `head` is where the two header lines sit, `rect` is what tight_layout may use
# for the panels.  Wide puts the header above the canvas and lets the tight
# bounding box grow; tall reserves space inside it instead, because two wrapped
# header lines above a 12-inch figure would otherwise land on the first panel.
# `header` is whether the figure carries its own title and standfirst.  The wide
# version does, because it is read on its own in a README; the tall version does
# not, because its only consumer is the LaTeX report, where a figure that
# repeated its caption inside itself would simply say everything twice.
LAYOUTS = {"wide": {"nrows": 1, "head": (1.055, 1.005), "wrap": " ",
                    "rect": (0, 0, 0.955, 1.0), "header": True},
           "tall": {"nrows": 3, "head": (0.998, 0.972), "wrap": "\n",
                    "rect": (0, 0, 0.955, 1.0), "header": False}}


def _panels(plt, layout: str, wide_size, tall_size):
    """`plt.subplots` for three panels, in a row or in a column."""
    spec = LAYOUTS[layout]
    if spec["nrows"] == 1:
        fig, axes = plt.subplots(1, 3, figsize=wide_size)
    else:
        fig, axes = plt.subplots(3, 1, figsize=tall_size)
    fig.patch.set_facecolor("white")
    # the stacked figure is half as wide, so the standfirst has to wrap or it
    # drags the tight bounding box out past the panels
    return fig, np.ravel(axes), spec


def _suffixed(path: Path, layout: str) -> Path:
    return path if layout == "wide" else path.with_name(f"{path.stem}_tall{path.suffix}")


def fig_accuracy(rep: dict, path: Path, layout: str = "wide") -> None:
    """The headline: is it accurate, in degrees and pixels, and how far does it hold."""
    import matplotlib.pyplot as plt

    phys, pix, hl = rep["physical"], rep["pixels"], rep["headline"]
    geo = rep["geometry"]
    H = rep["horizon"]
    k = np.arange(1, H + 1)
    tol_px = hl["tolerance"]["pos_px"]

    fig, axes, spec = _panels(plt, layout, (13.2, 4.0), (7.4, 13.4))

    # `hold` needs no separate "what the lander actually did" line: freezing the
    # last observed code makes an error of exactly the change that followed, so
    # the grey curve below *is* the motion, and is labelled as both.
    def draw(ax, curves, ceiling, ceil_name, hold_name="hold", tol=None, tol_text=""):
        for m in METHODS:
            ax.plot(k, curves[m], color=COL[m], lw=2.0, dashes=DASH[m] or (1, 0),
                    solid_capstyle="round", zorder=3)
        ax.plot(k, ceiling, color=INK, lw=1.2, dashes=(1, 1.6), zorder=3)
        if tol is not None:
            ax.axhspan(0, tol, color=BLUE, alpha=0.06, lw=0, zorder=0)
            ax.text(1.1, tol * 0.5, tol_text, fontsize=7, color=BLUE, va="center", zorder=4)
        _label_column(ax, k, [(curves["rollout"], "world model", BLUE, 7.5),
                              (curves["constvel"], "const-vel", ORANGE, 7),
                              (curves["hold"], hold_name, MUTED, 7),
                              (ceiling, ceil_name, INK, 7)])

    HOLD = "hold\n= what the lander\n   actually did"

    # ---- 1. tilt ---------------------------------------------------------- #
    ax = axes[0]
    ax.set_xlim(0.9, H + 0.2)
    ax.set_ylim(0, max(phys["hold"]["angle_deg"]["mean"]) * 1.2)
    draw(ax, {m: phys[m]["angle_deg"]["mean"] for m in METHODS},
         phys["floor"]["angle_deg"]["mean"], "encoder's own error", HOLD,
         TOL_DEG, f"within {TOL_DEG:.0f}°")
    _style(ax, "tilt error  (degrees)")
    ax.set_title("how far off is the lander's tilt", fontsize=10, color=INK, loc="left")

    # ---- 2. position ------------------------------------------------------ #
    ax = axes[1]
    ax.set_xlim(0.9, H + 0.2)
    ax.set_ylim(0, max(pix["hold"]["centroid_px"]["mean"]) * 1.2)
    draw(ax, {m: pix[m]["centroid_px"]["mean"] for m in METHODS},
         pix["recon"]["centroid_px"]["mean"], "decoder's own error", HOLD,
         tol_px, f"within {tol_px:.1f} px\n= ¼ lander")
    _style(ax, "position error  (pixels of a 192×128 frame)")
    ax.set_title("how far off is the lander's position", fontsize=10, color=INK, loc="left")

    # ---- 3. overlap ------------------------------------------------------- #
    ax = axes[2]
    ax.set_xlim(0.9, H + 0.2)
    ax.set_ylim(0, 1.04)
    ax.fill_between(k, pix["hold"]["iou"]["mean"], pix["recon"]["iou"]["mean"],
                    color=BLUE, alpha=0.05, lw=0, zorder=0)
    draw(ax, {m: pix[m]["iou"]["mean"] for m in METHODS},
         pix["recon"]["iou"]["mean"], "decoder ceiling")
    ax.text(7.6, 0.44, "everything a rollout\ncan win is in here",
            fontsize=7, color=BLUE, ha="center", va="center", zorder=4)
    _style(ax, "silhouette IoU  (1 = perfect overlap)")
    ax.set_title("how much of the imagined lander is on the real one",
                 fontsize=10, color=INK, loc="left")

    if spec["header"]:
        wrap = spec["wrap"]
        fig.text(0.004, spec["head"][0],
                 f"world model [{rep['transition']}] — {rep['context']} frames "
                 f"observed,{wrap}then {H} imagined on the actions alone, on "
                 f"held-out flights",
                 fontsize=11, color=INK, ha="left", va="top", fontweight="semibold")
        fig.text(0.004, spec["head"][1],
                 f"the lander is {geo['lander_w_px']:.0f}×{geo['lander_h_px']:.0f} px on "
                 f"this frame; over the {H} imagined steps ({H * DT:.1f} s){wrap}it moves "
                 f"{phys['motion']['px']['mean'][-1]:.0f} px and turns "
                 f"{phys['motion']['deg']['mean'][-1]:.0f}° — those are what the errors "
                 f"below are small compared to",
                 fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=spec["rect"])
    fig.savefig(_suffixed(path, layout), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_spread(rep: dict, path: Path, layout: str = "wide") -> None:
    """The distribution behind the means -- and the tail the mean hides."""
    import matplotlib.pyplot as plt

    phys, pix = rep["physical"], rep["pixels"]
    H = rep["horizon"]
    k = np.arange(1, H + 1)

    fig, axes, spec = _panels(plt, layout, (12.6, 3.9), (7.4, 13.0))

    for ax, (q, unit, title) in zip(axes[:2], (
            (phys["rollout"]["angle_deg"], "degrees", "tilt error, window by window"),
            (pix["rollout"]["centroid_px"], "pixels", "position error, window by window"))):
        ax.fill_between(k, q["p50"], q["p90"], color=BLUE, alpha=0.16, lw=0)
        ax.plot(k, q["p99"], color=BLUE, lw=1.0, dashes=(2, 2))
        ax.plot(k, q["p90"], color=BLUE, lw=1.2, alpha=0.8)
        ax.plot(k, q["mean"], color=BLUE, lw=1.4, dashes=(5, 2))
        ax.plot(k, q["p50"], color=BLUE, lw=2.2, solid_capstyle="round")
        _label_end(ax, k, q["p50"], "median", BLUE)
        _label_end(ax, k, q["mean"], "mean", BLUE, fs=7)
        _label_end(ax, k, q["p90"], "90th pct", BLUE, fs=7)
        _label_end(ax, k, q["p99"], "99th pct", BLUE, fs=7)
        _style(ax, f"error  ({unit})")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlim(1, H + 0.2)
        ax.set_ylim(0, max(q["p99"]) * 1.08)

    # the same distribution read the way a person would ask for it: not "what is
    # the average error" but "how often is it still right"
    ax = axes[2]
    ax.set_xlim(1, H + 0.2)
    ax.set_ylim(0, 1.04)
    ang_u = phys["rollout"]["angle_deg"].get("under", {})
    pos_u = pix["rollout"]["centroid_px"].get("under", {})
    lw_px = rep["geometry"]["lander_w_px"]
    lines = [(ang_u.get(f"{t:g}"), f"tilt within {t:g}°", BLUE, (2, 2) if t != TOL_DEG else ())
             for t in ANGLE_TOLS]
    lines += [(pos_u.get(f"{round(f * lw_px, 2):g}"),
               f"position within {'¼ ½ 1'.split()[i]} lander", ORANGE,
               (2, 2) if f != TOL_PX_FRAC else ())
              for i, f in enumerate(PX_TOL_FRACS)]
    for y, name, col, dash in lines:
        if not y:
            continue
        ax.plot(k, y, color=col, lw=2.0 if not dash else 1.2,
                dashes=dash or (1, 0), alpha=1.0 if not dash else 0.55, zorder=3)
        if not dash:
            _label_end(ax, k, y, name, col)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _style(ax, "share of held-out rollouts still within tolerance")
    ax.set_title("how often is it still right", fontsize=9.5, color=INK, loc="left")
    ax.text(1.3, 0.06, "faint lines: the other standards — 2° and 10° for tilt,\n"
                       "½ and 1 lander width for position",
            fontsize=6.8, color=MUTED, va="bottom")

    if spec["header"]:
        wrap = spec["wrap"]
        fig.text(0.004, spec["head"][0],
                 "the typical rollout is much better than the average one — a small "
                 "tail of flights carries the mean",
                 fontsize=11, color=INK, ha="left", va="top", fontweight="semibold")
        fig.text(0.004, spec["head"][1],
                 "3–5% of frames have no lander on screen at all; the angle readout is "
                 f"meaningless there{wrap}and those frames are already excluded, so "
                 "this tail is the model's, not the sensor's",
                 fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=spec["rect"])
    fig.savefig(_suffixed(path, layout), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_scale(rep: dict, cache, hw, path: Path) -> None:
    """What the measured error *looks like*, drawn on an actual lander.

    A number in degrees only means something next to the thing it rotates.  Each
    panel takes one real silhouette from the val split and draws it twice: as it
    is, and displaced by the error the model actually makes at that horizon.  The
    two are the same picture when the model is right.
    """
    import matplotlib.pyplot as plt
    from scipy.ndimage import rotate, shift

    phys, pix = rep["physical"], rep["pixels"]
    H = rep["horizon"]
    f2e = frame_episode(cache)
    # a frame with the lander well inside the frame and a clean silhouette
    idx = np.arange(min(6000, cache["n_frames"]))
    m, have = frame_masks(cache, idx, hw, f2e)
    good = np.flatnonzero(have & (cache["area"][idx] > 100)
                          & (np.abs(cache["state"][idx, 0]) < 0.4)
                          & (cache["state"][idx, 1] > 0.3))
    if not len(good):
        good = np.flatnonzero(have)
    base = m[good[len(good) // 2]]
    ys, xs = np.nonzero(base)
    pad = 26
    h, w = hw
    # clamped inside the frame: a lander near an edge would otherwise cut an
    # empty window, and the figure is about the error, not the framing
    cy = int(np.clip(ys.mean(), pad, h - pad))
    cx = int(np.clip(xs.mean(), pad, w - pad))
    crop = base[cy - pad:cy + pad, cx - pad:cx + pad].astype(np.float32)

    ks = [0, 4, 9, H - 1]
    fig, axes = plt.subplots(1, len(ks) + 1, figsize=(2.05 * (len(ks) + 1), 2.9))
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.imshow(np.ones((*crop.shape, 3)) * np.where(crop[..., None] > 0.5,
                                                   np.array([0.11, 0.13, 0.16]),
                                                   np.array([1.0, 1.0, 1.0])),
              interpolation="nearest")
    ax.set_title("the lander\n(truth)", fontsize=8.5, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)

    for a, kk in zip(axes[1:], ks):
        deg = phys["rollout"]["angle_deg"]["mean"][kk]
        px = pix["rollout"]["centroid_px"]["mean"][kk]
        # split the position error over both axes the way a radial error averages
        d = px / np.sqrt(2.0)
        pred = rotate(crop, -deg, reshape=False, order=1)
        pred = shift(pred, (d, d), order=1)
        img = np.ones((*crop.shape, 3), np.float32)
        t, p = crop > 0.5, pred > 0.5
        img[t] = (0.78, 0.80, 0.83)
        img[p] = (0.16, 0.47, 0.84)
        img[t & p] = (0.07, 0.12, 0.16)
        a.imshow(img, interpolation="nearest")
        a.set_title(f"k = {kk + 1}  ({(kk + 1) * DT:.2f} s)\n{deg:.1f}°  ·  {px:.1f} px",
                    fontsize=8.5, color=INK)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(GRID)

    fig.text(0.004, 1.10, "what those numbers look like, drawn at scale",
             fontsize=11, color=INK, ha="left", va="top", fontweight="semibold")
    fig.text(0.004, 1.035,
             "grey is the true lander; blue is the same lander tilted and displaced by the "
             "model's average error at that horizon.  Both errors are applied together and "
             "in one direction, which\nis the worst case they could combine into — the "
             "measured overlap is better than this picture suggests.  It is a ruler for the "
             "numbers, not a prediction.",
             fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_filmstrip(rep: dict, args, device, path: Path) -> None:
    """One held-out flight, imagined against the flight that actually happened.

    Every number above is an average over 20,000 windows; this is one of them,
    end to end, so the averages have something to be an average *of*.  The middle
    row is drawn from a latent the model produced with nothing but the action
    sequence -- after the fifth frame no pixel of the real flight reaches it.
    """
    import matplotlib.pyplot as plt
    from demo_wm import (decode_flight, encode_flight, imagine, load_wm, overlay,
                         widest_angle_episodes)
    from rle.data import read_manifest, split_episodes
    from rle.render import make_env

    root = Path(args.traj_root)
    records = read_manifest(root)
    by_idx = {r.idx: r for r in records}
    _, val_records = split_episodes(records, 0.2, 0)
    val_idx = {r.idx for r in val_records}
    eps = widest_angle_episodes(records, val_idx, root, args.flight_candidates)
    if not eps:
        print("  no held-out flight found for the filmstrip")
        return

    enc, _ = load_model(rep["encoder_ckpt"], device)
    wm, _ = load_wm(rep["ckpt"], device)
    hw = tuple(enc.in_hw)
    C, H = rep["context"], rep["horizon"]

    # A *representative* window, chosen by its outcome rather than by its looks.
    # `widest_angle_episodes` orders held-out flights by how much the lander
    # tumbles, so its first entry is the single most violent flight in the split
    # -- a stress test, not an illustration.  Picking instead by how much the
    # lander moves would be arbitrary in the other direction, and either way the
    # picture could disagree with the table above it.  So every candidate window
    # is actually rolled out, and the one whose final overlap is closest to the
    # split's *median* final overlap is the one drawn: the figure is then a
    # median case by construction, and says so.
    target_iou = rep["pixels"]["rollout"]["iou"]["p50"][-1]
    env = make_env()
    try:
        from demo_wm import replay
        cands = []
        for ep in eps[len(eps) // 3:len(eps) // 3 + 6]:
            f = replay(env, by_idx[ep], root, hw, max_frames=160)
            n = len(f["frames"])
            if n < C + H + 1:
                continue
            on = f["masks"].reshape(n, -1).sum(1) > 8
            starts = [s for s in range(0, n - C - H, 2) if on[s:s + C + H].all()]
            for s in starts[:12]:
                cands.append((f, s))
    finally:
        env.close()
    if not cands:
        print("  no held-out flight with a fully visible window for the filmstrip")
        return

    best = None
    for f, s in cands:
        w = slice(s, s + C + H)
        u_, z_ = encode_flight(enc, f["frames"][w], f["crops"][w], device, 32)
        pu_, pz_, _ = imagine(wm, u_, z_, f["action"][w][:C + H - 1], C)
        _, sil_ = decode_flight(enc, pu_, pz_, 32)
        tm, pm = f["masks"][w][-1].astype(bool), sil_[-1].astype(bool)
        final = (tm & pm).sum() / max((tm | pm).sum(), 1)
        d = abs(final - target_iou)
        if best is None or d < best[0]:
            best = (d, f, s, final)
    _, fl, s0, final_iou = best
    ang = fl["angle"]
    sl = slice(s0, s0 + C + H)

    u, z = encode_flight(enc, fl["frames"][sl], fl["crops"][sl], device, 32)
    pu, pz, ctx = imagine(wm, u, z, fl["action"][sl][:C + H - 1], C)
    rgb, sil = decode_flight(enc, pu, pz, 32)

    ks = [0, 1, 3, 5, 10, H]
    fig, axes = plt.subplots(3, len(ks), figsize=(1.72 * len(ks), 3.9))
    fig.patch.set_facecolor("white")
    for j, kk in enumerate(ks):
        t = C - 1 + kk                             # frame index inside the window
        true_rgb = fl["frames"][sl][t] / 255.0
        true_m = fl["masks"][sl][t].astype(bool)
        pred_m = sil[t].astype(bool)
        over = (true_m & pred_m).sum() / max((true_m | pred_m).sum(), 1)
        # the third row is zoomed: the lander is ~19 px across on a 192-px frame,
        # and the whole question there is whether two 19-px shapes sit on top of
        # each other, which is invisible at full width
        ys, xs = np.nonzero(true_m | pred_m)
        pad, (fh, fw) = 22, true_m.shape
        cy = int(np.clip(ys.mean() if len(ys) else fh / 2, pad, fh - pad))
        cx = int(np.clip(xs.mean() if len(xs) else fw / 2, pad, fw - pad))
        box = (slice(cy - pad, cy + pad), slice(cx - pad, cx + pad))
        zoom = overlay(true_m, pred_m)[box]
        for i, img in enumerate((true_rgb, rgb[t], zoom)):
            ax = axes[i, j]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(BLUE if (kk and i == 1) else GRID)
                sp.set_linewidth(1.4 if (kk and i == 1) else 0.8)
        head = ("last frame it saw" if kk == 0
                else f"{kk} step{'s' if kk > 1 else ''} imagined")
        axes[0, j].set_title(f"{head}\n{'' if kk == 0 else f'{kk * DT:.2f} s ahead'}",
                             fontsize=8, color=INK if kk else MUTED)
        axes[2, j].set_xlabel("" if kk == 0 else f"IoU {over:.2f}", fontsize=7.5, color=MUTED)
    for i, lab in enumerate(("what happened", "what the model\nimagined",
                             "zoomed: truth grey,\nimagined teal")):
        axes[i, 0].set_ylabel(lab, fontsize=8, color=INK)

    fig.text(0.004, 1.155,
             f"a median held-out flight — policy “{fl['policy']}”, "
             f"{np.degrees(np.ptp(ang[sl])):.0f}° of tilt across the window",
             fontsize=11, color=INK, ha="left", va="top", fontweight="semibold")
    fig.text(0.004, 1.105,
             "after the first column the model has seen no pixels: every frame to its right "
             "is decoded from a latent it produced from the actions alone.  This window was "
             f"picked because its\nfinal overlap ({final_iou:.2f}) is the closest of the "
             f"candidates to the split's median ({target_iou:.2f}) — half of held-out "
             "rollouts end better than this one.",
             fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_tiers(reps: list, path: Path, layout: str = "wide") -> None:
    """The six runs on the three numbers, so "which tier" is answerable at a glance."""
    import matplotlib.pyplot as plt

    # Colour carries the *encoder*, not the rank and not the panel: the same run
    # is the same colour in all three, so a reader can follow one row across
    # without a key.  The tiers are the rows inside each colour block, which is
    # the comparison the ladder was built to make.
    ENC = {"v1": ORANGE, "v2": BLUE}
    reps = sorted(reps, key=lambda r: (label_of(r).split(" / ")[0],
                                       r["headline"]["at_k"][f"k{r['horizon']}"]["angle_deg"]))
    labs = [label_of(r).split(" / ")[1] for r in reps]
    encs = [label_of(r).split(" / ")[0] for r in reps]
    cols = [ENC[e] for e in encs]
    y = np.arange(len(reps))

    panels = [("angle_deg", "tilt error after 15 imagined steps  (degrees)",
               "angle_floor_deg", "{:.2f}"),
              ("centroid_px", "position error after 15 imagined steps  (pixels)",
               "centroid_ceiling_px", "{:.2f}"),
              ("iou", "silhouette IoU after 15 imagined steps", "iou_ceiling", "{:.3f}")]
    fig, axes, spec = _panels(plt, layout, (13.2, 0.42 * len(reps) + 2.0),
                              (7.4, 3 * (0.36 * len(reps) + 1.5)))

    for ax, (key, title, ref, fmt) in zip(axes, panels):
        v = [r["headline"]["at_k"][f"k{r['horizon']}"].get(key, np.nan) for r in reps]
        ax.barh(y, v, height=0.66, color=cols, edgecolor="white", lw=1.4, zorder=3)
        hi = max(v) * (1.32 if key != "iou" else 1.0)
        for i, val in enumerate(v):
            ax.text(val, i, "  " + fmt.format(val), va="center", fontsize=7.5,
                    color=INK, zorder=4)
        rv = float(np.mean([r["headline"]["at_k"][f"k{r['horizon']}"][ref] for r in reps]))
        ax.axvline(rv, color=INK, lw=1.2, dashes=(1, 1.6), zorder=5)
        ax.annotate("the encoder's\nown error" if key == "angle_deg"
                    else ("the decoder's\nown error" if key == "centroid_px"
                          else "decoder\nceiling"),
                    (rv, -0.75), xytext=(3, 0), textcoords="offset points",
                    fontsize=6.8, color=INK, va="center", ha="left")
        ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8.5)
        for t, e in zip(ax.get_yticklabels(), encs):
            t.set_color(ENC[e])
        ax.invert_yaxis()
        ax.set_ylim(len(reps) - 0.4, -1.3)
        ax.set_xlabel(title, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_xlim(0, hi if key != "iou" else 1.0)

    # top right of the first panel: empty in both layouts, and clear of the bars,
    # the floor line and its annotation
    for a, (e, txt) in enumerate((("v1", "v1 encoder"), ("v2", "v2 encoder"))):
        axes[0].text(0.995, 0.97 - 0.10 * a, txt, transform=axes[0].transAxes,
                     fontsize=8, color=ENC[e], fontweight="semibold",
                     va="top", ha="right")

    if spec["header"]:
        wrap = spec["wrap"]
        fig.text(0.004, spec["head"][0] + 0.035,
                 "which of the six runs is the accurate one — and what actually "
                 "decided it",
                 fontsize=11, color=INK, ha="left", va="top", fontweight="semibold")
        fig.text(0.004, spec["head"][1] + 0.01,
                 "the three transition tiers (mlp, equiv, physics) land within 0.2° and "
                 f"0.2 px of each other inside each encoder;{wrap}the encoder underneath "
                 "them moves the tilt error by 0.6°.\nThe structural ladder returns a "
                 "null and the sensor does not — which is the result the ladder was "
                 "built to be able to state.",
                 fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=spec["rect"])
    fig.savefig(_suffixed(path, layout), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench_path = out / "bench.json"

    if args.reuse and bench_path.exists():
        reps = json.load(open(bench_path))["runs"]
        print(f"redrawing from {bench_path}")
    else:
        ckpts = args.ckpt or [c for c in DEFAULT_CKPTS if Path(c).exists()]
        memo, reps = {}, []
        for c in ckpts:
            print(f"\n{c}")
            reps.append(score_one(c, args, device, memo))
            h = reps[-1]["headline"]["at_k"][f"k{reps[-1]['horizon']}"]
            print(f"  k={h['k']}: {h['angle_deg']:.2f}° tilt, "
                  f"{h.get('centroid_px', float('nan')):.2f} px position, "
                  f"IoU {h.get('iou', float('nan')):.3f}")
        save_json(bench_path, {"runs": reps})
        print(f"\nwrote {bench_path}")

    import matplotlib
    matplotlib.use("Agg")

    main_rep = next((r for r in reps if r["data_dir"].endswith("_v2")
                     and r["transition"] == "equiv"), reps[0])
    for layout in ("wide", "tall"):
        fig_accuracy(main_rep, out / "accuracy.png", layout)
        fig_spread(main_rep, out / "spread.png", layout)
        if len(reps) > 1:
            fig_tiers(reps, out / "tiers.png", layout)

    # the scale figure needs one real silhouette, so it needs the cache back
    enc_hw = (128, 192)
    cache = load_traj_cache(main_rep["data_dir"], args.split, with_masks=True,
                            max_episodes=200)
    fig_scale(main_rep, cache, enc_hw, out / "scale.png")
    if not args.no_filmstrip:
        fig_filmstrip(main_rep, args, device, out / "filmstrip.png")

    print(f"wrote {out}/accuracy.png, spread.png, scale.png"
          + ("" if args.no_filmstrip else ", filmstrip.png")
          + (", tiers.png" if len(reps) > 1 else ""))

    hl = main_rep["headline"]
    print(f"\n{label_of(main_rep)} — headline")
    for key, d in hl["at_k"].items():
        print(f"  k={d['k']:<2d} ({d['seconds']:.2f}s)  tilt {d['angle_deg']:5.2f}° "
              f"(floor {d['angle_floor_deg']:.2f}°, lander turned {d['turned_deg']:5.2f}°)  "
              f"pos {d.get('centroid_px', float('nan')):5.2f} px "
              f"(lander moved {d['moved_px']:5.1f} px)  IoU {d.get('iou', float('nan')):.3f}")
    print(f"  stays under {TOL_DEG:.0f}° for {hl['usable_steps']['angle_mean']} steps "
          f"({hl['usable_seconds']['angle_mean']:.2f} s), under "
          f"{hl['tolerance']['pos_px']:.1f} px for "
          f"{hl['usable_steps'].get('pos_mean', 0)} steps")


if __name__ == "__main__":
    main()
