#!/usr/bin/env python3
"""Visual demos: figures where the rotation is actually large enough to see.

    python make_demos.py --ckpt runs/rotvae/model_best.pt --out figures

The lander spans ~20 px of a 192x128 frame -- 0.5% of the pixels -- so the
figures `evaluate.py` draws are honest but nearly unreadable: at full frame the
counterfactual and the control look like the same purple smudge.  Everything
here crops to a window around the lander and upsamples it *nearest-neighbour*,
so what is shown is the model's own pixels at the model's own resolution, only
bigger.  The full frame is kept alongside with the crop marked, because the
claim is about a lander turning inside a scene that does not move, and a crop
alone cannot show the second half of that.

Four outputs:

  demo_rotation.png      one encode per scene, the latent action swept across
                         the circle, against the simulator's render of the same
                         angles.  The row to read is the difference between the
                         two -- same pose, same place, same terrain.
  demo_counterfactual.png  source / target / counterfactual / control, per
                         scene.  The control column is the point: it is what the
                         counterfactual would look like if the rotation block
                         were decoration.
  demo_latent_dial.png   the rotation block drawn as what it is -- a circle --
                         with the decode at each phase placed around it.
  demo_rotation.gif      the sweep as motion, decoded next to the simulator.

`--no-truth` skips every simulator render (no gymnasium replay, much faster) and
draws the decoded halves alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rle.data import load_cache, unpack_masks
from rle.demo import (ACCENT, CROP, INK, MUTED, TruthRenderer, as_float, crop_box, cut,
                      decode_sweep, load_model, show, to_img, to_t, wrap_deg)
from rle.eval import pick_scenes
from rle.utils import get_device


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/rotvae/model_best.pt")
    p.add_argument("--data-dir", default="pairs_192x128_v4")
    p.add_argument("--traj-root", default="lunar_discrete/train")
    p.add_argument("--out", default="figures")
    p.add_argument("--device", default="auto")
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--scenes", type=int, default=3, help="scenes in the sweep figure")
    p.add_argument("--steps", type=int, default=11, help="sweep columns, -pi..pi inclusive")
    p.add_argument("--gif-scenes", type=int, default=2)
    p.add_argument("--gif-frames", type=int, default=48)
    p.add_argument("--no-truth", action="store_true", help="skip the simulator rows")
    p.add_argument("--seed", type=int, default=3)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# figure 1: the sweep, zoomed, against the simulator
# --------------------------------------------------------------------------- #
@torch.no_grad()
def rotation_figure(model, cache, device, path: Path, truth: TruthRenderer | None,
                    n: int, steps: int, seed: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    rng = np.random.default_rng(seed)
    idx = pick_scenes(cache, rng, n)
    n = len(idx)
    hw = cache["image_hw"]
    deltas = np.linspace(-np.pi, np.pi, steps)
    sub = 3 if truth is not None else 1      # decoded, simulator, difference
    # the context frame spans the scene's whole block and is 1.5:1, so its column
    # has to be 1.5*sub panels wide or the frame letterboxes inside a tall slot
    ctx_w = 1.5 * sub
    fw = 1.02 * (steps + ctx_w + 0.42) + 0.9
    fh = 1.02 * sub * n + 1.05
    # the header is a fixed number of inches; as fractions it would swallow the
    # figure whenever `sub` or `n` makes a short one
    top, y_title, y_sub = 1 - 0.95 / fh, 1 - 0.30 / fh, 1 - 0.62 / fh

    fig = plt.figure(figsize=(fw, fh))
    # column 1 is an empty spacer: the row labels are rotated text and need a gap
    # of their own, and `wspace` is uniform across a GridSpec
    gs = GridSpec(sub * n, steps + 2, figure=fig,
                  width_ratios=[ctx_w, 0.42] + [1.0] * steps, wspace=0.06, hspace=0.06,
                  left=0.038, right=0.996, top=top, bottom=0.018)

    for r, i in enumerate(idx):
        i = int(i)
        x = to_t(cache["images"][i, 0], device)
        box = crop_box(cache["centre"][i, 0], hw)
        dec = [f[0] for f in decode_sweep(model, x, deltas)]
        true = truth.sweep(cache, i, deltas) if truth is not None else None

        ctx = fig.add_subplot(gs[sub * r:sub * (r + 1), 0])
        show(ctx, to_img(x), box=box)
        ctx.set_ylabel(f"scene {i}\ninput frame", fontsize=8, color=INK)
        if r == 0:
            ctx.set_title("the whole frame\n(lander = 0.5% of pixels)", fontsize=8,
                          color=MUTED, pad=6)

        rows = [("decode  R(Δ)·z", [cut(d, box) for d in dec])]
        if true is not None:
            rows.append(("simulator", [cut(as_float(t), box) for t in true]))
            # x4 because the residual is a one-pixel rim and would otherwise read
            # as an empty row; the scale is stated so it cannot flatter the model
            rows.append(("|difference| ×4", [np.clip(4 * np.abs(a - b), 0, 1) for a, b in
                                             zip(rows[0][1], rows[1][1])]))
        for k, (label, imgs) in enumerate(rows):
            for c in range(steps):
                ax = fig.add_subplot(gs[sub * r + k, c + 2])
                show(ax, imgs[c], zoom=True)
                if r == 0 and k == 0:
                    ax.set_title(f"{np.degrees(deltas[c]):+.0f}°", fontsize=8, color=INK)
                if c == 0:
                    ax.set_ylabel(label, fontsize=7.5, color=INK)

    fig.suptitle("Turn the code, and the lander turns — at the same place, over the same terrain",
                 fontsize=13, color=INK, y=y_title)
    fig.text(0.5, y_sub,
             f"one encode per scene; the SO(2) action applied to z_rot at each Δ and decoded. "
             f"{CROP}px window on the lander, fixed per scene, nearest-neighbour upsampled.",
             ha="center", fontsize=8.5, color=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  {path}")


# --------------------------------------------------------------------------- #
# figure 2: the counterfactual against its control
# --------------------------------------------------------------------------- #
@torch.no_grad()
def counterfactual_figure(model, cache, device, path: Path, n: int, seed: int):
    """Source, target, counterfactual, control -- cropped, one column per scene.

    The control (decode the code we did *not* rotate) is the whole reason this
    figure exists.  Position dominates silhouette IoU on a 130-pixel shape, so a
    counterfactual that only got the position right already scores 0.52; what
    separates 0.52 from 0.92 is the pose, and at full frame that difference is
    four pixels wide.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    hw = cache["image_hw"]
    m = cache["images"].shape[1]
    idx = pick_scenes(cache, rng, n)
    n = len(idx)
    a = rng.integers(m, size=n)
    b = (a + 1 + rng.integers(m - 1, size=n)) % m

    rows_t = np.arange(n)
    x_a = to_t(cache["images"][idx, a], device)
    x_b = to_t(cache["images"][idx, b], device)
    d = torch.from_numpy(cache["angles"][idx, b] - cache["angles"][idx, a]).float().to(device)
    z_a = model.mean_code(model.encode(x_a))
    cross = torch.sigmoid(model.decode(model.rotate_code(z_a, d))["rgb_logits"])
    stay = torch.sigmoid(model.decode(z_a)["rgb_logits"])

    masks = unpack_masks(cache["masks"][idx], hw)
    m_a, m_b = masks[rows_t, a], masks[rows_t, b]
    cross_sil = (torch.sigmoid(model.decode(model.rotate_code(z_a, d))["mask_logits"])[:, 0]
                 > 0.5).cpu().numpy()
    stay_sil = (torch.sigmoid(model.decode(z_a)["mask_logits"])[:, 0] > 0.5).cpu().numpy()

    def iou1(p, t):
        return float((p & t).sum() / max((p | t).sum(), 1))

    arr = {"a": to_t(cache["images"][idx, a], device).cpu().numpy().transpose(0, 2, 3, 1),
           "b": x_b.cpu().numpy().transpose(0, 2, 3, 1),
           "cross": cross.cpu().numpy().transpose(0, 2, 3, 1),
           "stay": stay.cpu().numpy().transpose(0, 2, 3, 1)}

    labels = [("source  x_a\n(what we encoded)", "a", None),
              ("target  x_b\n(simulator, rotated by Δ)", "b", None),
              ("decode  R(Δ)·z_a\nthe counterfactual", "cross", cross_sil),
              ("decode  z_a\ncontrol: no rotation", "stay", stay_sil)]

    fig, axes = plt.subplots(len(labels), n, figsize=(1.32 * n + 1.5, 1.34 * len(labels) + 1.0),
                             squeeze=False)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.845, bottom=0.015,
                        wspace=0.05, hspace=0.06)
    for c in range(n):
        box = crop_box(cache["centre"][idx[c], a[c]], hw)
        for r, (label, key, sil) in enumerate(labels):
            ax = axes[r][c]
            show(ax, cut(arr[key][c], box), zoom=True)
            if r == 0:
                ax.set_title(f"Δ = {wrap_deg(float(d[c])):+.0f}°", fontsize=8.5, color=INK)
            if sil is not None:
                ax.text(0.5, 0.035, f"IoU {iou1(sil[c], m_b[c]):.2f}", transform=ax.transAxes,
                        ha="center", fontsize=7.5,
                        color="#0f5132" if key == "cross" else "#842029",
                        bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.4))
            if c == 0:
                ax.set_ylabel(label, fontsize=8, color=INK)

    fig.suptitle("The rotated code paints a rotated lander — the unrotated one does not",
                 fontsize=13, color=INK, y=0.985)
    fig.text(0.5, 0.905,
             "IoU is the decoded silhouette against the target's true silhouette. "
             "Both bottom rows decode the same z_a; only the top of the two was turned.",
             ha="center", fontsize=8.5, color=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  {path}")


# --------------------------------------------------------------------------- #
# figure 3: the rotation block drawn as a circle
# --------------------------------------------------------------------------- #
@torch.no_grad()
def dial_figure(model, cache, device, path: Path, n_ring: int = 12, n_pts: int = 600,
                seed: int = 0):
    """The rotation block drawn as what it is: a circle, with the decodes hung on it.

    Left: block 0 of `z_rot`, one point per frame, coloured by the lander's true
    angle.  The *radius* is not evidence -- the block is normalised, so every
    code lands on the circle by construction.  The phase is the whole claim, and
    the hue winding exactly once around is that claim: nothing in the objective
    ever saw an absolute angle, only the `Δθ` of an intervention.

    Right: the same circle used as an instrument.  One frame is encoded once and
    the action applied at `n_ring` phases; each decode is hung at the phase its
    own code actually occupies, so a tile's position on the right ring is the
    same coordinate as a point's position on the left scatter.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    hw = cache["image_hw"]
    n_scene, m = cache["images"].shape[:2]
    pick = rng.choice(n_scene, size=min(max(n_pts // m, 1), n_scene), replace=False)
    u, th = [], []
    for lo in range(0, len(pick), 64):
        sl = pick[lo:lo + 64]
        x = to_t(cache["images"][sl].reshape(-1, *hw, 3), device)
        u.append(model.encode(x)["u_rot"].cpu().numpy())
        th.append(cache["angles"][sl].reshape(-1))
    u = np.concatenate(u).reshape(-1, len(model.action.freqs), 2)
    th = np.concatenate(th)
    th_w = (th + np.pi) % (2 * np.pi) - np.pi

    hero = int(pick_scenes(cache, np.random.default_rng(seed + 1), 1)[0])
    x = to_t(cache["images"][hero, 0], device)
    box = crop_box(cache["centre"][hero, 0], hw)
    post = model.encode(x)
    u0 = post["u_rot"][0, :2].cpu().numpy()
    phase0 = float(np.arctan2(u0[1], u0[0]))          # where this code already sits
    ring_d = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    ring = [cut(f[0], box) for f in decode_sweep(model, x, ring_d)]

    fw, fh = 13.6, 6.9
    asp = fh / fw                                     # figure fractions are not square
    fig = plt.figure(figsize=(fw, fh))

    ax = fig.add_axes([0.045, 0.135, 0.30, 0.30 * fw / fh])   # square in inches
    sc = ax.scatter(u[:, 0, 0], u[:, 0, 1], c=th_w, cmap="twilight", s=9, alpha=0.75,
                    linewidths=0, vmin=-np.pi, vmax=np.pi)
    ax.scatter([u0[0]], [u0[1]], s=110, facecolors="none", edgecolors=ACCENT, lw=1.8,
               zorder=3)
    ax.annotate("the frame on the right", (u0[0], u0[1]), textcoords="offset points",
                xytext=(34 * np.cos(phase0), 34 * np.sin(phase0)),   # outward, off the circle
                ha="center", va="center", fontsize=8, color=ACCENT)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ec="#c9ccd1", lw=1.0, ls="--"))
    ax.set_aspect("equal"); ax.set_xlim(-1.32, 1.32); ax.set_ylim(-1.32, 1.32)
    ax.set_xlabel("z_rot[0]", fontsize=9, color=INK)
    ax.set_ylabel("z_rot[1]", fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("every held-out frame, encoded\ncolour = the lander's true angle",
                 fontsize=10, color=INK, pad=8)

    cax = fig.add_axes([0.356, 0.175, 0.011, 0.48])
    cb = fig.colorbar(sc, cax=cax, ticks=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cb.ax.set_yticklabels(["−180°", "−90°", "0°", "+90°", "+180°"], fontsize=8,
                          color=MUTED)
    cb.outline.set_visible(False)

    # the ring: radii and tile sizes given in *height* fractions and converted,
    # so the tiles come out square and the ring circular on a 2:1 canvas
    cx, cy, r, tile = 0.715, 0.440, 0.300, 0.145
    for k, dv in enumerate(ring_d):
        a_ang = phase0 + dv
        px = cx + r * asp * np.cos(a_ang) - tile * asp / 2
        py = cy + r * np.sin(a_ang) - tile / 2
        a = fig.add_axes([px, py, tile * asp, tile])
        show(a, ring[k], zoom=True)
        if k == 0:
            # the untouched decode, marked in place: a title on a ring tile would
            # land on top of whichever neighbour happens to sit above it
            for side in a.spines.values():
                side.set_color(ACCENT); side.set_linewidth(2.2)
            a.text(0.5, 0.92, "Δ = 0", transform=a.transAxes, ha="center", va="top",
                   fontsize=8, color=ACCENT,
                   bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.2))

    hub_h = 0.20
    hub_w = hub_h * (hw[1] / hw[0]) * asp             # keep the 192x128 frame exact
    hub = fig.add_axes([cx - hub_w / 2, cy - hub_h / 2, hub_w, hub_h])
    show(hub, to_img(x), box=box)
    hub.set_xlabel("the one frame encoded", fontsize=8, color=MUTED, labelpad=3)

    fig.text(cx, 0.895, f"one encode, {n_ring} phases of the same code",
             ha="center", fontsize=10.5, color=INK)
    fig.text(cx, 0.018,
             "each tile is hung at the phase its own rotated code occupies — "
             "the same coordinate as a point on the left",
             ha="center", fontsize=8.5, color=MUTED)
    fig.suptitle("The rotation block is a circle, and its phase is the lander's angle",
                 fontsize=13, color=INK, y=0.965)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  {path}")


# --------------------------------------------------------------------------- #
# the sweep as motion
# --------------------------------------------------------------------------- #
@torch.no_grad()
def rotation_gif(model, cache, device, path: Path, truth: TruthRenderer | None,
                 n: int, frames: int, seed: int):
    """The same sweep as an animation: decoded next to the simulator.

    A still grid samples the circle; the loop is what shows there are no jumps
    between the samples, which is the failure a four-angle cache cannot rule out.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = np.random.default_rng(seed)
    idx = [int(v) for v in pick_scenes(cache, rng, n)]
    hw = cache["image_hw"]
    deltas = np.linspace(0, 2 * np.pi, frames, endpoint=False)

    scenes = []
    for i in idx:
        x = to_t(cache["images"][i, 0], device)
        box = crop_box(cache["centre"][i, 0], hw)
        dec = decode_sweep(model, x, deltas)
        true = truth.sweep(cache, i, deltas) if truth is not None else None
        scenes.append({"i": i, "x": to_img(x), "box": box,
                       "dec": [f[0] for f in dec], "true": true})

    ncol = 3 if truth is not None else 2
    out = []
    for k in range(frames):
        fig, axes = plt.subplots(n, ncol, squeeze=False,
                                 figsize=(1.6 * (ncol + 0.5) + 0.7, 1.62 * n + 0.72),
                                 gridspec_kw={"width_ratios": [1.5] + [1.0] * (ncol - 1)})
        fig.subplots_adjust(left=0.02, right=0.985, top=0.845, bottom=0.02,
                            wspace=0.05, hspace=0.08)
        for r, s in enumerate(scenes):
            show(axes[r][0], s["x"], box=s["box"])
            show(axes[r][1], cut(s["dec"][k], s["box"]), zoom=True)
            if truth is not None:
                show(axes[r][2], cut(as_float(s["true"][k]), s["box"]), zoom=True)
            if r == 0:
                axes[0][0].set_title("input frame", fontsize=8.5, color=MUTED)
                axes[0][1].set_title("decode  R(Δ)·z", fontsize=8.5, color=INK)
                if truth is not None:
                    axes[0][2].set_title("simulator at Δ", fontsize=8.5, color=MUTED)
        fig.suptitle(f"latent rotation      Δ = {np.degrees(deltas[k]):+6.0f}°",
                     fontsize=12, color=INK, y=0.975, family="monospace")
        fig.set_dpi(120)
        fig.canvas.draw()
        out.append(Image.fromarray(
            np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)

    path.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(path, save_all=True, append_images=out[1:], duration=70, loop=0,
                optimize=True)
    print(f"  {path}  ({frames} frames)")


def main():
    args = parse_args()
    device = get_device(args.device)
    out = Path(args.out)
    model, ckpt = load_model(args.ckpt, device)
    print(f"loaded {args.ckpt} (epoch {ckpt.get('epoch')}) on {device}")

    cache = load_cache(Path(args.data_dir) / "pairs_val.npz")
    truth = None if args.no_truth else TruthRenderer(args.traj_root, args.env_id)

    rotation_figure(model, cache, device, out / "demo_rotation.png", truth,
                    args.scenes, args.steps, args.seed)
    counterfactual_figure(model, cache, device, out / "demo_counterfactual.png",
                          n=6, seed=args.seed)
    dial_figure(model, cache, device, out / "demo_latent_dial.png", seed=args.seed)
    rotation_gif(model, cache, device, out / "demo_rotation.gif", truth,
                 args.gif_scenes, args.gif_frames, args.seed)

    if truth is not None:
        truth.close()


if __name__ == "__main__":
    main()
