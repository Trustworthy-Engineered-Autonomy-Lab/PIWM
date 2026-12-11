#!/usr/bin/env python3
"""Step through a held-out flight frame by frame and watch the decoder follow.

    python demo_trajectory.py --ckpt runs/rotvae/model_best.pt

Drag the timestep slider (or hold the arrow keys) and the lander flies while the
decoder repaints it.  Every other demo here holds a scene still and moves the
code; this one moves the *world* and asks whether the code keeps up.

Two panels by default -- the input crop and the decode beside it -- because that
side-by-side is the whole question and anything else competes with it.  `--full`
adds the whole frame back if you want to see where in the flight you are.

The whole episode is encoded up front, one independent encode per frame -- no
temporal model, no filtering, nothing carried between frames -- so stepping is
instant and what you are watching is each frame landing where it should on its
own.

Episodes are split disjointly at the episode level (terrain is regenerated from
the episode seed), so anything in the val cache is held out whole.  The episode
slider walks the held-out episodes with the widest lander-angle range first,
since a long hover sits at one angle and asks nothing of the readout.

`--ckpt-b` puts a second model's decode in its own panel and its own trace, which
is how the ablation is watched failing on the same flight.

Controls
--------
    t slider        which frame of the flight (throttled; see --throttle-ms)
    episode slider  which held-out episode
    ← / →           step one frame, shift for 5
    space           play the flight
    n / p / r       next / previous / random episode
    0               back to t = 0

    --full          also show the whole frame, with the localiser's crop box
    --save PATH     write the current view and exit (layout check, no display)
    --figure        also write figures/demo_trajectory.png, the filmstrip
    --gif           also write figures/demo_trajectory.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rle.data import ANGLE_IDX, read_manifest, split_episodes
from rle.demo import (INK, MUTED, code_angle, crop_box, cut, load_model, load_phase, show,
                      to_t, wrap_rad)
from rle.render import (NATIVE_CROP, NATIVE_HW, crop_window, cut_window, lander_mask,
                        make_env, mask_centroid_px, render_background, resize, resize_mask,
                        snapshot_pose)
from rle.utils import get_device

C_READ, C_B, C_TRUE, GRIDC = "#2a78d6", "#eb6834", "#6b7280", "#d7d9dc"
C_WM = "#12a594"   # the imagined trace


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/rotvae/model_best.pt")
    p.add_argument("--ckpt-b", default=None,
                   help="a second model, in its own decode panel and trace")
    p.add_argument("--wm", default=None,
                   help="a world-model checkpoint: observe --wm-context frames, then imagine")
    p.add_argument("--wm-context", type=int, default=5)
    p.add_argument("--label-wm", default=None, help="default: 'imagined (N observed)'")
    p.add_argument("--label", default="with contract")
    p.add_argument("--label-b", default="no contract")
    p.add_argument("--traj-dir", default="traj_192x128",
                   help="the world model's cache; also where a missing readout phase is fitted")
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="the episode split every stage of this project shares")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--traj-root", default="lunar_discrete/train")
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--episode", type=int, default=None,
                   help="manifest idx to open on; default is the widest-angle held-out one")
    p.add_argument("--candidates", type=int, default=120,
                   help="held-out episodes the episode slider walks, widest angle first")
    p.add_argument("--max-frames", type=int, default=140)
    p.add_argument("--crop", type=int, default=56, help="zoom window, pixels")
    p.add_argument("--full", action="store_true",
                   help="also show the whole frame with the crop box riding the lander")
    p.add_argument("--throttle-ms", type=int, default=40,
                   help="coalesce slider events closer together than this; a drag emits "
                        "far more of them than a screen can show")
    p.add_argument("--fps", type=float, default=12.0, help="playback rate")
    p.add_argument("--t", type=int, default=0, help="timestep to open on")
    p.add_argument("--strip", type=int, default=9, help="timesteps in the --figure filmstrip")
    p.add_argument("--figure", action="store_true", help="also write the filmstrip PNG")
    p.add_argument("--gif", action="store_true", help="also write the animation")
    p.add_argument("--save", default=None, help="write the current view and exit")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="figures")
    return p.parse_args()
# --------------------------------------------------------------------------- #
# episode choice and rollout
# --------------------------------------------------------------------------- #
def rollout(env, rec, root: Path, hw, max_frames: int, crop: int = NATIVE_CROP):
    """Replay the episode once, rendering every step the way the encoder is fed.

    Two views per frame, which is what the encoder takes: the 128x192 image, and
    a `crop`x`crop` window cut from the *native* 400x600 render around that
    frame's own silhouette centroid.  The cached trajectory files store 96x128
    frames, a different aspect ratio to the 128x192 the model consumes, so
    everything is re-rendered rather than resized -- a squashed lander is a
    different shape, and shape is the thing being measured.

    The centroid is also returned, in grid coordinates.  The figures use it to
    place their zoom boxes; v1 read that off the encoder's localiser, which no
    longer exists, and the silhouette was where the localiser's target came from
    anyway.
    """
    with np.load(root / rec.path) as z:
        acts, repeat = z["action"], int(z["action_repeat"])

    frames, crops, masks, angles, centres = [], [], [], [], []
    H, W = NATIVE_HW

    def grab():
        # particles age as a side effect of render(), so a plume would be a
        # second factor of variation across the flight
        env._clean_particles(True)  # noqa: SLF001 -- no public API
        pose = snapshot_pose(env)
        bg = render_background(env, pose)
        native = env.render()
        full = lander_mask(native, bg)
        c = mask_centroid_px(full) or (W / 2.0, H / 2.0)
        frames.append(resize(native, hw))
        crops.append(cut_window(native, crop_window(c, crop), crop))
        masks.append(resize_mask(full, hw))
        angles.append(float(pose["angle"]))
        centres.append([c[0] / W * 2 - 1, c[1] / H * 2 - 1])

    env.reset(seed=int(rec.seed))
    grab()
    for a in acts[:max_frames]:
        done = False
        for _ in range(repeat):
            _, _, term, trunc, _ = env.step(int(a))
            if term or trunc:
                done = True
                break
        grab()
        if done:
            break
    return (np.asarray(frames), np.asarray(crops), np.asarray(masks),
            np.asarray(angles, np.float32), np.asarray(centres, np.float32))


@torch.no_grad()
def encode_flight(model, frames, crops, masks, device, phase, freqs, batch: int = 32) -> dict:
    """One independent encode per frame; reconstruction, readout and IoU per step."""
    recon, est, ious, u0 = [], [], [], []
    for lo in range(0, len(frames), batch):
        x = to_t(frames[lo:lo + batch], device)
        post = model.encode(x, to_t(crops[lo:lo + batch], device))
        z = model.mean_code(post)
        out = model.decode(z)
        rgb = torch.sigmoid(out["rgb_logits"]).cpu().numpy().transpose(0, 2, 3, 1)
        recon.append(rgb.clip(0, 1))
        u = post["u_rot"].cpu().numpy()
        u0.append(u[:, :2])
        if phase is not None:
            est += [code_angle(v, freqs, phase) for v in u]
        if out["mask_logits"] is not None:
            sil = (torch.sigmoid(out["mask_logits"])[:, 0] > 0.5).cpu().numpy()
            for k in range(len(sil)):
                m = masks[lo + k]
                union = (sil[k] | m).sum()
                ious.append(float((sil[k] & m).sum() / union) if union else 1.0)
    return {"recon": np.concatenate(recon), "u0": np.concatenate(u0),
            "est": np.asarray(est, np.float32) if est else None,
            "iou": np.asarray(ious, np.float32) if ious else None}


@torch.no_grad()
def imagine_flight(model, wm, frames, crops, masks, actions, device, phase, freqs,
                   context: int, batch: int = 32) -> dict:
    """Observe `context` frames of the flight, then fly the rest in the head.

    The same shape `encode_flight` returns, so every panel below takes it without
    knowing the difference -- which is the point of putting them side by side.
    Up to frame `context` the two are identical by construction; after it, one
    trace is still looking at the screen and the other is not.
    """
    post = {k: [] for k in ("u_rot", "mu_inv")}
    for lo in range(0, len(frames), batch):
        p = model.encode(to_t(frames[lo:lo + batch], device),
                         to_t(crops[lo:lo + batch], device))
        for k in post:
            post[k].append(p[k].float())
    u, z = (torch.cat(v) for v in (post["u_rot"], post["mu_inv"]))

    # action[t] carries frame t to frame t+1, so the last frame has none; it is
    # left at noop and never read, because nothing is imagined past the end
    n = min(len(actions), len(frames))
    a = torch.zeros(len(frames), dtype=torch.long, device=device)
    a[:n] = torch.as_tensor(np.asarray(actions[:n]), device=device).long()

    ctx = max(1, min(context, len(frames) - 1))
    h = u.new_zeros(1, wm.hidden)
    for t in range(ctx):
        h = wm._gru(h, u[t:t + 1], z[t:t + 1], a[t:t + 1])              # noqa: SLF001
    vel = wm.head_vel0(h) if wm.transition == "physics" else None
    cu, cz = u[ctx - 1:ctx], z[ctx - 1:ctx]

    # the observed prefix is the encoder's own code; nothing has been imagined yet
    pu, pz = [u[:ctx]], [z[:ctx]]
    for k in range(len(frames) - ctx):
        cu, cz, _, vel = wm.step(h, cu, cz, vel)
        pu.append(cu); pz.append(cz)
        h = wm._gru(h, cu, cz, a[ctx + k:ctx + k + 1])                  # noqa: SLF001
    u, z = torch.cat(pu), torch.cat(pz)

    recon, est, ious = [], [], []
    for lo in range(0, len(frames), batch):
        out = model.decode(torch.cat([u[lo:lo + batch], z[lo:lo + batch]], -1))
        recon.append(torch.sigmoid(out["rgb_logits"]).cpu().numpy()
                     .transpose(0, 2, 3, 1).clip(0, 1))
        if out["mask_logits"] is not None:
            sil = (torch.sigmoid(out["mask_logits"])[:, 0] > 0.5).cpu().numpy()
            for k in range(len(sil)):
                m = masks[lo + k]
                union = (sil[k] | m).sum()
                ious.append(float((sil[k] & m).sum() / union) if union else 1.0)
    un = u.cpu().numpy()
    if phase is not None:
        est = [code_angle(v, freqs, phase) for v in un]
    return {"recon": np.concatenate(recon), "u0": un[:, :2],
            "est": np.asarray(est, np.float32) if est else None,
            "iou": np.asarray(ious, np.float32) if ious else None,
            "context": ctx}


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRIDC)
    ax.tick_params(labelsize=7.5, colors=MUTED, length=3)
    ax.grid(True, color=GRIDC, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def angle_panel(ax, t, truth_deg, runs):
    style(ax)
    # wide and pale so a readout that sits exactly on it still leaves it visible
    ax.plot(t, truth_deg, color=C_TRUE, lw=5.0, alpha=0.28, zorder=2,
            solid_capstyle="round")
    ax.plot([], [], color=C_TRUE, lw=5.0, alpha=0.28, label="true angle")
    for (label, col, r) in runs:
        if r["est"] is None:
            continue
        ax.plot(t, np.degrees(r["est"]), color=col, lw=1.4, alpha=0.95, zorder=3)
        mae = np.degrees(np.abs(wrap_rad(np.radians(truth_deg) - r["est"]))).mean()
        ax.plot([], [], color=col, lw=2.0, label=f"{label}   MAE {mae:.1f}°")
    ax.set_xlabel("timestep", fontsize=8.5, color=INK)
    ax.set_ylabel("lander angle  (degrees)", fontsize=8.5, color=INK)
    ax.set_title("angle read off z_rot, frame by frame", fontsize=9.5, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK, loc="best", handlelength=1.4)


def iou_panel(ax, t, runs):
    style(ax)
    for (label, col, r) in runs:
        if r["iou"] is None:
            continue
        ax.plot(t, r["iou"], color=col, lw=1.6, zorder=3)
        ax.plot([], [], color=col, lw=2.0, label=f"{label}   mean {r['iou'].mean():.3f}")
    ax.set_ylim(0, 1)
    ax.set_xlabel("timestep", fontsize=8.5, color=INK)
    ax.set_ylabel("silhouette IoU", fontsize=8.5, color=INK)
    ax.set_title("reconstruction of the lander itself", fontsize=9.5, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK, loc="lower left", handlelength=1.4)


def circle_panel(ax, t, u0, label):
    import matplotlib.pyplot as plt
    style(ax)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ec=GRIDC, lw=1.0, ls="--"))
    ax.plot(u0[:, 0], u0[:, 1], "-", color=GRIDC, lw=0.9, zorder=2)
    sc = ax.scatter(u0[:, 0], u0[:, 1], c=t, cmap="viridis", s=14, zorder=3, linewidths=0)
    ax.set_aspect("equal"); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel("z_rot[0]", fontsize=8.5, color=INK)
    ax.set_ylabel("z_rot[1]", fontsize=8.5, color=INK)
    ax.set_title(f"the path block 0 walks — {label}", fontsize=9.5, color=INK,
                 loc="left")
    return sc

def static_figure(frames, centres, runs, t, truth_deg, box, path: Path, n_strip: int,
                  title: str):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    sel = np.linspace(0, len(frames) - 1, n_strip).round().astype(int)
    hw = frames.shape[1:3]
    boxes = [crop_box(centres[k], hw, 56) for k in sel]
    fig = plt.figure(figsize=(1.75 * n_strip + 0.6, 10.6), facecolor="white")
    gs = GridSpec(4, n_strip, figure=fig, height_ratios=[0.95, 1.0, 1.0, 1.55],
                  hspace=0.16, wspace=0.06, left=0.05, right=0.965, top=0.905, bottom=0.06)

    for c, (k, bx) in enumerate(zip(sel, boxes)):
        ax = fig.add_subplot(gs[0, c]); show(ax, frames[k] / 255.0, box=bx)
        ax.set_title(f"t = {k}", fontsize=8, color=MUTED, pad=3)
        if c == 0:
            ax.set_ylabel("frame", fontsize=8.5, color=INK)
        ax = fig.add_subplot(gs[1, c]); show(ax, cut(frames[k] / 255.0, bx), zoom=True)
        if c == 0:
            ax.set_ylabel("input", fontsize=8.5, color=INK)
        ax = fig.add_subplot(gs[2, c]); show(ax, cut(runs[0][2]["recon"][k], bx), zoom=True)
        if c == 0:
            ax.set_ylabel("reconstruction", fontsize=8.5, color=INK)

    # the strip's wspace is sized for touching images; axes with tick labels and
    # a colourbar need their own, so the analysis row gets a nested grid
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[3, :], wspace=0.34,
                                  width_ratios=[1.15, 1.0, 1.0])
    angle_panel(fig.add_subplot(bot[0]), t, truth_deg, runs)
    iou_panel(fig.add_subplot(bot[1]), t, runs)
    ax_c = fig.add_subplot(bot[2])
    sc = circle_panel(ax_c, t, runs[0][2]["u0"], runs[0][0])
    cb = fig.colorbar(sc, ax=ax_c, fraction=0.045, pad=0.04)
    cb.set_label("timestep", fontsize=7.5, color=MUTED)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)

    fig.suptitle(title, fontsize=13, color=INK, x=0.05, ha="left", y=0.978)
    fig.text(0.05, 0.951,
             "Each frame is encoded independently — no temporal model, no smoothing. "
             "The episode is held out whole: episodes are split disjointly, because terrain "
             "is regenerated from the episode seed.",
             fontsize=8.4, color=MUTED, ha="left", va="top")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"  {path}")


def gif(frames, centres, runs, t, truth_deg, box, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    out = []
    for k in range(len(frames)):
        fig = plt.figure(figsize=(11.4, 3.5), facecolor="white")
        gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.5, 2.2], wspace=0.18,
                              left=0.028, right=0.985, top=0.80, bottom=0.17)
        bx = crop_box(centres[k], frames.shape[1:3], 56)
        ax = fig.add_subplot(gs[0]); show(ax, frames[k] / 255.0, box=bx)
        ax.set_title("input frame", fontsize=9, color=MUTED)
        ax = fig.add_subplot(gs[1]); show(ax, runs[0][2]["recon"][k], box=bx)
        ax.set_title("reconstruction", fontsize=9, color=INK)

        ax = fig.add_subplot(gs[2]); style(ax)
        ax.plot(t, truth_deg, color=C_TRUE, lw=2.4, alpha=0.45, zorder=2)
        for (_, col, r) in runs:
            if r["est"] is not None:
                ax.plot(t, np.degrees(r["est"]), color=col, lw=1.3, zorder=3)
        ax.axvline(t[k], color=INK, lw=1.0, alpha=0.55, zorder=4)
        for (_, col, r) in runs:
            if r["est"] is not None:
                ax.plot([t[k]], [np.degrees(r["est"][k])], "o", ms=7, color=col,
                        mec="white", mew=1.4, zorder=5)
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel("timestep", fontsize=8.5, color=INK)
        ax.set_ylabel("angle  (deg)", fontsize=8.5, color=INK)
        ax.set_title("true angle (grey) vs read off z_rot", fontsize=9, color=INK)

        fig.suptitle(f"{title}      t = {k:3d}", fontsize=11, color=INK, y=0.955,
                     family="monospace")
        fig.set_dpi(110)
        fig.canvas.draw()
        out.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)

    path.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(path, save_all=True, append_images=out[1:], duration=90, loop=0, optimize=True)
    print(f"  {path}  ({len(out)} frames)")


# --------------------------------------------------------------------------- #
# the stepper
# --------------------------------------------------------------------------- #
class FlightStepper:
    """The app.  One rollout and one encode per episode; the slider only indexes.

    Selecting an episode pays for everything: the rollout, one independent encode
    per frame, and the crops themselves, since the crop window is a function of
    the localiser's output and so is known as soon as the flight is encoded.
    After that a step is `set_data` on an array that already exists, which is
    what keeps a held arrow key smooth.

    Slider drags are *throttled* on top of that.  A drag emits far more events
    than a screen can show, and rendering every one of them makes the slider feel
    slow -- it is not the model that is behind, it is the queue.  The first event
    draws immediately and the rest are coalesced onto the latest value.
    """

    def __init__(self, models, hw, device, env, records, episodes, args):
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from matplotlib.patches import Rectangle
        from matplotlib.widgets import Button, Slider

        self.models, self.args, self.device = models, args, device
        self.env, self.by_idx, self.episodes = env, records, episodes
        self.hw = hw
        self.root = Path(args.traj_root)
        self.rng = np.random.default_rng(0)
        self.playing = False
        self.use_blit = args.save is None
        self._bg, self._full_draw = None, True
        self._pending, self._cooling = None, False

        ncol = 1 + len(models) + (1 if args.full else 0)
        fig = plt.figure(figsize=(3.05 * ncol + 5.2, 4.9), facecolor="white")
        fig.canvas.manager.set_window_title("stepping a held-out flight")
        self.fig = fig
        ratios = ([1.5] if args.full else []) + [1.0] * (1 + len(models))
        gs = GridSpec(1, ncol, figure=fig, width_ratios=ratios, wspace=0.10,
                      left=0.028, right=0.605, top=0.86, bottom=0.40)

        blank_c = np.zeros((args.crop, args.crop, 3), np.float32)
        c = 0
        self.im_full, self.box_patch = None, None
        if args.full:
            self.ax_full = fig.add_subplot(gs[0, 0])
            show(self.ax_full, np.zeros((*self.hw, 3), np.float32))
            self.im_full = self.ax_full.images[0]
            self.ax_full.set_title("the flight", fontsize=9.5, color=MUTED)
            # the localiser's own window, so it moves with the lander rather than
            # sitting where the first frame happened to put it
            self.box_patch = self.ax_full.add_patch(
                Rectangle((0, 0), args.crop, args.crop, fill=False, ec="#ffd166", lw=1.2))
            c = 1

        self.ax_in = fig.add_subplot(gs[0, c])
        show(self.ax_in, blank_c, zoom=True)
        self.im_in = self.ax_in.images[0]
        self.ax_in.set_title("input", fontsize=10, color=MUTED)
        self.im_dec = []
        for k in range(len(models)):
            ax = fig.add_subplot(gs[0, c + 1 + k])
            show(ax, blank_c, zoom=True)
            self.im_dec.append(ax.images[0])
            for side in ax.spines.values():
                side.set_color(models[k]["color"]); side.set_linewidth(1.8)
            title = "decode" if len(models) == 1 else f"{models[k]['label']}\ndecode"
            ax.set_title(title, fontsize=10, color=INK, linespacing=1.35)

        ax_t = fig.add_axes([0.075, 0.238, 0.44, 0.038])
        ax_e = fig.add_axes([0.075, 0.158, 0.44, 0.038])
        self.sl_t = Slider(ax_t, "t", 0, 1, valstep=1, valinit=0, valfmt="%d",
                           color="#8b9099", initcolor="none")
        self.sl_ep = Slider(ax_e, "episode", 0, max(len(episodes) - 1, 1), valstep=1,
                            valinit=0, valfmt="%d", color="#b9bdc4", initcolor="none")
        self.sl_t.on_changed(lambda _: self._on_t())
        self.sl_ep.on_changed(lambda _: self._on_episode())

        self._buttons = []              # Buttons die silently if not referenced

        def button(x, w, label, cb):
            b = Button(fig.add_axes([x, 0.045, w, 0.060]), label, color="#f1f3f5",
                       hovercolor="#e3e7ea")
            b.label.set_fontsize(9)
            b.on_clicked(lambda _: cb())
            self._buttons.append(b)
            return b

        button(0.075, 0.050, "◀ prev", lambda: self._step_ep(-1))
        button(0.130, 0.050, "next ▶", lambda: self._step_ep(+1))
        button(0.185, 0.068, "random", self._random_ep)
        self.btn_play = button(0.258, 0.068, "▶ play", self._toggle_play)
        button(0.331, 0.058, "t = 0", lambda: self.sl_t.set_val(0))

        self.readout = fig.text(0.028, 0.360, "", fontsize=10.5, color=INK,
                                family="monospace", va="top", linespacing=1.5)
        blurb = ("Each frame is encoded on its own — no temporal\n"
                 "model, no filtering, nothing carried between frames.\n"
                 "The decode beside the input is the whole question.\n\n")
        if any(m.get("wm") for m in self.models):
            c = next(m["context"] for m in self.models if m.get("wm"))
            blurb = (f"The blue trace still encodes every frame on its own.\n"
                     f"The green one sees the first {c} and then stops\n"
                     "looking: from there it has the actions and its own\n"
                     "predictions, and nothing else. Where the two part\n"
                     "company is the world model's error, not the\n"
                     "encoder's.\n\n")
        fig.text(0.635, 0.72, blurb +
                 "The flight is encoded when the episode is selected,\n"
                 "so stepping is an array lookup, not a forward pass.\n"
                 "Changing episode is the one slow move: it replays\n"
                 "and re-renders the whole flight.",
                 fontsize=8.8, color=MUTED, va="top", linespacing=1.5)
        fig.text(0.635, 0.30,
                 "←  → step (shift = 5)      space  play\n"
                 "n / p  episode      r  random      0  reset t",
                 fontsize=8.8, color=MUTED, va="top", family="monospace")

        self._art = [a for a in (self.im_full, self.box_patch, self.im_in, *self.im_dec,
                                 self.readout) if a is not None]
        for sl in (self.sl_t, self.sl_ep):
            self._art += [sl.poly, sl.valtext]
            handle = getattr(sl, "_handle", None)     # private since 3.5; tolerate its loss
            if handle is not None:
                self._art.append(handle)
            if self.use_blit:
                sl.drawon = False       # otherwise set_val forces the full redraw back
        if self.use_blit:
            for a in self._art:
                a.set_animated(True)
            self._bbox = self._blit_bbox()
            fig.canvas.mpl_connect("draw_event", self._on_draw)
            fig.canvas.mpl_connect("resize_event", self._on_resize)

        # a timer only fires inside a GUI loop, so --save renders straight through
        self._throttle = fig.canvas.new_timer(interval=max(1, args.throttle_ms))
        self._throttle.single_shot = True
        self._throttle.add_callback(self._flush)
        self._throttled = self.use_blit

        fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.timer = fig.canvas.new_timer(interval=int(1000 / max(args.fps, 1)))
        self.timer.add_callback(self._tick)

        if args.episode is not None and args.episode in episodes:
            self.sl_ep.set_val(episodes.index(args.episode))
        else:
            self._on_episode()

    # -- drawing ------------------------------------------------------------ #
    def _blit_bbox(self):
        from matplotlib.transforms import Bbox
        b = self.fig.bbox
        return Bbox.from_bounds(0, 0.13 * b.height, b.width, 0.87 * b.height)

    def _on_draw(self, _event=None):
        self._bg = self.fig.canvas.copy_from_bbox(self._bbox)
        self._blit()

    def _on_resize(self, _event=None):
        self._bbox = self._blit_bbox()
        self._bg = None
        self.fig.canvas.draw_idle()

    def _blit(self):
        canvas = self.fig.canvas
        if self._bg is None:
            canvas.draw_idle()
            return
        canvas.restore_region(self._bg)
        for a in self._art:
            (a.axes or self.fig).draw_artist(a)
        canvas.blit(self._bbox)

    def _refresh(self):
        if not self.use_blit or self._full_draw:
            self._full_draw = False
            self.fig.canvas.draw_idle()     # draw_event re-caches, then re-blits
        else:
            self._blit()

    # -- state -------------------------------------------------------------- #
    def _on_episode(self):
        ep = self.episodes[int(self.sl_ep.val)]
        rec = self.by_idx[ep]
        frames, crops, masks, angles, centres = rollout(self.env, rec, self.root, self.hw,
                                                       self.args.max_frames)
        self.frames, self.centres = frames, centres
        self.truth_deg = np.degrees(wrap_rad(angles))
        self.t = np.arange(len(frames))
        with np.load(self.root / rec.path) as z:
            acts = z["action"]
        self.runs = [
            imagine_flight(m["model"], m["wm"], frames, crops, masks, acts, self.device,
                           m["phase"], m["model"].action.freqs, m["context"])
            if m.get("wm") is not None else
            encode_flight(m["model"], frames, crops, masks, self.device, m["phase"],
                          m["model"].action.freqs)
            for m in self.models]
        self.ep, self.policy = ep, rec.policy

        # the zoom windows follow the silhouette, which the rollout already
        # computed; precomputing them is what makes a step a lookup, not a slice
        self.boxes = [crop_box(centres[k], self.hw, self.args.crop)
                      for k in range(len(frames))]
        self.in_crop = np.stack([cut(frames[k] / 255.0, self.boxes[k])
                                 for k in range(len(frames))])
        self.dec_crop = [np.stack([cut(r["recon"][k], self.boxes[k])
                                   for k in range(len(frames))]) for r in self.runs]

        self.sl_t.valmax = len(frames) - 1
        self.sl_t.ax.set_xlim(0, len(frames) - 1)
        self._pending, self._cooling = None, False
        self._full_draw = True
        self.sl_t.set_val(int(np.clip(self.args.t, 0, len(frames) - 1)))
        self._render(int(self.sl_t.val))

    # -- the throttle ------------------------------------------------------- #
    def _on_t(self):
        """Leading-edge throttle: draw the first event, coalesce the rest."""
        k = int(np.clip(self.sl_t.val, 0, len(self.frames) - 1))
        if not self._throttled:
            self._render(k)
            return
        if self._cooling:
            self._pending = k           # a newer value supersedes any older one
            return
        self._render(k)
        self._cooling = True
        self._throttle.start()

    def _flush(self):
        self._cooling = False
        if self._pending is not None:
            k, self._pending = self._pending, None
            self._render(k)
            self._cooling = True
            self._throttle.start()

    def _render(self, k: int):
        self.im_in.set_data(self.in_crop[k])
        for j, d in enumerate(self.dec_crop):
            self.im_dec[j].set_data(d[k])
        if self.im_full is not None:
            x0, y0, _ = self.boxes[k]
            self.im_full.set_data(self.frames[k] / 255.0)
            self.box_patch.set_xy((x0 - 0.5, y0 - 0.5))

        line = (f"episode {self.ep} ({self.policy})   ·   t {k:3d}/{len(self.frames) - 1}"
                f"   ·   true angle {self.truth_deg[k]:+7.1f}°")
        parts = []
        for m, r in zip(self.models, self.runs):
            bits = []
            if r["iou"] is not None:
                bits.append(f"IoU {r['iou'][k]:.3f}")
            if r["est"] is not None:
                err = abs(float(np.degrees(
                    wrap_rad(np.radians(self.truth_deg[k]) - r["est"][k]))))
                bits.append(f"angle err {err:5.1f}°")
            if bits:
                parts.append(f"{m['label']}  " + "  ".join(bits))
        self.readout.set_text(line + ("\n" + "     ".join(parts) if parts else ""))
        self._refresh()

    # -- controls ----------------------------------------------------------- #
    def _step_t(self, k: int):
        self.sl_t.set_val((int(self.sl_t.val) + k) % len(self.frames))

    def _step_ep(self, k: int):
        self.sl_ep.set_val((int(self.sl_ep.val) + k) % len(self.episodes))

    def _random_ep(self):
        self.sl_ep.set_val(int(self.rng.integers(len(self.episodes))))

    def _toggle_play(self):
        self.playing = not self.playing
        self.btn_play.label.set_text("❚❚ pause" if self.playing else "▶ play")
        (self.timer.start if self.playing else self.timer.stop)()
        self.fig.canvas.draw_idle()      # the button label is outside the blit region

    def _tick(self):
        if self.playing:
            self._step_t(+1)

    def _on_key(self, event):
        keys = {"right": 1, "left": -1, "shift+right": 5, "shift+left": -5}
        if event.key in keys:
            self._step_t(keys[event.key])
        elif event.key == " ":
            self._toggle_play()
        elif event.key == "n":
            self._step_ep(+1)
        elif event.key == "p":
            self._step_ep(-1)
        elif event.key == "r":
            self._random_ep()
        elif event.key == "0":
            self.sl_t.set_val(0)


def widest_angle_episodes(records, val_idx: set[int], root: Path, n_scan: int) -> list[int]:
    """Held-out episodes ordered by how much the lander actually tilts.

    Length is the wrong order: the longest episodes here are hovers that sit at
    one angle, where a readout has nothing to be wrong about.
    """
    cands = sorted((r for r in records if r.idx in val_idx), key=lambda r: -r.length)[:n_scan]
    spans = []
    for r in cands:
        with np.load(root / r.path) as z:
            a = z["state"][:, ANGLE_IDX]
        spans.append((float(a.max() - a.min()), r.idx))
    spans.sort(reverse=True)
    return [i for _, i in spans]


def main():
    args = parse_args()
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device(args.device)
    root = Path(args.traj_root)
    records = read_manifest(root)
    by_idx = {r.idx: r for r in records}

    # The held-out set is *recomputed*, not read out of a cache: `split_episodes`
    # with the same fraction and seed is the split every other stage of this
    # project used, so it stays disjoint without the pairs cache having to exist.
    _, val_records = split_episodes(records, args.val_fraction, args.split_seed)
    val_idx = {r.idx for r in val_records}
    episodes = widest_angle_episodes(records, val_idx, root, args.candidates)
    if args.episode is not None and args.episode not in episodes:
        if args.episode not in val_idx:
            print(f"  warning: episode {args.episode} is not held out — it was trained on")
        episodes.insert(0, args.episode)
    print(f"{len(episodes)} held-out episodes on the slider, widest angle first")

    models = []
    for path, label, col in ((args.ckpt, args.label, C_READ),
                             (args.ckpt_b, args.label_b, C_B)):
        if path is None:
            continue
        model, ckpt = load_model(path, device)
        phase = load_phase(path, len(model.action.freqs))
        print(f"loaded {path} (epoch {ckpt.get('epoch')}) on {device}")
        if phase is None:
            # Fit the readout's offsets from the trajectory cache's *train* split
            # rather than dropping the readout.  Fitting them on this flight --
            # which is held out, and is the thing being shown -- would make the
            # number self-confirming.
            try:
                from rle.traj import fit_phase, load_traj_cache
                phase = fit_phase(load_traj_cache(args.traj_dir, "train", max_episodes=2000),
                                  model.action.freqs)
                print(f"  no eval/report.json beside it — phases fitted on "
                      f"{args.traj_dir}/train instead")
            except FileNotFoundError:
                print("  no eval/report.json and no trajectory cache — the angle error "
                      "needs phases fitted on train, so it is left out of the readout")
        models.append({"model": model, "phase": phase, "label": label, "color": col})
    hw = tuple(models[0]["model"].in_hw)

    if args.wm:
        # the world model rides on the *same* frozen encoder as the first trace,
        # so the two panels differ in exactly one thing: whether the code came
        # off the frame in front of it or out of the model's own rollout
        from rle.wm import WorldModel
        wck = torch.load(args.wm, map_location=device, weights_only=False)
        cfg = wck["config"]
        wm = WorldModel(rot_freqs=tuple(cfg["rot_freqs"]), inv_dim=cfg["inv_dim"],
                        hidden=cfg["hidden"], transition=cfg["transition"], dt=cfg["dt"],
                        predict_done=cfg["predict_done"],
                        predict_reward=cfg["predict_reward"]).to(device).eval()
        wm.load_state_dict(wck["model"])
        label = args.label_wm or f"imagined ({args.wm_context} observed)"
        print(f"loaded {args.wm} [{cfg['transition']}] (epoch {wck.get('epoch')}): {label}")
        models.append({"model": models[0]["model"], "phase": models[0]["phase"],
                       "label": label, "color": C_WM, "wm": wm, "context": args.wm_context})

    env = make_env(args.env_id)
    app = FlightStepper(models, hw, device, env, by_idx, episodes, args)

    if args.figure or args.gif:
        out = Path(args.out)
        runs = [(m["label"], m["color"], r) for m, r in zip(app.models, app.runs)]
        box = crop_box(app.centres[0], app.hw, args.crop)
        title = (f"one held-out flight, decoded frame by frame   ·   "
                 f"episode {app.ep} ({app.policy})")
        if args.wm:
            title = (f"one held-out flight: {args.wm_context} frames observed, the rest "
                     f"imagined   ·   episode {app.ep} ({app.policy})")
        if args.figure:
            static_figure(app.frames, app.centres, runs, app.t, app.truth_deg, box,
                          out / "demo_trajectory.png", args.strip, title)
        if args.gif:
            gif(app.frames, app.centres, runs, app.t, app.truth_deg, box,
                out / "demo_trajectory.gif", title)

    if args.save:
        app.fig.savefig(args.save, dpi=140, facecolor="white")
        print(f"  {args.save}")
        return
    if args.figure or args.gif:
        # asked for files, not for the window.  `plt.show()` on a GUI backend
        # blocks until someone closes it, which is forever in a pipeline.
        return
    plt.show()


if __name__ == "__main__":
    main()
