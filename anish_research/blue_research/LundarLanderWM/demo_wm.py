#!/usr/bin/env python3
"""Play a held-out flight beside what the world model imagined of it.

    python demo_wm.py --wm runs/wm_equiv/model_best.pt

The model watches `--context` frames of a flight and is then told nothing but the
action sequence.  Every frame after that is a code it produced itself, put
through the frozen decoder.  This plays that rollout against the flight that
actually happened, one frame at a time, with a transport you can stop:

    space           play / pause
    <- / ->         one frame, shift for five
    , / .           same thing, for keyboards that swallow shift-arrow
    0               back to the start
    t slider        scrub the flight
    episode slider  a different held-out flight
    n / p / r       next / previous / random episode
    [ / ]           imagine from one frame earlier / later, and re-roll
    q               quit

Five panels.  The leftmost is the past; the other four are the *same* timestep:

    truth t-5   the simulator's frame `--lag` steps earlier, for the scale of the
                motion the model had to get right (`--no-past` drops this panel)
    truth       the simulator's frame -- the future state, rendered
    imagined    the decode of the world model's own code for that frame
    recon       the decode of the encoder's code for the true frame: the ceiling,
                because no rollout on a frozen decoder can beat its own decode
    overlay     the two silhouettes on top of each other, which is where a few
                pixels of drift are actually visible

`--zoom` adds the same panels windowed on the lander, since it spans ~20 px of a
192x128 frame and the interesting error is a handful of pixels wide.  The window
follows the *true* lander at the current `t` -- the same box in every column,
including the past one -- so an imagined lander sliding out of its own box is the
position error, drawn, and the past lander sitting off-centre is the distance the
flight covered in `--lag` frames.

Up to `t = context` the imagined panel is the encoder's code by construction and
the two agree; after it, one panel is looking at the screen and the other is not.
Engine plumes are scrubbed from every render here as they are everywhere in this
project, so firing a thruster has no immediate visual signature -- the action can
only show up in the motion that follows it.

The whole flight is replayed, encoded, rolled out and decoded up front, so
scrubbing is instant and nothing is recomputed while you drag.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rle.data import ANGLE_IDX, read_manifest, split_episodes
from rle.demo import (INK, MUTED, code_angle, crop_box, cut, load_model, load_phase,
                      to_t, wrap_rad)
from rle.render import (MIN_MASK_PX, NATIVE_CROP, NATIVE_HW, crop_window, cut_window,
                        lander_mask, make_env, mask_centroid_px, render_background,
                        resize, resize_mask, snapshot_pose)
from rle.utils import get_device
from rle.wm import WorldModel

ACTION_NAMES = ("noop", "left engine", "main engine", "right engine")
C_TRUE, C_WM, C_CEIL, GRIDC = "#6b7280", "#12a594", "#2a78d6", "#d7d9dc"
CTX_BAND, OFF_BAND = "#eef1f4", "#faeeea"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm", default="runs/wm_equiv/model_best.pt")
    p.add_argument("--enc-ckpt", default=None,
                   help="default: the encoder the world model's config was trained on")
    p.add_argument("--traj-dir", default=None,
                   help="the trajectory cache; only read if the readout phase has to be "
                        "fitted. default: the world model's own --data-dir")
    p.add_argument("--traj-root", default="lunar_discrete/train")
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--context", type=int, default=0,
                   help="frames observed before the rollout takes over; 0 = what the run "
                        "trained with")
    p.add_argument("--episode", type=int, default=None, help="open on this episode index")
    p.add_argument("--candidates", type=int, default=120,
                   help="held-out episodes scanned for the widest lander-angle range")
    p.add_argument("--max-frames", type=int, default=160)
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="the episode split every stage of this project shares")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--crop", type=int, default=56, help="zoom window, pixels of the frame")
    p.add_argument("--lag", type=int, default=5,
                   help="how many frames back the past-truth panel looks")
    p.add_argument("--past", dest="past", action="store_true", default=True,
                   help="leftmost panel: the true frame --lag steps ago (default)")
    p.add_argument("--no-past", dest="past", action="store_false")
    p.add_argument("--zoom", dest="zoom", action="store_true", default=True,
                   help="second row, windowed on the lander (default)")
    p.add_argument("--no-zoom", dest="zoom", action="store_false")
    p.add_argument("--fps", type=float, default=10.0, help="playback rate")
    p.add_argument("--t", type=int, default=0, help="frame to open on")
    p.add_argument("--batch", type=int, default=32, help="frames per encoder/decoder forward")
    p.add_argument("--save", default=None, help="write the current view and exit")
    p.add_argument("--gif", default=None, metavar="PATH",
                   help="write the animation and exit, e.g. figures/demo_wm.gif")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# the flight
# --------------------------------------------------------------------------- #
def replay(env, rec, root: Path, hw, max_frames: int, crop: int = NATIVE_CROP) -> dict:
    """Replay one recorded episode, rendering every step the way the encoder is fed.

    Two views per frame, because that is what the encoder takes: the 128x192
    image, and a `crop`x`crop` window cut from the *native* render around this
    frame's own silhouette centroid.  The trajectory cache stores neither -- it
    holds codes, not pixels -- so the flight is re-rendered rather than read back.

    `action[t]` carries frame t to frame t+1, which is the recording's own
    convention and the one the world model was trained under, so `T` actions come
    back with `T+1` frames.
    """
    with np.load(root / rec.path) as z:
        acts, repeat = z["action"], int(z["action_repeat"])

    frames, crops, masks, angles, centres = [], [], [], [], []
    H, W = NATIVE_HW

    def grab():
        # particles age as a side effect of render(), so a plume would make a
        # frame depend on how many times the flight had been drawn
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
    used = 0
    for a in acts[:max_frames]:
        done = False
        for _ in range(repeat):
            _, _, term, trunc, _ = env.step(int(a))
            if term or trunc:
                done = True
                break
        used += 1
        grab()
        if done:
            break
    return {"frames": np.asarray(frames), "crops": np.asarray(crops),
            "masks": np.asarray(masks), "angle": np.asarray(angles, np.float32),
            "centre": np.asarray(centres, np.float32),
            "action": np.asarray(acts[:used], np.int64), "policy": rec.policy}


def widest_angle_episodes(records, val_idx: set[int], root: Path, n_scan: int) -> list[int]:
    """Held-out episodes ordered by how much the lander actually tilts.

    Length is the wrong order: the longest flights here are hovers that sit at one
    angle, where a rollout has nothing much to get wrong.
    """
    cands = sorted((r for r in records if r.idx in val_idx), key=lambda r: -r.length)[:n_scan]
    spans = []
    for r in cands:
        with np.load(root / r.path) as z:
            a = z["state"][:, ANGLE_IDX]
        spans.append((float(a.max() - a.min()), r.idx))
    spans.sort(reverse=True)
    return [i for _, i in spans]


# --------------------------------------------------------------------------- #
# encode, imagine, decode
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode_flight(enc, frames, crops, device, batch: int):
    """One independent encode per frame -- no temporal model, nothing carried."""
    u, z = [], []
    for lo in range(0, len(frames), batch):
        post = enc.encode(to_t(frames[lo:lo + batch], device),
                          to_t(crops[lo:lo + batch], device))
        u.append(post["u_rot"].float())
        z.append(post["mu_inv"].float())
    return torch.cat(u), torch.cat(z)


@torch.no_grad()
def imagine(wm, u, z, actions, context: int):
    """Observe `context` frames, then fly the rest of the flight in the head.

    Returns a code per frame of the same flight: the encoder's own for the
    observed prefix, the model's own after it.  The GRU is fed its *predictions*
    from there on, which is the point -- nothing but the action sequence enters
    after frame `context`.
    """
    n = len(u)
    a = torch.zeros(n, dtype=torch.long, device=u.device)
    # the last frame has no action; it is left at noop and never read, because
    # nothing is imagined past the end of the flight
    m = min(len(actions), n)
    a[:m] = torch.as_tensor(np.asarray(actions[:m]), device=u.device).long()

    ctx = max(1, min(context, n - 1))
    h = u.new_zeros(1, wm.hidden)
    for t in range(ctx):
        h = wm._gru(h, u[t:t + 1], z[t:t + 1], a[t:t + 1])              # noqa: SLF001
    vel = wm.head_vel0(h) if wm.transition == "physics" else None
    cu, cz = u[ctx - 1:ctx], z[ctx - 1:ctx]

    pu, pz = [u[:ctx]], [z[:ctx]]
    for k in range(n - ctx):
        cu, cz, _, vel = wm.step(h, cu, cz, vel)
        pu.append(cu); pz.append(cz)
        h = wm._gru(h, cu, cz, a[ctx + k:ctx + k + 1])                  # noqa: SLF001
    return torch.cat(pu), torch.cat(pz), ctx


@torch.no_grad()
def decode_flight(enc, u, z, batch: int):
    """[N, 56] codes -> the pictures: RGB in [0, 1] and the thresholded silhouette."""
    rgb, sil = [], []
    for lo in range(0, len(u), batch):
        out = enc.decode(torch.cat([u[lo:lo + batch], z[lo:lo + batch]], -1))
        rgb.append(torch.sigmoid(out["rgb_logits"]).permute(0, 2, 3, 1).cpu().numpy())
        if out["mask_logits"] is not None:
            sil.append((torch.sigmoid(out["mask_logits"])[:, 0] > 0.5).cpu().numpy())
    return np.concatenate(rgb).clip(0, 1), (np.concatenate(sil) if sil else None)


def silhouette_centroid(mask: np.ndarray, min_px: int = 8):
    """Pixel centroid of a silhouette, or None if the decoder painted nothing.

    An empty decode is a real failure mode at long horizons, so it is reported as
    absent rather than scored as a lander at the origin.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < min_px:
        return None
    return np.array([xs.mean(), ys.mean()], np.float32)


def iou(pred: np.ndarray, true: np.ndarray) -> float:
    union = (pred | true).sum()
    return float((pred & true).sum() / union) if union else 1.0


def overlay(true_m: np.ndarray, pred_m: np.ndarray) -> np.ndarray:
    """The two silhouettes on one picture: truth grey, imagined teal, overlap dark."""
    img = np.ones((*true_m.shape, 3), np.float32)
    img[true_m] = (0.78, 0.80, 0.83)
    img[pred_m] = (0.07, 0.65, 0.58)
    img[true_m & pred_m] = (0.13, 0.20, 0.25)
    return img


# --------------------------------------------------------------------------- #
# the viewer
# --------------------------------------------------------------------------- #
class Player:
    """Everything for one flight, held in memory, and the widgets over it."""

    def __init__(self, enc, wm, phase, freqs, hw, device, env, by_idx, episodes, args):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider

        # 'p' steps back an episode here; matplotlib binds it to pan, and with pan
        # armed a drag on the slider drags the axes instead
        plt.rcParams["keymap.pan"] = [k for k in plt.rcParams["keymap.pan"] if k != "p"]

        self.enc, self.wm, self.phase, self.freqs = enc, wm, phase, freqs
        self.hw, self.device, self.env, self.args = hw, device, env, args
        self.by_idx, self.episodes = by_idx, episodes
        self.root = Path(args.traj_root)
        self.rng = np.random.default_rng(args.seed)
        self.ei = 0 if args.episode is None else (
            episodes.index(args.episode) if args.episode in episodes else 0)
        self.context = args.context
        self.playing = False

        self.load_episode(self.episodes[self.ei])
        self.t = int(np.clip(args.t, 0, self.n - 1))

        # ------------------------------------------------------------ layout #
        rows = 2 if args.zoom else 1
        self.lag = max(1, args.lag) if args.past else 0
        cols = 5 if self.lag else 4
        self.fig = plt.figure(figsize=(2.9 + 2.6 * cols, 4.0 + 2.6 * rows),
                              facecolor="white")
        gs = self.fig.add_gridspec(
            rows + 1, cols, left=0.045, right=0.985, top=0.90, bottom=0.145,
            hspace=0.28 if rows == 2 else 0.30, wspace=0.11,
            height_ratios=([1.0] * rows) + [1.28])

        titles = ["truth  ·  the frame that happened", "imagined  ·  the model's code",
                  "recon  ·  the decoder's ceiling", "silhouettes  ·  truth vs imagined"]
        if self.lag:
            # a placeholder: set_frame rewrites it with the frame actually shown,
            # which near t = 0 is less than --lag steps back
            titles.insert(0, f"truth t−{self.lag}")
        self.im_full, self.im_zoom = [], []
        for c in range(cols):
            ax = self.fig.add_subplot(gs[0, c])
            ax.set_title(titles[c], fontsize=9, color=INK, pad=6)
            self.im_full.append(self._image(ax, np.zeros((*hw, 3), np.float32)))
        if args.zoom:
            for c in range(cols):
                ax = self.fig.add_subplot(gs[1, c])
                self.im_zoom.append(self._image(
                    ax, np.zeros((args.crop, args.crop, 3), np.float32)))
            self.im_zoom[0].axes.set_ylabel(f"{args.crop}px window", fontsize=8, color=MUTED)

        half = cols // 2
        self.ax_iou = self.fig.add_subplot(gs[rows, :half])
        self.ax_ang = self.fig.add_subplot(gs[rows, half:])

        self.ax_t = self.fig.add_axes([0.10, 0.072, 0.80, 0.022])
        self.ax_ep = self.fig.add_axes([0.10, 0.032, 0.80, 0.022])
        self.s_t = Slider(self.ax_t, "t", 0, max(self.n - 1, 1), valinit=self.t,
                          valstep=1, color=C_WM)
        self.s_ep = Slider(self.ax_ep, "episode", 0, max(len(episodes) - 1, 1),
                           valinit=self.ei, valstep=1, color=MUTED)
        for s in (self.s_t, self.s_ep):
            s.label.set_color(MUTED); s.label.set_fontsize(8.5)
            s.valtext.set_color(INK); s.valtext.set_fontsize(8.5)
        self.s_t.on_changed(self._on_t)
        self.s_ep.on_changed(self._on_ep)

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.timer = self.fig.canvas.new_timer(interval=int(1000 / max(args.fps, 0.5)))
        self.timer.add_callback(self._tick)

        self.draw_traces()
        self.set_frame(self.t)

    # ------------------------------------------------------------- plumbing #
    def _image(self, ax, data):
        im = ax.imshow(data, interpolation="nearest")   # nearest: no pixel invented
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#d5d8dd"); side.set_linewidth(0.6)
        return im

    def load_episode(self, ep: int) -> None:
        """Replay, encode, imagine and decode a whole flight up front."""
        rec = self.by_idx[ep]
        a = self.args
        print(f"episode {ep} ({rec.policy}, seed {rec.seed}) ...", end="", flush=True)
        self.flight = replay(self.env, rec, self.root, self.hw, a.max_frames)
        self.ep, self.n = ep, len(self.flight["frames"])
        u, z = encode_flight(self.enc, self.flight["frames"], self.flight["crops"],
                             self.device, a.batch)
        self.u_true, self.z_true = u, z
        self.rgb_ceil, self.sil_ceil = decode_flight(self.enc, u, z, a.batch)
        self.roll(self.context)
        print(f" {self.n} frames")

    def roll(self, context: int) -> None:
        """Re-imagine the loaded flight from a different number of observed frames."""
        u, z, ctx = imagine(self.wm, self.u_true, self.z_true,
                            self.flight["action"], context or self.context)
        self.context = ctx
        self.rgb_wm, self.sil_wm = decode_flight(self.enc, u, z, self.args.batch)
        self.u_wm = u.cpu().numpy()

        truth = self.flight["masks"]
        self.iou_wm = np.array([iou(self.sil_wm[t], truth[t]) for t in range(self.n)])
        self.iou_ceil = np.array([iou(self.sil_ceil[t], truth[t]) for t in range(self.n)])
        self.pos_err = np.full(self.n, np.nan, np.float32)
        for t in range(self.n):
            c_t, c_p = silhouette_centroid(truth[t]), silhouette_centroid(self.sil_wm[t])
            if c_t is not None and c_p is not None:
                self.pos_err[t] = float(np.linalg.norm(c_p - c_t))

        # a lander off screen or clipped to a sliver has no angle to read: the crop
        # tower sees noise there and the readout is ~85 deg wrong, so those frames
        # are dropped from the traces rather than drawn as a spike
        self.visible = truth.sum((1, 2)) >= MIN_MASK_PX
        theta = self.flight["angle"].astype(np.float64)
        self.ang_true = np.rad2deg(np.unwrap(theta))
        if self.phase is not None:
            # each readout is plotted as truth plus its own signed deviation: the
            # code pins the angle mod 2*pi, so a deviation is the only thing that
            # is defined, and adding it to the truth keeps all three on one axis
            self.ang_wm = self._readout(self.u_wm, theta)
            self.ang_enc = self._readout(self.u_true.cpu().numpy(), theta)
        else:
            self.ang_wm = self.ang_enc = None

    def _readout(self, u: np.ndarray, theta: np.ndarray) -> np.ndarray:
        est = np.array([code_angle(v, self.freqs, self.phase) for v in u], np.float64)
        out = self.ang_true + np.rad2deg(wrap_rad(est - theta))
        out[~self.visible] = np.nan
        return out

    def invisible_spans(self):
        """Contiguous runs of frames with no lander on screen, as (start, end) pairs."""
        spans, run = [], None
        for t, v in enumerate(self.visible):
            if not v and run is None:
                run = t
            elif v and run is not None:
                spans.append((run, t - 1)); run = None
        if run is not None:
            spans.append((run, len(self.visible) - 1))
        return spans

    # --------------------------------------------------------------- traces #
    def draw_traces(self) -> None:
        k = np.arange(self.n)
        for ax in (self.ax_iou, self.ax_ang):
            ax.clear()
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRIDC)
            ax.tick_params(labelsize=7.5, colors=MUTED, length=3)
            ax.grid(True, color=GRIDC, lw=0.6, alpha=0.7)
            ax.axvspan(0, self.context - 1, color=CTX_BAND, zorder=0)
            for lo, hi in self.invisible_spans():
                ax.axvspan(lo - 0.5, hi + 0.5, color=OFF_BAND, zorder=0)

        self.ax_iou.plot(k, self.iou_ceil, color=C_CEIL, lw=1.2, label="recon (ceiling)")
        self.ax_iou.plot(k, self.iou_wm, color=C_WM, lw=1.6, label="imagined")
        self.ax_iou.set_ylim(-0.03, 1.03)
        self.ax_iou.set_ylabel("silhouette IoU vs truth", fontsize=8.5, color=MUTED)
        self.ax_iou.set_xlabel("frame", fontsize=8.5, color=MUTED)
        self.ax_iou.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)

        if self.ang_wm is not None:
            self.ax_ang.plot(k, self.ang_true, color=C_TRUE, lw=1.2, label="truth")
            self.ax_ang.plot(k, self.ang_enc, color=C_CEIL, lw=1.0, ls="--",
                             label="read off the true code")
            self.ax_ang.plot(k, self.ang_wm, color=C_WM, lw=1.6, label="imagined")
            self.ax_ang.set_ylabel("lander angle (deg)", fontsize=8.5, color=MUTED)
            self.ax_ang.legend(fontsize=7.5, frameon=False, loc="best", ncol=1)
            if not self.visible.all():
                self.ax_ang.text(0.5, 1.03, "shaded warm: lander off screen, nothing to read",
                                 transform=self.ax_ang.transAxes, ha="center",
                                 fontsize=7.0, color=MUTED)
        else:
            self.ax_ang.plot(k, self.pos_err, color=C_WM, lw=1.6)
            self.ax_ang.set_ylabel("imagined centroid error (px)", fontsize=8.5, color=MUTED)
            self.ax_ang.text(0.5, 0.92, "no fitted phase — angle readout unavailable",
                             transform=self.ax_ang.transAxes, ha="center", fontsize=7.5,
                             color=MUTED)
        self.ax_ang.set_xlabel("frame", fontsize=8.5, color=MUTED)
        self.cursor = [ax.axvline(self.t if hasattr(self, "t") else 0, color=INK,
                                  lw=0.9, alpha=0.55) for ax in (self.ax_iou, self.ax_ang)]

    # ---------------------------------------------------------------- frame #
    def set_frame(self, t: int):
        t = int(np.clip(t, 0, self.n - 1))
        self.t = t
        f = self.flight
        truth_m, wm_m = f["masks"][t], self.sil_wm[t]
        panels = [f["frames"][t].astype(np.float32) / 255.0, self.rgb_wm[t],
                  self.rgb_ceil[t], overlay(truth_m, wm_m)]
        if self.lag:
            # clamped, not hidden: in the first --lag frames the panel simply
            # shows the furthest back there is, and says how far back that was
            tp = max(t - self.lag, 0)
            panels.insert(0, f["frames"][tp].astype(np.float32) / 255.0)
            back = t - tp
            self.im_full[0].axes.set_title(
                f"truth t−{back}  ·  frame {tp}" if back else "truth  ·  the flight begins",
                fontsize=9, color=INK, pad=6)
        for im, img in zip(self.im_full, panels):
            im.set_data(img)
        if self.im_zoom:
            # the window is a function of where the *true* lander is *now*, and
            # every column gets that same box: an imagined lander drifting out of
            # it is the position error, and the past lander sitting off-centre is
            # how far the flight moved over --lag frames
            box = crop_box(f["centre"][t], self.hw, self.args.crop)
            for im, img in zip(self.im_zoom, panels):
                im.set_data(cut(img, box))
        for c in self.cursor:
            c.set_xdata([t, t])

        act = f["action"][t] if t < len(f["action"]) else -1
        act_s = ACTION_NAMES[act] if act >= 0 else "end of flight"
        k = t - self.context + 1
        phase = f"observing ({t + 1}/{self.context})" if k <= 0 else f"imagined {k} steps ahead"
        err = "" if not np.isfinite(self.pos_err[t]) else \
            f"   ·   centroid off by {self.pos_err[t]:5.1f} px"
        ang = ""
        if self.ang_wm is not None and self.visible[t]:
            ang = (f"   ·   angle {self.ang_wm[t] - self.ang_true[t]:+.1f}° "
                   f"(encoder {self.ang_enc[t] - self.ang_true[t]:+.1f}°)")
        elif self.ang_wm is not None:
            ang = "   ·   lander off screen"
        self.fig.suptitle(
            f"episode {self.ep} ({self.flight['policy']})   ·   frame {t}/{self.n - 1}   ·   "
            f"{phase}   ·   action: {act_s}\n"
            f"IoU {self.iou_wm[t]:.2f} against a ceiling of {self.iou_ceil[t]:.2f}{err}{ang}",
            fontsize=10, color=INK, y=0.985)
        self.fig.canvas.draw_idle()
        return [*self.im_full, *self.im_zoom, *self.cursor]

    # -------------------------------------------------------------- widgets #
    def _on_t(self, v):
        if int(v) != self.t:
            self.set_frame(int(v))

    def _on_ep(self, v):
        if int(v) != self.ei:
            self.ei = int(v)
            self.switch(self.episodes[self.ei])

    def switch(self, ep: int) -> None:
        self.pause()
        self.load_episode(ep)
        self.t = min(self.t, self.n - 1)
        self.s_t.valmax = self.n - 1
        self.ax_t.set_xlim(0, self.n - 1)
        self.s_t.set_val(self.t)
        self.draw_traces()
        self.set_frame(self.t)

    def _tick(self):
        self.s_t.set_val((self.t + 1) % self.n)      # loops; pause with space

    def play(self):
        self.playing = True
        self.timer.start()

    def pause(self):
        self.playing = False
        self.timer.stop()

    def on_key(self, event):
        k = event.key
        if k == " ":
            self.pause() if self.playing else self.play()
        elif k in ("right", "."):
            self.pause(); self.s_t.set_val(min(self.t + 1, self.n - 1))
        elif k in ("left", ","):
            self.pause(); self.s_t.set_val(max(self.t - 1, 0))
        elif k in ("shift+right", ">"):
            self.pause(); self.s_t.set_val(min(self.t + 5, self.n - 1))
        elif k in ("shift+left", "<"):
            self.pause(); self.s_t.set_val(max(self.t - 5, 0))
        elif k in ("0", "home"):
            self.pause(); self.s_t.set_val(0)
        elif k == "n":
            self.s_ep.set_val(min(self.ei + 1, len(self.episodes) - 1))
        elif k == "p":
            self.s_ep.set_val(max(self.ei - 1, 0))
        elif k == "r":
            self.s_ep.set_val(int(self.rng.integers(len(self.episodes))))
        elif k in ("[", "]"):
            self.pause()
            self.roll(max(1, min(self.context + (1 if k == "]" else -1), self.n - 1)))
            print(f"  context = {self.context}")
            self.draw_traces()
            self.set_frame(self.t)


# --------------------------------------------------------------------------- #
def load_wm(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    wm = WorldModel(rot_freqs=tuple(cfg["rot_freqs"]), inv_dim=cfg["inv_dim"],
                    hidden=cfg["hidden"], transition=cfg["transition"], dt=cfg["dt"],
                    predict_done=cfg["predict_done"],
                    predict_reward=cfg["predict_reward"]).to(device).eval()
    wm.load_state_dict(ckpt["model"])
    return wm, ckpt


def run_settings(ckpt: dict, ckpt_path: str) -> dict:
    """What the run was trained with: `args` in the checkpoint, `config.json` beside it.

    The checkpoint's `config` is the *model's* shape and carries neither the
    context length nor which encoder the codes came off; those live in the
    training args and in the run directory's own config, so the defaults here are
    read from the run rather than guessed and silently mismatched.
    """
    import json

    out = dict(ckpt.get("args") or {})
    side = Path(ckpt_path).parent / "config.json"
    if side.exists():
        out = {**json.load(open(side)), **out}
    return out


def main():
    args = parse_args()
    import matplotlib
    if args.save or args.gif:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device(args.device)
    wm, wck = load_wm(args.wm, device)
    run = run_settings(wck, args.wm)
    enc_path = args.enc_ckpt or run.get("encoder_ckpt") or "runs/rotvae_v2/model_best.pt"
    traj_dir = args.traj_dir or run.get("data_dir") or "traj_192x128_v2"
    if not args.context:
        args.context = int(run.get("context", 5))
    print(f"loaded {args.wm} [{wm.transition}] (epoch {wck.get('epoch')}) on {device}, "
          f"observing {args.context} frames")

    # the encoder is frozen and is the *same* one every panel goes through: the
    # imagined and recon panels differ in exactly one thing, whether the code came
    # off the frame in front of it or out of the model's own rollout
    enc, eck = load_model(enc_path, device)
    print(f"loaded {enc_path} (epoch {eck.get('epoch')})")
    freqs = enc.action.freqs
    phase = load_phase(enc_path, len(freqs))
    if phase is None:
        # fitted on *train*, never on the flight being shown -- an offset fitted
        # on these frames would make the angle readout confirm itself
        try:
            from rle.traj import fit_phase, load_traj_cache
            phase = fit_phase(load_traj_cache(traj_dir, "train", max_episodes=2000), freqs)
            print(f"  no eval/report.json beside it — phases fitted on {traj_dir}/train")
        except FileNotFoundError:
            print("  no eval/report.json and no trajectory cache — the angle panel needs "
                  "phases fitted on train, so the position error is drawn instead")

    root = Path(args.traj_root)
    records = read_manifest(root)
    by_idx = {r.idx: r for r in records}
    # the held-out set is recomputed rather than read out of a cache: the same
    # fraction and seed every other stage of this project used
    _, val_records = split_episodes(records, args.val_fraction, args.split_seed)
    val_idx = {r.idx for r in val_records}
    episodes = widest_angle_episodes(records, val_idx, root, args.candidates)
    if args.episode is not None and args.episode not in episodes:
        if args.episode not in val_idx:
            print(f"  warning: episode {args.episode} is not held out — it was trained on")
        episodes.insert(0, args.episode)
    print(f"{len(episodes)} held-out flights on the episode slider, widest angle first")

    env = make_env(args.env_id)
    app = Player(enc, wm, phase, freqs, tuple(enc.in_hw), device, env, by_idx, episodes, args)

    if args.gif:
        from matplotlib.animation import FuncAnimation, PillowWriter
        out = Path(args.gif)
        out.parent.mkdir(parents=True, exist_ok=True)
        anim = FuncAnimation(app.fig, app.set_frame, frames=range(app.n),
                             interval=1000 / max(args.fps, 0.5), blit=False)
        anim.save(out, writer=PillowWriter(fps=args.fps), dpi=90)
        print(f"  {out}")
        return
    if args.save:
        app.fig.savefig(args.save, dpi=140, facecolor="white")
        print(f"  {args.save}")
        return

    print("space play/pause · ←/→ step (shift ×5) · 0 restart · n/p/r episode · "
          "[/] context · q quit")
    plt.show()


if __name__ == "__main__":
    main()
