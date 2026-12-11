#!/usr/bin/env python3
"""Interactive demo: drag a slider, watch the decoder paint a turned lander.

    python demo_slider.py --ckpt runs/rotvae/model_best.pt

The frame is encoded **once** when a scene is selected.  Moving the slider never
touches the encoder or the image -- it applies `R(Δ)` to `z_rot`, leaves `z_inv`
alone, and decodes.  So everything that moves on screen came out of latent
surgery, and everything that stays put -- position, terrain, flags -- stayed put
because `z_inv` was untouched, not because anything asked it to.

Next to it, the simulator is re-rendered at the same angle.  That panel is the
control on the whole exercise: the decode can only be judged against a frame the
renderer actually produced, and the cache holds four angles per scene, so a
continuous slider is exactly where a model that memorised those four would come
apart.  `--no-truth` drops the panel and the gymnasium dependency with it.

Four panels: the frame as encoded, the decode of `R(Δ)·z`, the simulator at the
same angle, and `z_rot`'s first block with the current code riding it.  Two live
numbers, and only one of them is a function of Δ -- `R(Δ)` is exact on the
circle, so the angle-readout error is the encoder's on the input frame and is
carried along unchanged; the silhouette IoU against the simulator is the number
that actually varies with the angle.

`--save PATH` writes the current view and exits, which is also how the layout is
checked without a display.

Controls
--------
    Δ slider        the rotation applied to the code, -180..180 degrees
    scene slider    which held-out scene to encode
    ← / →           nudge Δ by 2 degrees, shift for 15
    space           run the sweep continuously
    n / p / r       next / previous / random scene
    0               back to Δ = 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rle.data import load_cache, visible_scenes
from rle.demo import (ACCENT, CROP, INK, MUTED, TruthRenderer, as_float, code_angle,
                      crop_box, cut, decode_at, iou, load_model, load_phase, show, to_img,
                      to_t, wrap_rad)
from rle.utils import get_device


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/rotvae/model_best.pt")
    p.add_argument("--data-dir", default="pairs_192x128_v4")
    p.add_argument("--split", default="val", choices=("val", "train"))
    p.add_argument("--traj-root", default="lunar_discrete/train")
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-truth", action="store_true",
                   help="drop the simulator panel; no gymnasium replay")
    p.add_argument("--crop", type=int, default=CROP, help="zoom window, pixels")
    p.add_argument("--scatter-scenes", type=int, default=150,
                   help="scenes encoded for the latent-circle backdrop")
    p.add_argument("--fps", type=float, default=20.0, help="playback rate")
    p.add_argument("--delta", type=float, default=0.0, help="Δ to open on, degrees")
    p.add_argument("--scene", type=int, default=0, help="index into the on-screen scenes")
    p.add_argument("--save", default=None, help="write a PNG of the current view and exit")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class RotationSlider:
    """The app.  One encode per scene; the slider only ever moves the code.

    Held state is deliberately small: the code `z` for the current scene, the
    crop window (a function of position, which the rotation does not change),
    and the simulator parked at that scene's replayed timestep.  Everything on
    screen is recomputed from the slider value, so there is no path by which a
    stale panel can survive a scene change.
    """

    def __init__(self, model, cache, device, truth, args, phase):
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from matplotlib.widgets import Button, Slider

        self.model, self.cache, self.device, self.truth = model, cache, device, truth
        self.args, self.phase = args, phase
        self.freqs = model.action.freqs
        self.hw = cache["image_hw"]
        self.scenes = visible_scenes(cache)
        if not len(self.scenes):
            raise SystemExit("no scene in this cache has an unclipped lander")
        self.rng = np.random.default_rng(args.seed)
        self.playing = False
        # a full redraw of this figure costs ~50 ms, which is most of a slider
        # step; only the panels and the two sliders actually change, so they are
        # blitted over a cached background.  `--save` renders through savefig,
        # which skips animated artists, so that path keeps ordinary drawing.
        self.use_blit = args.save is None
        self._bg = None
        self._full = True

        fig = plt.figure(figsize=(14.0, 5.2), facecolor="white")
        fig.canvas.manager.set_window_title("rotation-equivariant latent — decode R(Δ)·z")
        self.fig = fig
        ncol = 4 if truth is not None else 3
        ratios = [1.5, 1, 1, 1] if truth is not None else [1.5, 1, 1]
        # the panel row is sized so the 192x128 frame fills its cell exactly:
        # square crops of height H need a 1.5H cell beside them
        gs = GridSpec(1, ncol, figure=fig, width_ratios=ratios, wspace=0.07,
                      left=0.03, right=0.985, top=0.94, bottom=0.394)
        self.ax_full = fig.add_subplot(gs[0, 0])
        self.ax_dec = fig.add_subplot(gs[0, 1])
        self.ax_sim = fig.add_subplot(gs[0, 2]) if truth is not None else None
        self.ax_circle = fig.add_subplot(gs[0, ncol - 1])

        blank_f = np.zeros((*self.hw, 3), np.float32)
        blank_c = np.zeros((args.crop, args.crop, 3), np.float32)
        show(self.ax_full, blank_f)
        show(self.ax_dec, blank_c, zoom=True)
        self.im_full = self.ax_full.images[0]
        self.im_dec = self.ax_dec.images[0]
        self.ax_full.set_title("the frame, encoded once", fontsize=9.5, color=MUTED)
        self.ax_dec.set_title("decode  R(Δ)·z", fontsize=10, color=INK)
        if self.ax_sim is not None:
            show(self.ax_sim, blank_c, zoom=True)
            self.im_sim = self.ax_sim.images[0]
            self.ax_sim.set_title("simulator at the same Δ", fontsize=9.5, color=MUTED)
        self.box_patch = None

        self._setup_circle(args.scatter_scenes)

        ax_d = fig.add_axes([0.105, 0.232, 0.46, 0.038])
        ax_s = fig.add_axes([0.105, 0.152, 0.46, 0.038])
        self.sl_delta = Slider(ax_d, "Δ  (deg)", -180.0, 180.0, valstep=0.5,
                               valinit=float(np.clip(args.delta, -180, 180)),
                               valfmt="%+.1f°", color=ACCENT, initcolor="none")
        self.sl_scene = Slider(ax_s, "scene", 0, len(self.scenes) - 1, valstep=1,
                               valinit=int(np.clip(args.scene, 0, len(self.scenes) - 1)),
                               valfmt="%d", color="#4C78A8", initcolor="none")
        self.sl_delta.on_changed(lambda _: self._on_delta())
        self.sl_scene.on_changed(lambda _: self._on_scene())

        self._buttons = []              # Buttons die silently if not referenced

        def button(x, w, label, cb):
            b = Button(fig.add_axes([x, 0.042, w, 0.060]), label, color="#f1f3f5",
                       hovercolor="#e3e7ea")
            b.label.set_fontsize(9)
            b.on_clicked(lambda _: cb())
            self._buttons.append(b)
            return b

        button(0.105, 0.045, "◀ prev", lambda: self._step_scene(-1))
        button(0.155, 0.045, "next ▶", lambda: self._step_scene(+1))
        button(0.205, 0.070, "random", self._random_scene)
        self.btn_play = button(0.280, 0.070, "▶ play", self._toggle_play)
        button(0.355, 0.060, "Δ = 0", lambda: self.sl_delta.set_val(0.0))

        self.readout = fig.text(0.032, 0.378, "", fontsize=10.5, color=INK,
                                family="monospace", va="top", linespacing=1.5)
        # the honest reading of the numbers below: the action is exact, so the
        # angle error is not a function of Δ and should not be read as one
        note = ("the slider moves the code, never the image:\n"
                "R(Δ) turns z_rot and leaves z_inv alone.\n\n"
                "R(Δ) is exact on the circle, so the angle error is the\n"
                "encoder's on this one frame and does not move with Δ.\n"
                + ("The IoU is the number that varies with the angle."
                   if truth is not None else
                   "Drop --no-truth to check each angle against the simulator."))
        fig.text(0.655, 0.228, note, fontsize=8.5, color=MUTED, va="center",
                 linespacing=1.45)
        fig.text(0.655, 0.048,
                 "←  → nudge Δ (shift = 15°)      space  play\n"
                 "n / p  scene      r  random      0  reset Δ",
                 fontsize=8.5, color=MUTED, va="center", family="monospace")

        self._art = [a for a in (self.im_dec, getattr(self, "im_sim", None), self.dot,
                                 self.spoke, self.readout) if a is not None]
        for sl in (self.sl_delta, self.sl_scene):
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

        fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.timer = fig.canvas.new_timer(interval=int(1000 / max(args.fps, 1)))
        self.timer.add_callback(self._tick)

        self._on_scene()

    # -- the latent circle -------------------------------------------------- #
    def _setup_circle(self, n_scenes: int):
        """Backdrop: block 0 of `z_rot` for a sample of frames, coloured by truth.

        The radius is not evidence -- the block is normalised, so every code is
        on the circle by construction.  The phase is the claim, and the marker
        that rides it is the current code.
        """
        import matplotlib.pyplot as plt

        idx = self.rng.choice(self.scenes, size=min(n_scenes, len(self.scenes)),
                              replace=False)
        u, th = [], []
        with torch.no_grad():
            for lo in range(0, len(idx), 64):
                sl = idx[lo:lo + 64]
                x = to_t(self.cache["images"][sl].reshape(-1, *self.hw, 3), self.device)
                u.append(self.model.encode(x)["u_rot"][:, :2].cpu().numpy())
                th.append(self.cache["angles"][sl].reshape(-1))
        u, th = np.concatenate(u), wrap_rad(np.concatenate(th))

        ax = self.ax_circle
        ax.clear()
        ax.scatter(u[:, 0], u[:, 1], c=th, cmap="twilight", s=7, alpha=0.55, linewidths=0,
                   vmin=-np.pi, vmax=np.pi)
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, ec="#c9ccd1", lw=1.0, ls="--"))
        self.dot, = ax.plot([], [], "o", ms=11, mfc="none", mec=ACCENT, mew=2.2, zorder=4)
        self.spoke, = ax.plot([], [], "-", lw=1.4, color=ACCENT, alpha=0.75, zorder=3)
        ax.set_aspect("equal"); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#d5d8dd")
        ax.set_title("z_rot block 0  (colour = true angle)", fontsize=9.5, color=MUTED)

    # -- drawing ------------------------------------------------------------ #
    def _blit_bbox(self):
        """Everything above the button row: the panels, the readout, the sliders."""
        from matplotlib.transforms import Bbox

        b = self.fig.bbox
        return Bbox.from_bounds(0, 0.125 * b.height, b.width, 0.875 * b.height)

    def _on_draw(self, _event=None):
        """Re-cache the background after any full draw, then put the panels back.

        Anything can force a full redraw -- a button hover, a window expose --
        and the cached background would be stale afterwards, so it is captured
        here rather than once at startup.  Animated artists are skipped by the
        draw that just finished, so what is captured is clean.
        """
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
        """A scene change moves artists outside the blit set, so it draws in full."""
        if not self.use_blit or self._full:
            self._full = False
            self.fig.canvas.draw_idle()     # draw_event re-caches, then re-blits
        else:
            self._blit()

    # -- state -------------------------------------------------------------- #
    def _on_scene(self):
        i = int(self.scenes[int(self.sl_scene.val)])
        self.scene = i
        frame = self.cache["images"][i, 0]
        x = to_t(frame, self.device)
        with torch.no_grad():
            self.z = self.model.mean_code(self.model.encode(x))
        self.box = crop_box(self.cache["centre"][i, 0], self.hw, self.args.crop)
        self.theta0 = float(self.cache["angles"][i, 0])

        self.im_full.set_data(to_img(x))
        if self.box_patch is not None:
            self.box_patch.remove()
        import matplotlib.patches as mp
        x0, y0, s = self.box
        self.box_patch = self.ax_full.add_patch(
            mp.Rectangle((x0 - 0.5, y0 - 0.5), s, s, fill=False, ec="#ffd166", lw=1.2))
        if self.truth is not None:
            self.truth.load(self.cache, i)
        self._full = True
        self._on_delta()

    def _on_delta(self):
        d = float(np.radians(self.sl_delta.val))
        out = decode_at(self.model, self.z, d)
        self.im_dec.set_data(cut(out["rgb"][0], self.box))

        line = (f"scene {self.scene}   ·   true angle {np.degrees(self.theta0):+.1f}°"
                f"   ·   Δ {np.degrees(d):+7.1f}°")
        if self.truth is not None:
            frame, mask = self.truth.at(d)
            self.im_sim.set_data(cut(as_float(frame), self.box))
            if out["sil"] is not None and mask is not None:
                line += f"   ·   silhouette IoU vs sim {iou(out['sil'][0], mask):5.3f}"

        self._fill_from_zero(d)
        u = out["u_rot"][0]
        self.dot.set_data([u[0]], [u[1]])
        self.spoke.set_data([0, u[0]], [0, u[1]])
        if self.phase is not None:
            est = code_angle(u, self.freqs, self.phase)
            err = float(wrap_rad(self.theta0 + d - est))
            line += (f"\nangle read off z_rot {np.degrees(est):+7.1f}°"
                     f"   vs true {np.degrees(wrap_rad(self.theta0 + d)):+7.1f}°"
                     f"   ·   readout error {np.degrees(abs(err)):4.1f}°")
        else:
            line += "\n(no eval report next to the checkpoint — angle readout unavailable)"
        self.readout.set_text(line)
        self._refresh()

    def _fill_from_zero(self, d: float):
        """Fill the Δ track outward from the centre, not up from the minimum.

        A slider fills from `valmin` by default, which draws a signed rotation as
        if it were a level and makes Δ = 0 look like it is already half applied.
        """
        try:
            deg = np.degrees(d)
            self.sl_delta.poly.set_x(min(0.0, deg))
            self.sl_delta.poly.set_width(abs(deg))
        except AttributeError:      # older matplotlib draws the track as a Polygon
            pass

    # -- controls ----------------------------------------------------------- #
    def _step_scene(self, k: int):
        self.sl_scene.set_val((int(self.sl_scene.val) + k) % len(self.scenes))

    def _random_scene(self):
        self.sl_scene.set_val(int(self.rng.integers(len(self.scenes))))

    def _nudge(self, deg: float):
        # the slider is a bounded axis but the group is a circle, so wrap rather
        # than clamp: sitting stuck at 180 would misrepresent what the code does
        v = ((self.sl_delta.val + deg + 180.0) % 360.0) - 180.0
        self.sl_delta.set_val(v)

    def _toggle_play(self):
        self.playing = not self.playing
        self.btn_play.label.set_text("❚❚ pause" if self.playing else "▶ play")
        (self.timer.start if self.playing else self.timer.stop)()
        self.fig.canvas.draw_idle()      # the button label is outside the blit region

    def _tick(self):
        if self.playing:
            self._nudge(360.0 / max(self.args.fps, 1) / 3.0)   # one turn every ~3 s

    def _on_key(self, event):
        keys = {"right": 2.0, "left": -2.0, "shift+right": 15.0, "shift+left": -15.0}
        if event.key in keys:
            self._nudge(keys[event.key])
        elif event.key == " ":
            self._toggle_play()
        elif event.key == "n":
            self._step_scene(+1)
        elif event.key == "p":
            self._step_scene(-1)
        elif event.key == "r":
            self._random_scene()
        elif event.key == "0":
            self.sl_delta.set_val(0.0)


def main():
    args = parse_args()
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device(args.device)
    model, ckpt = load_model(args.ckpt, device)
    phase = load_phase(args.ckpt, len(model.action.freqs))
    print(f"loaded {args.ckpt} (epoch {ckpt.get('epoch')}) on {device}")
    if phase is None:
        print("  no eval/report.json beside the checkpoint: the absolute-angle readout "
              "needs the phase offsets fitted on train, so it is left off")

    cache = load_cache(Path(args.data_dir) / f"pairs_{args.split}.npz")
    truth = None if args.no_truth else TruthRenderer(args.traj_root, args.env_id)
    app = RotationSlider(model, cache, device, truth, args, phase)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        app.fig.savefig(args.save, dpi=140, facecolor="white")
        print(f"  {args.save}")
    else:
        plt.show()
    if truth is not None:
        truth.close()


if __name__ == "__main__":
    main()
