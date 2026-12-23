#!/usr/bin/env python3
"""Two models, one slider: what the rotation contract actually buys you.

    python demo_compare.py --ckpt-a runs/rotvae/model_best.pt \
                           --ckpt-b runs/ablation_nocontract/model_best.pt

Both models have the *same* two-branch architecture and the same `R(Δ)` action --
`RotAction` has no parameters, so the latent surgery is defined for either.  The
only difference is that one was trained under the rotation contract and the other
under reconstruction alone.  Drag Δ and the difference is the whole demo: the
contract model's decode tracks the simulator around the entire circle, the
ablation's comes apart as soon as you leave the angle it was handed.

Each frame is encoded **once per model** when a scene is selected.  Moving the
slider never touches an encoder or an image -- it applies `R(Δ)` to `z_rot`,
leaves `z_inv` alone, and decodes.  The simulator panel is the control: the cache
holds four angles per scene, so a continuous slider is exactly where a model that
memorised those four comes apart.

The rightmost panel sweeps Δ over the full circle for the current scene and plots
both silhouette IoUs against the simulator, so the live numbers are read against
the whole curve rather than one lucky angle.

`--save PATH` writes the current view and exits, which is also how the layout is
checked without a display.

Controls
--------
    Δ slider        the rotation applied to both codes, -180..180 degrees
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
from rle.demo import (CROP, INK, MUTED, TruthRenderer, as_float, crop_box, cut, decode_at,
                      iou, load_model, show, to_img, to_t)
from rle.utils import get_device

# validated categorical slots 1 and 2 (see plot_ablation.py); the slider stays
# neutral so its fill is not read as a third series
C_A, C_B, NEUTRAL, GRIDC = "#2a78d6", "#eb6834", "#6b7280", "#d7d9dc"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-a", default="runs/rotvae/model_best.pt")
    p.add_argument("--ckpt-b", default="runs/ablation_nocontract/model_best.pt")
    p.add_argument("--label-a", default="with contract")
    p.add_argument("--label-b", default="no contract")
    p.add_argument("--data-dir", default="pairs_192x128_v4")
    p.add_argument("--split", default="val", choices=("val", "train"))
    p.add_argument("--traj-root", default="lunar_discrete/train")
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--device", default="auto")
    p.add_argument("--crop", type=int, default=CROP, help="zoom window, pixels")
    p.add_argument("--sweep-steps", type=int, default=73,
                   help="Δ samples in the IoU curve; ~0.9 s per scene at the default")
    p.add_argument("--fps", type=float, default=20.0, help="playback rate")
    p.add_argument("--delta", type=float, default=0.0, help="Δ to open on, degrees")
    p.add_argument("--scene", type=int, default=0, help="index into the on-screen scenes")
    p.add_argument("--save", default=None, help="write a PNG of the current view and exit")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class CompareSlider:
    """One Δ, two decoders, and the simulator both are judged against.

    State per scene: one code per model, the crop window (a function of position,
    which rotation does not change), the simulator parked at the replayed
    timestep, and the precomputed IoU sweep.  Everything on screen is recomputed
    from the slider, so no stale panel can survive a scene change.
    """

    def __init__(self, models, labels, cache, device, truth, args):
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from matplotlib.lines import Line2D
        from matplotlib.widgets import Button, Slider

        self.models, self.labels = models, labels
        self.cache, self.device, self.truth, self.args = cache, device, truth, args
        self.hw = cache["image_hw"]
        self.scenes = visible_scenes(cache)
        if not len(self.scenes):
            raise SystemExit("no scene in this cache has an unclipped lander")
        self.rng = np.random.default_rng(args.seed)
        self.playing = False
        self.use_blit = args.save is None
        self._bg, self._full = None, True
        self.sweep_deg = np.linspace(-180.0, 180.0, args.sweep_steps)

        fig = plt.figure(figsize=(16.2, 5.4), facecolor="white")
        fig.canvas.manager.set_window_title("what the rotation contract buys")
        self.fig = fig
        gs = GridSpec(1, 5, figure=fig, width_ratios=[1.5, 1, 1, 1, 1.5], wspace=0.16,
                      left=0.022, right=0.988, top=0.90, bottom=0.40)
        self.ax_full = fig.add_subplot(gs[0, 0])
        self.ax_a = fig.add_subplot(gs[0, 1])
        self.ax_b = fig.add_subplot(gs[0, 2])
        self.ax_sim = fig.add_subplot(gs[0, 3])
        self.ax_curve = fig.add_subplot(gs[0, 4])

        blank_f = np.zeros((*self.hw, 3), np.float32)
        blank_c = np.zeros((args.crop, args.crop, 3), np.float32)
        show(self.ax_full, blank_f)
        self.im_full = self.ax_full.images[0]
        self.ax_full.set_title("the frame, encoded once", fontsize=9.5, color=MUTED)
        self.ims = []
        for ax, lab, col in ((self.ax_a, labels[0], C_A), (self.ax_b, labels[1], C_B)):
            show(ax, blank_c, zoom=True)
            self.ims.append(ax.images[0])
            for side in ax.spines.values():
                side.set_color(col); side.set_linewidth(1.8)
            ax.set_title(f"{lab}\ndecode  R(Δ)·z", fontsize=9.5, color=INK, linespacing=1.4)
        show(self.ax_sim, blank_c)
        self.im_sim = self.ax_sim.images[0]
        self.ax_sim.set_title("simulator\nat the same Δ", fontsize=9.5, color=MUTED,
                              linespacing=1.4)
        self.box_patch = None

        # -- the sweep panel ------------------------------------------------ #
        ax = self.ax_curve
        ax.set_facecolor("white")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRIDC)
        ax.grid(True, color=GRIDC, lw=0.6, alpha=0.7); ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.5, colors=MUTED, length=3)
        self.ln_a, = ax.plot([], [], color=C_A, lw=2.0, solid_capstyle="round", zorder=3)
        self.ln_b, = ax.plot([], [], color=C_B, lw=2.0, solid_capstyle="round", zorder=3)
        self.vline = ax.axvline(0.0, color=NEUTRAL, lw=1.2, ls=(0, (3, 3)), zorder=4)
        self.pt_a, = ax.plot([], [], "o", ms=8, color=C_A, mec="white", mew=1.5, zorder=5)
        self.pt_b, = ax.plot([], [], "o", ms=8, color=C_B, mec="white", mew=1.5, zorder=5)
        ax.set_xlim(-180, 180); ax.set_ylim(0, 1)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xlabel("Δ  (degrees)", fontsize=8.5, color=INK)
        ax.set_ylabel("IoU vs simulator", fontsize=8.5, color=INK, labelpad=2)
        ax.set_title("the whole circle, this scene", fontsize=9.5, color=MUTED)
        ax.legend(handles=[Line2D([], [], color=C_A, lw=2.4, label=labels[0]),
                           Line2D([], [], color=C_B, lw=2.4, label=labels[1])],
                  fontsize=7.8, frameon=False, labelcolor=INK, loc="lower center",
                  ncol=1, handlelength=1.4, borderpad=0.2)

        # -- controls ------------------------------------------------------- #
        ax_d = fig.add_axes([0.095, 0.238, 0.40, 0.038])
        ax_s = fig.add_axes([0.095, 0.158, 0.40, 0.038])
        self.sl_delta = Slider(ax_d, "Δ  (deg)", -180.0, 180.0, valstep=0.5,
                               valinit=float(np.clip(args.delta, -180, 180)),
                               valfmt="%+.1f°", color=NEUTRAL, initcolor="none")
        self.sl_scene = Slider(ax_s, "scene", 0, len(self.scenes) - 1, valstep=1,
                               valinit=int(np.clip(args.scene, 0, len(self.scenes) - 1)),
                               valfmt="%d", color="#b9bdc4", initcolor="none")
        self.sl_delta.on_changed(lambda _: self._on_delta())
        self.sl_scene.on_changed(lambda _: self._on_scene())

        self._buttons = []              # Buttons die silently if not referenced

        def button(x, w, label, cb):
            b = Button(fig.add_axes([x, 0.045, w, 0.060]), label, color="#f1f3f5",
                       hovercolor="#e3e7ea")
            b.label.set_fontsize(9)
            b.on_clicked(lambda _: cb())
            self._buttons.append(b)
            return b

        button(0.095, 0.042, "◀ prev", lambda: self._step_scene(-1))
        button(0.142, 0.042, "next ▶", lambda: self._step_scene(+1))
        button(0.189, 0.064, "random", self._random_scene)
        self.btn_play = button(0.258, 0.064, "▶ play", self._toggle_play)
        button(0.327, 0.055, "Δ = 0", lambda: self.sl_delta.set_val(0.0))

        self.readout = fig.text(0.028, 0.375, "", fontsize=10.5, color=INK,
                                family="monospace", va="top", linespacing=1.5)
        fig.text(0.56, 0.235,
                 "Both models share the architecture and the action: R(Δ) has no\n"
                 "parameters, so the same latent surgery is defined for either one.\n"
                 "Only the training objective differs.\n\n"
                 "Δ = 0 is ordinary reconstruction and both do it well — the gap is\n"
                 "everything you see once the slider leaves zero.",
                 fontsize=8.5, color=MUTED, va="center", linespacing=1.45)
        fig.text(0.56, 0.055,
                 "←  → nudge Δ (shift = 15°)      space  play\n"
                 "n / p  scene      r  random      0  reset Δ",
                 fontsize=8.5, color=MUTED, va="center", family="monospace")

        self._art = [*self.ims, self.im_sim, self.vline, self.pt_a, self.pt_b, self.readout]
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
        if not self.use_blit or self._full:
            self._full = False
            self.fig.canvas.draw_idle()     # draw_event re-caches, then re-blits
        else:
            self._blit()

    # -- state -------------------------------------------------------------- #
    def _on_scene(self):
        i = int(self.scenes[int(self.sl_scene.val)])
        self.scene = i
        x = to_t(self.cache["images"][i, 0], self.device)
        with torch.no_grad():
            self.z = [m.mean_code(m.encode(x)) for m in self.models]
        self.box = crop_box(self.cache["centre"][i, 0], self.hw, self.args.crop)
        self.theta0 = float(self.cache["angles"][i, 0])
        self.truth.load(self.cache, i)

        self.im_full.set_data(to_img(x))
        if self.box_patch is not None:
            self.box_patch.remove()
        import matplotlib.patches as mp
        x0, y0, s = self.box
        self.box_patch = self.ax_full.add_patch(
            mp.Rectangle((x0 - 0.5, y0 - 0.5), s, s, fill=False, ec="#ffd166", lw=1.2))

        self._sweep()
        self._full = True
        self._on_delta()

    def _sweep(self):
        """IoU against the simulator across the whole circle, both models.

        The live numbers mean little on their own -- any single Δ can be lucky --
        so the curve is what the readout is quoted against.
        """
        curves = [[], []]
        for deg in self.sweep_deg:
            d = float(np.radians(deg))
            _, mask = self.truth.at(d)
            for k, m in enumerate(self.models):
                sil = decode_at(m, self.z[k], d)["sil"]
                curves[k].append(iou(sil[0], mask) if (sil is not None and mask is not None)
                                 else np.nan)
        self.curves = [np.asarray(c) for c in curves]
        self.ln_a.set_data(self.sweep_deg, self.curves[0])
        self.ln_b.set_data(self.sweep_deg, self.curves[1])

    def _on_delta(self):
        deg = float(self.sl_delta.val)
        d = float(np.radians(deg))
        frame, mask = self.truth.at(d)
        self.im_sim.set_data(cut(as_float(frame), self.box))

        ious = []
        for k, m in enumerate(self.models):
            out = decode_at(m, self.z[k], d)
            self.ims[k].set_data(cut(out["rgb"][0], self.box))
            ious.append(iou(out["sil"][0], mask)
                        if (out["sil"] is not None and mask is not None) else float("nan"))

        self._fill_from_zero(deg)
        self.vline.set_xdata([deg, deg])
        self.pt_a.set_data([deg], [ious[0]])
        self.pt_b.set_data([deg], [ious[1]])

        w = max(len(self.labels[0]), len(self.labels[1]))
        self.readout.set_text(
            f"scene {self.scene}   ·   true angle {np.degrees(self.theta0):+.1f}°"
            f"   ·   Δ {deg:+7.1f}°\n"
            f"IoU vs simulator    {self.labels[0]:<{w}} {ious[0]:5.3f}"
            f"    {self.labels[1]:<{w}} {ious[1]:5.3f}"
            f"    gap {ious[0] - ious[1]:+5.3f}")
        self._refresh()

    def _fill_from_zero(self, deg: float):
        """Fill the Δ track outward from the centre, not up from the minimum."""
        try:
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
        # the slider is a bounded axis but the group is a circle, so wrap
        self.sl_delta.set_val(((self.sl_delta.val + deg + 180.0) % 360.0) - 180.0)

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
    models = []
    for tag, path in (("a", args.ckpt_a), ("b", args.ckpt_b)):
        model, ckpt = load_model(path, device)
        print(f"loaded {path} (epoch {ckpt.get('epoch')}) on {device}")
        models.append(model)
    if models[0].action.freqs != models[1].action.freqs:
        raise SystemExit(f"the two checkpoints disagree on rot_freqs "
                         f"({models[0].action.freqs} vs {models[1].action.freqs}); "
                         f"one Δ slider cannot drive both")

    cache = load_cache(Path(args.data_dir) / f"pairs_{args.split}.npz")
    truth = TruthRenderer(args.traj_root, args.env_id)

    app = CompareSlider(models, (args.label_a, args.label_b), cache, device, truth, args)
    if args.save:
        app.fig.savefig(args.save, dpi=140, facecolor="white")
        print(f"  {args.save}")
        return
    plt.show()


if __name__ == "__main__":
    main()
