#!/usr/bin/env python3
"""Contract vs no-contract: what the rotation contract actually buys.

    python plot_ablation.py --sweep runs/probe_sweep.npz --out figures/

Two figures, from `probe_sweep.py`'s dump:

  ablation_performance.png  how well the angle can be read out of each half of
                            each model's latent, as a whole distribution rather
                            than a single mean, plus the reconstruction numbers
                            that show the contract is not bought with image
                            quality
  ablation_structure.png    *why* the two readouts differ: the contract puts the
                            angle on the circle in order, the ablation folds it,
                            which is what makes the built-in circular readout
                            report chance while a learned probe does not

The readout is the learned probe, not `rle.eval.angle_readout` -- the circular
readout scores the hypothesis `block g sits at f_g*theta + phi_g`, which the
ablation has no reason to satisfy and which would score it at chance for the
wrong reason.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK, MUTED, GRIDC = "#22262b", "#6b7280", "#d7d9dc"
SURFACE = "white"
# validated all-pairs (blue / orange / aqua): worst CVD dE 9.2, normal dE 24.0
C_BASE, C_ABL, C_BOTH, C_CHANCE = "#2a78d6", "#eb6834", "#1baf7a", "#9aa0a6"

RUNS = {"rotvae": "with contract", "ablation_nocontract": "no contract"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRIDC)
    ax.tick_params(labelsize=8, colors=MUTED, length=3)
    ax.grid(True, color=GRIDC, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def cumulative(err_deg: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return (np.abs(err_deg)[None, :] <= grid[:, None]).mean(1) * 100.0


# --------------------------------------------------------------------------- #
def performance_figure(d, summ, metrics, path: Path):
    fig = plt.figure(figsize=(12.6, 4.5), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.72], wspace=0.34,
                          left=0.055, right=0.985, top=0.80, bottom=0.14)

    # -- (a) the whole error distribution, not one mean --------------------- #
    ax = fig.add_subplot(gs[0]); style(ax)
    grid = np.linspace(0, 90, 361)
    # all three read at the same 5 deg slice, which is exactly the "within 5" statistic
    series = [("rotvae", "rot", C_BASE, "with contract  ·  z_rot"),
              ("ablation_nocontract", "both", C_BOTH, "no contract  ·  whole latent"),
              ("ablation_nocontract", "rot", C_ABL, "no contract  ·  z_rot")]
    ax.axvline(5, color=GRIDC, lw=1.2, zorder=1)
    for tag, src, col, label in series:
        y = cumulative(np.degrees(d[f"{tag}/{src}/err"]), grid)
        ax.plot(grid, y, color=col, lw=2.0, solid_capstyle="round", zorder=3)
        ya = float(np.interp(5.0, grid, y))
        ax.plot([5.0], [ya], marker="o", ms=6, color=col, zorder=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5)   # 2px surface ring
        ax.annotate(f"{label}   {ya:.0f}%", xy=(5.0, ya), xytext=(10, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=8.2, color=INK, zorder=5)
    # chance: a uniform angle guess, the curve a model with no angle at all draws
    ax.plot(grid, grid / 180.0 * 100.0, color=C_CHANCE, lw=1.6, ls=(0, (4, 3)), zorder=2)
    ax.annotate("chance", xy=(78, 78 / 180 * 100), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=8, color=MUTED)
    ax.annotate("read at 5° tolerance", xy=(5, 4), xytext=(8, 0), textcoords="offset points",
                fontsize=7.5, color=MUTED, ha="left")
    ax.set_xlim(0, 90); ax.set_ylim(0, 100)
    ax.set_xlabel("angle error tolerance  (degrees)", fontsize=9, color=INK)
    ax.set_ylabel("held-out frames within tolerance  (%)", fontsize=9, color=INK)
    ax.set_title("a.  the angle is readable without the contract — just less so",
                 fontsize=9.5, color=INK, loc="left", pad=8)

    # -- (b) mean error, by which half of the latent you read ---------------- #
    ax = fig.add_subplot(gs[1]); style(ax)
    srcs = ["rot", "inv", "both"]
    names = ["z_rot\n(crop branch)", "z_inv\n(full-frame branch)", "whole latent"]
    y = np.arange(len(srcs)); h = 0.36
    for k, (tag, col) in enumerate((("rotvae", C_BASE), ("ablation_nocontract", C_ABL))):
        vals = [summ[tag][s]["mae_deg"] for s in srcs]
        off = (0.5 - k) * (h + 0.03)
        ax.barh(y + off, vals, height=h, color=col, zorder=3,
                edgecolor=SURFACE, linewidth=1.2)   # 2px surface gap between bars
        for yi, v in zip(y + off, vals):
            ax.annotate(f"{v:.1f}°", xy=(v, yi), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
    ax.axvline(summ["rotvae"]["chance_deg"], color=C_CHANCE, lw=1.6, ls=(0, (4, 3)), zorder=2)
    ax.text(summ["rotvae"]["chance_deg"] - 1.5, 0.985, "chance", ha="right", va="top",
            fontsize=7.5, color=MUTED,
            transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes))
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 88)
    ax.set_xlabel("mean angle error  (degrees, lower is better)", fontsize=9, color=INK)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], color=C_BASE, lw=6, label="with contract"),
                       Line2D([], [], color=C_ABL, lw=6, label="no contract")],
              fontsize=8, frameon=False, labelcolor=INK, loc="lower right",
              handlelength=1.1, borderpad=0.2)
    ax.set_title("b.  and without it, the angle leaks into z_inv",
                 fontsize=9.5, color=INK, loc="left", pad=8)

    # -- (c) the control: none of this was paid for in image quality --------- #
    ax = fig.add_subplot(gs[2]); ax.set_facecolor(SURFACE); ax.axis("off")
    ax.set_title("c.  bought at no cost to the image", fontsize=9.5, color=INK,
                 loc="left", pad=8)
    rows = [("lander MSE", "lander_mse", "{:.4f}"),
            ("crop centre error", "centre_px", "{:.3f} px"),
            ("reconstruction", "recon", "{:.1f}")]
    for x, name, col in ((0.40, "contract", C_BASE), (0.80, "ablation", C_ABL)):
        ax.plot([x - 0.155], [0.972], marker="s", ms=6, color=col, clip_on=False,
                transform=ax.transAxes)
        ax.text(x, 0.96, name, fontsize=8, color=MUTED, ha="center", transform=ax.transAxes)
    for i, (label, key, fmt) in enumerate(rows):
        yy = 0.84 - i * 0.175
        ax.text(0.0, yy, label, fontsize=8.5, color=INK, transform=ax.transAxes)
        for x, tag in ((0.40, "rotvae"), (0.80, "ablation_nocontract")):
            ax.text(x, yy - 0.075, fmt.format(metrics[tag][key]), fontsize=12.5,
                    color=INK, ha="center", transform=ax.transAxes)
    ax.text(0.0, 0.02,
            "Identical lander error and crop\n"
            "accuracy: the ablation is converged,\n"
            "not undertrained. Reconstruction is\n"
            "not matched — the contract run warm-\n"
            "started from stage1 (~100 ep vs 60).",
            fontsize=7.5, color=MUTED, transform=ax.transAxes, linespacing=1.6,
            va="bottom")

    fig.suptitle("Reading the lander's angle out of the latent, on held-out episodes",
                 fontsize=12.5, color=INK, x=0.055, ha="left", y=0.955)
    fig.text(0.055, 0.895,
             "A learned probe (MLP → cos θ, sin θ) fit on train, scored on val — it reads a warped code as "
             "well as a clean one, so a poor score means the angle is absent, not merely scrambled.",
             fontsize=8.2, color=MUTED, ha="left")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def structure_figure(d, summ, path: Path):
    fig = plt.figure(figsize=(10.2, 6.5), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.24,
                          left=0.075, right=0.90, top=0.775, bottom=0.085)

    for j, (tag, title) in enumerate(RUNS.items()):
        col = C_BASE if tag == "rotvae" else C_ABL
        th = d[f"{tag}/theta"]
        u = d[f"{tag}/u_rot"].reshape(len(th), -1, 2)

        # top: the code itself -- block 0 on the plane, coloured by the true angle
        ax = fig.add_subplot(gs[0, j]); style(ax)
        sc = ax.scatter(u[:, 0, 0], u[:, 0, 1], c=th, cmap="twilight", s=7,
                        alpha=0.6, linewidths=0, vmin=-np.pi, vmax=np.pi, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35)
        ax.set_xlabel("z_rot[0]", fontsize=8.5, color=INK)
        ax.set_ylabel("z_rot[1]", fontsize=8.5, color=INK)
        ax.plot([0.012], [1.075], marker="s", ms=7, color=col, clip_on=False,
                transform=ax.transAxes, zorder=6)
        ax.set_title(f"     {title} — z_rot block 0",
                     fontsize=9.5, color=INK, loc="left", pad=8)
        if j == 1:
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.06,
                              ticks=[-np.pi, 0, np.pi])
            cb.ax.set_yticklabels(["−180°", "0°", "+180°"], fontsize=7.5, color=MUTED)
            cb.outline.set_visible(False)

        # bottom: what a probe can get back out of it
        ax = fig.add_subplot(gs[1, j]); style(ax)
        est = np.degrees(d[f"{tag}/rot/est"]); true = np.degrees(th)
        ax.plot([-180, 180], [-180, 180], color=C_CHANCE, lw=1.4, ls=(0, (4, 3)), zorder=2)
        ax.scatter(true, est, s=5, alpha=0.30, linewidths=0, color=col, zorder=3)
        ax.set_xlim(-185, 185); ax.set_ylim(-185, 185); ax.set_aspect("equal")
        ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-180, -90, 0, 90, 180])
        ax.set_xlabel("true angle  (degrees)", fontsize=8.5, color=INK)
        ax.set_ylabel("read off z_rot  (degrees)", fontsize=8.5, color=INK)
        m = summ[tag]["rot"]
        ax.set_title(f"MAE {m['mae_deg']:.1f}°   ·   median {m['median_deg']:.1f}°   ·   "
                     f"{m['within_5deg']*100:.0f}% within 5°",
                     fontsize=9, color=INK, loc="left", pad=7)

    fig.suptitle("Why the same code scores 2.9° one way and 65° the other",
                 fontsize=12.5, color=INK, x=0.075, ha="left", y=0.978)
    fig.text(0.075, 0.935,
             "Top: block 0 of z_rot for every held-out frame, coloured by the true angle. With the contract the angle\n"
             "runs smoothly around the circle, so a single phase offset reads it. Without it the angle is present but\n"
             "folded — which is why the built-in circular readout reports chance (65°) while the learned probe below\n"
             "recovers it to 16°.",
             fontsize=8.2, color=MUTED, ha="left", linespacing=1.6, va="top")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", type=Path, default=Path("runs/probe_sweep.npz"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()

    d = dict(np.load(args.sweep))
    summ = json.loads(args.sweep.with_suffix(".json").read_text())
    metrics = {t: json.load(open(f"runs/{t}/final_metrics.json"))["val"] for t in RUNS}

    args.out.mkdir(parents=True, exist_ok=True)
    performance_figure(d, summ, metrics, args.out / "ablation_performance.png")
    structure_figure(d, summ, args.out / "ablation_structure.png")
    print(f"wrote {args.out/'ablation_performance.png'}\nwrote {args.out/'ablation_structure.png'}")


if __name__ == "__main__":
    main()
