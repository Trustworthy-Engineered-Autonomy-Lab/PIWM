#!/usr/bin/env python3
"""Performance figures for a trained run.

    python plot_results.py --run runs/rotvae --stage1 runs/stage1 --out figures/

Three figures, answering the three things the model claims:

  training.png   the two halves of the contract over training, and the ordering
                 between them -- the rotation block cannot move until the
                 localiser has settled, and the curves show it happening
  contract.png   the final numbers, each against the control that makes it mean
                 something rather than on its own
  readout.png    the angle read off z_rot on held-out episodes, which the
                 objective never supervised

`--stage1` stitches an earlier warm-start segment onto the front of the epoch
axis; leave it off for a single uninterrupted run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

INK = "#22262b"
GRID = 0.22
C = {"equiv": "#E45756", "centre": "#4C78A8", "recon": "#54A24B", "cross": "#F58518",
     "kl": "#B279A2", "ceiling": "#9aa0a6", "control": "#c9ccd1"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="runs/rotvae")
    p.add_argument("--stage1", default=None,
                   help="an earlier segment to prepend on the epoch axis (warm start)")
    p.add_argument("--out", default="figures")
    return p.parse_args()


def read_log(path: Path) -> dict:
    import csv
    rows = list(csv.DictReader(open(path)))
    out: dict[str, np.ndarray] = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[k] = np.array([float(v) if v not in ("", None) else np.nan for v in vals])
    return out


def stitch(run: dict, stage1: dict | None) -> tuple[dict, float | None]:
    """Concatenate two segments on a shared epoch axis; returns the seam position."""
    if stage1 is None:
        return run, None
    seam = float(stage1["epoch"][-1])
    keys = [k for k in run if k in stage1]
    merged = {k: np.concatenate([stage1[k], run[k] + (seam if k == "epoch" else 0)])
              for k in keys}
    return merged, seam


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.grid(alpha=GRID, which="both", lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10.5, color=INK, pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)


def chance_residual_deg(freqs) -> float:
    """What `equiv_angle_err` reads when the two codes are unrelated.

    The residual is `arccos(<u_b, R u_a>) / freq` averaged over blocks.  For
    independent unit vectors the arccos averages 90 degrees, so a block at
    frequency f contributes 90/f -- a mix of frequencies does *not* sit at 90.
    """
    return float(np.mean([90.0 / f for f in freqs]))


def figure_training(log: dict, seam, path: Path, freqs=(1,)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = log["epoch"]
    deg = np.degrees(log["val_equiv_angle_err"])
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0))

    # -- the ordering: localiser first, rotation block second ------------------
    ax = axes[0, 0]
    chance = chance_residual_deg(freqs)
    ax.plot(ep, deg, lw=2.0, color=C["equiv"], label="equivariance residual")
    ax.axhline(chance, color="0.55", ls="--", lw=1)
    ax.text(ep[-1], chance * 1.04, f"chance for these frequencies ({chance:.0f}°)",
            ha="right", va="bottom", fontsize=8, color="0.4")
    ax.set_ylim(min(deg) * 0.7, chance * 1.9)
    ax.set_yscale("log")
    _style(ax, "The rotation block waits for the localiser",
           "epoch", "equivariance residual (° of lander angle)")
    ax.yaxis.label.set_color(C["equiv"])
    ax.tick_params(axis="y", colors=C["equiv"])
    ax2 = ax.twinx()
    ax2.plot(ep, log["val_centre_px"], lw=1.6, color=C["centre"], alpha=0.85)
    ax2.set_yscale("log")
    ax2.set_ylabel("crop-centre error (px)", fontsize=9, color=C["centre"])
    ax2.tick_params(axis="y", colors=C["centre"])
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    below = deg < 0.5 * chance
    brk = int(np.argmax(below)) if below.any() else 0
    if brk:
        px_at = log["val_centre_px"][brk]
        ax.axvline(ep[brk], color="0.7", lw=1, ls=":")
        ax.annotate(f"centre within {px_at:.1f} px —\nequivariance breaks away",
                    xy=(ep[brk], deg[brk]),
                    xytext=(ep[brk] + 0.13 * ep[-1], chance * 0.40),
                    fontsize=8.5, color="0.3",
                    arrowprops=dict(arrowstyle="->", color="0.55", lw=0.9,
                                    connectionstyle="arc3,rad=0.15"))

    # -- the pixel half --------------------------------------------------------
    ax = axes[0, 1]
    ax.plot(ep, log["val_recon"], lw=2.0, color=C["recon"], label="reconstruct $x_a$")
    ax.plot(ep, log["val_cross"], lw=2.0, color=C["cross"],
            label=r"counterfactual: decode $R(\Delta\theta)\cdot z_a$ vs $x_b$")
    ax.set_yscale("log")
    _style(ax, "The counterfactual decode converges onto the ordinary one",
           "epoch", "validation loss (summed over pixels)")
    ax.legend(fontsize=8.5, frameon=False)

    # -- where the lander actually lands --------------------------------------
    ax = axes[1, 0]
    ax.plot(ep, log["val_lander_mse"], lw=2.0, color=C["recon"], label="reconstruction")
    ax.plot(ep, log["val_cross_lander_mse"], lw=2.0, color=C["cross"], label="counterfactual")
    ax.set_yscale("log")
    _style(ax, "Pixel error inside the lander silhouette", "epoch", "MSE on lander pixels")
    ax.legend(fontsize=8.5, frameon=False)

    # -- the latent's own terms ------------------------------------------------
    ax = axes[1, 1]
    ax.plot(ep, log["val_equiv_rot"], lw=2.0, color=C["equiv"],
            label=r"$\|\mu_{rot}(x_b) - R(\Delta\theta)\mu_{rot}(x_a)\|^2$")
    ax.plot(ep, log["val_equiv_inv"], lw=2.0, color=C["centre"],
            label=r"$z_{inv}$ drift, relative to batch spread")
    ax.axhline(2.0, color="0.55", ls="--", lw=1)
    ax.text(ep[-1], 2.1, "two independent codes", ha="right", va="bottom",
            fontsize=8, color="0.4")
    ax.set_yscale("log")
    _style(ax, "The latent half of the contract", "epoch", "validation term")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")

    if seam:
        for ax in axes.flat:
            ax.axvline(seam, color="0.85", lw=1.2, zorder=0)
        lo = axes[1, 0].get_ylim()[0]
        axes[1, 0].text(seam, lo * 1.06, " warm start", fontsize=8, color="0.5",
                        ha="left", va="bottom")

    fig.suptitle("Training the rotation contract", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def figure_contract(rep: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cd, inv, pos = rep["cross_decode"], rep["invariance"], rep["position_readout"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8),
                             gridspec_kw={"width_ratios": [1.35, 1.0, 1.15]})

    # -- IoU, each bar beside the control that gives it meaning ---------------
    ax = axes[0]
    bars = [("do nothing\n(ground truth)", cd["truth_no_rotate_iou"], C["control"]),
            ("no rotation\n(control)", cd["no_rotate_iou"], C["control"]),
            ("counterfactual\n$R(\\Delta\\theta)\\cdot z_a$", cd["cross_iou"], C["cross"]),
            ("direct decode\n(ceiling)", cd["recon_iou"], C["ceiling"])]
    xs = np.arange(len(bars))
    ax.bar(xs, [b[1] for b in bars], color=[b[2] for b in bars], width=0.6)
    for x, (_, v, _) in zip(xs, bars):
        ax.text(x, v + 0.02, f"{v:.3f}", ha="center", fontsize=10, color=INK)
    # the span the counterfactual has to close, drawn rather than described
    lo, hi = cd["truth_no_rotate_iou"], cd["recon_iou"]
    ax.annotate("", xy=(3.42, hi), xytext=(3.42, lo),
                arrowprops=dict(arrowstyle="<->", color="0.45", lw=1.2))
    ax.text(3.5, (lo + hi) / 2, f"{cd['rotation_credit']:.0%}\nof this span\nclosed",
            fontsize=8.5, color="0.3", va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.0)
    ax.set_xlim(-0.6, 4.5)
    ax.set_ylim(0, 1.06)
    _style(ax, f"Counterfactual silhouette IoU\n(n={cd['n']} held-out scenes)",
           None, "IoU vs the target frame")

    # -- the same decodes in RGB, as a multiple of the decoder's own error ----
    ax = axes[1]
    base = cd["recon_rgb_mse"]
    keys = [("counterfactual", cd["cross_rgb_mse"] / base, C["cross"]),
            ("direct decode", 1.0, C["ceiling"]),
            ("unrotated control", cd["no_rotate_rgb_mse"] / base, C["control"])]
    ys = np.arange(len(keys))
    ax.barh(ys, [k[1] for k in keys], color=[k[2] for k in keys], height=0.55)
    for i, (_, v, _) in enumerate(keys):
        ax.text(v + 0.15, i, f"{v:.2f}×", va="center", fontsize=10, color=INK)
    ax.axvline(1.0, color="0.55", ls="--", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([k[0] for k in keys], fontsize=9)
    ax.set_xlim(0, max(k[1] for k in keys) * 1.2)
    ax.invert_yaxis()
    _style(ax, "RGB error against the target frame,\nrelative to a direct decode of it",
           "× the direct-decode MSE")

    # -- what the invariant block holds ---------------------------------------
    ax = axes[2]
    ys = np.arange(2)
    ax.barh(ys - 0.19, [pos["ridge"]["r2_x"], pos["ridge"]["r2_y"]],
            color=C["control"], height=0.34, label="ridge (linear)")
    ax.barh(ys + 0.19, [pos["mlp"]["r2_x"], pos["mlp"]["r2_y"]],
            color=C["recon"], height=0.34, label="MLP")
    for i, (r, m) in enumerate([(pos["ridge"]["r2_x"], pos["mlp"]["r2_x"]),
                                (pos["ridge"]["r2_y"], pos["mlp"]["r2_y"])]):
        ax.text(max(r, 0) + 0.03, i - 0.19, f"{r:.2f}", va="center", fontsize=9, color=INK)
        ax.text(m + 0.03, i + 0.19, f"{m:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(0, color="0.6", lw=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels(["$x$", "$y$"], fontsize=11)
    ax.set_xlim(-0.15, 1.35)
    ax.invert_yaxis()
    # the vertical gap between the x and y groups is the only clear space here
    ax.legend(fontsize=8.5, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.5))
    _style(ax, "$(x,y)$ read back off $z_{inv}$:\nthere, but not along its axes",
           "held-out $R^2$")
    ax.text(0.98, 0.97, f"$z_{{inv}}$ drift within a scene:\n"
                        f"{inv['ratio']:.3f} of its between-scene spread",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="0.35")

    fig.suptitle("What the contract bought, each number next to its control",
                 fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def figure_readout(rep: dict, errors: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ang = rep["angle"]
    comb = ang["_combined_f1"]
    err_deg = np.degrees(np.abs(errors["err"]))
    blocks = [(k, v) for k, v in ang.items() if k.startswith("block")]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4),
                             gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})

    # -- the whole error distribution, not just its mean ----------------------
    ax = axes[0]
    xs = np.sort(err_deg)
    ys = np.arange(1, len(xs) + 1) / len(xs) * 100
    ax.plot(xs, ys, lw=2.0, color=C["equiv"])
    for mark in (5.0, 10.0):
        frac = float((err_deg < mark).mean()) * 100
        ax.plot([mark, mark], [0, frac], color="0.6", ls=":", lw=1)
        ax.plot([0, mark], [frac, frac], color="0.6", ls=":", lw=1)
        ax.text(mark + 0.6, frac - 6, f"{frac:.1f}% within {mark:.0f}°",
                fontsize=8.5, color="0.3")
    ax.set_xlim(0, min(45, xs.max()))
    ax.set_ylim(0, 101)
    _style(ax, f"Angle read off $z_{{rot}}$ — circular MAE {comb['mae_deg']:.2f}°",
           "absolute error (°)", "% of held-out frames within")

    # -- signed error, to show it is centred and not a systematic offset ------
    ax = axes[1]
    signed = np.degrees(errors["err"])
    ax.hist(signed, bins=90, range=(-30, 30), color=C["equiv"], alpha=0.85)
    ax.axvline(0, color="0.5", lw=1)
    ax.set_xlim(-30, 30)
    _style(ax, "Signed readout error\n(absolute angle was never supervised)",
           "error (°)", "frames")

    # -- per block ------------------------------------------------------------
    ax = axes[2]
    names = [b[0].replace("block", "block ").replace("_f", ", freq ") for b in blocks]
    vals = [np.degrees(b[1]["mae_rad"]) for b in blocks]
    cols = [C["equiv"] if "freq 1" in n else C["cross"] for n in names]
    ax.barh(np.arange(len(names)), vals, color=cols, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.06, i, f"{v:.2f}°", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.invert_yaxis()
    _style(ax, "Per block: frequency 2 is more precise but\nfolds the circle, so only "
               "frequency 1 pins the angle", "circular MAE (°)")

    fig.suptitle("Reading the lander's angle back out of the latent", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    args = parse_args()
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    log = read_log(run / "log.csv")
    stage1 = read_log(Path(args.stage1) / "log.csv") if args.stage1 else None
    merged, seam = stitch(log, stage1)
    cfg_path = run / "config.json"
    freqs = json.load(open(cfg_path))["rot_freqs"] if cfg_path.exists() else [1]
    figure_training(merged, seam, out / "training.png", freqs)
    print(f"-> {out/'training.png'}")

    rep_path = run / "eval" / "report.json"
    if rep_path.exists():
        rep = json.load(open(rep_path))
        figure_contract(rep, out / "contract.png")
        print(f"-> {out/'contract.png'}")
        err_path = run / "eval" / "angle_errors.npz"
        if err_path.exists():
            with np.load(err_path) as z:
                errors = {k: z[k] for k in z.files}
            figure_readout(rep, errors, out / "readout.png")
            print(f"-> {out/'readout.png'}")
        else:
            print(f"no {err_path}; re-run evaluate.py for the readout figure")
    else:
        print(f"no {rep_path}; run evaluate.py for the contract and readout figures")


if __name__ == "__main__":
    main()
