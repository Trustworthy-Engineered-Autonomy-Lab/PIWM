#!/usr/bin/env python3
"""Validation-performance figures for the resolution ladder.

Caches each run's validation predictions to runs/<run>/val_preds.npz on first
use (loading the 384x256 cache is the slow part), then draws:

    figures/curves.png        val mean R^2 and val loss vs epoch, per rung
    figures/ladder.png        per-dimension val R^2 vs lander size
    figures/angle.png         why angle is still failing: core vs tail
    figures/angle_scatter.png angle pred vs true per rung, with the output clamp

    python plot_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIMS = ["x", "y", "vx", "vy", "angle", "angular_vel"]
RUNS = [
    ("128x96", "data", "runs/oracle_data"),
    ("144x96", "data_r144x96", "runs/oracle_r144x96"),
    ("192x128", "data_r192x128", "runs/oracle_r192x128"),
    ("288x192", "data_r288x192", "runs/oracle_r288x192"),
    ("384x256", "data_r384x256", "runs/oracle_r384x256"),
]
LANDER_PX = {"128x96": 9.0, "144x96": 10.0, "192x128": 17.0, "288x192": 27.0, "384x256": 36.0}
CORE, TAIL = 0.2, 0.5  # |angle| thresholds


def val_preds(data_dir: str, run: str) -> tuple[np.ndarray, np.ndarray]:
    """Validation predictions, cached: recomputing needs the full image cache."""
    cache = Path(run) / "val_preds.npz"
    if cache.exists():
        z = np.load(cache)
        return z["pred"], z["true"]

    import torch
    from torch.utils.data import DataLoader
    from lle.data import StackDataset, StateNormalizer, load_frame_cache
    from oracle_probe import OracleCNN

    ck = torch.load(Path(run) / "oracle_best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    val = load_frame_cache(Path(data_dir) / "frames_val.npz")
    h, w = val["images"].shape[2:4]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = OracleCNN(cfg["n_frames"], (h, w), cfg["base_channels"], cfg["depth"], cfg["hidden"], 0.0)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    norm = StateNormalizer.from_state_dict(ck["state_norm"])

    P, T = [], []
    with torch.no_grad():
        for x, y in DataLoader(StackDataset(val), batch_size=64, num_workers=0):
            c, _ = model(x.to(dev))
            P.append(norm.decode(c).cpu().numpy())
            T.append(y.numpy())
    pred, true = np.concatenate(P), np.concatenate(T)
    np.savez_compressed(cache, pred=pred, true=true)
    del val, model
    return pred, true


def r2(p, t):
    return 1 - ((p - t) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-9)


def load_all():
    out = []
    for tag, data_dir, run in RUNS:
        if not (Path(run) / "final_metrics.json").exists():
            continue
        fm = json.loads((Path(run) / "final_metrics.json").read_text())
        log = np.genfromtxt(Path(run) / "log.csv", delimiter=",", names=True)
        pred, true = val_preds(data_dir, run)
        out.append({"tag": tag, "run": run, "px": LANDER_PX[tag], "fm": fm, "log": log,
                    "pred": pred, "true": true})
    return out


def fig_curves(runs, colors, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for r, c in zip(runs, colors):
        lg = r["log"]
        lbl = f"{r['tag']}  ({r['px']:.0f} px)"
        ax[0].plot(lg["epoch"], lg["val_mean_r2"], color=c, lw=1.6, label=lbl)
        best_r2 = int(np.argmax(lg["val_mean_r2"]))
        ax[0].plot(lg["epoch"][best_r2], lg["val_mean_r2"][best_r2], "o", color=c, ms=5)
        ax[1].plot(lg["epoch"], lg["val_loss"], color=c, lw=1.6, label=lbl)
        lo = int(np.argmin(lg["val_loss"]))
        ax[1].plot(lg["epoch"][lo], lg["val_loss"][lo], "o", color=c, ms=5)
    ax[0].set_ylabel("validation mean $R^2$ (6 continuous dims)")
    ax[0].set_ylim(0, 0.62)
    ax[1].set_ylabel("validation loss")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.25)
        a.legend(title="render size", fontsize=8, title_fontsize=8, loc="lower right" if a is ax[0] else "upper right")
    ax[0].set_title("Validation mean $R^2$ climbs to ~epoch 90 (dot = selected checkpoint)")
    ax[1].set_title("Validation loss bottoms out near epoch 5, then rises (dot = minimum)\n"
                    "loss and $R^2$ disagree: overfitting at 3000 frames")
    fig.suptitle("Resolution ladder: same 3000/3000 frames, unmodified oracle, 100 epochs", y=1.00)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_ladder(runs, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.25, 1])
    px = [r["px"] for r in runs]
    cmap = plt.get_cmap("tab10")
    for i, d in enumerate(DIMS):
        ys = [r["fm"]["metrics"][d]["r2"] for r in runs]
        ax[0].plot(px, ys, "o-", color=cmap(i), lw=1.8, ms=5, label=d)
        ax[0].annotate(d, (px[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                       fontsize=8, color=cmap(i), va="center")
    ax[0].set_xlabel("lander width in pixels (measured median)")
    ax[0].set_ylabel("validation $R^2$")
    ax[0].set_title("Only the resolution-limited dims move")
    ax[0].grid(alpha=0.25)
    ax[0].axhline(0, color="k", lw=0.8, alpha=0.5)
    ax[0].set_xlim(min(px) - 2, max(px) + 8)

    base = runs[0]
    w = 0.15
    idx = np.arange(len(DIMS))
    cmap2 = plt.get_cmap("viridis")
    for j, r in enumerate(runs[1:]):
        delta = [r["fm"]["metrics"][d]["r2"] - base["fm"]["metrics"][d]["r2"] for d in DIMS]
        ax[1].bar(idx + (j - 1.5) * w, delta, w, color=cmap2(j / max(len(runs) - 2, 1)),
                  label=f"{r['tag']}")
    ax[1].set_xticks(idx)
    ax[1].set_xticklabels(DIMS, rotation=20)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel(f"$\\Delta R^2$ vs {base['tag']}")
    ax[1].set_title("Gain concentrates in angle, not everywhere\n(a capacity effect would be broad)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out / "ladder.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_angle(runs, out):
    px = [r["px"] for r in runs]
    core_mae, tail_mae, slope, maxpred, r2a, core_r2 = [], [], [], [], [], []
    for r in runs:
        p, t = r["pred"][:, 4], r["true"][:, 4]
        c, tl = np.abs(t) < CORE, np.abs(t) > TAIL
        core_mae.append(np.abs(p[c] - t[c]).mean())
        tail_mae.append(np.abs(p[tl] - t[tl]).mean())
        slope.append(np.polyfit(t, p, 1)[0])
        maxpred.append(np.abs(p).max())
        r2a.append(r2(p, t))
        core_r2.append(r2(p[c], t[c]))

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8))
    a = ax[0, 0]
    a.plot(px, r2a, "o-", color="#c0392b", lw=2, ms=6)
    for x, y in zip(px, r2a):
        a.annotate(f"{y:.3f}", (x, y), xytext=(0, 7), textcoords="offset points",
                   ha="center", fontsize=8)
    a.set_title("angle $R^2$ rises with resolution\nbut is far from usable")
    a.set_ylabel("validation $R^2$ (angle)")
    a.set_ylim(0, 0.30)

    a = ax[0, 1]
    a.plot(px, core_mae, "o-", color="#2980b9", lw=2, ms=6, label=f"core  $|\\theta|<{CORE}$  (67% of frames)")
    a.plot(px, tail_mae, "s-", color="#e67e22", lw=2, ms=6, label=f"tail  $|\\theta|>{TAIL}$  (8%, 80% of signal)")
    a.set_title("Resolution barely touches the tail\ncore MAE $-14\\%$, tail MAE $-7\\%$")
    a.set_ylabel("mean absolute error (rad)")
    a.set_ylim(0, 1.05)
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(px, maxpred, "o-", color="#8e44ad", lw=2, ms=6, label="max $|$predicted angle$|$")
    a.axhline(np.abs(runs[-1]["true"][:, 4]).max(), color="k", ls="--", lw=1.4,
              label=f"max $|$true angle$|$ = {np.abs(runs[-1]['true'][:, 4]).max():.2f}")
    a.set_title("The output clamp is invariant to resolution\nthe model never emits a large angle")
    a.set_ylabel("angle (rad)")
    a.set_ylim(0, 3.6)
    a.legend(fontsize=8)

    a = ax[1, 1]
    a.plot(px, slope, "o-", color="#16a085", lw=2, ms=6)
    a.axhline(1.0, color="k", ls="--", lw=1.4, label="no shrinkage")
    a.axhline(0.204, color="#999", ls=":", lw=1.4, label="two-stage MLP @128x96 = 0.204")
    for i in (0, len(px) - 1):
        a.annotate(f"{slope[i]:.3f}", (px[i], slope[i]), xytext=(0, 9),
                   textcoords="offset points", ha="center", fontsize=8)
    a.set_title("Regression slope: the MSE conditional-mean signature\n"
                "3x the pixels moves it 0.147 $\\to$ 0.205")
    a.set_ylabel("fitted slope of pred vs true")
    a.set_ylim(0, 1.08)
    a.legend(fontsize=8)

    for a in ax.ravel():
        a.set_xlabel("lander width in pixels")
        a.grid(alpha=0.25)
    fig.suptitle("Why angle is still failing at 384x256 — and why it is no longer a resolution problem",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out / "angle.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_angle_scatter(runs, out):
    n = len(runs)
    fig, ax = plt.subplots(1, n, figsize=(3.1 * n, 3.5), sharex=True, sharey=True)
    lim = 3.4
    for a, r in zip(np.atleast_1d(ax), runs):
        p, t = r["pred"][:, 4], r["true"][:, 4]
        a.scatter(t, p, s=3, alpha=0.25, color="#c0392b", edgecolors="none")
        a.plot([-lim, lim], [-lim, lim], "k--", lw=1, alpha=0.7)
        m = np.abs(p).max()
        a.axhline(m, color="#8e44ad", lw=1, ls=":")
        a.axhline(-m, color="#8e44ad", lw=1, ls=":")
        a.set_title(f"{r['tag']}  ({r['px']:.0f} px)\n$R^2$={r2(p,t):.3f}   max|pred|={m:.2f}", fontsize=9)
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_xlabel("true angle (rad)")
        a.grid(alpha=0.2)
        a.set_aspect("equal")
    np.atleast_1d(ax)[0].set_ylabel("predicted angle (rad)")
    fig.suptitle("Predictions stay inside a fixed band (dotted) no matter the resolution — "
                 "the dashed line is $y=x$", y=1.04)
    fig.tight_layout()
    fig.savefig(out / "angle_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    out = Path("figures")
    out.mkdir(exist_ok=True)
    runs = load_all()
    if not runs:
        raise SystemExit("no completed runs found")
    print("runs:", ", ".join(r["tag"] for r in runs))
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.85, len(runs)))
    fig_curves(runs, colors, out)
    fig_ladder(runs, out)
    fig_angle(runs, out)
    fig_angle_scatter(runs, out)
    for f in sorted(out.glob("*.png")):
        print(f"  {f}  ({f.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
