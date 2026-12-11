#!/usr/bin/env python3
"""Collect every run's numbers into one place and draw the comparison figures.

    python benchmark.py --out figures

Three questions get their own figure, because they are three different claims
and putting them on one axis would only make each of them harder to read:

**`ladder.png` -- did the structure matter?**  The three transition tiers on
identical data, identical trunk, identical heads, as curves against `k`.  The
ladder is allowed to return "the structure didn't matter": that is a result, and
the figure is drawn so it would be visible if it were true.

**`encoder.png` -- did v2's encoder beat v1's?**  The angle readout, the
counterfactual IoU, and the position probe, side by side for the two encoders.
Position is the one where v2 was expected to *lose*: v1 trained a localiser off
the same feature vector `z_inv` comes from, and deleting it removes any pressure
on the trunk to keep position linearly readable.

**`warmup.png` -- did the equivariance ramp's stated reason survive?**  v1 ramped
the latent terms in over ten epochs because "until that window is on the lander,
equivariance is a constraint on noise."  v2 has no ramp and no localiser, so the
two training curves answer it directly.

**`horizon.png` -- how far does a rollout get?**  The best tier against `hold`
and `const-vel`, with the encoder's own error drawn as the floor nothing above
it can beat.

Everything is read from the `report.json` files the individual evaluations
already wrote.  Nothing is recomputed here, so a figure can never disagree with
the number it was made from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

INK, MUTED, GRID = "#1b1e23", "#6b7280", "#d7d9dc"
TIER_COL = {"equiv": "#2a78d6", "mlp": "#9aa0a8", "physics": "#54A24B"}
METH_COL = {"rollout": "#2a78d6", "constvel": "#eb6834", "hold": "#9aa0a8"}
ENC_COL = {"v1": "#9aa0a8", "v2": "#F58518"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="figures")
    p.add_argument("--tiers", nargs="+", default=["equiv", "mlp", "physics"])
    p.add_argument("--wm-prefix", default="wm", help="runs/<prefix>_<tier>/eval/report.json")
    p.add_argument("--baseline-prefix", default="v1enc_wm",
                   help="the same ladder on the v1 encoder's cache")
    p.add_argument("--enc-v1", default="runs/rotvae/eval/report.json")
    p.add_argument("--enc-v2", default="runs/rotvae_v2/eval/report.json")
    p.add_argument("--probe-v1", default="runs/probe_pos_v1.json")
    p.add_argument("--probe-v2", default="runs/probe_pos_v2.json")
    p.add_argument("--readout", default="figures/readout_probe.json")
    p.add_argument("--log-v1", default="_archive/runs/stage1/log.csv",
                   help="v1's from-scratch encoder run, the one with the warmup ramp")
    p.add_argument("--log-v2", default="runs/rotvae_v2/log.csv")
    p.add_argument("--wm-log-v1", default="runs/v1_wm_equiv/summary.json",
                   help="the world model that still consumed `centre`")
    return p.parse_args()


def read(path) -> dict | None:
    path = Path(path)
    if not path.exists():
        print(f"  (missing: {path})")
        return None
    return json.loads(path.read_text())


def style(ax, ylab, xlab="steps imagined", title=None):
    ax.set_xlabel(xlab, fontsize=8.5, color=INK)
    ax.set_ylabel(ylab, fontsize=8.5, color=INK)
    ax.tick_params(labelsize=7.5, colors=MUTED)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    if title:
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")


# --------------------------------------------------------------------------- #
def ladder_figure(reports: dict, path: Path, subtitle: str):
    """The three tiers, term by term.  `rot` and `inv` never share an axis.

    They are different claims: `equiv` asserts rotation is a group action,
    `physics` asserts on top of that that motion is second-order -- in the
    rotation *and* in a nonlinear embedding, which is the shaky half.  A tier
    that wins on one and loses on the other is the informative outcome, and one
    combined panel would hide it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    have = {t: r for t, r in reports.items() if r}
    if not have:
        return
    k = np.arange(1, len(next(iter(have.values()))["latent"]["rollout"]["rot"]) + 1)

    panels = [("angle vs simulator (deg)", lambda r: r["latent"]["rollout"]["angle_deg"],
               "rotation: the tier's own claim"),
              ("z_inv error / spread", lambda r: r["latent"]["rollout"]["inv"],
               "z_inv: where `physics` is only a hypothesis"),
              ("silhouette IoU", lambda r: (r.get("pixels") or {}).get("rollout_iou"),
               "pixels: does the decode still look right"),
              ("decoded centroid vs truth (px)",
               lambda r: (r.get("pixels") or {}).get("rollout_centroid_px"),
               "position, read where it is produced")]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), facecolor="white")
    for ax, (ylab, get, title) in zip(axes.ravel(), panels):
        drew = False
        for t, r in have.items():
            v = get(r)
            if v is None:
                continue
            ax.plot(k, v, color=TIER_COL.get(t, INK), lw=1.8, label=t)
            drew = True
        if not drew:
            ax.axis("off")
            continue
        style(ax, ylab, title=title)
        ax.legend(fontsize=8, frameon=False, labelcolor=INK)
    fig.suptitle("the transition ladder — identical data, trunk and heads; only the "
                 f"`u_rot` update differs\n{subtitle}", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  -> {path}")


def horizon_figure(rep: dict, path: Path, subtitle: str):
    """One tier against its baselines, with the encoder's own error as the floor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat, pix = rep["latent"], rep.get("pixels") or {}
    k = np.arange(1, len(lat["rollout"]["rot"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), facecolor="white")
    ax = axes.ravel()

    for m in ("rollout", "constvel", "hold"):
        ax[0].plot(k, lat[m]["angle_deg"], color=METH_COL[m], lw=1.8, label=m)
    ax[0].axhline(np.mean(lat["encoder_floor"]["angle_deg"]), color=INK, ls="--", lw=1.1,
                  label="encoder's own error")
    style(ax[0], "angle vs simulator (deg)",
          title="the same readout on the true code is the floor")
    ax[0].legend(fontsize=8, frameon=False, labelcolor=INK)

    for m in ("rollout", "constvel", "hold"):
        ax[1].plot(k, lat[m]["inv"], color=METH_COL[m], lw=1.8, label=m)
    style(ax[1], "z_inv error / spread", title="z_inv, in units of its own spread")

    if "rollout_iou" in pix:
        for m in ("rollout", "constvel", "hold"):
            ax[2].plot(k, pix[f"{m}_iou"], color=METH_COL[m], lw=1.8, label=m)
        ax[2].plot(k, pix["recon_iou"], color=INK, ls="--", lw=1.1, label="decoder ceiling")
        style(ax[2], "silhouette IoU", title="decode the prediction, score it against truth")
        ax[2].legend(fontsize=8, frameon=False, labelcolor=INK)

        for m in ("rollout", "constvel", "hold"):
            ax[3].plot(k, pix[f"{m}_centroid_px"], color=METH_COL[m], lw=1.8, label=m)
        ax[3].plot(k, pix["recon_centroid_px"], color=INK, ls="--", lw=1.1,
                   label="decoder ceiling")
        style(ax[3], "decoded centroid vs truth (px)",
              title="position, off the decoder rather than a side channel")
    else:
        ax[2].axis("off"); ax[3].axis("off")

    fig.suptitle(f"{rep['context']} frames observed, then {rep['horizon']} imagined on "
                 f"actions alone\n{subtitle}", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  -> {path}")


def encoder_figure(v1: dict, v2: dict, p1: dict, p2: dict, readout: dict, path: Path):
    """v1 against v2 on the four numbers the encoder change was supposed to move.

    The position panel is the one to read carefully: it is where v2 was expected
    to pay.  v1's localiser was trained off the same feature vector `z_inv` comes
    from, so deleting it removes any pressure on the trunk to keep position
    linearly readable, and ridge-vs-MLP is exactly the gap that would show it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.1), facecolor="white")

    def bars(ax, vals, ylab, title, note=None, pct=False):
        names = [n for n, v in vals if v is not None]
        ys = [v for _, v in vals if v is not None]
        if not ys:
            ax.axis("off")
            return
        # colour says which encoder, hatch says which estimator: the ridge-vs-MLP
        # gap *within* an encoder is the thing being read, not just the heights
        b = ax.bar(names, ys, color=[ENC_COL.get(n.split()[0], MUTED) for n in names],
                   width=0.58,
                   hatch=["//" if "ridge" in n else "" for n in names],
                   edgecolor="white", linewidth=0)
        for r, v in zip(b, ys):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(),
                    f"{v:.1%}" if pct else f"{v:.3g}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
        style(ax, ylab, xlab="", title=title)
        ax.margins(y=0.22)
        if note:
            ax.text(0.5, -0.20, note, transform=ax.transAxes, ha="center", va="top",
                    fontsize=7.5, color=MUTED, wrap=True)

    g = lambda r, *ks: (None if r is None else
                        (lambda d: d)(r) and _dig(r, ks))
    bars(axes[0], [("v1", g(v1, "angle", "_combined_f1", "mae_deg")),
                   ("v2", g(v2, "angle", "_combined_f1", "mae_deg"))],
         "angle MAE (deg)", "angle readout, phase fitted on train",
         "lower is better")
    bars(axes[1], [("v1", g(v1, "cross_decode", "rotation_credit")),
                   ("v2", g(v2, "cross_decode", "rotation_credit"))],
         "fraction of the span closed", "counterfactual: rotate the code, decode",
         "between do-nothing and the decoder's ceiling", pct=True)
    bars(axes[2], [("v1 MLP", None if p1 is None else p1["mlp_r2"]),
                   ("v1 ridge", None if p1 is None else p1["ridge_r2"]),
                   ("v2 MLP", None if p2 is None else p2["mlp_r2"]),
                   ("v2 ridge", None if p2 is None else p2["ridge_r2"])],
         "R²", "position probe:  z_inv → (x, y)",
         "the cost v2 was expected to pay")
    axes[2].set_ylim(min(0.0, axes[2].get_ylim()[0]), 1.05)

    if readout:
        fin = readout["final"]
        order = [("full frame", fin.get("angle_full")),
                 ("48×48 crop\nof that frame", fin.get("angle_crop48")),
                 ("96×96 crop of\nthe native render", fin.get("angle_crop96"))]
        names = [n for n, v in order if v is not None]
        ys = [v for _, v in order if v is not None]
        b = axes[3].bar(names, ys, color=["#E45756", "#54A24B", "#F58518"], width=0.58)
        for r, v in zip(b, ys):
            axes[3].text(r.get_x() + r.get_width() / 2, r.get_height() * 1.15,
                         f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        axes[3].set_yscale("log")
        axes[3].axhline(1.0, color=MUTED, ls="--", lw=1.0)
        style(axes[3], "held-out loss (1.0 = the mean)", xlab="",
              title="supervised probe: where the angle is legible at all")
    else:
        axes[3].axis("off")

    fig.suptitle("encoder v1 → v2:  the localiser and its supervised term deleted, "
                 "the crop cut from the native render instead", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  -> {path}")


def read_log(path) -> list[dict] | None:
    import csv
    path = Path(path)
    if not path.exists():
        print(f"  (missing: {path})")
        return None
    return list(csv.DictReader(open(path)))


def warmup_figure(v1: list[dict], v2: list[dict], path: Path):
    """Equivariance against epoch, from scratch, with and without a localiser.

    v1's ramp had a stated reason -- the rotation block reads whatever window the
    localiser points at, so before the localiser converges the equivariance term
    is a constraint on noise.  That is a falsifiable claim about *why* the ramp
    was needed, and this is the picture that settles it: if v2 converges from step
    0 with the latent terms at full weight, the reason was right and the ramp was
    the right fix for it; if v2 also stalls, it was not.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not v1 and not v2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), facecolor="white")

    def col(rows, key):
        return ([int(r["epoch"]) for r in rows if r.get(key)],
                [float(r[key]) for r in rows if r.get(key)])

    for rows, name, c in ((v1, "v1: localiser + 10-epoch ramp", ENC_COL["v1"]),
                          (v2, "v2: window supplied, no ramp", ENC_COL["v2"])):
        if not rows:
            continue
        e, y = col(rows, "val_equiv_angle_err")
        axes[0].plot(e, np.degrees(y), lw=1.9, color=c, label=name)
        e, y = col(rows, "val_equiv_rot")
        axes[1].plot(e, y, lw=1.9, color=c, label=name)

    axes[1].axhline(2.0, color=MUTED, ls="--", lw=1.0)
    axes[1].text(0.99, 2.0, " two independent codes", transform=axes[1].get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=7.5, color=MUTED)
    extra = []
    if v1:
        # the localiser's own error on the same axis: the two curves falling
        # together is the whole claim, so it cannot be an unlabelled dotted line
        e, y = col(v1, "val_centre_px")
        ax2 = axes[0].twinx()
        extra = ax2.plot(e, y, lw=1.2, color="#54A24B", ls=":",
                         label="v1 localiser error (px, right axis)")
        ax2.set_ylabel("v1 localiser error (px)", fontsize=8.5, color="#54A24B")
        ax2.tick_params(labelsize=7.5, colors="#54A24B")
        ax2.spines["top"].set_visible(False)

    style(axes[0], "equivariance residual (deg of lander angle)", xlab="epoch",
          title="v1 cannot train the contract until it can find the lander")
    style(axes[1], "equiv_rot  (chordal, 0 = exact)", xlab="epoch",
          title="the same thing in the units the loss uses")
    axes[0].set_xlim(0, 40); axes[1].set_xlim(0, 40)
    h0, l0 = axes[0].get_legend_handles_labels()
    axes[0].legend(h0 + extra, l0 + [x.get_label() for x in extra],
                   fontsize=8, frameon=False, labelcolor=INK, loc="upper right")
    fig.suptitle("the warmup ramp's stated reason, tested: "
                 "\"until that window is on the lander, equivariance is a constraint on noise\"",
                 fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  -> {path}")


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def summary_table(wm: dict, base: dict, v1: dict, v2: dict, p1: dict, p2: dict,
                  wm_v1: dict | None = None) -> dict:
    """The headline numbers, as a dict and as something readable on a terminal."""
    at = lambda v, k: (None if v is None else v[min(k, len(v) - 1)])
    rows = {}
    for name, reps in (("v2 encoder", wm), ("v1 encoder", base)):
        for t, r in reps.items():
            if not r:
                continue
            lat, pix = r["latent"], r.get("pixels") or {}
            rows[f"{name} / {t}"] = {
                "angle_k15_deg": at(lat["rollout"]["angle_deg"], 14),
                "inv_k15": at(lat["rollout"]["inv"], 14),
                "iou_k5": at(pix.get("rollout_iou"), 4),
                "credit_k1": at(pix.get("rollout_credit"), 0),
                "credit_k15": at(pix.get("rollout_credit"), 14),
                "centroid_k15_px": at(pix.get("rollout_centroid_px"), 14),
                "encoder_floor_deg": float(np.mean(lat["encoder_floor"]["angle_deg"])),
            }
    if wm_v1:
        # the world model that still consumed `centre`: quoted from its validation
        # log, because the code that produced it is what this change deletes
        rows["v1 encoder / equiv, with `centre`"] = {
            "angle_k15_deg": None, "inv_k15": wm_v1["val"]["inv"],
            "rot_k15_deg": wm_v1["val"]["rot_deg"], "iou_k5": None,
            "credit_k1": None, "credit_k15": None, "centroid_k15_px": None,
            "encoder_floor_deg": None}
    enc = {}
    for name, r, pp in (("v1", v1, p1), ("v2", v2, p2)):
        enc[name] = {"angle_mae_deg": _dig(r, ("angle", "_combined_f1", "mae_deg")),
                     "equiv_residual_deg": None,
                     "cross_iou": _dig(r, ("cross_decode", "cross_iou")),
                     "rotation_credit": _dig(r, ("cross_decode", "rotation_credit")),
                     "inv_ratio": _dig(r, ("invariance", "ratio")),
                     "pos_mlp_r2": None if pp is None else pp["mlp_r2"],
                     "pos_ridge_r2": None if pp is None else pp["ridge_r2"]}
    return {"world_model": rows, "encoder": enc}


def print_summary(s: dict) -> None:
    print("\n=== encoder ===")
    keys = ["angle_mae_deg", "cross_iou", "rotation_credit", "inv_ratio",
            "pos_mlp_r2", "pos_ridge_r2"]
    print(f"  {'':22s}" + "".join(f"{k:>18s}" for k in keys))
    for name, d in s["encoder"].items():
        print(f"  {name:22s}" + "".join(
            f"{'--':>18s}" if d.get(k) is None else f"{d[k]:18.4f}" for k in keys))

    print("\n=== world model (held-out flights, 5 observed then 15 imagined) ===")
    keys = ["angle_k15_deg", "inv_k15", "iou_k5", "credit_k1", "credit_k15",
            "centroid_k15_px", "rot_k15_deg"]
    print(f"  {'':38s}" + "".join(f"{k:>17s}" for k in keys))
    for name, d in s["world_model"].items():
        print(f"  {name:38s}" + "".join(
            f"{'--':>17s}" if d.get(k) is None else f"{d[k]:17.3f}" for k in keys))


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs)

    print("reading reports:")
    wm = {t: read(runs / f"{args.wm_prefix}_{t}" / "eval" / "report.json") for t in args.tiers}
    base = {t: read(runs / f"{args.baseline_prefix}_{t}" / "eval" / "report.json")
            for t in args.tiers}
    v1, v2 = read(args.enc_v1), read(args.enc_v2)
    p1, p2 = read(args.probe_v1), read(args.probe_v2)
    readout = read(args.readout)

    if any(wm.values()):
        ladder_figure(wm, out / "ladder.png",
                      "encoder v2 · 96×96 native crop, no localiser")
    if any(base.values()):
        ladder_figure(base, out / "ladder_v1enc.png",
                      "encoder v1 · 48×48 crop placed by a supervised localiser")
    best = next((wm[t] for t in args.tiers if wm.get(t)), None) or \
           next((base[t] for t in args.tiers if base.get(t)), None)
    if best:
        horizon_figure(best, out / "horizon.png",
                       f"transition `{best['transition']}`, {best['split']} split, "
                       f"{best['latent']['n_windows']} windows")
    if v1 or v2 or p1 or p2:
        encoder_figure(v1, v2, p1, p2, readout, out / "encoder.png")

    warmup_figure(read_log(args.log_v1), read_log(args.log_v2), out / "warmup.png")
    wm_v1 = read(args.wm_log_v1)
    s = summary_table(wm, base, v1, v2, p1, p2, wm_v1)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print_summary(s)
    print(f"\nwrote {out}/summary.json")


if __name__ == "__main__":
    main()
