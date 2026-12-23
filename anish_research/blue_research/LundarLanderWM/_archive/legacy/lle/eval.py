"""Shared evaluation: per-dimension metrics in raw physical units, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lle.data import BINARY_IDX, CONTINUOUS_IDX, STATE_KEYS


def metrics(pred_raw: np.ndarray, true_raw: np.ndarray, contact_prob: np.ndarray,
            contact_true: np.ndarray) -> dict:
    """pred_raw/true_raw are [N, 6] in raw units; contact_* are [N, 2]."""
    out = {}
    for j, k in enumerate(CONTINUOUS_IDX):
        name = STATE_KEYS[k]
        e = pred_raw[:, j] - true_raw[:, j]
        var = true_raw[:, j].var()
        out[name] = {
            "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e**2).mean())),
            # R^2 against predicting the val-set mean; <=0 means "no better than the mean"
            "r2": float(1.0 - (e**2).mean() / var) if var > 1e-12 else float("nan"),
            "target_std": float(np.sqrt(var)),
        }
    for j, k in enumerate(BINARY_IDX):
        name = STATE_KEYS[k]
        pred = (contact_prob[:, j] > 0.5).astype(np.float32)
        t = contact_true[:, j]
        tp = float((pred * t).sum()); fp = float((pred * (1 - t)).sum()); fn = float(((1 - pred) * t).sum())
        out[name] = {
            "accuracy": float((pred == t).mean()),
            "precision": tp / max(tp + fp, 1e-9),
            "recall": tp / max(tp + fn, 1e-9),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1e-9),
            "positive_rate": float(t.mean()),
        }
    cont = [out[STATE_KEYS[k]]["r2"] for k in CONTINUOUS_IDX]
    out["_summary"] = {
        "mean_r2": float(np.nanmean(cont)),
        "mean_mae": float(np.mean([out[STATE_KEYS[k]]["mae"] for k in CONTINUOUS_IDX])),
        "contact_accuracy": float(np.mean([out[STATE_KEYS[k]]["accuracy"] for k in BINARY_IDX])),
    }
    return out


def plot_scatter(pred: np.ndarray, tgt: np.ndarray, m: dict, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for j, k in enumerate(CONTINUOUS_IDX):
        ax = axes.flat[j]
        name = STATE_KEYS[k]
        t, p = tgt[:, k], pred[:, j]
        ax.scatter(t, p, s=4, alpha=0.25, linewidths=0)
        lo, hi = float(min(t.min(), p.min())), float(max(t.max(), p.max()))
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_title(f"{name}   R²={m[name]['r2']:.3f}  MAE={m[name]['mae']:.3f}", fontsize=10)
        ax.set_xlabel("true"); ax.set_ylabel("predicted")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def print_table(m: dict) -> None:
    print(f"{'state':<14}{'R²':>8}{'MAE':>10}{'RMSE':>10}{'std':>10}")
    for k in CONTINUOUS_IDX:
        d = m[STATE_KEYS[k]]
        print(f"{STATE_KEYS[k]:<14}{d['r2']:>8.3f}{d['mae']:>10.4f}{d['rmse']:>10.4f}{d['target_std']:>10.4f}")
    print(f"{'state':<14}{'acc':>8}{'F1':>10}{'pos rate':>10}")
    for k in BINARY_IDX:
        d = m[STATE_KEYS[k]]
        print(f"{STATE_KEYS[k]:<14}{d['accuracy']:>8.3f}{d['f1']:>10.3f}{d['positive_rate']:>10.3f}")
