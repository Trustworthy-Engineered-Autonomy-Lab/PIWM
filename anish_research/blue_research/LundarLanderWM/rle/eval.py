"""Diagnostics for the rotation contract.

Three questions, three families of numbers:

1. *Does the latent move the way the action says it should?*  `equiv_angle_err`
   is the residual after applying `R(dtheta)`, converted back into radians of
   lander angle, and the per-block breakdown says which frequencies are pulling
   their weight.
2. *Does the latent actually encode the angle?*  The rotation block is only
   pinned up to a global phase, so `angle_readout` fits one phase per block on
   the train split and then reports circular error on val.  Nothing in the
   objective ever saw an absolute angle, so this is a genuine readout, not a
   fit.
3. *Does the decoded image show a rotated lander?*  `cross_decode` compares the
   counterfactual decode's silhouette against the truth.  Raw IoU on a 130-pixel
   silhouette is dominated by position, so it is reported between two anchors:

   * `truth_no_rotate_iou` = IoU of the two *ground-truth* silhouettes.  This is
     what "do nothing" scores, model-free, and it is high precisely because both
     landers sit at the same place.
   * `recon_iou` = the decoder's own reconstruction of a frame it actually saw.
     A blurry decoder caps everything, so this is the ceiling.

   `rotation_credit` is the fraction of the gap between those two that the
   counterfactual actually closes -- 0 means the rotation block is decoration,
   1 means the counterfactual is as good as decoding the target directly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def circ_mean(angles: np.ndarray, axis=0) -> np.ndarray:
    return np.arctan2(np.sin(angles).mean(axis), np.cos(angles).mean(axis))


def wrap(a: np.ndarray) -> np.ndarray:
    """Wrap to (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def iou(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Per-sample silhouette IoU; [N, H, W] bools -> [N]."""
    p, t = pred.reshape(len(pred), -1), true.reshape(len(true), -1)
    inter = (p & t).sum(1)
    union = (p | t).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


# --------------------------------------------------------------------------- #
# latent -> angle readout
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode_variants(model, loader, device) -> dict:
    """Run `VariantDataset` through the encoder; returns numpy arrays."""
    model.eval()
    u, mi, th, st = [], [], [], []
    for x, crop, state, theta in loader:
        post = model.encode(x.to(device, non_blocking=True),
                            crop.to(device, non_blocking=True))
        u.append(post["u_rot"].cpu().numpy())
        mi.append(post["mu_inv"].cpu().numpy())
        th.append(theta.numpy())
        st.append(state.numpy())
    return {"u_rot": np.concatenate(u), "mu_inv": np.concatenate(mi),
            "theta": np.concatenate(th), "state": np.concatenate(st)}


def fit_phase(u_rot: np.ndarray, theta: np.ndarray, freqs) -> np.ndarray:
    """Per-block phase offset: the code is `(cos(f*theta + phi), sin(...))` up to phi."""
    g = len(freqs)
    v = u_rot.reshape(-1, g, 2)
    code_ang = np.arctan2(v[..., 1], v[..., 0])                  # [N, G]
    return circ_mean(wrap(code_ang - theta[:, None] * np.asarray(freqs)[None, :]), axis=0)


def angle_readout(u_rot: np.ndarray, theta: np.ndarray, freqs, phase: np.ndarray) -> dict:
    """Circular error of the angle read off each block, in radians.

    A block at frequency f folds the circle f times, so it can only place the
    angle within one of f branches; the branch is resolved against the truth
    here, which is why a high-frequency block's error is a *precision* number
    and not a standalone estimator.
    """
    g = len(freqs)
    v = u_rot.reshape(-1, g, 2)
    code_ang = np.arctan2(v[..., 1], v[..., 0])
    out = {}
    per_block = []
    for j, f in enumerate(freqs):
        est = (code_ang[:, j] - phase[j]) / f
        # pick the branch nearest the truth: only frequency 1 is unambiguous
        k = np.round((theta - est) * f / (2 * np.pi))
        err = wrap(theta - (est + k * 2 * np.pi / f))
        per_block.append(err)
        out[f"block{j}_f{f}"] = {"mae_rad": float(np.abs(err).mean()),
                                 "rmse_rad": float(np.sqrt((err ** 2).mean()))}
    ones = [j for j, f in enumerate(freqs) if f == 1]
    if ones:
        # frequency-1 blocks are the only unambiguous ones; combine them circularly
        est = circ_mean(np.stack([wrap(np.arctan2(v[:, j, 1], v[:, j, 0]) - phase[j]) for j in ones], 1),
                        axis=1)
        err = wrap(theta - est)
        out["_combined_f1"] = {"mae_rad": float(np.abs(err).mean()),
                               "rmse_rad": float(np.sqrt((err ** 2).mean())),
                               "mae_deg": float(np.degrees(np.abs(err).mean())),
                               "within_5deg": float((np.abs(err) < np.radians(5)).mean())}
        out["_pred"] = est
    out["_per_block_err"] = np.stack(per_block, 1)
    return out


def invariance_report(mu_inv: np.ndarray, n_variants: int) -> dict:
    """How much the invariant block drifts across a scene's variants vs across scenes.

    The ratio is the number that matters: the objective asks for within-scene
    drift of zero, and only the between-scene spread says whether that was
    achieved by encoding position or by encoding nothing.
    """
    z = mu_inv.reshape(-1, n_variants, mu_inv.shape[-1])
    within = z.std(axis=1).mean()
    between = z.mean(axis=1).std(axis=0).mean()
    return {"within_scene_std": float(within), "between_scene_std": float(between),
            "ratio": float(within / max(between, 1e-9))}


# --------------------------------------------------------------------------- #
# counterfactual decode
# --------------------------------------------------------------------------- #
@torch.no_grad()
def cross_decode_report(model, cache, device, n_scenes: int = 512, seed: int = 0,
                        batch: int = 64) -> dict:
    """Silhouette IoU of the counterfactual decode, with its ceiling and its controls.

    Three decoder passes over `n_scenes` frames at full resolution, so it runs in
    batches: asking for a few hundred scenes at once is reasonable and would
    otherwise allocate gigabytes.
    """
    from rle.data import unpack_masks

    model.eval()
    rng = np.random.default_rng(seed)
    n, m = cache["images"].shape[:2]
    idx = rng.choice(n, size=min(n_scenes, n), replace=False)
    hw = cache["image_hw"]
    a = rng.integers(m, size=len(idx))
    b = (a + 1 + rng.integers(m - 1, size=len(idx))) % m

    def to_t(arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2) \
            .float().div_(255.).to(device)

    acc = {k: [] for k in ("cross_iou", "recon_iou", "no_rotate_iou", "truth_no_rotate_iou",
                           "cross_iou_vs_source")}
    sq = {k: 0.0 for k in ("cross_rgb_mse", "recon_rgb_mse", "no_rotate_rgb_mse")}
    seen = 0
    for lo in range(0, len(idx), batch):
        sl = slice(lo, min(lo + batch, len(idx)))
        sub, sa, sb = idx[sl], a[sl], b[sl]
        rows = np.arange(len(sub))
        masks = unpack_masks(cache["masks"][sub], hw)
        m_a, m_b = masks[rows, sa], masks[rows, sb]
        imgs, crps = cache["images"][sub], cache["crops"][sub]
        x_a, x_b = to_t(imgs[rows, sa]), to_t(imgs[rows, sb])
        c_a, c_b = to_t(crps[rows, sa]), to_t(crps[rows, sb])
        ang = cache["angles"][sub]
        d = torch.from_numpy(ang[rows, sb] - ang[rows, sa]).float().to(device)

        z_a = model.mean_code(model.encode(x_a, c_a))
        z_b = model.mean_code(model.encode(x_b, c_b))
        cross = model.decode(model.rotate_code(z_a, d))
        plain = model.decode(z_b)
        stay = model.decode(z_a)

        def sil(out):
            return (torch.sigmoid(out["mask_logits"])[:, 0] > 0.5).cpu().numpy()

        cross_sil = sil(cross)
        acc["cross_iou"].append(iou(cross_sil, m_b))
        acc["recon_iou"].append(iou(sil(plain), m_b))
        acc["no_rotate_iou"].append(iou(sil(stay), m_b))
        acc["truth_no_rotate_iou"].append(iou(m_a, m_b))
        acc["cross_iou_vs_source"].append(iou(cross_sil, m_a))
        k = len(sub)
        for name, out in (("cross_rgb_mse", cross), ("recon_rgb_mse", plain),
                          ("no_rotate_rgb_mse", stay)):
            sq[name] += float(((torch.sigmoid(out["rgb_logits"]) - x_b) ** 2).mean()) * k
        seen += k

    rep = {k: float(np.concatenate(v).mean()) for k, v in acc.items()}
    rep.update({k: v / seen for k, v in sq.items()})
    rep["n"] = int(seen)
    span = rep["recon_iou"] - rep["truth_no_rotate_iou"]
    rep["rotation_credit"] = (rep["cross_iou"] - rep["truth_no_rotate_iou"]) / span \
        if abs(span) > 1e-6 else float("nan")
    rep["iou_gain_over_control"] = rep["cross_iou"] - rep["no_rotate_iou"]
    rep["iou_fraction_of_ceiling"] = rep["cross_iou"] / max(rep["recon_iou"], 1e-9)
    return rep


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def pick_scenes(cache: dict, rng, n: int, margin: float = 0.72) -> np.ndarray:
    """Scenes whose lander is on screen and clear of the border, for the figures.

    A lander clipped by the frame edge still trains fine but reads as a bug in a
    figure -- half a shape cannot look correctly rotated.
    """
    from rle.data import visible_scenes

    idx = visible_scenes(cache, margin)
    if len(idx) < n:
        idx = np.arange(cache["images"].shape[0])
    return rng.choice(idx, size=min(n, len(idx)), replace=False)


def _ax_grid(nrow, ncol, w=1.6, h=1.15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    return plt, fig, axes


@torch.no_grad()
def counterfactual_figure(model, cache, device, path: Path, n: int = 6, seed: int = 0):
    """Rows: source frame, true rotated frame, counterfactual decode, its error.

    The control row -- decoding the *unrotated* code against the same target --
    is what makes the figure readable: without it a blurry-but-correct-looking
    lander is hard to tell from a lander the decoder simply left where it was.
    """
    from rle.data import unpack_masks

    model.eval()
    rng = np.random.default_rng(seed)
    m = cache["images"].shape[1]
    idx = pick_scenes(cache, rng, n)
    n = len(idx)
    a = rng.integers(m, size=n)
    b = (a + 1 + rng.integers(m - 1, size=n)) % m
    imgs, crps, angles = cache["images"][idx], cache["crops"][idx], cache["angles"][idx]

    def to_t(arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float().div_(255.).to(device)

    rows = np.arange(n)
    x_a, x_b = to_t(imgs[rows, a]), to_t(imgs[rows, b])
    d = torch.from_numpy(angles[rows, b] - angles[rows, a]).float().to(device)
    z_a = model.mean_code(model.encode(x_a, to_t(crps[rows, a])))
    cross = torch.sigmoid(model.decode(model.rotate_code(z_a, d))["rgb_logits"])
    stay = torch.sigmoid(model.decode(z_a)["rgb_logits"])

    rows = [("source  x_a", x_a), ("true  x_b", x_b), ("R(d)·z_a decoded", cross),
            ("control: z_a decoded", stay), ("|cross - x_b|", (cross - x_b).abs())]
    plt, fig, axes = _ax_grid(len(rows), n)
    for r, (label, t) in enumerate(rows):
        arr = t.cpu().numpy().transpose(0, 2, 3, 1)
        for c in range(n):
            axes[r, c].imshow(arr[c].clip(0, 1))
            if r == 0:
                axes[r, c].set_title(f"Δ={float(d[c]):+.2f} rad", fontsize=7)
        axes[r, 0].set_ylabel(label, fontsize=7)
    fig.suptitle("counterfactual decode: rotate the latent, not the pixels", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def sweep_figure(model, cache, device, path: Path, n: int = 4, steps: int = 9, seed: int = 0):
    """Encode once, sweep the latent action across the full circle, decode each step."""
    model.eval()
    rng = np.random.default_rng(seed)
    idx = pick_scenes(cache, rng, n)
    n = len(idx)
    def to_t(arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float().div_(255.).to(device)

    x = to_t(cache["images"][idx, 0])
    z = model.mean_code(model.encode(x, to_t(cache["crops"][idx, 0])))
    deltas = np.linspace(-np.pi, np.pi, steps)

    plt, fig, axes = _ax_grid(n, steps + 1)
    for r in range(n):
        axes[r, 0].imshow(x[r].cpu().numpy().transpose(1, 2, 0))
        axes[r, 0].set_ylabel(f"scene {int(idx[r])}\ninput", fontsize=7)
    for c, dv in enumerate(deltas):
        d = torch.full((n,), float(dv), device=device)
        img = torch.sigmoid(model.decode(model.rotate_code(z, d))["rgb_logits"])
        arr = img.cpu().numpy().transpose(0, 2, 3, 1)
        for r in range(n):
            axes[r, c + 1].imshow(arr[r].clip(0, 1))
        axes[0, c + 1].set_title(f"{dv:+.1f}", fontsize=7)
    fig.suptitle("latent rotation sweep (position and terrain must not move)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def angle_figure(theta: np.ndarray, pred: np.ndarray, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    err = wrap(theta - pred)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].scatter(theta, pred, s=4, alpha=0.25, linewidths=0)
    axes[0].plot([-np.pi, np.pi], [-np.pi, np.pi], "r--", lw=1)
    axes[0].set_xlabel("true angle (rad)"); axes[0].set_ylabel("read off z_rot (rad)")
    axes[0].set_title(f"circular MAE {np.degrees(np.abs(err).mean()):.2f}°")
    axes[1].hist(np.degrees(err), bins=80)
    axes[1].set_xlabel("error (deg)"); axes[1].set_ylabel("count")
    axes[1].set_title("readout error")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def print_report(rep: dict) -> None:
    ang = rep.get("angle", {}).get("_combined_f1")
    print("\n--- rotation contract ---")
    if ang:
        print(f"  angle read off z_rot   MAE {ang['mae_deg']:6.2f}°   "
              f"within 5° {ang['within_5deg']:.1%}")
    for k, v in rep.get("angle", {}).items():
        if k.startswith("block"):
            print(f"    {k:<14} MAE {np.degrees(v['mae_rad']):6.2f}°")
    eq = rep.get("equivariance", {})
    if eq:
        print(f"  latent equivariance    residual {np.degrees(eq['angle_err_rad']):6.2f}° "
              f"of lander angle")
    inv = rep.get("invariance", {})
    if inv:
        print(f"  z_inv drift across a scene's variants: {inv['within_scene_std']:.4f} "
              f"vs {inv['between_scene_std']:.4f} between scenes "
              f"(ratio {inv['ratio']:.3f}, lower is better)")
    cd = rep.get("cross_decode", {})
    if cd:
        print(f"  counterfactual silhouette IoU {cd['cross_iou']:.3f}")
        print(f"    anchors: do-nothing {cd['truth_no_rotate_iou']:.3f} (ground truth, "
              f"model-free)  ..  decoder ceiling {cd['recon_iou']:.3f}")
        print(f"    rotation credit {cd['rotation_credit']:.1%} of that span; "
              f"vs the source frame it scores {cd['cross_iou_vs_source']:.3f} "
              f"(lower = it really moved)")
