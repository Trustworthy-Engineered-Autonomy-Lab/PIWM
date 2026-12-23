#!/usr/bin/env python3
"""
Aadesh-style direct gradient correction on Cade's frozen SpatialLanderAE.

What this script does
---------------------
- NO diffusion / denoising / random re-noising.
- Freezes the spatial autoencoder weights.
- Freezes the requested physical pose (x, y, theta).
- Optimizes ONLY the spatial appearance grid using direct gradient descent.
- Uses Cade's differentiable x/y + axis-theta + transformed-source-shape objective.
- Uses true future RGB/state ONLY for evaluation, never for optimization.
- Refuses to evaluate caches whose source files are not from Aadesh by default.

Expected dependencies live in Cade's HiPerGator directory:
    /blue/iruchkin/liammcglothlin/piwm_diffusion

Override that import location with:
    export PIWM_CADE_ROOT=/path/to/piwm_diffusion

This is an experiment script, not a replacement for Cade's original files.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

CADE_ROOT = Path(
    os.environ.get(
        "PIWM_CADE_ROOT",
        "/blue/iruchkin/liammcglothlin/piwm_diffusion",
    )
).resolve()

if str(CADE_ROOT) not in sys.path:
    sys.path.insert(0, str(CADE_ROOT))

import spatial_ae_diffusion as base
from spatial_diffusion_data import file_hash, load_episodes, physical_pose
from train_lander_spatial_ae import hard_mask, soft_mask_log

EXPECTED_X = np.array([0.01558235, -0.99001140])
EXPECTED_Y = np.array([-0.02103094, 1.40286245])


def coordinates(mask):
    h, w = mask.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=mask.device, dtype=mask.dtype),
        torch.arange(w, device=mask.device, dtype=mask.dtype),
        indexing="ij",
    )
    return x, y


def mask_stats(mask):
    x, y = coordinates(mask)
    mass = mask.sum((-2, -1)).clamp_min(1e-8)
    cx = (mask * x).sum((-2, -1)) / mass
    cy = (mask * y).sum((-2, -1)) / mass
    dx, dy = x - cx[:, None, None], y - cy[:, None, None]
    xx = (mask * dx.square()).sum((-2, -1)) / mass
    yy = (mask * dy.square()).sum((-2, -1)) / mass
    xy = (mask * dx * dy).sum((-2, -1)) / mass
    return mass, cx, cy, xx, yy, xy


def shape_terms(mask, target):
    dims = (-2, -1)
    area = target.sum(dims).clamp_min(1.0)
    dice = 1 - (2 * (mask * target).sum(dims) + 1) / (
        mask.sum(dims) + area + 1
    )
    missing = (target * (1 - mask)).sum(dims) / area
    excess = ((1 - target) * mask).sum(dims) / area
    edge = mask.new_zeros(len(mask))
    for dim in (-2, -1):
        pd, td = torch.diff(mask, dim=dim), torch.diff(target, dim=dim)
        edge = edge + (pd - td).abs().sum(dims) / (td.abs().sum(dims) + 1)
    return dice + missing + 0.35 * excess + 0.25 * edge, dice


def guidance_terms(image, pose, target, coef_x, coef_y, a):
    """Cade's differentiable x/y + axis-theta + source-shape objective."""
    mask = soft_mask_log(image, a.temperature).exp()
    mass, cx, cy, xx, yy, xy = mask_stats(mask)

    x = coef_x[0] * cx + coef_x[1]
    y = coef_y[0] * cy + coef_y[1]
    xy_loss = ((x - pose[:, 0]) / 0.06).square() + (
        (y - pose[:, 1]) / 0.10
    ).square()

    # Axis-only theta, invariant to theta + pi.
    q = torch.stack((xx - yy, 2 * xy), -1)
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    desired = torch.stack(
        (torch.cos(2 * pose[:, 2]), -torch.sin(2 * pose[:, 2])), -1
    )
    axis = 1 - (q * desired).sum(-1)

    shape = mask.new_zeros(len(mask))
    dice = mask.new_zeros(len(mask))
    if target is not None:
        shape, dice = shape_terms(mask, target)

    total = xy_loss + a.theta_weight * axis + a.shape_weight * shape
    return total.mean(), {
        "xy": xy_loss.mean(),
        "axis": axis.mean(),
        "shape": shape.mean(),
        "dice": dice.mean(),
        "mass": mass.mean(),
    }


@torch.no_grad()
def make_shape_target(
    source_rgb, source_theta, requested_pose, coef_x, coef_y, dev
):
    """Rigid transformed source silhouette. No future RGB is used."""
    mask = hard_mask(source_rgb)
    ys, xs = np.where(mask)
    meta = dict(enabled=False, source_pixels=int(len(xs)))

    if len(xs) < 20:
        return None, dict(meta, reason="source_not_detectable")

    h, w = mask.shape
    if (
        xs.min() == 0
        or xs.max() == w - 1
        or ys.min() == 0
        or ys.max() == h - 1
    ):
        return None, dict(meta, reason="source_clipped")

    if not np.isfinite(source_theta) or not torch.isfinite(requested_pose).all():
        return None, dict(meta, reason="nonfinite_pose")

    tensor = torch.as_tensor(mask, device=dev, dtype=torch.float32)[None]
    target_cx = (requested_pose[0, 0] - coef_x[1]) / coef_x[0]
    target_cy = (requested_pose[0, 1] - coef_y[1]) / coef_y[0]

    delta = requested_pose[0, 2] - float(source_theta)
    c, s = torch.cos(delta), torch.sin(delta)
    x, y = coordinates(tensor)
    dx, dy = x - target_cx, y - target_cy

    sx = c * dx - s * dy + float(xs.mean())
    sy = s * dx + c * dy + float(ys.mean())

    grid = torch.stack(
        (2 * (sx + 0.5) / w - 1, 2 * (sy + 0.5) / h - 1), -1
    )[None]

    warped = F.grid_sample(
        tensor[:, None],
        grid,
        align_corners=False,
        mode="bilinear",
        padding_mode="zeros",
    )[:, 0]

    retained = float(warped.sum()) / len(xs)
    meta.update(
        target_mass=float(warped.sum()), retained_fraction=retained
    )

    if warped.sum() < 20 or retained < 0.8:
        return None, dict(meta, reason="target_mostly_outside_frame")

    return warped.detach(), dict(meta, enabled=True, reason="valid")


def selection_key(metrics):
    """Select only from requested-pose metrics, never true-future information."""
    errors = [metrics[k] for k in ("x_err", "y_err", "theta_err")]
    if any(v is None for v in errors):
        return (1, float("inf"))
    x, y, theta = errors
    return (int(not metrics["all_ok"]), x / 0.06 + y / 0.10 + theta / 0.30)


def direct_gd_step(z, ae, pose, target, coef_x, coef_y, a):
    """
    One direct gradient-descent step on the appearance grid only.

    This is intentionally NOT diffusion guidance:
        z <- z - lr * dL/dz
    """
    z_req = z.detach().requires_grad_(True)
    image = base.decode(ae, pose, z_req)
    loss, parts = guidance_terms(
        image, pose, target, coef_x, coef_y, a
    )

    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite direct-GD loss")

    grad = torch.autograd.grad(loss, z_req)[0]
    if not torch.isfinite(grad).all():
        raise RuntimeError("Nonfinite direct-GD gradient")

    update = a.gd_lr * grad

    if a.max_update_rms > 0:
        rms = update.square().mean((1, 2, 3), keepdim=True).sqrt()
        update = update * (
            a.max_update_rms / rms.clamp_min(1e-12)
        ).clamp(max=1)

    candidate = (z_req - update).detach()

    if a.clip_grid > 0:
        candidate = candidate.clamp(-a.clip_grid, a.clip_grid)

    return candidate, float(loss.detach()), {
        k: float(v.detach()) for k, v in parts.items()
    }


def summarize(records):
    output = {}
    for group in ("all_pairs", "future_detectable"):
        subset = (
            records
            if group == "all_pairs"
            else [r for r in records if r["future_detectable"]]
        )
        result = {}

        variants = {
            "initial": [(r["history"][0], r) for r in subset],
            "final": [(r["history"][-1], r) for r in subset],
            "selected": [
                (r["history"][r["selected_index"]], r) for r in subset
            ],
            "real_future": [(r["real_future"], r) for r in subset],
            "future_ae": [(r["future_ae"], r) for r in subset],
            "pose_swap": [(r["pose_swap"], r) for r in subset],
        }

        for name, entries in variants.items():
            metrics = [h["requested"] if "requested" in h else h for h, _ in entries]
            n = len(metrics)
            row = dict(n=n)

            for key in ("xy_ok", "theta_ok", "all_ok"):
                row[key] = sum(m[key] for m in metrics)
                row[key + "_rate"] = row[key] / n if n else None

            for key in (
                "x_err",
                "y_err",
                "theta_err",
                "future_mask_iou",
                "components",
                "largest_fraction",
            ):
                values = [m[key] for m in metrics if m[key] is not None]
                row[key + "_finite"] = len(values)
                row[key + "_mean"] = (
                    float(np.mean(values)) if values else None
                )

            if name in ("initial", "final", "selected"):
                drifts = [
                    h.get("appearance_rms_from_initial")
                    for h, _ in entries
                    if h.get("appearance_rms_from_initial") is not None
                ]
                row["appearance_rms_from_initial_mean"] = (
                    float(np.mean(drifts)) if drifts else None
                )

            result[name] = row

        output[group] = result

    return output


def validate_aadesh_cache(data):
    """
    Hard safety check for Anish's experiments:
    every raw source path must come from Aadesh's shared tree.
    """
    paths = [str(info["path"]) for info in data["files"]]
    bad = [p for p in paths if "a.toshniwal" not in p]
    if bad:
        preview = "\n".join(bad[:5])
        raise RuntimeError(
            "Refusing to evaluate a non-Aadesh cache. "
            "Expected every raw source path to contain 'a.toshniwal'.\n"
            f"Examples that failed:\n{preview}"
        )


def run(a):
    import constraint_checker as checker_module

    checker = checker_module.constraint_checker
    coef_x = np.asarray(checker_module.COEF_X, dtype=float)
    coef_y = np.asarray(checker_module.COEF_Y, dtype=float)

    if not np.allclose(coef_x, EXPECTED_X, atol=1e-7, rtol=0):
        raise ValueError(
            f"Unexpected X calibration {coef_x}; expected {EXPECTED_X}"
        )
    if not np.allclose(coef_y, EXPECTED_Y, atol=1e-7, rtol=0):
        raise ValueError(
            f"Unexpected Y calibration {coef_y}; expected {EXPECTED_Y}"
        )

    base.seed_all(a.seed)
    torch.use_deterministic_algorithms(True)

    dev = base.device()
    out = Path(a.out).resolve()

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a fresh --out directory: {out}")
    (out / "images").mkdir(parents=True, exist_ok=True)

    manifest = base.cache_manifest(a.cache)
    base.verify_cache_files(a.cache, manifest, (a.split,))

    ae_hash = file_hash(Path(a.ae_checkpoint))
    ae, ae_info = base.load_ae(a.ae_checkpoint, dev, ae_hash)
    ae.eval().requires_grad_(False)

    data = base.CachedPairs(
        Path(a.cache) / f"{a.split}.pt", ae_info["sha256"]
    ).data

    if not a.allow_other_data:
        validate_aadesh_cache(data)

    dynamics = None
    if a.pose_mode == "dynamics":
        if data["horizon"] != 2 or data["pose_columns"] != [0, 1, 4]:
            raise ValueError(
                "Two-state dynamics requires horizon=2 and pose columns 0,1,4"
            )
        dynamics = base.load_dynamics(
            a.dynamics_checkpoint, a.project, dev
        )

    ids = np.arange(len(data["source"]))
    if a.max_pairs and len(ids) > a.max_pairs:
        ids = np.sort(
            np.random.default_rng(a.seed).choice(
                len(ids), a.max_pairs, replace=False
            )
        )

    config = {
        "settings": vars(a),
        "cade_root": str(CADE_ROOT),
        "ae": ae_info,
        "pairs": len(ids),
        "coef_x": coef_x.tolist(),
        "coef_y": coef_y.tolist(),
        "script_sha256": file_hash(__file__),
        "method": (
            "Pure direct gradient descent on frozen spatial appearance grid; "
            "no diffusion, no denoising, no noise injection."
        ),
        "objective": (
            "calibrated xy + axis-only theta + transformed SOURCE mask"
        ),
        "selection": (
            "requested-pose hard-checker metrics only; "
            "no true-future information"
        ),
        "data_policy": (
            "Aadesh-only enforced"
            if not a.allow_other_data
            else "other data explicitly allowed"
        ),
    }

    if dynamics is not None:
        config["dynamics_sha256"] = file_hash(a.dynamics_checkpoint)

    base.write_json(out / "config.json", config)
    print(json.dumps(config, indent=2), flush=True)

    records = []
    episodes = None
    cached_path = None

    eval_steps = set(range(0, a.gd_steps + 1, a.eval_every))
    eval_steps.add(a.gd_steps)

    for number, i in enumerate(ids, 1):
        b = {
            k: data[k][i : i + 1].to(dev)
            for k in (
                "source",
                "source_pose",
                "future_pose",
                "context_raw",
                "actions",
            )
        }

        archive, episode, frame = map(
            int, data["identity"][i].tolist()
        )
        path = data["files"][archive]["path"]

        if path != cached_path:
            if file_hash(path) != data["files"][archive]["sha256"]:
                raise ValueError(f"Trajectory changed: {path}")
            episodes, cached_path = load_episodes(path), path

        source_rgb = (
            episodes[episode][0][frame].astype(np.float32) / 255.0
        )
        source_true_pose = physical_pose(
            episodes[episode][1][frame : frame + 1],
            data["pose_columns"],
            data["xy_scales"],
            data["xy_offsets"],
        )[0]

        with torch.no_grad():
            if dynamics is None:
                pose = b["future_pose"].clone()
            else:
                prediction = dynamics(
                    b["context_raw"][:, 0],
                    b["context_raw"][:, 1],
                    b["actions"][:, 1].long(),
                )
                pose = torch.from_numpy(
                    physical_pose(
                        prediction.cpu().numpy(),
                        data["pose_columns"],
                        data["xy_scales"],
                        data["xy_offsets"],
                    )
                ).to(dev)

            if not torch.isfinite(pose).all():
                raise RuntimeError("Nonfinite requested pose")

        target, shape_meta = make_shape_target(
            source_rgb,
            source_true_pose[2],
            pose,
            coef_x,
            coef_y,
            dev,
        )

        # Direct-GD starts from the SOURCE spatial appearance grid.
        initial = b["source"].detach().clone()
        current = initial.clone()

        future_rgb = (
            data["future_rgb"][i].numpy().astype(np.float32) / 255.0
        )
        true_pose = data["future_pose"][i].numpy()
        requested = pose[0].cpu().numpy()

        def measurement(image):
            return {
                "true_future": base.image_metrics(
                    image, true_pose, future_rgb, checker
                ),
                "requested": base.image_metrics(
                    image, requested, future_rgb, checker
                ),
            }

        fm = hard_mask(future_rgb)

        record = {
            "path": path,
            "episode": episode,
            "source_frame": frame,
            "future_frame": frame + data["horizon"],
            "true_future_pose": true_pose.tolist(),
            "requested_pose": requested.tolist(),
            "future_detectable": bool(fm.sum() >= 20),
            "shape_target": shape_meta,
            "history": [],
            "selected_index": 0,
        }

        keep = number <= a.save_n

        with torch.no_grad():
            source_ae = base.decode(
                ae, b["source_pose"], b["source"]
            )[0]
            pose_swap = base.decode(ae, pose, b["source"])[0]
            future_ae = base.decode(
                ae,
                data["future_encoded_pose"][i : i + 1].to(dev),
                data["future"][i : i + 1].to(dev),
            )[0]
            initial_rgb = base.decode(ae, pose, initial)[0]

        record["real_future"] = measurement(future_rgb)["requested"]
        record["future_ae"] = measurement(future_ae)["requested"]
        record["pose_swap"] = measurement(pose_swap)["requested"]

        best_key = None
        best_image = None

        def record_step(step, z, soft_loss=None, soft_parts=None):
            nonlocal best_key, best_image
            with torch.no_grad():
                image = base.decode(ae, pose, z)[0]

            entry = measurement(image)
            entry["step"] = step
            entry["soft_loss"] = soft_loss
            entry["soft_parts"] = soft_parts
            entry["appearance_rms_from_initial"] = float(
                (z - initial).square().mean().sqrt()
            )

            record["history"].append(entry)
            key = selection_key(entry["requested"])

            if best_key is None or key < best_key:
                best_key = key
                record["selected_index"] = len(record["history"]) - 1
                if keep:
                    best_image = image.detach().cpu()

            return image.detach().cpu() if keep else None

        first_image = record_step(0, current)

        saved_panels = []
        saved_titles = []

        if keep:
            saved_panels.extend(
                [
                    source_rgb,
                    source_ae.cpu(),
                    future_rgb,
                    future_ae.cpu(),
                    pose_swap.cpu(),
                    first_image,
                ]
            )
            saved_titles.extend(
                [
                    "Real source",
                    "Source spatial AE",
                    "Real future (evaluation only)",
                    "Future spatial AE (evaluation only)",
                    "Source grid + requested pose",
                    "Direct GD step 0",
                ]
            )

        last_soft_loss = None
        last_soft_parts = None

        for step in range(1, a.gd_steps + 1):
            current, last_soft_loss, last_soft_parts = direct_gd_step(
                current,
                ae,
                pose,
                target,
                coef_x,
                coef_y,
                a,
            )

            if step in eval_steps:
                image = record_step(
                    step,
                    current,
                    last_soft_loss,
                    last_soft_parts,
                )

                if keep and step in a.panel_steps:
                    saved_panels.append(image)
                    req = record["history"][-1]["requested"]
                    saved_titles.append(
                        f"Direct GD step {step}\n"
                        f'xy={req["xy_ok"]} theta={req["theta_ok"]}'
                    )

        if keep:
            saved_panels.append(best_image)
            selected = record["history"][record["selected_index"]]
            saved_titles.append(
                f'Direct GD selected step {selected["step"]}'
            )

            base.render_panel(
                out / "images" / f"pair_{number:05d}.png",
                saved_panels,
                saved_titles,
            )

            if target is not None:
                target_rgb = (
                    target[0, :, :, None]
                    .expand(-1, -1, 3)
                    .cpu()
                    .numpy()
                )
                base.render_panel(
                    out / "images" / f"target_{number:05d}.png",
                    [source_rgb, target_rgb],
                    [
                        "Observed source",
                        "Transformed source mask (guidance target)",
                    ],
                )

        records.append(record)

        if number % 10 == 0 or number == len(ids):
            base.write_json(out / "measurements.json", records)
            base.write_json(out / "summary.json", summarize(records))
            print(
                f"Evaluated {number}/{len(ids)}; "
                f'source shape: {shape_meta["reason"]}',
                flush=True,
            )

    assert all(p.grad is None for p in ae.parameters())

    summary = summarize(records)

    for group, variants in summary.items():
        print(f"\n{group} | requested pose | missing outputs fail")
        for name, r in variants.items():
            print(
                f'{name}: x/y={r["xy_ok"]}/{r["n"]} '
                f'({100*r["xy_ok_rate"]:.1f}%) '
                f'theta={r["theta_ok"]}/{r["n"]} '
                f'({100*r["theta_ok_rate"]:.1f}%) '
                f'all={r["all_ok"]}/{r["n"]} '
                f'({100*r["all_ok_rate"]:.1f}%) '
                f'future IoU={r["future_mask_iou_mean"]:.4f}',
                flush=True,
            )

    with zipfile.ZipFile(
        out / "comparisons.zip", "w", zipfile.ZIP_DEFLATED
    ) as zf:
        for p in sorted((out / "images").glob("*.png")):
            zf.write(p, p.relative_to(out))

    print(
        f"\nFinished: {out}\n"
        f"Summary: {out / 'summary.json'}\n"
        f"Images: {out / 'comparisons.zip'}",
        flush=True,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "--ae-checkpoint",
        required=True,
        help="SpatialLanderAE checkpoint to freeze.",
    )
    p.add_argument(
        "--cache",
        required=True,
        help="Cached spatial-pair dataset containing val.pt/test.pt.",
    )
    p.add_argument(
        "--dynamics-checkpoint",
        default=(
            "/blue/iruchkin/liammcglothlin/piwm_diffusion/"
            "PIWM/dynamic/checkpoints/dynamics_discrete/best.pt"
        ),
    )
    p.add_argument(
        "--project",
        default="/blue/iruchkin/liammcglothlin/piwm_diffusion",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument(
        "--pose-mode",
        choices=["oracle", "dynamics"],
        default="dynamics",
    )

    p.add_argument("--max-pairs", type=int, default=400)
    p.add_argument("--save-n", type=int, default=40)

    # Aadesh-style direct GD.
    p.add_argument("--gd-steps", type=int, default=100)
    p.add_argument("--gd-lr", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=5)

    # Cade objective weights.
    p.add_argument("--theta-weight", type=float, default=0.02)
    p.add_argument("--shape-weight", type=float, default=0.10)
    p.add_argument("--temperature", type=float, default=0.02)

    # Optional safeguards; 0 disables.
    p.add_argument("--max-update-rms", type=float, default=0.0)
    p.add_argument("--clip-grid", type=float, default=0.0)

    p.add_argument(
        "--panel-steps",
        nargs="*",
        type=int,
        default=[25, 50, 100],
    )
    p.add_argument("--seed", type=int, default=42)

    # Off by default on purpose: Anish's experiment should stay Aadesh-only.
    p.add_argument(
        "--allow-other-data",
        action="store_true",
        help=(
            "Disable the Aadesh-only cache check. "
            "Do NOT use this for Anish's official experiment."
        ),
    )

    return p


def main():
    a = parser().parse_args()

    if a.gd_steps < 1:
        raise SystemExit("--gd-steps must be >= 1")
    if a.gd_lr <= 0:
        raise SystemExit("--gd-lr must be > 0")
    if a.eval_every < 1:
        raise SystemExit("--eval-every must be >= 1")
    if min(
        a.max_pairs,
        a.save_n,
        a.theta_weight,
        a.shape_weight,
        a.temperature,
        a.max_update_rms,
        a.clip_grid,
    ) < 0:
        raise SystemExit("Counts/weights must be nonnegative")

    run(a)


if __name__ == "__main__":
    main()
