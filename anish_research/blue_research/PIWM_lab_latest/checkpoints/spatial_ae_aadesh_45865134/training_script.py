#!/usr/bin/env python3
"""
Train Cade's SpatialLanderAE architecture directly on Aadesh's LunarLander
trajectory files.

Key experiment choices
----------------------
- Uses ONLY trajectory files under Aadesh's data root by default.
- Reads raw trajectory key "image" with shape (T,96,128,3).
- Supervises pose with raw state columns [0,1,4] = x,y,theta.
- Splits by trajectory file, not by frame, to avoid train/validation leakage.
- Each trajectory contributes one randomly sampled frame per training epoch.
- Validation uses one fixed deterministic frame per trajectory.
- No diffusion and no background loss.
- Trains Cade's 16 x 6 x 8 spatial appearance representation from scratch.

This script imports the architecture and loss helpers from the lab's
spatial_ae/train_lander_spatial_ae.py, but does not use its Ajitesh dataset,
split, or warm-start checkpoints.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import Dataset, DataLoader

# Allow running from PIWM_lab_latest root.
HERE = Path(__file__).resolve().parent
SPATIAL_DIR = HERE / "spatial_ae"
if not SPATIAL_DIR.is_dir():
    raise RuntimeError(
        f"Expected {SPATIAL_DIR}. Put this script in the PIWM_lab_latest root."
    )
sys.path.insert(0, str(SPATIAL_DIR))

from train_lander_spatial_ae import (  # noqa: E402
    SpatialLanderAE,
    hard_mask,
    mask_metadata,
    loss_terms,
    objective_spatial,
    save_spatial,
    seed_all,
    seed_worker,
    to_device,
)

DEFAULT_DATA_ROOT = (
    "/blue/iruchkin/a.toshniwal/tea_lab/tea_lab/PIWM/"
    "dynamic/data/lunar/lunar_discrete/train"
)


def sha256_text(lines):
    h = hashlib.sha256()
    for line in lines:
        h.update(str(line).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def discover_trajectories(root):
    root = Path(root).resolve()
    files = sorted(root.glob("shard_*/traj_*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No shard_*/traj_*.npz files found under {root}"
        )

    # Hard safety rule for this experiment.
    if "a.toshniwal" not in str(root):
        raise RuntimeError(
            "Refusing non-Aadesh data root. "
            "Expected a path containing 'a.toshniwal'."
        )
    return files


def inspect_trajectory(path):
    with np.load(path, allow_pickle=False) as z:
        required = {"image", "state"}
        missing = required.difference(z.files)
        if missing:
            raise ValueError(f"{path}: missing keys {sorted(missing)}")

        image = z["image"]
        state = z["state"]

        if image.ndim != 4 or image.shape[1:] != (96, 128, 3):
            raise ValueError(
                f"{path}: expected image (T,96,128,3), got {image.shape}"
            )
        if image.dtype != np.uint8:
            raise ValueError(
                f"{path}: expected uint8 images, got {image.dtype}"
            )
        if state.ndim != 2 or state.shape[0] != image.shape[0]:
            raise ValueError(
                f"{path}: incompatible state shape {state.shape}"
            )
        if state.shape[1] <= 4:
            raise ValueError(
                f"{path}: need state columns 0,1,4; got {state.shape}"
            )
        if image.shape[0] < 1:
            raise ValueError(f"{path}: empty trajectory")


def split_files(files, val_fraction, seed, max_trajectories):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(files))
    rng.shuffle(indices)

    if max_trajectories and max_trajectories < len(indices):
        indices = indices[:max_trajectories]

    selected = [files[int(i)] for i in indices]
    n_val = max(1, int(round(len(selected) * val_fraction)))
    if n_val >= len(selected):
        raise ValueError("Need at least one train and one validation trajectory.")

    val = selected[:n_val]
    train = selected[n_val:]
    return sorted(train), sorted(val)


class AadeshTrajectoryFrames(Dataset):
    """
    One dataset item = one trajectory.

    Training:
      chooses a random frame each time the trajectory is requested.

    Validation:
      chooses one fixed deterministic frame based on path hash.
    """

    def __init__(
        self,
        files,
        training,
        crop_size=32,
        near_threshold=0.65,
        min_pixels=20,
        state_cols=(0, 1, 4),
        seed=42,
    ):
        self.files = [Path(p) for p in files]
        self.training = bool(training)
        self.crop_size = int(crop_size)
        self.near_threshold = float(near_threshold)
        self.min_pixels = int(min_pixels)
        self.state_cols = tuple(int(x) for x in state_cols)
        self.seed = int(seed)

    def __len__(self):
        return len(self.files)

    def _frame_index(self, path, length):
        if self.training:
            # Each DataLoader worker has an independently seeded NumPy RNG.
            return int(np.random.randint(0, length))

        digest = hashlib.sha256(
            (str(path) + f":{self.seed}").encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "little") % length

    def __getitem__(self, index):
        path = self.files[index]

        with np.load(path, allow_pickle=False) as z:
            images = z["image"]
            states = z["state"]
            frame = self._frame_index(path, len(images))

            im = images[frame].astype(np.float32) / 255.0
            state = states[frame, list(self.state_cols)].astype(np.float32)

        if not np.isfinite(im).all() or not np.isfinite(state).all():
            raise RuntimeError(
                f"Non-finite values: {path}, frame {frame}"
            )

        mask = hard_mask(im)
        meta = mask_metadata(
            mask,
            crop_size=self.crop_size,
            threshold=self.near_threshold,
            min_pixels=self.min_pixels,
        )

        x0, y0, s = meta["x0"], meta["y0"], self.crop_size
        crop = mask[y0 : y0 + s, x0 : x0 + s]
        boundary = crop & ~binary_erosion(crop)

        if boundary.any():
            dist = distance_transform_edt(~boundary).astype(np.float32)
        else:
            dist = np.zeros_like(crop, dtype=np.float32)

        return {
            "image": torch.from_numpy(im).permute(2, 0, 1),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "distance": torch.from_numpy(dist),
            "x0": x0,
            "y0": y0,
            "near": meta["near"],
            "valid": meta["valid"],
            "state": torch.from_numpy(state),
            "trajectory_index": index,
            "frame_index": frame,
        }


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()

    sums = {
        "total": 0.0,
        "reconstruction": 0.0,
        "physical": 0.0,
        "hard_iou": 0.0,
        "latent_x_mae": 0.0,
        "latent_y_mae": 0.0,
        "latent_theta_circular_mae": 0.0,
    }
    valid_iou = 0
    count = 0

    for cpu in loader:
        batch = to_device(cpu, device)
        pred, latent = model(batch["image"])
        terms = objective_spatial(model, batch, args)

        b = len(batch["image"])
        count += b

        for key in ("total", "reconstruction", "physical"):
            sums[key] += float(terms[key].mean()) * b

        err = latent[:, :3] - batch["state"]
        sums["latent_x_mae"] += float(err[:, 0].abs().sum())
        sums["latent_y_mae"] += float(err[:, 1].abs().sum())

        theta_err = torch.atan2(
            torch.sin(err[:, 2]), torch.cos(err[:, 2])
        ).abs()
        sums["latent_theta_circular_mae"] += float(theta_err.sum())

        pred_np = pred.permute(0, 2, 3, 1).cpu().numpy()
        target_np = (
            batch["image"].permute(0, 2, 3, 1).cpu().numpy()
        )
        valid_np = batch["valid"].cpu().numpy().astype(bool)

        for j in range(b):
            if not valid_np[j]:
                continue
            pm = hard_mask(pred_np[j])
            tm = hard_mask(target_np[j])
            union = (pm | tm).sum()
            if union:
                sums["hard_iou"] += float((pm & tm).sum() / union)
                valid_iou += 1

    if not count:
        raise RuntimeError("Empty validation loader.")

    result = {
        "count": count,
        "valid_iou_count": valid_iou,
        "total": sums["total"] / count,
        "reconstruction": sums["reconstruction"] / count,
        "physical": sums["physical"] / count,
        "hard_iou": (
            sums["hard_iou"] / valid_iou if valid_iou else None
        ),
        "latent_x_mae": sums["latent_x_mae"] / count,
        "latent_y_mae": sums["latent_y_mae"] / count,
        "latent_theta_circular_mae": (
            sums["latent_theta_circular_mae"] / count
        ),
    }
    return result


@torch.no_grad()
def save_preview(model, dataset, device, path, n=12):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    n = min(n, len(dataset))
    if n <= 0:
        return

    fig, axes = plt.subplots(
        n,
        2,
        figsize=(6, 2.6 * n),
        squeeze=False,
    )

    for row in range(n):
        item = dataset[row]
        image = item["image"][None].to(device)
        pred, _ = model(image)

        real = image[0].permute(1, 2, 0).cpu().numpy()
        recon = pred[0].permute(1, 2, 0).cpu().numpy()

        axes[row, 0].imshow(real, interpolation="nearest")
        axes[row, 0].set_title(
            f"Real | traj {row} frame {item['frame_index']}"
        )
        axes[row, 1].imshow(recon, interpolation="nearest")
        axes[row, 1].set_title("Spatial AE reconstruction")

        for ax in axes[row]:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--out", required=True)

    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    # 0 = all 29,984 trajectories.
    p.add_argument(
        "--max-trajectories",
        type=int,
        default=5000,
        help="0 means use all trajectories.",
    )
    p.add_argument("--val-fraction", type=float, default=0.10)

    # Cade architecture.
    p.add_argument("--appearance-channels", type=int, default=16)

    # Aadesh raw state: x, y, theta.
    p.add_argument(
        "--state-cols",
        type=int,
        nargs=3,
        default=[0, 1, 4],
    )

    # Cade reconstruction/state objective defaults.
    p.add_argument("--state-weight", type=float, default=1.0)
    p.add_argument("--crop-size", type=int, default=32)
    p.add_argument("--min-pixels", type=int, default=20)
    p.add_argument("--near-threshold", type=float, default=0.65)
    p.add_argument("--near-weight", type=float, default=5.0)
    p.add_argument("--temperature", type=float, default=0.02)
    p.add_argument("--global-weight", type=float, default=1.0)
    p.add_argument("--rgb-weight", type=float, default=0.1)
    p.add_argument("--mask-bce-weight", type=float, default=1.0)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--boundary-weight", type=float, default=1.0)
    p.add_argument("--moment-weight", type=float, default=0.2)

    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--preview-n", type=int, default=12)

    args = p.parse_args()

    if args.epochs < 1:
        p.error("--epochs must be >= 1")
    if args.batch_size < 1:
        p.error("--batch-size must be >= 1")
    if args.workers < 0:
        p.error("--workers must be >= 0")
    if args.lr <= 0:
        p.error("--lr must be > 0")
    if not 0 < args.val_fraction < 0.5:
        p.error("--val-fraction must be between 0 and 0.5")
    if args.max_trajectories < 0:
        p.error("--max-trajectories must be >= 0")
    if args.state_cols != [0, 1, 4]:
        p.error(
            "For this Aadesh experiment use --state-cols 0 1 4."
        )

    seed_all(args.seed)

    root = Path(args.out).resolve()
    if root.exists():
        p.error(
            f"Output already exists: {root}. "
            "Use a fresh directory."
        )
    root.mkdir(parents=True)

    all_files = discover_trajectories(args.data_root)

    # Validate representative files before allocating a GPU job.
    for path in (
        all_files[0],
        all_files[len(all_files) // 2],
        all_files[-1],
    ):
        inspect_trajectory(path)

    max_traj = (
        args.max_trajectories if args.max_trajectories else None
    )
    train_files, val_files = split_files(
        all_files,
        args.val_fraction,
        args.seed,
        max_traj,
    )

    (root / "train_files.txt").write_text(
        "\n".join(map(str, train_files)) + "\n"
    )
    (root / "val_files.txt").write_text(
        "\n".join(map(str, val_files)) + "\n"
    )

    settings = {
        **vars(args),
        "data_root_resolved": str(Path(args.data_root).resolve()),
        "discovered_trajectories": len(all_files),
        "train_trajectories": len(train_files),
        "validation_trajectories": len(val_files),
        "train_manifest_sha256": sha256_text(train_files),
        "val_manifest_sha256": sha256_text(val_files),
        "architecture": "SpatialLanderAE",
        "appearance_shape": [args.appearance_channels, 6, 8],
        "pose_columns": [0, 1, 4],
        "training_note": (
            "One random frame per training trajectory per epoch; "
            "one deterministic frame per validation trajectory. "
            "Train/validation split is by trajectory."
        ),
        "warm_start": False,
        "diffusion": False,
        "background_loss": False,
    }
    write_json(root / "settings.json", settings)
    shutil.copy2(__file__, root / "training_script.py")

    print(json.dumps(settings, indent=2), flush=True)

    train_ds = AadeshTrajectoryFrames(
        train_files,
        training=True,
        crop_size=args.crop_size,
        near_threshold=args.near_threshold,
        min_pixels=args.min_pixels,
        state_cols=args.state_cols,
        seed=args.seed,
    )
    val_ds = AadeshTrajectoryFrames(
        val_files,
        training=False,
        crop_size=args.crop_size,
        near_threshold=args.near_threshold,
        min_pixels=args.min_pixels,
        state_cols=args.state_cols,
        seed=args.seed,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}", flush=True)

    model = SpatialLanderAE(
        args.appearance_channels
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )

    print(
        f"Spatial AE parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    print(
        "Training from scratch on Aadesh data only; "
        "no Ajitesh warm start/checkpoint.",
        flush=True,
    )

    best_iou = -1.0
    best_loss = float("inf")
    history = []

    initial = evaluate(model, val_loader, device, args)
    print(
        f"Epoch 0 | val loss={initial['total']:.5f} "
        f"IoU={initial['hard_iou']} "
        f"x_mae={initial['latent_x_mae']:.5f} "
        f"y_mae={initial['latent_y_mae']:.5f} "
        f"theta_mae={initial['latent_theta_circular_mae']:.5f}",
        flush=True,
    )
    save_spatial(
        root / "initial.pt",
        model,
        optimizer,
        0,
        initial,
        args,
    )
    save_preview(
        model,
        val_ds,
        device,
        root / "preview_epoch_00.png",
        args.preview_n,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()

        sums = {
            "total": 0.0,
            "reconstruction": 0.0,
            "physical": 0.0,
        }
        seen = 0

        for step, cpu in enumerate(train_loader, 1):
            batch = to_device(cpu, device)
            terms = objective_spatial(model, batch, args)

            weights = torch.where(
                batch["near"],
                torch.tensor(
                    args.near_weight,
                    device=device,
                    dtype=terms["total"].dtype,
                ),
                torch.tensor(
                    1.0,
                    device=device,
                    dtype=terms["total"].dtype,
                ),
            )

            loss = (terms["total"] * weights).mean()

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}, "
                    f"batch {step}"
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()

            n = len(batch["image"])
            seen += n
            for key in sums:
                sums[key] += (
                    float(terms[key].detach().mean()) * n
                )

            if step % 100 == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} "
                    f"batch {step}/{len(train_loader)} "
                    f"loss={loss.item():.5f}",
                    flush=True,
                )

        train_metrics = {
            k: v / seen for k, v in sums.items()
        }
        val_metrics = evaluate(
            model, val_loader, device, args
        )

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
        }
        history.append(row)
        write_json(root / "history.json", history)

        iou = (
            val_metrics["hard_iou"]
            if val_metrics["hard_iou"] is not None
            else -1.0
        )

        print(
            f"Epoch {epoch} | "
            f"train={train_metrics['total']:.5f} "
            f"val={val_metrics['total']:.5f} "
            f"IoU={iou:.4f} "
            f"x_mae={val_metrics['latent_x_mae']:.5f} "
            f"y_mae={val_metrics['latent_y_mae']:.5f} "
            f"theta_mae="
            f"{val_metrics['latent_theta_circular_mae']:.5f}",
            flush=True,
        )

        save_spatial(
            root / "last.pt",
            model,
            optimizer,
            epoch,
            val_metrics,
            args,
        )

        if iou > best_iou:
            best_iou = iou
            save_spatial(
                root / "best_iou.pt",
                model,
                optimizer,
                epoch,
                val_metrics,
                args,
            )

        if val_metrics["total"] < best_loss:
            best_loss = val_metrics["total"]
            save_spatial(
                root / "best_loss.pt",
                model,
                optimizer,
                epoch,
                val_metrics,
                args,
            )

        if (
            epoch % args.save_every == 0
            or epoch == args.epochs
        ):
            save_spatial(
                root / f"epoch_{epoch:02d}.pt",
                model,
                optimizer,
                epoch,
                val_metrics,
                args,
            )
            save_preview(
                model,
                val_ds,
                device,
                root / f"preview_epoch_{epoch:02d}.png",
                args.preview_n,
            )

    final_summary = {
        "best_iou": best_iou,
        "best_validation_loss": best_loss,
        "last": history[-1]["validation"],
        "checkpoints": {
            "best_iou": str(root / "best_iou.pt"),
            "best_loss": str(root / "best_loss.pt"),
            "last": str(root / "last.pt"),
        },
    }
    write_json(root / "summary.json", final_summary)

    print(
        f"\nFinished: {root}\n"
        f"Best IoU checkpoint: {root / 'best_iou.pt'}\n"
        f"Summary: {root / 'summary.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
