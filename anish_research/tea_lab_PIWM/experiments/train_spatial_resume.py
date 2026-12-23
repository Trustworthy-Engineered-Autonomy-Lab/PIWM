
import argparse
import fcntl
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spatial_ae"))

from train_lander_spatial_ae import (
    StateFrames,
    SpatialLanderAE,
    loss_terms,
)
from spatial_extrinsic import SpatialExtrinsicAE


def save_atomic(checkpoint, path):
    """Save checkpoint atomically to avoid partial files."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")

    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["baseline", "vq"], required=True
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--state-weight", type=float, default=1.0)
    parser.add_argument("--vq-weight", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid training settings")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}", flush=True)

    # Dataset configuration
    data_args = SimpleNamespace(
        data=(
            "/blue/iruchkin/aj.byreddy/tea_lab/"
            "data/lunar/lunar_train_intrinsic.npz"
        ),
        crop_size=32,
        near_threshold=0.65,
        min_pixels=20,
        state_cols=[0, 1, 2],
    )

    loss_args = SimpleNamespace(
        crop_size=32,
        temperature=0.02,
        mask_bce_weight=1.0,
        dice_weight=1.0,
        boundary_weight=1.0,
        moment_weight=0.2,
        global_weight=1.0,
        rgb_weight=0.1,
    )

    dataset = StateFrames(data_args)

    # Load checkpoint and original dataset split
    checkpoint = None

    if args.resume:
        resume_path = Path(args.resume)

        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)

        checkpoint = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False,
        )

        source_split = (
            resume_path.parent / "split_indices.npz"
        )

        if not source_split.is_file():
            raise FileNotFoundError(source_split)

        with np.load(source_split) as split:
            train_idx = split["train"]
            val_idx = split["val"]

        print(
            f"Loaded original dataset split: {source_split}",
            flush=True,
        )

    else:
        indices = np.random.default_rng(42).permutation(
            len(dataset)
        )
        val_count = int(0.1 * len(dataset))
        train_idx = indices[val_count:]
        val_idx = indices[:val_count]

    # Output directory and concurrency protection
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    lock_file = (output_dir / ".training.lock").open("a+")

    try:
        fcntl.flock(
            lock_file.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError(
            f"Another training process is using {output_dir}"
        )

    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"pid={os.getpid()}\n")
    lock_file.flush()

    if (
        (output_dir / "last.pt").exists()
        or (output_dir / "best.pt").exists()
        or list(output_dir.glob("epoch_*.pt"))
    ):
        raise FileExistsError(
            f"Output directory already contains checkpoints: "
            f"{output_dir}. Choose a new output directory."
        )

    split_file = output_dir / "split_indices.npz"

    if split_file.exists():
        with np.load(split_file) as existing:
            if (
                not np.array_equal(existing["train"], train_idx)
                or not np.array_equal(existing["val"], val_idx)
            ):
                raise ValueError(
                    "Output directory contains a different "
                    "training/validation split."
                )
    else:
        np.savez(
            split_file,
            train=train_idx,
            val=val_idx,
        )

    print(
        f"Training samples: {len(train_idx)} | "
        f"Validation samples: {len(val_idx)}",
        flush=True,
    )

    def make_loader(indices, shuffle):
        return DataLoader(
            Subset(dataset, indices.tolist()),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)

    # Model setup
    if args.model == "baseline":
        model = SpatialLanderAE(
            appearance_channels=16
        ).to(device)
        expected_architecture = "SpatialLanderAE"
    else:
        model = SpatialExtrinsicAE(
            appearance_channels=16,
            num_embeddings=512,
        ).to(device)
        expected_architecture = "SpatialExtrinsicAE"

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    start_epoch = 1
    best_val = float("inf")

    # Restore model and optimizer
    if checkpoint is not None:
        if checkpoint["architecture"] != expected_architecture:
            raise ValueError(
                "Checkpoint architecture mismatch: "
                f"expected {expected_architecture}, "
                f"found {checkpoint['architecture']}"
            )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = int(checkpoint["epoch"]) + 1
        best_val = float(
            checkpoint["val_metrics"]["total"]
        )

        print(
            f"Resuming from epoch {checkpoint['epoch']}; "
            f"next epoch={start_epoch}; "
            f"best validation loss={best_val:.6f}",
            flush=True,
        )

    # Training and validation
    def run_epoch(data_loader, training):
        model.train(training)

        totals = {
            "total": 0.0,
            "recon": 0.0,
            "state": 0.0,
            "vq": 0.0,
        }
        samples = 0

        for step, batch in enumerate(data_loader):
            if (
                args.max_batches is not None
                and step >= args.max_batches
            ):
                break

            batch = {
                key: (
                    value.to(device)
                    if torch.is_tensor(value)
                    else value
                )
                for key, value in batch.items()
            }

            with torch.set_grad_enabled(training):
                if args.model == "baseline":
                    reconstruction, latent = model(
                        batch["image"]
                    )
                    state = latent[:, :3]
                    vq_loss = reconstruction.new_zeros(())
                else:
                    if (
                        training
                        and not model.quantizer.initialized.item()
                    ):
                        with torch.no_grad():
                            _, initial_appearance = (
                                model.spatial.encode(
                                    batch["image"]
                                )
                            )
                            model.quantizer.initialize_from_data(
                                initial_appearance
                            )

                    result = model(batch["image"])
                    reconstruction = result["reconstruction"]
                    state = result["state"]
                    vq_loss = result["vq_loss"]

                reconstruction_loss = loss_terms(
                    reconstruction,
                    batch,
                    loss_args,
                )["total"].mean()

                physical_loss = (
                    (state - batch["state"])
                    .square()
                    .sum(dim=1)
                    .mean()
                )

                total_loss = (
                    reconstruction_loss
                    + args.state_weight * physical_loss
                    + args.vq_weight * vq_loss
                )

                if not torch.isfinite(total_loss):
                    raise RuntimeError(
                        f"Non-finite loss at step {step}"
                    )

                if training:
                    optimizer.zero_grad(
                        set_to_none=True
                    )
                    total_loss.backward()
                    optimizer.step()

            n = batch["image"].shape[0]
            samples += n

            for name, value in [
                ("total", total_loss),
                ("recon", reconstruction_loss),
                ("state", physical_loss),
                ("vq", vq_loss),
            ]:
                totals[name] += value.detach().item() * n

        if samples == 0:
            raise RuntimeError("No samples processed")

        return {
            name: value / samples
            for name, value in totals.items()
        }

    # Epoch loop
    if start_epoch > args.epochs:
        print(
            "Checkpoint has already reached "
            "the requested number of epochs.",
            flush=True,
        )
        return

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(
            train_loader,
            training=True,
        )
        val_metrics = run_epoch(
            val_loader,
            training=False,
        )

        print(
            f"Model={args.model} Epoch={epoch}\n"
            f"Train={train_metrics}\n"
            f"Validation={val_metrics}",
            flush=True,
        )

        checkpoint_data = {
            "architecture": expected_architecture,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "settings": vars(args),
        }

        # Save each epoch separately
        epoch_path = output_dir / f"epoch_{epoch:02d}.pt"

        if epoch_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite {epoch_path}"
            )

        save_atomic(checkpoint_data, epoch_path)

        # Save latest checkpoint
        save_atomic(
            checkpoint_data,
            output_dir / "last.pt",
        )

        # Save best checkpoint
        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]

            save_atomic(
                checkpoint_data,
                output_dir / "best.pt",
            )

            print(
                f"New best checkpoint: "
                f"epoch={epoch}, loss={best_val:.6f}",
                flush=True,
            )

    print(
        "Comparison training completed",
        flush=True,
    )


if __name__ == "__main__":
    main()
