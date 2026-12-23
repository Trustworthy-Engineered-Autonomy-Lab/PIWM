import argparse
import json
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
    StateFrames, SpatialLanderAE, loss_terms
)
from spatial_extrinsic import SpatialExtrinsicAE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "vq"], required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--state-weight", type=float, default=1.0)
    p.add_argument("--vq-weight", type=float, default=1.0)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        p.error("Invalid training settings")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_args = SimpleNamespace(
        data="/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz",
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

    indices = np.random.default_rng(42).permutation(len(dataset))
    val_count = int(0.1 * len(dataset))
    train_idx = indices[val_count:]
    val_idx = indices[:val_count]

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_file = output_dir / "split_indices.npz"
    np.savez(split_file, train=train_idx, val=val_idx)

    def loader(subset, shuffle):
        return DataLoader(
            Subset(dataset, subset.tolist()),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )

    train_loader = loader(train_idx, True)
    val_loader = loader(val_idx, False)

    if args.model == "baseline":
        model = SpatialLanderAE(appearance_channels=16).to(device)
    else:
        model = SpatialExtrinsicAE(
            appearance_channels=16,
            num_embeddings=512,
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def run_epoch(data_loader, training):
        model.train(training)
        totals = {"total": 0., "recon": 0., "state": 0., "vq": 0.}
        samples = 0

        for step, batch in enumerate(data_loader):
            if args.max_batches is not None and step >= args.max_batches:
                break

            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }

            with torch.set_grad_enabled(training):
                if args.model == "baseline":
                    reconstruction, latent = model(batch["image"])
                    state = latent[:, :3]
                    vq_loss = reconstruction.new_zeros(())
                else:
                    if training and not model.quantizer.initialized.item():
                        with torch.no_grad():
                            _, initial_appearance = model.spatial.encode(
                                batch["image"]
                            )
                            model.quantizer.initialize_from_data(
                                initial_appearance
                            )

                    result = model(batch["image"])
                    reconstruction = result["reconstruction"]
                    state = result["state"]
                    vq_loss = result["vq_loss"]

                reconstruction_loss = loss_terms(
                    reconstruction, batch, loss_args
                )["total"].mean()

                physical_loss = (
                    (state - batch["state"]).square().sum(1).mean()
                )

                total_loss = (
                    reconstruction_loss
                    + args.state_weight * physical_loss
                    + args.vq_weight * vq_loss
                )

                if not torch.isfinite(total_loss):
                    raise RuntimeError("Non-finite loss")

                if training:
                    optimizer.zero_grad(set_to_none=True)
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
                totals[name] += value.item() * n

        if samples == 0:
            raise RuntimeError("No samples processed")

        return {k: v / samples for k, v in totals.items()}

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(train_loader, True)
        val_metrics = run_epoch(val_loader, False)

        print(
            f"Model={args.model} Epoch={epoch}\n"
            f"Train={train_metrics}\n"
            f"Validation={val_metrics}",
            flush=True,
        )

        checkpoint = {
            "architecture": (
                "SpatialLanderAE"
                if args.model == "baseline"
                else "SpatialExtrinsicAE"
            ),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "settings": vars(args),
        }

        torch.save(checkpoint, output_dir / "last.pt")

        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            torch.save(checkpoint, output_dir / "best.pt")

    print("Comparison training completed", flush=True)


if __name__ == "__main__":
    main()
