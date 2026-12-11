import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from spatial_extrinsic import SpatialExtrinsicAE

DEFAULT_TRAIN = "/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz"
DEFAULT_TEST = "/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_test_intrinsic.npz"


class LunarDataset(Dataset):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.frames = data["frame"]
            self.states = data["state"].astype(np.float32)

        assert self.frames.ndim == 4
        assert self.frames.shape[1:] == (96, 128, 3)
        assert self.states.shape == (len(self.frames), 3)
        assert np.isfinite(self.states).all()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        image = torch.from_numpy(
            self.frames[index].copy()
        ).permute(2, 0, 1).float() / 255.0

        state = torch.from_numpy(self.states[index].copy())
        return image, state


def run_epoch(model, loader, optimizer, device, state_weight, vq_weight,
              max_batches=None):
    training = optimizer is not None
    model.train(training)

    totals = {"total": 0.0, "recon": 0.0, "state": 0.0, "vq": 0.0}
    count = 0

    for step, (images, states) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        images = images.to(device)
        states = states.to(device)

        with torch.set_grad_enabled(training):
            output = model(images)

            recon = F.mse_loss(output["reconstruction"], images)
            physical = (
                (output["state"] - states).square().sum(dim=1).mean()
            )
            vq = output["vq_loss"]

            loss = recon + state_weight * physical + vq_weight * vq

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss encountered")

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = images.shape[0]
        count += batch_size

        for key, value in (
            ("total", loss),
            ("recon", recon),
            ("state", physical),
            ("vq", vq),
        ):
            totals[key] += value.item() * batch_size

    if count == 0:
        raise RuntimeError("No batches processed")

    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", default=DEFAULT_TRAIN)
    parser.add_argument("--test-data", default=DEFAULT_TEST)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--state-weight", type=float, default=1.0)
    parser.add_argument("--vq-weight", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output", default="runs/spatial_extrinsic")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    train_data = LunarDataset(args.train_data)
    test_data = LunarDataset(args.test_data)

    print("Training samples:", len(train_data), flush=True)
    print("Testing samples:", len(test_data), flush=True)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = SpatialExtrinsicAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, optimizer, device,
            args.state_weight, args.vq_weight, args.max_batches
        )

        with torch.no_grad():
            test_metrics = run_epoch(
                model, test_loader, None, device,
                args.state_weight, args.vq_weight, args.max_batches
            )

        print(
            f"Epoch {epoch}/{args.epochs}\n"
            f"  Train: {train_metrics}\n"
            f"  Test:  {test_metrics}",
            flush=True,
        )

        checkpoint = {
            "architecture": "SpatialExtrinsicAE",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "settings": vars(args),
        }

        torch.save(checkpoint, output_dir / "last.pt")

    print("Training completed successfully", flush=True)


if __name__ == "__main__":
    main()
