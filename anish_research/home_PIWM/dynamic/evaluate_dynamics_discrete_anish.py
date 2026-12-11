import argparse
import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from lunar_discrete import LunarLanderDynamicsDiscrete


class EvalDataset(Dataset):
    def __init__(self, files):
        self.samples = []

        print(f"Loading {len(files)} validation trajectories...")

        for f in tqdm(files):
            try:
                d = np.load(f, allow_pickle=False)

                states = d["lander_raw"].astype(np.float32)
                actions = d["action"].astype(np.int64)

                n = min(
                    len(actions),
                    len(states) - 1
                )

                for i in range(n):
                    self.samples.append(
                        (
                            states[i],
                            actions[i],
                            states[i + 1]
                        )
                    )

            except Exception as e:
                print("Skipping:", f, e)

        print("Evaluation transitions:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        state, action, next_state = self.samples[idx]

        return (
            torch.tensor(state, dtype=torch.float32),
            torch.tensor(action, dtype=torch.long),
            torch.tensor(next_state, dtype=torch.float32),
        )


def main(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    files = sorted(
        glob.glob(
            os.path.join(
                args.data_dir,
                "**",
                "*.npz"
            ),
            recursive=True
        )
    )

    print("Total trajectories:", len(files))

    random.Random(args.seed).shuffle(files)

    val_count = max(
        1,
        int(len(files) * args.val_split)
    )

    val_files = files[:val_count]

    if args.max_files > 0:
        val_files = val_files[:args.max_files]

    print("Validation trajectories:", len(val_files))

    dataset = EvalDataset(val_files)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    model = LunarLanderDynamicsDiscrete(
        learnable=True
    ).to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nLoaded checkpoint:")
    print(args.checkpoint)

    print(
        "Checkpoint epoch:",
        checkpoint.get("epoch")
    )

    print(
        "Stored validation loss:",
        checkpoint.get("val_loss")
    )

    mse_sum = 0.0
    mae_sum = 0.0
    n_values = 0

    dim_squared_error = torch.zeros(
        6,
        device=device
    )

    dim_absolute_error = torch.zeros(
        6,
        device=device
    )

    total_samples = 0

    with torch.no_grad():

        for state, action, target in tqdm(
            loader,
            desc="Evaluating"
        ):

            state = state.to(device)
            action = action.to(device)
            target = target.to(device)

            pred = model(
                state,
                action
            )

            error = pred - target

            mse_sum += (
                error.pow(2).sum().item()
            )

            mae_sum += (
                error.abs().sum().item()
            )

            n_values += error.numel()

            dim_squared_error += (
                error.pow(2).sum(dim=0)
            )

            dim_absolute_error += (
                error.abs().sum(dim=0)
            )

            total_samples += state.shape[0]

    mse = mse_sum / n_values
    rmse = np.sqrt(mse)
    mae = mae_sum / n_values

    per_dim_mse = (
        dim_squared_error
        / total_samples
    ).cpu().numpy()

    per_dim_rmse = np.sqrt(
        per_dim_mse
    )

    per_dim_mae = (
        dim_absolute_error
        / total_samples
    ).cpu().numpy()

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print(f"Samples: {total_samples}")
    print(f"MSE:  {mse:.8f}")
    print(f"RMSE: {rmse:.8f}")
    print(f"MAE:  {mae:.8f}")

    print("\nPer-dimension metrics:")

    names = [
        "x",
        "y",
        "vx",
        "vy",
        "angle",
        "angular_velocity"
    ]

    for i, name in enumerate(names):

        print(
            f"{name:18s} "
            f"MSE={per_dim_mse[i]:.8f} "
            f"RMSE={per_dim_rmse[i]:.8f} "
            f"MAE={per_dim_mae[i]:.8f}"
        )

    if hasattr(
        model,
        "main_engine_power"
    ):
        print(
            "\nMain engine power:",
            model.main_engine_power.item()
        )

    if hasattr(
        model,
        "side_engine_power"
    ):
        print(
            "Side engine power:",
            model.side_engine_power.item()
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=str,
        default=(
            "/blue/iruchkin/"
            "a.toshniwal/"
            "tea_lab/"
            "tea_lab/"
            "PIWM/"
            "dynamic/"
            "data/"
            "lunar/"
            "lunar_discrete/"
            "train"
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=(
            "./checkpoints/"
            "dynamics_discrete_anish/"
            "best.pt"
        )
    )

    parser.add_argument(
        "--val-split",
        type=float,
        default=0.10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--max-files",
        type=int,
        default=200
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    main(args)
