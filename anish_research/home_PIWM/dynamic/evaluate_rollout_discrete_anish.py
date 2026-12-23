import argparse
import glob
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from lunar_discrete import LunarLanderDynamicsDiscrete


def load_model(checkpoint_path, device):
    model = LunarLanderDynamicsDiscrete(
        learnable=True
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint:", checkpoint_path)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Stored val loss:", checkpoint.get("val_loss"))

    return model


@torch.no_grad()
def evaluate_rollouts(
    model,
    files,
    horizons,
    device
):
    results = {
        h: {
            "sq_error": np.zeros(6, dtype=np.float64),
            "abs_error": np.zeros(6, dtype=np.float64),
            "samples": 0
        }
        for h in horizons
    }

    max_horizon = max(horizons)

    for file_path in tqdm(
        files,
        desc="Rollout evaluation"
    ):
        try:
            data = np.load(
                file_path,
                allow_pickle=False
            )

            if (
                "lander_raw" not in data.files
                or "action" not in data.files
            ):
                continue

            states = data[
                "lander_raw"
            ].astype(np.float32)

            actions = data[
                "action"
            ].astype(np.int64)

            n_steps = min(
                len(actions),
                len(states) - 1
            )

            if n_steps < max_horizon:
                continue

            # Evaluate multiple starting positions
            # throughout each trajectory.
            for start in range(
                0,
                n_steps - max_horizon + 1,
                max_horizon
            ):
                predicted_state = torch.tensor(
                    states[start],
                    dtype=torch.float32,
                    device=device
                ).unsqueeze(0)

                for step in range(
                    1,
                    max_horizon + 1
                ):
                    action_index = (
                        start + step - 1
                    )

                    action = torch.tensor(
                        [actions[action_index]],
                        dtype=torch.long,
                        device=device
                    )

                    # Recursive rollout:
                    # prediction becomes input
                    # for the next step.
                    predicted_state = model(
                        predicted_state,
                        action
                    )

                    if step in horizons:
                        target = torch.tensor(
                            states[start + step],
                            dtype=torch.float32,
                            device=device
                        ).unsqueeze(0)

                        error = (
                            predicted_state
                            - target
                        )

                        error_np = (
                            error
                            .squeeze(0)
                            .cpu()
                            .numpy()
                        )

                        results[step][
                            "sq_error"
                        ] += error_np ** 2

                        results[step][
                            "abs_error"
                        ] += np.abs(
                            error_np
                        )

                        results[step][
                            "samples"
                        ] += 1

        except Exception as e:
            print(
                "Skipping:",
                file_path,
                e
            )

    return results


def print_results(results):
    names = [
        "x",
        "y",
        "vx",
        "vy",
        "angle",
        "angular_velocity"
    ]

    print()
    print("=" * 80)
    print("MULTI-STEP ROLLOUT RESULTS")
    print("=" * 80)

    for horizon in sorted(results):
        r = results[horizon]

        n = r["samples"]

        if n == 0:
            print(
                f"\nHorizon {horizon}: "
                "no valid samples"
            )
            continue

        per_dim_mse = (
            r["sq_error"] / n
        )

        per_dim_rmse = np.sqrt(
            per_dim_mse
        )

        per_dim_mae = (
            r["abs_error"] / n
        )

        overall_mse = np.mean(
            per_dim_mse
        )

        overall_rmse = np.sqrt(
            overall_mse
        )

        overall_mae = np.mean(
            per_dim_mae
        )

        print()
        print("-" * 80)
        print(
            f"Horizon: {horizon} steps"
        )
        print(
            f"Samples: {n}"
        )
        print(
            f"MSE:  {overall_mse:.8f}"
        )
        print(
            f"RMSE: {overall_rmse:.8f}"
        )
        print(
            f"MAE:  {overall_mae:.8f}"
        )

        print(
            "\nPer-dimension:"
        )

        for i, name in enumerate(names):
            print(
                f"{name:18s} "
                f"MSE={per_dim_mse[i]:.8f} "
                f"RMSE={per_dim_rmse[i]:.8f} "
                f"MAE={per_dim_mae[i]:.8f}"
            )


def main(args):
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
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

    print(
        "Total trajectories:",
        len(files)
    )

    # IMPORTANT:
    # Same seed and split strategy
    # as training/evaluation.
    random.Random(
        args.seed
    ).shuffle(files)

    val_count = max(
        1,
        int(
            len(files)
            * args.val_split
        )
    )

    val_files = files[
        :val_count
    ]

    if args.max_files > 0:
        val_files = val_files[
            :args.max_files
        ]

    print(
        "Rollout validation trajectories:",
        len(val_files)
    )

    model = load_model(
        args.checkpoint,
        device
    )

    horizons = [
        int(x)
        for x in args.horizons.split(",")
    ]

    results = evaluate_rollouts(
        model,
        val_files,
        horizons,
        device
    )

    print_results(results)

    if hasattr(
        model,
        "main_engine_power"
    ):
        print()
        print(
            "Main engine power:",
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
        "--horizons",
        type=str,
        default="1,5,10,20"
    )

    parser.add_argument(
        "--val-split",
        type=float,
        default=0.10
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

