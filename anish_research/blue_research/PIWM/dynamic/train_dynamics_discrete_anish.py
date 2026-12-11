import argparse
import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from tqdm import tqdm

from lunar_discrete import LunarLanderDynamicsDiscrete


# ============================================================
# Dataset
# ============================================================

class LunarDiscreteIterableDataset(IterableDataset):
    """
    Streams trajectory files from disk.

    Each training sample is:

        lander_raw[t], action[t] -> lander_raw[t + 1]

    Expected NPZ structure:
        lander_raw : (T, 6)
        action     : (T - 1,)
    """

    def __init__(
        self,
        files,
        shuffle=True,
        seed=42
    ):
        super().__init__()

        self.files = list(files)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0


    def set_epoch(self, epoch):
        self.epoch = epoch


    def _worker_files(self):

        files = self.files.copy()

        # Shuffle trajectory order each epoch
        if self.shuffle:
            rng = random.Random(
                self.seed + self.epoch
            )

            rng.shuffle(files)

        # Split files between DataLoader workers
        worker_info = get_worker_info()

        if worker_info is not None:

            worker_id = worker_info.id
            num_workers = worker_info.num_workers

            files = files[
                worker_id::num_workers
            ]

        return files


    def __iter__(self):

        files = self._worker_files()

        rng = np.random.default_rng(
            self.seed + self.epoch
        )

        for file_path in files:

            try:

                data = np.load(
                    file_path,
                    allow_pickle=False
                )

                # Make sure required arrays exist
                if (
                    "lander_raw" not in data.files
                    or
                    "action" not in data.files
                ):
                    continue


                states = data[
                    "lander_raw"
                ].astype(
                    np.float32,
                    copy=False
                )

                actions = data[
                    "action"
                ].astype(
                    np.int64,
                    copy=False
                )


                # Example:
                #
                # states  = (108, 6)
                # actions = (107,)
                #
                # transitions = 107

                n_transitions = min(
                    len(actions),
                    len(states) - 1
                )


                if n_transitions <= 0:
                    continue


                indices = np.arange(
                    n_transitions
                )


                # Shuffle transitions within trajectory
                if self.shuffle:
                    rng.shuffle(indices)


                for i in indices:

                    state = states[i]

                    action = actions[i]

                    next_state = states[i + 1]


                    yield (
                        torch.from_numpy(
                            state
                        ).float(),

                        torch.tensor(
                            action,
                            dtype=torch.long
                        ),

                        torch.from_numpy(
                            next_state
                        ).float()
                    )


            except Exception as e:

                print(
                    f"Skipping bad file: "
                    f"{file_path}"
                )

                print(
                    f"Reason: {e}"
                )

                continue


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    dataloader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    num_batches = 0


    for state, action, next_state in dataloader:

        state = state.to(
            device,
            non_blocking=True
        )

        action = action.to(
            device,
            non_blocking=True
        )

        next_state = next_state.to(
            device,
            non_blocking=True
        )


        prediction = model(
            state,
            action
        )


        loss = criterion(
            prediction,
            next_state
        )


        total_loss += loss.item()

        num_batches += 1


    if num_batches == 0:
        return float("inf")


    return (
        total_loss / num_batches
    )


# ============================================================
# Main training
# ============================================================

def main(args):

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    random.seed(args.seed)

    np.random.seed(args.seed)

    torch.manual_seed(args.seed)


    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            args.seed
        )


    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        f"Using device: {device}"
    )


    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )


    # --------------------------------------------------------
    # Find trajectory files
    # --------------------------------------------------------

    pattern = os.path.join(
        args.data_dir,
        "**",
        "*.npz"
    )


    files = sorted(
        glob.glob(
            pattern,
            recursive=True
        )
    )


    print(
        f"Found {len(files)} "
        f"trajectory files"
    )


    if len(files) == 0:

        raise RuntimeError(
            "No .npz files found. "
            "Check --data-dir."
        )


    # --------------------------------------------------------
    # Split by trajectory
    #
    # IMPORTANT:
    # We split whole trajectories,
    # NOT individual transitions.
    #
    # This prevents train/validation leakage.
    # --------------------------------------------------------

    rng = random.Random(
        args.seed
    )

    rng.shuffle(files)


    val_count = max(
        1,
        int(
            len(files)
            * args.val_split
        )
    )


    val_files = files[:val_count]

    train_files = files[val_count:]


    print(
        f"Training trajectories: "
        f"{len(train_files)}"
    )

    print(
        f"Validation trajectories: "
        f"{len(val_files)}"
    )


    # --------------------------------------------------------
    # Optional smoke-test mode
    # --------------------------------------------------------

    if args.max_train_files > 0:

        train_files = train_files[
            :args.max_train_files
        ]


        print(
            "Smoke test:"
            f" using {len(train_files)} "
            "training files"
        )


    if args.max_val_files > 0:

        val_files = val_files[
            :args.max_val_files
        ]


        print(
            "Smoke test:"
            f" using {len(val_files)} "
            "validation files"
        )


    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = (
        LunarDiscreteIterableDataset(
            train_files,
            shuffle=True,
            seed=args.seed
        )
    )


    val_dataset = (
        LunarDiscreteIterableDataset(
            val_files,
            shuffle=False,
            seed=args.seed
        )
    )


    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,

        batch_size=args.batch_size,

        num_workers=args.num_workers,

        pin_memory=torch.cuda.is_available(),

        drop_last=False
    )


    val_loader = DataLoader(
        val_dataset,

        batch_size=args.batch_size,

        num_workers=args.num_workers,

        pin_memory=torch.cuda.is_available(),

        drop_last=False
    )


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = LunarLanderDynamicsDiscrete(
        learnable=True
    ).to(device)


    print(model)


    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr
    )


    # Existing PIWM trainer uses MSE
    criterion = nn.MSELoss()


    # --------------------------------------------------------
    # Checkpoint directory
    # --------------------------------------------------------

    os.makedirs(
        args.save_dir,
        exist_ok=True
    )


    best_val_loss = float(
        "inf"
    )


    # ========================================================
    # Training loop
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1
    ):

        print()
        print(
            "=" * 70
        )

        print(
            f"Epoch "
            f"{epoch}/"
            f"{args.epochs}"
        )

        print(
            "=" * 70
        )


        train_dataset.set_epoch(
            epoch
        )


        model.train()


        running_loss = 0.0

        num_batches = 0


        progress = tqdm(
            train_loader,
            desc=f"Training epoch {epoch}"
        )


        for (
            state,
            action,
            next_state
        ) in progress:


            state = state.to(
                device,
                non_blocking=True
            )

            action = action.to(
                device,
                non_blocking=True
            )

            next_state = next_state.to(
                device,
                non_blocking=True
            )


            # -------------------------------
            # Forward
            # -------------------------------

            optimizer.zero_grad(
                set_to_none=True
            )


            prediction = model(
                state,
                action
            )


            loss = criterion(
                prediction,
                next_state
            )


            # -------------------------------
            # Backward
            # -------------------------------

            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=args.grad_clip
            )


            optimizer.step()


            # -------------------------------
            # Logging
            # -------------------------------

            running_loss += (
                loss.item()
            )

            num_batches += 1


            progress.set_postfix(
                loss=f"{loss.item():.6f}"
            )


        if num_batches == 0:

            raise RuntimeError(
                "No training batches "
                "were produced."
            )


        train_loss = (
            running_loss
            / num_batches
        )


        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_loss = evaluate(
            model,
            val_loader,
            criterion,
            device
        )


        print()
        print(
            f"Epoch {epoch}"
        )

        print(
            f"Train Loss: "
            f"{train_loss:.8f}"
        )

        print(
            f"Val Loss:   "
            f"{val_loss:.8f}"
        )


        # ----------------------------------------------------
        # PIWM physical parameters
        # ----------------------------------------------------

        if hasattr(
            model,
            "main_engine_power"
        ):

            print(
                "Main engine power:",
                f"{model.main_engine_power.item():.6f}"
            )


        if hasattr(
            model,
            "side_engine_power"
        ):

            print(
                "Side engine power:",
                f"{model.side_engine_power.item():.6f}"
            )


        # ----------------------------------------------------
        # Latest checkpoint
        # ----------------------------------------------------

        checkpoint = {

            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "train_loss":
                train_loss,

            "val_loss":
                val_loss,

            "best_val_loss":
                best_val_loss,

            "args":
                vars(args)
        }


        torch.save(
            checkpoint,

            os.path.join(
                args.save_dir,
                "latest.pt"
            )
        )


        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss


            checkpoint[
                "best_val_loss"
            ] = best_val_loss


            torch.save(
                checkpoint,

                os.path.join(
                    args.save_dir,
                    "best.pt"
                )
            )


            print(
                "✓ Saved new best model"
            )


        # ----------------------------------------------------
        # Periodic checkpoint
        # ----------------------------------------------------

        if (
            args.save_every > 0
            and
            epoch % args.save_every == 0
        ):

            torch.save(
                checkpoint,

                os.path.join(
                    args.save_dir,
                    f"epoch_{epoch:04d}.pt"
                )
            )


    # ========================================================
    # Done
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "Best validation loss:",
        best_val_loss
    )

    print(
        "Best checkpoint:"
    )

    print(
        os.path.join(
            args.save_dir,
            "best.pt"
        )
    )


# ============================================================
# Arguments
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Train PIWM discrete "
            "LunarLander dynamics model"
        )
    )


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
        "--save-dir",

        type=str,

        default=(
            "./checkpoints/"
            "dynamics_discrete_anish"
        )
    )


    parser.add_argument(
        "--epochs",

        type=int,

        default=200
    )


    parser.add_argument(
        "--batch-size",

        type=int,

        default=256
    )


    parser.add_argument(
        "--lr",

        type=float,

        default=1e-4
    )


    parser.add_argument(
        "--val-split",

        type=float,

        default=0.10
    )


    parser.add_argument(
        "--num-workers",

        type=int,

        default=4
    )


    parser.add_argument(
        "--grad-clip",

        type=float,

        default=5.0
    )


    parser.add_argument(
        "--save-every",

        type=int,

        default=10
    )


    parser.add_argument(
        "--seed",

        type=int,

        default=42
    )


    # Smoke-test options
    parser.add_argument(
        "--max-train-files",

        type=int,

        default=0,

        help=(
            "Limit training trajectory "
            "files. 0 uses all files."
        )
    )


    parser.add_argument(
        "--max-val-files",

        type=int,

        default=0,

        help=(
            "Limit validation trajectory "
            "files. 0 uses all files."
        )
    )


    args = parser.parse_args()


    main(args)
