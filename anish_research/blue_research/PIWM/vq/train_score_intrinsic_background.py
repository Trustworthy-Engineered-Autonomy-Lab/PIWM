#!/usr/bin/env python

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


sys.path.insert(0, "./")
sys.path.insert(0, "../../LSGM")
sys.path.insert(0, "../in-conti")
sys.path.insert(0, "../dynamic")


from score_sde.ncsnpp_linear import NCSNppLinear
from setup import DiffusionProcess

from differentiable_checker import (
    soft_purple_mask,
    soft_centroid,
    differentiable_constraint_loss,
)

from train_lunar_aadesh_background import IntrinsicVAE


# ============================================================
# LATENT LAYOUT
# ============================================================

LATENT_DIM = 128

PHYS_END = 3

BG_START = 96

EDIT_START = 3
EDIT_END = 96

EDIT_DIM = EDIT_END - EDIT_START       # 93
BG_DIM = LATENT_DIM - BG_START         # 32

COND_DIM = 3 + BG_DIM                  # 35


# Checker calibration
CALIB_X_SLOPE = 0.01329
CALIB_X_INTERCEPT = -0.9906

CALIB_Y_SLOPE = -0.02001
CALIB_Y_INTERCEPT = 1.3958


# ============================================================
# LOAD FRAMES
# ============================================================

def load_frames(
    train_dir,
    max_files,
    frames_per_file,
):

    files = sorted(
        glob.glob(
            f"{train_dir}/**/*.npz",
            recursive=True
        )
    )[:max_files]

    if not files:
        raise FileNotFoundError(
            f"No NPZ files found under {train_dir}"
        )

    all_frames = []

    for path in tqdm(
        files,
        desc="Loading frames"
    ):

        d = np.load(
            path,
            allow_pickle=False
        )

        images = d["image"]

        # T,H,W,C -> T,C,H,W
        if (
            images.ndim == 4
            and images.shape[-1] in (1, 3)
        ):
            images = images.transpose(
                0, 3, 1, 2
            )

        n = min(
            frames_per_file,
            len(images)
        )

        indices = np.linspace(
            0,
            len(images) - 1,
            n
        ).astype(int)

        all_frames.append(
            images[indices]
        )

    frames = np.concatenate(
        all_frames,
        axis=0
    )

    print(
        f"Loaded {len(frames)} frames "
        f"from {len(files)} trajectories"
    )

    print(
        "Frame shape:",
        frames.shape
    )

    return frames


# ============================================================
# ENCODE WITH OUR NEW INTRINSIC VAE
# ============================================================

@torch.no_grad()
def encode_all(
    vae,
    frames,
    batch_size,
    device,
):

    phys_all = []
    edit_all = []
    bg_all = []

    for i in tqdm(
        range(
            0,
            len(frames),
            batch_size
        ),
        desc="Encoding"
    ):

        batch = torch.as_tensor(
            frames[i:i + batch_size],
            device=device,
        ).float().div_(255.0)

        mu, _ = vae.encode(batch)

        # --------------------------------
        # Split intrinsic latent
        # --------------------------------

        phys = mu[:, :3]

        editable = mu[
            :,
            EDIT_START:EDIT_END
        ]

        background = mu[
            :,
            BG_START:
        ]

        phys_all.append(
            phys.cpu()
        )

        edit_all.append(
            editable.cpu()
        )

        bg_all.append(
            background.cpu()
        )

    phys = torch.cat(
        phys_all,
        dim=0
    ).to(device)

    editable = torch.cat(
        edit_all,
        dim=0
    ).to(device)

    background = torch.cat(
        bg_all,
        dim=0
    ).to(device)

    print("\nEncoded latent shapes:")

    print(
        "physical:",
        tuple(phys.shape)
    )

    print(
        "editable:",
        tuple(editable.shape)
    )

    print(
        "background:",
        tuple(background.shape)
    )

    return phys, editable, background


# ============================================================
# ORIGINAL-IMAGE XY TARGET
# ============================================================

@torch.no_grad()
def constraint_targets(
    frames,
    device,
    batch_size,
):

    xs = []
    ys = []

    for i in range(
        0,
        len(frames),
        batch_size
    ):

        img = torch.as_tensor(
            frames[i:i + batch_size],
            device=device,
        ).float().div_(255.0)

        cx, cy = soft_centroid(
            soft_purple_mask(img)
        )

        x = (
            CALIB_X_SLOPE * cx
            + CALIB_X_INTERCEPT
        )

        y = (
            CALIB_Y_SLOPE * cy
            + CALIB_Y_INTERCEPT
        )

        xs.append(x)
        ys.append(y)

    return (
        torch.cat(xs),
        torch.cat(ys),
    )


# ============================================================
# MAIN
# ============================================================

def main(args):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        and not args.cpu
        else "cpu"
    )

    print("\n========================================")
    print("INTRINSIC BACKGROUND-FROZEN SCORE TRAIN")
    print("========================================")

    print("Device:", device)

    print("\nLatent layout:")
    print("Physical:   0:3")
    print("Editable:   3:96")
    print("Background: 96:128")

    print(
        f"\nEditable diffusion dim: {EDIT_DIM}"
    )

    print(
        f"Condition dim: {COND_DIM}"
    )

    # --------------------------------------------------------
    # SMOKE TEST
    # --------------------------------------------------------

    if args.smoke_test:

        args.max_files = 2
        args.frames_per_file = 8
        args.epochs = 2

        print("\nSMOKE TEST MODE")


    # --------------------------------------------------------
    # LOAD OUR SUPERVISED VAE
    # --------------------------------------------------------

    vae = IntrinsicVAE(
        latent_dim=128,
        state_dim=3,
    ).to(device)

    vae_ckpt = torch.load(
        args.vae_checkpoint,
        map_location=device,
        weights_only=False,
    )

    vae.load_state_dict(
        vae_ckpt[
            "model_state_dict"
        ]
    )

    vae.eval()

    # Freeze VAE parameters but preserve
    # gradients through decoder wrt latent.
    for p in vae.parameters():
        p.requires_grad_(False)

    print(
        "\nLoaded VAE checkpoint:"
    )

    print(
        args.vae_checkpoint
    )

    print(
        "VAE epoch:",
        vae_ckpt.get("epoch")
    )


    # --------------------------------------------------------
    # LOAD AADESH DATA ONLY
    # --------------------------------------------------------

    frames = load_frames(
        args.train_dir,
        args.max_files,
        args.frames_per_file,
    )


    # --------------------------------------------------------
    # ENCODE DATA
    # --------------------------------------------------------

    phys_all, edit_all, bg_all = (
        encode_all(
            vae,
            frames,
            args.batch_size,
            device,
        )
    )


    # --------------------------------------------------------
    # XY TARGETS
    # --------------------------------------------------------

    target_x, target_y = (
        constraint_targets(
            frames,
            device,
            args.batch_size,
        )
    )


    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------

    edit_mean = edit_all.mean(
        dim=0
    )

    edit_std = edit_all.std(
        dim=0
    )

    edit_std = torch.where(
        edit_std < 1e-8,
        torch.ones_like(edit_std),
        edit_std,
    )


    bg_mean = bg_all.mean(
        dim=0
    )

    bg_std = bg_all.std(
        dim=0
    )

    bg_std = torch.where(
        bg_std < 1e-8,
        torch.ones_like(bg_std),
        bg_std,
    )


    os.makedirs(
        args.save_dir,
        exist_ok=True
    )


    np.save(
        os.path.join(
            args.save_dir,
            "edit_mean.npy"
        ),
        edit_mean.cpu().numpy(),
    )

    np.save(
        os.path.join(
            args.save_dir,
            "edit_std.npy"
        ),
        edit_std.cpu().numpy(),
    )

    np.save(
        os.path.join(
            args.save_dir,
            "bg_mean.npy"
        ),
        bg_mean.cpu().numpy(),
    )

    np.save(
        os.path.join(
            args.save_dir,
            "bg_std.npy"
        ),
        bg_std.cpu().numpy(),
    )


    print(
        "\nSaved normalization statistics."
    )


    # --------------------------------------------------------
    # SCORE NETWORK
    # --------------------------------------------------------

    score_net = NCSNppLinear(
        latent_dim=EDIT_DIM,
        physical_dim=COND_DIM,
        nf=128,
        ch_mult=(1, 2, 2),
        num_res_blocks=2,
        temb_dim=128,
    ).to(device)


    print(
        "Score net parameters:",
        f"{sum(p.numel() for p in score_net.parameters()):,}"
    )


    diffusion = DiffusionProcess(
        T=1000,
        device=device,
    )


    optimizer = torch.optim.Adam(
        score_net.parameters(),
        lr=args.lr,
    )


    n = len(edit_all)

    best_loss = float("inf")


    # ========================================================
    # TRAIN
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1
    ):

        score_net.train()

        perm = torch.randperm(
            n,
            device=device
        )

        total_score = 0.0
        total_constraint = 0.0

        num_batches = 0


        for i in range(
            0,
            n,
            args.batch_size
        ):

            idx = perm[
                i:i + args.batch_size
            ]


            editable = edit_all[idx]

            physical = phys_all[idx]

            background = bg_all[idx]

            tx = target_x[idx]
            ty = target_y[idx]


            # ------------------------------------------------
            # NORMALIZE EDITABLE LATENT
            # ------------------------------------------------

            editable_norm = (
                editable - edit_mean
            ) / edit_std


            # ------------------------------------------------
            # BACKGROUND IS CONDITION ONLY
            # ------------------------------------------------

            bg_norm = (
                background - bg_mean
            ) / bg_std


            condition = torch.cat(
                [
                    physical,
                    bg_norm
                ],
                dim=1
            )


            # ------------------------------------------------
            # ADD NOISE ONLY TO EDITABLE 93 DIMS
            # ------------------------------------------------

            t = torch.randint(
                0,
                1000,
                (editable.shape[0],),
                device=device,
            )


            editable_noisy, noise = (
                diffusion.add_noise(
                    editable_norm,
                    t
                )
            )


            predicted_noise = (
                score_net(
                    editable_noisy,
                    t,
                    condition,
                )
            )


            score_loss = (
                nn.functional.mse_loss(
                    predicted_noise,
                    noise,
                )
            )


            # ------------------------------------------------
            # TWEEDIE ONE-STEP ESTIMATE
            # ------------------------------------------------

            alpha_bar = (
                diffusion.alpha_bars[t]
                .to(device)
                .view(-1, 1)
            )


            editable0_norm = (
                editable_noisy
                - torch.sqrt(
                    1 - alpha_bar
                )
                * predicted_noise
            ) / (
                torch.sqrt(
                    alpha_bar
                )
                + 1e-8
            )


            editable0 = (
                editable0_norm
                * edit_std
                + edit_mean
            )


            # ------------------------------------------------
            # IMPORTANT:
            # BACKGROUND IS ORIGINAL AND UNCHANGED
            # ------------------------------------------------

            z_combined = torch.cat(
                [
                    physical,
                    editable0,
                    background,
                ],
                dim=1
            )


            img = vae.decode(
                z_combined
            )


            constraint_loss, _, _ = (
                differentiable_constraint_loss(
                    img,
                    tx,
                    ty,
                    eps_x=args.train_eps_x,
                    eps_y=args.train_eps_y,
                )
            )


            loss = (
                score_loss
                + args.lambda_c
                * constraint_loss
            )


            optimizer.zero_grad()

            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                score_net.parameters(),
                1.0,
            )


            optimizer.step()


            total_score += (
                score_loss.item()
            )

            total_constraint += (
                constraint_loss.item()
            )

            num_batches += 1


        avg_score = (
            total_score
            / num_batches
        )

        avg_constraint = (
            total_constraint
            / num_batches
        )

        avg_total = (
            avg_score
            + args.lambda_c
            * avg_constraint
        )


        if avg_total < best_loss:

            best_loss = avg_total

            torch.save(
                {
                    "epoch":
                        epoch,

                    "score_net":
                        score_net.state_dict(),

                    "loss":
                        best_loss,

                    "score_loss":
                        avg_score,

                    "constraint_loss":
                        avg_constraint,

                    "editable_dim":
                        EDIT_DIM,

                    "condition_dim":
                        COND_DIM,

                    "bg_start":
                        BG_START,

                    "lambda_c":
                        args.lambda_c,
                },

                os.path.join(
                    args.save_dir,
                    "best.pt"
                )
            )


        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"score={avg_score:.6f} | "
            f"constraint={avg_constraint:.6f} | "
            f"total={avg_total:.6f} | "
            f"best={best_loss:.6f}"
        )


    print("\n========================================")
    print("TRAINING COMPLETE")
    print("========================================")

    print(
        "Best loss:",
        best_loss
    )

    print(
        "Checkpoint:",
        os.path.join(
            args.save_dir,
            "best.pt"
        )
    )


# ============================================================
# ARGS
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--vae-checkpoint",
        type=str,
        default=(
            "../in-conti/checkpoints/"
            "intrinsic_aadesh_background_supervised/"
            "best.pt"
        ),
    )


    parser.add_argument(
        "--train-dir",
        type=str,
        default=(
            "/blue/iruchkin/a.toshniwal/"
            "tea_lab/tea_lab/PIWM/"
            "dynamic/data/lunar/"
            "lunar_discrete/train"
        ),
    )


    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            "./checkpoints/"
            "score_intrinsic_background"
        ),
    )


    parser.add_argument(
        "--max-files",
        type=int,
        default=1000,
    )


    parser.add_argument(
        "--frames-per-file",
        type=int,
        default=16,
    )


    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )


    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )


    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )


    parser.add_argument(
        "--lambda-c",
        type=float,
        default=5.0,
    )


    parser.add_argument(
        "--train-eps-x",
        type=float,
        default=0.06,
    )


    parser.add_argument(
        "--train-eps-y",
        type=float,
        default=0.10,
    )


    parser.add_argument(
        "--cpu",
        action="store_true",
    )


    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )


    args = parser.parse_args()

    main(args)
