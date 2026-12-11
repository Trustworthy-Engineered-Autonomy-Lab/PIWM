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


LATENT_DIM = 128

PHYS_END = 3

VISUAL_START = 3
VISUAL_END = 128

VISUAL_DIM = 125

COND_DIM = 3


CALIB_X_SLOPE = 0.01329
CALIB_X_INTERCEPT = -0.9906

CALIB_Y_SLOPE = -0.02001
CALIB_Y_INTERCEPT = 1.3958


def load_frames(
    train_dir,
    max_files,
    frames_per_file,
):

    files = sorted(
        glob.glob(
            f"{train_dir}/**/*.npz",
            recursive=True,
        )
    )[:max_files]

    if not files:
        raise FileNotFoundError(
            f"No trajectories found under {train_dir}"
        )

    out = []

    for path in tqdm(
        files,
        desc="Loading frames",
    ):

        images = np.load(
            path,
            allow_pickle=False,
        )["image"]

        if (
            images.ndim == 4
            and images.shape[-1] in (1, 3)
        ):

            images = images.transpose(
                0,
                3,
                1,
                2,
            )

        n = min(
            frames_per_file,
            len(images),
        )

        idx = np.linspace(
            0,
            len(images) - 1,
            n,
        ).astype(int)

        out.append(
            images[idx]
        )

    frames = np.concatenate(
        out,
        axis=0,
    )

    print(
        f"Loaded {len(frames)} frames "
        f"from {len(files)} trajectories"
    )

    return frames


@torch.no_grad()
def encode_all(
    vae,
    frames,
    batch_size,
    device,
):

    physical_all = []
    visual_all = []

    for i in tqdm(
        range(
            0,
            len(frames),
            batch_size,
        ),
        desc="Encoding",
    ):

        batch = torch.as_tensor(
            frames[
                i:i + batch_size
            ],
            device=device,
        ).float().div_(255.0)

        mu, _ = vae.encode(
            batch
        )

        physical = mu[
            :,
            :3
        ]

        visual = mu[
            :,
            3:
        ]

        physical_all.append(
            physical.cpu()
        )

        visual_all.append(
            visual.cpu()
        )

    physical = torch.cat(
        physical_all,
        dim=0,
    ).to(device)

    visual = torch.cat(
        visual_all,
        dim=0,
    ).to(device)

    print(
        "physical:",
        tuple(physical.shape),
    )

    print(
        "unfrozen visual:",
        tuple(visual.shape),
    )

    return physical, visual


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
        batch_size,
    ):

        img = torch.as_tensor(
            frames[
                i:i + batch_size
            ],
            device=device,
        ).float().div_(255.0)

        cx, cy = soft_centroid(
            soft_purple_mask(
                img
            )
        )

        xs.append(
            CALIB_X_SLOPE
            * cx
            + CALIB_X_INTERCEPT
        )

        ys.append(
            CALIB_Y_SLOPE
            * cy
            + CALIB_Y_INTERCEPT
        )

    return (
        torch.cat(xs),
        torch.cat(ys),
    )


def main(args):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        and not args.cpu
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    print(
        "\nUNFROZEN BASELINE"
    )

    print(
        "Physical: 0:3"
    )

    print(
        "Diffused visual: 3:128"
    )

    print(
        "Visual dim:",
        VISUAL_DIM,
    )


    if args.smoke_test:

        args.max_files = 2
        args.frames_per_file = 8
        args.epochs = 2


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


    for p in vae.parameters():
        p.requires_grad_(False)


    print(
        "VAE epoch:",
        vae_ckpt.get("epoch"),
    )


    frames = load_frames(
        args.train_dir,
        args.max_files,
        args.frames_per_file,
    )


    physical_all, visual_all = (
        encode_all(
            vae,
            frames,
            args.batch_size,
            device,
        )
    )


    target_x, target_y = (
        constraint_targets(
            frames,
            device,
            args.batch_size,
        )
    )


    visual_mean = visual_all.mean(
        dim=0
    )


    visual_std = visual_all.std(
        dim=0
    )


    visual_std = torch.where(
        visual_std < 1e-8,
        torch.ones_like(
            visual_std
        ),
        visual_std,
    )


    os.makedirs(
        args.save_dir,
        exist_ok=True,
    )


    np.save(
        f"{args.save_dir}/visual_mean.npy",
        visual_mean.cpu().numpy(),
    )


    np.save(
        f"{args.save_dir}/visual_std.npy",
        visual_std.cpu().numpy(),
    )


    score_net = NCSNppLinear(
        latent_dim=VISUAL_DIM,
        physical_dim=COND_DIM,
        nf=128,
        ch_mult=(
            1,
            2,
            2,
        ),
        num_res_blocks=2,
        temb_dim=128,
    ).to(device)


    diffusion = DiffusionProcess(
        T=1000,
        device=device,
    )


    optimizer = torch.optim.Adam(
        score_net.parameters(),
        lr=args.lr,
    )


    n = len(
        visual_all
    )


    best = float(
        "inf"
    )


    for epoch in range(
        1,
        args.epochs + 1,
    ):

        score_net.train()

        perm = torch.randperm(
            n,
            device=device,
        )


        total_score = 0.0
        total_constraint = 0.0
        batches = 0


        for i in range(
            0,
            n,
            args.batch_size,
        ):

            idx = perm[
                i:i + args.batch_size
            ]


            visual = visual_all[
                idx
            ]

            physical = physical_all[
                idx
            ]

            tx = target_x[
                idx
            ]

            ty = target_y[
                idx
            ]


            visual_norm = (
                visual
                - visual_mean
            ) / visual_std


            t = torch.randint(
                0,
                1000,
                (
                    visual.shape[0],
                ),
                device=device,
            )


            noisy, noise = (
                diffusion.add_noise(
                    visual_norm,
                    t,
                )
            )


            predicted_noise = (
                score_net(
                    noisy,
                    t,
                    physical,
                )
            )


            score_loss = (
                nn.functional.mse_loss(
                    predicted_noise,
                    noise,
                )
            )


            alpha_bar = (
                diffusion.alpha_bars[
                    t
                ]
                .to(device)
                .view(
                    -1,
                    1,
                )
            )


            visual0_norm = (
                noisy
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


            visual0 = (
                visual0_norm
                * visual_std
                + visual_mean
            )


            z = torch.cat(
                [
                    physical,
                    visual0,
                ],
                dim=1,
            )


            img = vae.decode(
                z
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

            batches += 1


        avg_score = (
            total_score
            / batches
        )


        avg_constraint = (
            total_constraint
            / batches
        )


        avg_total = (
            avg_score
            + args.lambda_c
            * avg_constraint
        )


        if avg_total < best:

            best = avg_total


            torch.save(
                {
                    "epoch":
                        epoch,

                    "score_net":
                        score_net.state_dict(),

                    "loss":
                        best,

                    "score_loss":
                        avg_score,

                    "constraint_loss":
                        avg_constraint,

                    "visual_dim":
                        VISUAL_DIM,

                    "condition_dim":
                        COND_DIM,

                    "lambda_c":
                        args.lambda_c,
                },

                f"{args.save_dir}/best.pt",
            )


        print(
            f"Epoch "
            f"{epoch:3d}/"
            f"{args.epochs} | "
            f"score="
            f"{avg_score:.6f} | "
            f"constraint="
            f"{avg_constraint:.6f} | "
            f"total="
            f"{avg_total:.6f} | "
            f"best="
            f"{best:.6f}"
        )


    print(
        "\nTraining complete."
    )

    print(
        "Best:",
        best,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--vae-checkpoint",
        default=(
            "../in-conti/checkpoints/"
            "intrinsic_aadesh_background_supervised/"
            "best.pt"
        ),
    )


    parser.add_argument(
        "--train-dir",
        default=(
            "/blue/iruchkin/a.toshniwal/"
            "tea_lab/tea_lab/PIWM/"
            "dynamic/data/lunar/"
            "lunar_discrete/train"
        ),
    )


    parser.add_argument(
        "--save-dir",
        default=(
            "./checkpoints/"
            "score_intrinsic_unfrozen"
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


    main(
        parser.parse_args()
    )
