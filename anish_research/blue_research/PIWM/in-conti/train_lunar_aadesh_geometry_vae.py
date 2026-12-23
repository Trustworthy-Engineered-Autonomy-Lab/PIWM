import os
import glob
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm

from train_lunar_aadesh_background import IntrinsicVAE


# ============================================================
# DATASET
# ============================================================

class AadeshBackgroundSupervisedDataset(IterableDataset):

    def __init__(
        self,
        root_dir,
        max_files=None,
        shuffle_files=True,
    ):
        super().__init__()

        self.files = sorted(
            glob.glob(
                os.path.join(
                    root_dir,
                    "shard_*",
                    "*.npz"
                )
            )
        )

        if max_files is not None:
            self.files = self.files[:max_files]

        self.shuffle_files = shuffle_files

        print(f"Found {len(self.files)} trajectory files")

    def __iter__(self):

        files = list(self.files)

        worker = get_worker_info()

        if worker is not None:
            files = files[
                worker.id::worker.num_workers
            ]

        rng = random.Random(torch.initial_seed())

        if self.shuffle_files:
            rng.shuffle(files)

        for path in files:

            try:
                d = np.load(path)

                images = d["image"]
                states = d["state"]

                T = len(images)

                if T < 2:
                    continue

                # physical target: x, y, theta
                physical_states = states[:, [0, 1, 4]]

                # useful varying terrain dimensions only
                terrain_y = d["terrain_y"].astype(np.float32)

                bg_target = terrain_y[
                    [0, 1, 2, 3, 7, 8, 9, 10]
                ].astype(np.float32)

                BG_MEAN = np.array([
                    3.3199115,
                    3.3076286,
                    3.2908700,
                    3.3007140,
                    3.3074980,
                    3.3106544,
                    3.2866400,
                    3.2921388,
                ], dtype=np.float32)

                BG_STD = np.array([
                    1.1366310,
                    1.1430031,
                    0.9199980,
                    0.6364914,
                    0.6412109,
                    0.9199772,
                    1.1430737,
                    1.1491129,
                ], dtype=np.float32)

                bg_target = (bg_target - BG_MEAN) / BG_STD

                # repeat same trajectory background target
                # for all frame pairs
                for t1 in range(T):

                    t2 = rng.randrange(T - 1)

                    if t2 >= t1:
                        t2 += 1

                    image1 = images[t1].astype(np.float32) / 255.0
                    image2 = images[t2].astype(np.float32) / 255.0

                    state1 = physical_states[t1].astype(np.float32)
                    state2 = physical_states[t2].astype(np.float32)

                    image1 = torch.from_numpy(
                        image1
                    ).permute(2, 0, 1)

                    image2 = torch.from_numpy(
                        image2
                    ).permute(2, 0, 1)

                    state1 = torch.from_numpy(state1)
                    state2 = torch.from_numpy(state2)

                    bg = torch.from_numpy(
                        bg_target.astype(np.float32)
                    )

                    yield image1, state1, image2, state2, bg

            except Exception as e:
                print(f"Skipping {path}: {e}")


# ============================================================
# BACKGROUND HEAD
# ============================================================

class BackgroundHead(nn.Module):

    def __init__(
        self,
        bg_dim=32,
        output_dim=8,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(bg_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, z_bg):
        return self.net(z_bg)


# ============================================================
# NORMAL INTRINSIC LOSS
# ============================================================
# ============================================================
# LANDER GEOMETRY LOSSES
# ============================================================

def hard_lander_mask(
    image,
):
    """
    image: (B, 3, H, W), values in [0,1]

    Returns hard target mask:
        (B, 1, H, W)
    """

    r = image[:, 0:1]
    g = image[:, 1:2]
    b = image[:, 2:3]

    purple = (
        (r > 0.20)
        &
        (b > 0.20)
        &
        (g < 0.55)
    )

    orange = (
        (r > 0.30)
        &
        (g > 0.05)
        &
        (g < 0.55)
        &
        (b < 0.35)
    )

    return (
        purple
        |
        orange
    ).float()


def dilate_binary_mask(
    mask,
    radius=3,
):

    kernel_size = (
        2 * radius
        + 1
    )

    return nn.functional.max_pool2d(
        mask,
        kernel_size=kernel_size,
        stride=1,
        padding=radius,
    )


def soft_lander_mask(
    image,
    temperature=20.0,
):
    """
    Differentiable approximation of the purple/orange
    lander detector.

    Returns values in [0,1].
    """

    r = image[:, 0:1]
    g = image[:, 1:2]
    b = image[:, 2:3]

    sigmoid = torch.sigmoid

    # Purple detector
    purple = (
        sigmoid(
            temperature
            * (r - 0.20)
        )
        *
        sigmoid(
            temperature
            * (b - 0.20)
        )
        *
        sigmoid(
            temperature
            * (0.55 - g)
        )
    )

    # Orange detector
    orange = (
        sigmoid(
            temperature
            * (r - 0.30)
        )
        *
        sigmoid(
            temperature
            * (g - 0.05)
        )
        *
        sigmoid(
            temperature
            * (0.55 - g)
        )
        *
        sigmoid(
            temperature
            * (0.35 - b)
        )
    )

    soft_mask = (
        1.0
        - (
            1.0 - purple
        )
        * (
            1.0 - orange
        )
    )

    return torch.clamp(
        soft_mask,
        0.0,
        1.0,
    )


def normalized_centroid(
    mask,
):
    """
    Differentiable centroid.

    x and y are normalized to [-1, 1].
    """

    batch_size, _, height, width = (
        mask.shape
    )

    xs = torch.linspace(
        -1.0,
        1.0,
        width,
        device=mask.device,
        dtype=mask.dtype,
    ).view(
        1,
        1,
        1,
        width,
    )

    ys = torch.linspace(
        -1.0,
        1.0,
        height,
        device=mask.device,
        dtype=mask.dtype,
    ).view(
        1,
        1,
        height,
        1,
    )

    mass = mask.sum(
        dim=(2, 3),
        keepdim=True,
    ) + 1e-8

    cx = (
        mask * xs
    ).sum(
        dim=(2, 3),
        keepdim=True,
    ) / mass

    cy = (
        mask * ys
    ).sum(
        dim=(2, 3),
        keepdim=True,
    ) / mass

    return (
        cx,
        cy,
    )


def lander_geometry_losses(
    recon,
    image,
):
    """
    Returns:

      lander_pixel_loss
      silhouette_loss
      centroid_loss
    """

    # --------------------------------------------------------
    # Ground-truth lander mask
    # --------------------------------------------------------

    target_mask = hard_lander_mask(
        image
    ).detach()

    # Small region surrounding the target lander.
    roi = dilate_binary_mask(
        target_mask,
        radius=3,
    ).detach()


    # ========================================================
    # 1. LANDER PIXEL RECONSTRUCTION
    # ========================================================

    pixel_bce = (
        nn.functional.binary_cross_entropy(
            recon,
            image,
            reduction="none",
        )
    )

    roi_rgb = roi.expand_as(
        pixel_bce
    )

    lander_pixel_loss = (
        (
            pixel_bce
            * roi_rgb
        ).sum()
        /
        (
            roi_rgb.sum()
            + 1e-8
        )
    )


    # ========================================================
    # 2. SILHOUETTE LOSS
    # ========================================================

    recon_soft_mask = soft_lander_mask(
        recon
    )

    # Compare only near the relevant lander region.
    silhouette_error = (
        recon_soft_mask
        - target_mask
    ) ** 2

    silhouette_loss = (
        (
            silhouette_error
            * roi
        ).sum()
        /
        (
            roi.sum()
            + 1e-8
        )
    )


    # ========================================================
    # 3. CENTROID LOSS
    # ========================================================

    target_cx, target_cy = (
        normalized_centroid(
            target_mask
        )
    )

    recon_cx, recon_cy = (
        normalized_centroid(
            recon_soft_mask
        )
    )

    centroid_loss = (
        (
            recon_cx
            - target_cx
        ) ** 2
        +
        (
            recon_cy
            - target_cy
        ) ** 2
    ).mean()


    return (
        lander_pixel_loss,
        silhouette_loss,
        centroid_loss,
    )
def intrinsic_loss(
    recon,
    image,
    mu,
    logvar,
    state,
    state_weight=1000.0,
    kl_weight=1.0,
    lander_pixel_weight=500.0,
    silhouette_weight=500.0,
    centroid_weight=1000.0,
):

    # ========================================================
    # STANDARD VAE RECONSTRUCTION
    # ========================================================

    recon_loss = (
        nn.functional.binary_cross_entropy(
            recon,
            image,
            reduction="sum",
        )
    )


    # ========================================================
    # KL
    # ========================================================

    kld = -0.5 * torch.sum(
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )


    # ========================================================
    # PHYSICAL LATENT: x, y, theta
    # ========================================================

    state_pred = mu[:, :3]

    state_loss = (
        nn.functional.mse_loss(
            state_pred,
            state,
            reduction="sum",
        )
    )


    # ========================================================
    # LANDER GEOMETRY
    # ========================================================

    (
        lander_pixel_loss,
        silhouette_loss,
        centroid_loss,
    ) = lander_geometry_losses(
        recon,
        image,
    )


    total = (
        recon_loss
        +
        kl_weight
        * kld
        +
        state_weight
        * state_loss
        +
        lander_pixel_weight
        * lander_pixel_loss
        +
        silhouette_weight
        * silhouette_loss
        +
        centroid_weight
        * centroid_loss
    )


    return (
        total,
        recon_loss,
        kld,
        state_loss,
        lander_pixel_loss,
        silhouette_loss,
        centroid_loss,
    )

    recon_loss = nn.functional.binary_cross_entropy(
        recon,
        image,
        reduction="sum",
    )

    kld = -0.5 * torch.sum(
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    state_pred = mu[:, :3]

    state_loss = nn.functional.mse_loss(
        state_pred,
        state,
        reduction="sum",
    )

    total = (
        recon_loss
        + kl_weight * kld
        + state_weight * state_loss
    )

    return total, recon_loss, kld, state_loss


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-files", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--bg-dim", type=int, default=32)
    parser.add_argument("--consistency-weight", type=float, default=10.0)
    parser.add_argument("--prediction-weight", type=float, default=100.0)
    
    parser.add_argument(
        "--lander-pixel-weight",
        type=float,
        default=500.0,
    )

    parser.add_argument(
        "--silhouette-weight",
        type=float,
        default=500.0,
    )

    parser.add_argument(
        "--centroid-weight",
        type=float,
        default=1000.0,
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="./checkpoints/intrinsic_aadesh_background_supervised_smoke"
    )

    args = parser.parse_args()

    latent_dim = 128
    state_dim = 3

    learning_rate = 1e-4

    bg_start = latent_dim - args.bg_dim

    data_root = (
        "/blue/iruchkin/a.toshniwal/"
        "tea_lab/tea_lab/PIWM/dynamic/data/"
        "lunar/lunar_discrete/train"
    )

    checkpoint_path = (
        "/blue/iruchkin/anish.mannem/PIWM/"
        "in-conti/checkpoints/"
        "intrinsic_aadesh_background/best.pt"
    )

    os.makedirs(
        args.save_dir,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n==========================================")
    print("BACKGROUND-SUPERVISED INTRINSIC TRAINING")
    print("==========================================")

    print("Device:", device)
    print("Background dims:", f"{bg_start}:128")
    print("Consistency weight:", args.consistency_weight)
    print("Prediction weight:", args.prediction_weight)
    
    print(
        "Lander pixel weight:",
        args.lander_pixel_weight,
    )

    print(
        "Silhouette weight:",
        args.silhouette_weight,
    )

    print(
        "Centroid weight:",
        args.centroid_weight,
    )    

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    dataset = AadeshBackgroundSupervisedDataset(
        root_dir=data_root,
        max_files=args.max_files,
        shuffle_files=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # --------------------------------------------------------
    # LOAD EXISTING BACKGROUND MODEL
    # --------------------------------------------------------

    model = IntrinsicVAE(
        latent_dim=latent_dim,
        state_dim=state_dim,
    ).to(device)

    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        ckpt["model_state_dict"]
    )

    print(
        "Loaded background checkpoint epoch:",
        ckpt.get("epoch")
    )

    background_head = BackgroundHead(
        bg_dim=args.bg_dim,
        output_dim=8,
    ).to(device)

    optimizer = optim.Adam(
        list(model.parameters())
        + list(background_head.parameters()),
        lr=learning_rate,
    )

    best_loss = float("inf")

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    for epoch in range(args.epochs):

        model.train()
        background_head.train()

        total_loss = 0.0
        total_consistency = 0.0
        total_prediction = 0.0
        total_recon = 0.0
        total_state = 0.0
        total_lander_pixel = 0.0
        total_silhouette = 0.0
        total_centroid = 0.0

        num_samples = 0

        for (
            image1,
            state1,
            image2,
            state2,
            bg_target
        ) in tqdm(
            loader,
            desc=f"Epoch {epoch+1}/{args.epochs}"
        ):

            image1 = image1.to(device)
            image2 = image2.to(device)

            state1 = state1.to(device)
            state2 = state2.to(device)

            bg_target = bg_target.to(device)

            optimizer.zero_grad()

            recon1, mu1, logvar1 = model(image1)
            recon2, mu2, logvar2 = model(image2)

            (
                loss1,
                recon_loss1,
                kld1,
                state_loss1,
                lander_pixel_loss1,
                silhouette_loss1,
                centroid_loss1,
            ) = intrinsic_loss(
                recon1,
                image1,
                mu1,
                logvar1,
                state1,
                lander_pixel_weight=
                    args.lander_pixel_weight,
                silhouette_weight=
                    args.silhouette_weight,
                centroid_weight=
                    args.centroid_weight,
            )

            (
                loss2,
                recon_loss2,
                kld2,
                state_loss2,
                lander_pixel_loss2,
                silhouette_loss2,
                centroid_loss2,
            ) = intrinsic_loss(
                recon2,
                image2,
                mu2,
                logvar2,
                state2,
                lander_pixel_weight=
                    args.lander_pixel_weight,
                silhouette_weight=
                    args.silhouette_weight,
                centroid_weight=
                    args.centroid_weight,
            )

            z_bg1 = mu1[:, bg_start:]
            z_bg2 = mu2[:, bg_start:]

            # ----------------------------------------------
            # SAME-TRAJECTORY CONSISTENCY
            # ----------------------------------------------

            consistency_loss = nn.functional.mse_loss(
                z_bg1,
                z_bg2,
                reduction="sum",
            )

            # ----------------------------------------------
            # BACKGROUND TERRAIN PREDICTION
            # ----------------------------------------------

            pred_bg1 = background_head(z_bg1)
            pred_bg2 = background_head(z_bg2)

            prediction_loss1 = nn.functional.mse_loss(
                pred_bg1,
                bg_target,
                reduction="sum",
            )

            prediction_loss2 = nn.functional.mse_loss(
                pred_bg2,
                bg_target,
                reduction="sum",
            )

            prediction_loss = 0.5 * (
                prediction_loss1
                + prediction_loss2
            )

            base_loss = 0.5 * (
                loss1 + loss2
            )

            loss = (
                base_loss
                + args.consistency_weight * consistency_loss
                + args.prediction_weight * prediction_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(model.parameters())
                + list(background_head.parameters()),
                max_norm=5.0,
            )

            optimizer.step()

            bs = image1.size(0)

            num_samples += bs

            total_loss += loss.item()

            total_consistency += (
                consistency_loss.item()
            )

            total_prediction += (
                prediction_loss.item()
            )

            total_recon += (
                0.5
                * (
                    recon_loss1.item()
                    + recon_loss2.item()
                )
            )

            total_state += (
                0.5
                * (
                    state_loss1.item()
                    + state_loss2.item()
                )
            )
            
            total_lander_pixel += (
                0.5
                * (
                    lander_pixel_loss1.item()
                    +
                    lander_pixel_loss2.item()
                )
            )

            total_silhouette += (
                0.5
                * (
                    silhouette_loss1.item()
                    +
                    silhouette_loss2.item()
                )
            )

            total_centroid += (
                0.5
                * (
                    centroid_loss1.item()
                    +
                    centroid_loss2.item()
                )
            )


        avg_loss = total_loss / num_samples

        avg_consistency = (
            total_consistency / num_samples
        )

        avg_prediction = (
            total_prediction / num_samples
        )

        avg_recon = (
            total_recon / num_samples
        )

        avg_state = (
            total_state / num_samples
        )

        print("\n------------------------------------------")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print("------------------------------------------")

        print(f"Samples:                  {num_samples}")
        print(f"Total loss/sample:        {avg_loss:.6f}")
        print(f"Recon loss/sample:        {avg_recon:.6f}")
        print(f"State loss/sample:        {avg_state:.6f}")
        print(f"Consistency loss/sample:  {avg_consistency:.6f}")
        print(f"Prediction loss/sample:   {avg_prediction:.6f}")

        if avg_loss < best_loss:

            best_loss = avg_loss

            save_path = os.path.join(
                args.save_dir,
                "best.pt"
            )

            torch.save(
                {
                    "epoch": epoch + 1,

                    "model_state_dict":
                        model.state_dict(),

                    "background_head_state_dict":
                        background_head.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "loss":
                        avg_loss,

                    "latent_dim":
                        latent_dim,

                    "state_dim":
                        state_dim,

                    "bg_dim":
                        args.bg_dim,

                    "bg_start":
                        bg_start,

                    "consistency_weight":
                        args.consistency_weight,

                    "prediction_weight":
                        args.prediction_weight,
                },
                save_path,
            )

            print(
                "Saved best checkpoint:",
                save_path
            )

    print("\n==========================================")
    print("Training complete")
    print("Best loss:", best_loss)
    print("==========================================")


if __name__ == "__main__":
    main()
