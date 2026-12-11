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

# ============================================================
# HIGH-RESOLUTION INTRINSIC VAE
#
# OLD:
#   96x128 -> ... -> 3x4
#
# NEW:
#   96x128 -> ... -> 6x8
#
# Latent dimension remains 128.
# ============================================================

class IntrinsicVAE(nn.Module):

    def __init__(
        self,
        latent_dim=128,
        state_dim=3,
        image_channels=3,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.state_dim = state_dim

        # ----------------------------------------------------
        # ENCODER
        #
        # 96x128
        # -> 48x64
        # -> 24x32
        # -> 12x16
        # -> 6x8
        # ----------------------------------------------------

        self.encoder = nn.Sequential(

            nn.Conv2d(
                image_channels,
                32,
                4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv2d(
                32,
                64,
                4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv2d(
                64,
                128,
                4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv2d(
                128,
                256,
                4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
        )

        # 256 x 6 x 8
        self.feature_dim = (
            256
            * 6
            * 8
        )

        self.fc_mu = nn.Linear(
            self.feature_dim,
            latent_dim,
        )

        self.fc_logvar = nn.Linear(
            self.feature_dim,
            latent_dim,
        )

        self.fc_decode = nn.Linear(
            latent_dim,
            self.feature_dim,
        )

        # ----------------------------------------------------
        # DECODER
        #
        # 6x8
        # -> 12x16
        # -> 24x32
        # -> 48x64
        # -> 96x128
        # ----------------------------------------------------

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                256,
                128,
                4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                128,
                64,
                4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                64,
                32,
                4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32,
                image_channels,
                4,
                stride=2,
                padding=1,
            ),
            nn.Sigmoid(),
        )

    def encode(
        self,
        x,
    ):

        h = self.encoder(
            x
        )

        h = h.reshape(
            h.size(0),
            -1,
        )

        mu = self.fc_mu(
            h
        )

        logvar = self.fc_logvar(
            h
        )

        return (
            mu,
            logvar,
        )


    def reparameterize(
        self,
        mu,
        logvar,
    ):

        std = torch.exp(
            0.5
            * logvar
        )

        eps = torch.randn_like(
            std
        )

        return (
            mu
            + eps * std
        )


    def decode(
        self,
        z,
    ):

        h = self.fc_decode(
            z
        )

        h = h.view(
            h.size(0),
            256,
            6,
            8,
        )

        return self.decoder(
            h
        )


    def forward(
        self,
        x,
    ):

        mu, logvar = self.encode(
            x
        )

        z = self.reparameterize(
            mu,
            logvar,
        )

        recon = self.decode(
            z
        )

        return (
            recon,
            mu,
            logvar,
        )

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

def intrinsic_loss(
    recon,
    image,
    mu,
    logvar,
    state,
    state_weight=1000.0,
    kl_weight=1.0,
):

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
# PARTIAL CHECKPOINT LOADING
# ============================================================

def load_compatible_weights(
    model,
    checkpoint_state,
):

    model_state = (
        model.state_dict()
    )

    compatible = {}

    skipped = []

    for key, value in checkpoint_state.items():

        if (
            key in model_state
            and
            model_state[key].shape
            == value.shape
        ):

            compatible[
                key
            ] = value

        else:

            skipped.append(
                key
            )

    model_state.update(
        compatible
    )

    model.load_state_dict(
        model_state
    )

    print(
        f"Loaded compatible VAE tensors: "
        f"{len(compatible)}"
    )

    print(
        f"Skipped incompatible tensors: "
        f"{len(skipped)}"
    )

    for key in skipped:

        print(
            "  skipped:",
            key,
        )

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
        "--save-dir",
        type=str,
        default="./checkpoints/intrinsic_aadesh_highress"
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
        "intrinsic_aadesh_background_supervised/best.pt"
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

    load_compatible_weights(
        model,
        ckpt[
            "model_state_dict"
        ],
    )

    print(
        "Loaded background checkpoint epoch:",
        ckpt.get("epoch")
    )

    background_head = BackgroundHead(
        bg_dim=args.bg_dim,
        output_dim=8,
    ).to(device)
    if "background_head_state_dict" in ckpt:

        background_head.load_state_dict(
            ckpt[
                "background_head_state_dict"
            ]
        )

        print(
            "Loaded background head from checkpoint"
        )

    else:

        print(
            "WARNING: background_head_state_dict "
            "not found in checkpoint"
        )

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

            loss1, recon_loss1, kld1, state_loss1 = intrinsic_loss(
                recon1,
                image1,
                mu1,
                logvar1,
                state1,
            )

            loss2, recon_loss2, kld2, state_loss2 = intrinsic_loss(
                recon2,
                image2,
                mu2,
                logvar2,
                state2,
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
