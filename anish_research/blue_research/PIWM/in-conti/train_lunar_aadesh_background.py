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
# INTRINSIC VAE
# ============================================================

class IntrinsicVAE(nn.Module):
    def __init__(self, latent_dim=128, state_dim=3, image_channels=3):
        super().__init__()

        self.latent_dim = latent_dim
        self.state_dim = state_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(image_channels, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.ReLU(),
        )

        # 96x128 -> 48x64 -> 24x32 -> 12x16 -> 6x8 -> 3x4
        self.fc_mu = nn.Linear(512 * 3 * 4, latent_dim)
        self.fc_logvar = nn.Linear(512 * 3 * 4, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, 512 * 3 * 4)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, image_channels, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        h = h.reshape(h.size(0), -1)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(h.size(0), 512, 3, 4)

        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)

        return recon, mu, logvar


# ============================================================
# SAME-TRAJECTORY PAIR DATASET
# ============================================================

class AadeshBackgroundPairDataset(IterableDataset):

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
            files = files[worker.id::worker.num_workers]

        rng = random.Random(torch.initial_seed())

        if self.shuffle_files:
            rng.shuffle(files)

        for path in files:

            try:
                data = np.load(path)

                images = data["image"]
                states = data["state"]

                T = len(images)

                if T < 2:
                    continue

                # Aadesh state order:
                # x, y, vx, vy, angle, angular_vel, ...
                physical_states = states[:, [0, 1, 4]]

                # Every frame gets paired with another frame
                # from the SAME trajectory.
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

                    yield image1, state1, image2, state2

            except Exception as e:
                print(f"Skipping {path}: {e}")


# ============================================================
# NORMAL INTRINSIC LOSS
# ============================================================

def normal_intrinsic_loss(
    recon_x,
    x,
    mu,
    logvar,
    state,
    state_weight,
    kl_weight,
):

    recon_loss = nn.functional.binary_cross_entropy(
        recon_x,
        x,
        reduction="sum",
    )

    kld = -0.5 * torch.sum(
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    # first 3 dimensions:
    # x, y, theta
    state_pred = mu[:, :3]

    state_loss = nn.functional.mse_loss(
        state_pred,
        state,
        reduction="sum",
    )

    loss = (
        recon_loss
        + kl_weight * kld
        + state_weight * state_loss
    )

    return loss, recon_loss, kld, state_loss


# ============================================================
# TRAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-files", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument(
        "--bg-dim",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--bg-weight",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            "/blue/iruchkin/anish.mannem/PIWM/"
            "in-conti/checkpoints/"
            "intrinsic_aadesh_background_smoke"
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # CONFIG
    # --------------------------------------------------------

    latent_dim = 128
    state_dim = 3

    learning_rate = 1e-4
    kl_weight = 1.0
    state_weight = 1000.0

    data_root = (
        "/blue/iruchkin/a.toshniwal/"
        "tea_lab/tea_lab/PIWM/dynamic/data/"
        "lunar/lunar_discrete/train"
    )

    # Layout:
    #
    # 0:3       = physical x,y,theta
    # 3:bg_start = other/non-background
    # bg_start:128 = background
    #
    bg_start = latent_dim - args.bg_dim

    if bg_start <= state_dim:
        raise ValueError(
            "Background dimensions overlap physical dimensions."
        )

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n==========================================")
    print("Intrinsic Background-Separation Training")
    print("==========================================")

    print("Device:", device)
    print("Data:", data_root)

    print("\nLatent layout:")
    print("Physical:       dims 0:3")
    print(f"Non-background: dims 3:{bg_start}")
    print(f"Background:     dims {bg_start}:128")

    print("\nBackground dimensions:", args.bg_dim)
    print("Background loss weight:", args.bg_weight)
    print("Max trajectories:", args.max_files)
    print("Epochs:", args.epochs)
    print("Save dir:", args.save_dir)

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    dataset = AadeshBackgroundPairDataset(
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
    # MODEL
    # --------------------------------------------------------

    model = IntrinsicVAE(
        latent_dim=latent_dim,
        state_dim=state_dim,
    ).to(device)
    baseline_checkpoint = (
        "/blue/iruchkin/anish.mannem/PIWM/"
        "in-conti/checkpoints/intrinsic_aadesh_baseline/best.pt"
    )

    print("\nLoading baseline checkpoint:")
    print(baseline_checkpoint)

    ckpt = torch.load(
        baseline_checkpoint,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        ckpt["model_state_dict"]
    )

    print(
        "Loaded baseline checkpoint from epoch:",
        ckpt.get("epoch")
    )

    print(
      "Baseline loss:",
      ckpt.get("loss")
    )



    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    print(
        "\nModel parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    best_loss = float("inf")

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for epoch in range(args.epochs):

        model.train()

        total_loss = 0.0
        total_recon = 0.0
        total_kld = 0.0
        total_state = 0.0
        total_bg = 0.0

        total_bg_raw = 0.0

        num_samples = 0

        progress = tqdm(
            loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}"
        )

        for (
            image1,
            state1,
            image2,
            state2
        ) in progress:

            image1 = image1.to(device)
            image2 = image2.to(device)

            state1 = state1.to(device)
            state2 = state2.to(device)

            optimizer.zero_grad()

            # ------------------------------------------------
            # Encode/reconstruct both SAME-TRAJECTORY frames
            # ------------------------------------------------

            recon1, mu1, logvar1 = model(image1)
            recon2, mu2, logvar2 = model(image2)

            loss1, recon_loss1, kld1, state_loss1 = (
                normal_intrinsic_loss(
                    recon1,
                    image1,
                    mu1,
                    logvar1,
                    state1,
                    state_weight,
                    kl_weight,
                )
            )

            loss2, recon_loss2, kld2, state_loss2 = (
                normal_intrinsic_loss(
                    recon2,
                    image2,
                    mu2,
                    logvar2,
                    state2,
                    state_weight,
                    kl_weight,
                )
            )

            # ------------------------------------------------
            # BACKGROUND CONSISTENCY
            # ------------------------------------------------

            bg1 = mu1[:, bg_start:]
            bg2 = mu2[:, bg_start:]

            # SAME trajectory:
            # background latents should remain similar.
            bg_loss = nn.functional.mse_loss(
                bg1,
                bg2,
                reduction="sum",
            )

            # ------------------------------------------------
            # TOTAL LOSS
            # ------------------------------------------------

            base_loss = 0.5 * (loss1 + loss2)

            loss = (
                base_loss
                + args.bg_weight * bg_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            bs = image1.size(0)

            num_samples += bs

            total_loss += loss.item()

            total_recon += (
                0.5
                * (
                    recon_loss1.item()
                    + recon_loss2.item()
                )
            )

            total_kld += (
                0.5
                * (
                    kld1.item()
                    + kld2.item()
                )
            )

            total_state += (
                0.5
                * (
                    state_loss1.item()
                    + state_loss2.item()
                )
            )

            total_bg_raw += bg_loss.item()
            total_bg += args.bg_weight * bg_loss.item()

        if num_samples == 0:
            raise RuntimeError("Dataset produced zero samples.")

        avg_loss = total_loss / num_samples
        avg_recon = total_recon / num_samples
        avg_kld = total_kld / num_samples
        avg_state = total_state / num_samples
        avg_bg_raw = total_bg_raw / num_samples
        avg_bg_weighted = total_bg / num_samples

        print("\n------------------------------------------")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print("------------------------------------------")

        print(f"Samples:                {num_samples}")
        print(f"Total loss/sample:      {avg_loss:.6f}")
        print(f"Recon loss/sample:      {avg_recon:.6f}")
        print(f"KLD/sample:             {avg_kld:.6f}")
        print(f"State loss/sample:      {avg_state:.6f}")
        print(f"BG raw loss/sample:     {avg_bg_raw:.6f}")
        print(f"BG weighted/sample:     {avg_bg_weighted:.6f}")

        if avg_loss < best_loss:

            best_loss = avg_loss

            checkpoint_path = os.path.join(
                args.save_dir,
                "best.pt"
            )

            torch.save(
                {
                    "epoch": epoch + 1,

                    "model_state_dict":
                        model.state_dict(),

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

                    "bg_weight":
                        args.bg_weight,

                    "max_files":
                        args.max_files,
                },
                checkpoint_path,
            )

            print(
                "\nSaved best checkpoint:",
                checkpoint_path
            )

    print("\n==========================================")
    print("Training complete")
    print("Best loss:", best_loss)
    print("==========================================")


if __name__ == "__main__":
    main()
