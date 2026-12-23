import os
import glob
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm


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


class AadeshIntrinsicDataset(IterableDataset):

    def __init__(
        self,
        root_dir,
        max_files=None,
        shuffle_files=True,
    ):
        super().__init__()

        self.root_dir = root_dir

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

        if self.shuffle_files:
            random.shuffle(files)

        for path in files:

            try:
                data = np.load(path)

                images = data["image"]

                # state order:
                # x, y, vx, vy, angle, angular_vel, ...
                states = data["state"][:, [0, 1, 4]]

                for image, state in zip(images, states):

                    image = (
                        image.astype(np.float32) / 255.0
                    )

                    image = torch.from_numpy(
                        image
                    ).permute(2, 0, 1)

                    state = torch.from_numpy(
                        state.astype(np.float32)
                    )

                    yield image, state

            except Exception as e:
                print(f"Skipping {path}: {e}")


def intrinsic_vae_loss(
    recon_x,
    x,
    mu,
    logvar,
    state,
    state_weight=1000.0,
    kl_weight=1.0,
):

    bce = nn.functional.binary_cross_entropy(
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

    # Intrinsic physical latent:
    # first three dimensions = x, y, theta
    state_pred = mu[:, :3]

    state_loss = nn.functional.mse_loss(
        state_pred,
        state,
        reduction="sum",
    )

    total_loss = (
        bce
        + kl_weight * kld
        + state_weight * state_loss
    )

    return total_loss, bce, kld, state_loss


def main():

    # -------------------------
    # CONFIG
    # -------------------------

    latent_dim = 128
    state_dim = 3

    batch_size = 32

    # SMOKE TEST FIRST
    num_epochs = 20
    max_files = 1000

    learning_rate = 1e-4

    kl_weight = 1.0
    state_weight = 1000.0

    data_root = (
        "/blue/iruchkin/a.toshniwal/"
        "tea_lab/tea_lab/PIWM/dynamic/data/"
        "lunar/lunar_discrete/train"
    )

    save_dir = (
        "/blue/iruchkin/anish.mannem/"
        "PIWM/in-conti/checkpoints/"
        "intrinsic_aadesh_baseline"
    )

    os.makedirs(
        save_dir,
        exist_ok=True
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Data root: {data_root}")
    print(f"Save dir: {save_dir}")

    # -------------------------
    # DATA
    # -------------------------

    dataset = AadeshIntrinsicDataset(
        root_dir=data_root,
        max_files=max_files,
        shuffle_files=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=2,
    )

    # -------------------------
    # MODEL
    # -------------------------

    model = IntrinsicVAE(
        latent_dim=latent_dim,
        state_dim=state_dim,
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    print(
        "Model parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}",
    )

    print(
        f"Latent dim: {latent_dim}"
    )

    print(
        "Physical latent dims:",
        "0=x, 1=y, 2=theta"
    )

    best_loss = float("inf")

    # -------------------------
    # TRAIN
    # -------------------------

    for epoch in range(num_epochs):

        model.train()

        total_loss = 0.0
        total_bce = 0.0
        total_kld = 0.0
        total_state_loss = 0.0

        num_samples = 0

        loader = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{num_epochs}",
        )

        for batch_img, batch_state in loader:

            batch_img = batch_img.to(device)
            batch_state = batch_state.to(device)

            optimizer.zero_grad()

            recon_batch, mu, logvar = model(
                batch_img
            )

            loss, bce, kld, state_loss = (
                intrinsic_vae_loss(
                    recon_batch,
                    batch_img,
                    mu,
                    logvar,
                    batch_state,
                    state_weight=state_weight,
                    kl_weight=kl_weight,
                )
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            bs = batch_img.size(0)

            num_samples += bs

            total_loss += loss.item()
            total_bce += bce.item()
            total_kld += kld.item()
            total_state_loss += state_loss.item()

        if num_samples == 0:
            raise RuntimeError(
                "Dataset produced zero samples"
            )

        avg_loss = (
            total_loss / num_samples
        )

        avg_bce = (
            total_bce / num_samples
        )

        avg_kld = (
            total_kld / num_samples
        )

        avg_state = (
            total_state_loss / num_samples
        )

        print(
            f"\nEpoch [{epoch + 1}/{num_epochs}]"
        )

        print(
            f"Samples: {num_samples}"
        )

        print(
            f"Loss: {avg_loss:.6f}"
        )

        print(
            f"BCE: {avg_bce:.6f}"
        )

        print(
            f"KLD: {avg_kld:.6f}"
        )

        print(
            f"State loss: {avg_state:.6f}"
        )

        if avg_loss < best_loss:

            best_loss = avg_loss

            path = os.path.join(
                save_dir,
                "best.pt",
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": avg_loss,
                    "latent_dim": latent_dim,
                    "state_dim": state_dim,
                    "max_files": max_files,
                },
                path,
            )

            print(
                f"Saved best checkpoint: {path}"
            )

    print(
        f"\nTraining complete."
    )

    print(
        f"Best loss: {best_loss:.6f}"
    )


if __name__ == "__main__":
    main()
