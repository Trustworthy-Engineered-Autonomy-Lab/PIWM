import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt

from train_lunar_aadesh_background import IntrinsicVAE


DATA_ROOT = (
    "/blue/iruchkin/a.toshniwal/"
    "tea_lab/tea_lab/PIWM/dynamic/data/"
    "lunar/lunar_discrete/train"
)

CHECKPOINT = (
    "/blue/iruchkin/anish.mannem/PIWM/"
    "in-conti/checkpoints/"
    "intrinsic_aadesh_background_supervised/best.pt"
)
OUTPUT_DIR = "./background_swap_images"

SEED = 42
NUM_PAIRS = 8


def load_middle_frame(path):
    d = np.load(path)

    images = d["image"]

    t = len(images) // 2

    image = images[t].astype(np.float32) / 255.0

    image_tensor = torch.from_numpy(
        image
    ).permute(2, 0, 1)

    return image, image_tensor, t


def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    latent_dim = checkpoint.get(
        "latent_dim",
        128
    )

    state_dim = checkpoint.get(
        "state_dim",
        3
    )

    bg_dim = checkpoint.get(
        "bg_dim",
        32
    )

    bg_start = checkpoint.get(
        "bg_start",
        latent_dim - bg_dim
    )

    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Checkpoint loss:", checkpoint.get("loss"))

    print("\nLatent layout:")
    print("Physical:       0:3")
    print(f"Non-background: 3:{bg_start}")
    print(f"Background:     {bg_start}:{latent_dim}")

    model = IntrinsicVAE(
        latent_dim=latent_dim,
        state_dim=state_dim
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------
    # Select trajectories
    # --------------------------------------------------

    files = sorted(
        glob.glob(
            os.path.join(
                DATA_ROOT,
                "shard_*",
                "*.npz"
            )
        )
    )

    rng = np.random.default_rng(SEED)

    selected = rng.choice(
        files,
        size=NUM_PAIRS * 2,
        replace=False
    )

    # --------------------------------------------------
    # Process trajectory pairs
    # --------------------------------------------------

    for i in range(NUM_PAIRS):

        path_a = selected[2 * i]
        path_b = selected[2 * i + 1]

        image_a, tensor_a, ta = load_middle_frame(
            path_a
        )

        image_b, tensor_b, tb = load_middle_frame(
            path_b
        )

        batch = torch.stack(
            [tensor_a, tensor_b]
        ).to(device)

        with torch.no_grad():

            mu, logvar = model.encode(batch)

            z_a = mu[0].clone()
            z_b = mu[1].clone()

            # Normal deterministic reconstructions
            recon_a = model.decode(
                z_a.unsqueeze(0)
            )[0]

            recon_b = model.decode(
                z_b.unsqueeze(0)
            )[0]

            # ------------------------------------------------
            # SWAP ONLY BACKGROUND
            # ------------------------------------------------

            z_a_bg_b = z_a.clone()

            z_a_bg_b[bg_start:] = (
                z_b[bg_start:]
            )

            swapped = model.decode(
                z_a_bg_b.unsqueeze(0)
            )[0]

        recon_a = (
            recon_a
            .cpu()
            .permute(1, 2, 0)
            .numpy()
        )

        recon_b = (
            recon_b
            .cpu()
            .permute(1, 2, 0)
            .numpy()
        )

        swapped = (
            swapped
            .cpu()
            .permute(1, 2, 0)
            .numpy()
        )

        # --------------------------------------------------
        # Plot
        # --------------------------------------------------

        fig, axes = plt.subplots(
            1,
            5,
            figsize=(18, 4)
        )

        axes[0].imshow(image_a)
        axes[0].set_title(
            f"Original A\n{os.path.basename(path_a)}"
        )
        axes[0].axis("off")

        axes[1].imshow(
            np.clip(recon_a, 0, 1)
        )
        axes[1].set_title(
            "Reconstruction A"
        )
        axes[1].axis("off")

        axes[2].imshow(image_b)
        axes[2].set_title(
            f"Original B\n{os.path.basename(path_b)}"
        )
        axes[2].axis("off")

        axes[3].imshow(
            np.clip(recon_b, 0, 1)
        )
        axes[3].set_title(
            "Reconstruction B"
        )
        axes[3].axis("off")

        axes[4].imshow(
            np.clip(swapped, 0, 1)
        )
        axes[4].set_title(
            "A + background latent from B"
        )
        axes[4].axis("off")

        plt.tight_layout()

        output_path = os.path.join(
            OUTPUT_DIR,
            f"background_swap_{i:02d}.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"Saved {output_path}"
        )

    print("\nDone.")
    print(
        f"Check images in: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
