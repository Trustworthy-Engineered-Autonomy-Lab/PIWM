import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt

from train_lunar_aadesh_baseline import IntrinsicVAE


DATA_ROOT = (
    "/blue/iruchkin/a.toshniwal/tea_lab/tea_lab/"
    "PIWM/dynamic/data/lunar/lunar_discrete/train"
)

CHECKPOINT = (
    "/blue/iruchkin/anish.mannem/PIWM/in-conti/"
    "checkpoints/intrinsic_aadesh_baseline/best.pt"
)

OUTPUT_DIR = "./baseline_aadesh_images"

NUM_IMAGES = 12
SEED = 42


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # -------------------------
    # Pick fixed trajectory files
    # -------------------------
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

    selected_files = rng.choice(
        files,
        size=NUM_IMAGES,
        replace=False
    )

    images = []
    states = []
    metadata = []

    for path in selected_files:

        d = np.load(path)

        frames = d["image"]
        state = d["state"]

        # pick middle frame from each trajectory
        t = len(frames) // 2

        img = frames[t].astype(np.float32) / 255.0

        # x, y, theta = indices 0,1,4
        phys = state[t, [0, 1, 4]].astype(np.float32)

        images.append(img)
        states.append(phys)

        metadata.append(
            (os.path.basename(path), t)
        )

    images_np = np.stack(images)

    images_tensor = torch.from_numpy(
        images_np
    ).permute(0, 3, 1, 2).to(device)

    states_np = np.stack(states)

    # -------------------------
    # Load model
    # -------------------------
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    model = IntrinsicVAE(
        latent_dim=128,
        state_dim=3
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Loaded epoch:", checkpoint.get("epoch"))
    print("Checkpoint loss:", checkpoint.get("loss"))

    # -------------------------
    # Encode + deterministic decode
    # -------------------------
    with torch.no_grad():

        mu, logvar = model.encode(
            images_tensor
        )

        # deterministic reconstruction
        recon = model.decode(mu)

    recon_np = (
        recon
        .cpu()
        .permute(0, 2, 3, 1)
        .numpy()
    )

    latent_np = mu.cpu().numpy()

    # -------------------------
    # Save individual images
    # -------------------------
    for i in range(NUM_IMAGES):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(8, 4)
        )

        axes[0].imshow(images_np[i])

        axes[0].set_title(
            f"Original\n"
            f"x={states_np[i,0]:.3f}, "
            f"y={states_np[i,1]:.3f}, "
            f"theta={states_np[i,2]:.3f}"
        )

        axes[0].axis("off")

        axes[1].imshow(
            np.clip(
                recon_np[i],
                0,
                1
            )
        )

        axes[1].set_title(
            f"Baseline reconstruction\n"
            f"latent="
            f"({latent_np[i,0]:.3f}, "
            f"{latent_np[i,1]:.3f}, "
            f"{latent_np[i,2]:.3f})"
        )

        axes[1].axis("off")

        fig.suptitle(
            f"{metadata[i][0]} | frame {metadata[i][1]}"
        )

        plt.tight_layout()

        out = os.path.join(
            OUTPUT_DIR,
            f"baseline_{i:02d}.png"
        )

        plt.savefig(
            out,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved:", out)

    # -------------------------
    # Save grid
    # -------------------------
    fig, axes = plt.subplots(
        2,
        NUM_IMAGES,
        figsize=(NUM_IMAGES * 2.2, 5)
    )

    for i in range(NUM_IMAGES):

        axes[0, i].imshow(
            images_np[i]
        )

        axes[0, i].axis("off")

        axes[1, i].imshow(
            np.clip(
                recon_np[i],
                0,
                1
            )
        )

        axes[1, i].axis("off")

    axes[0, 0].set_ylabel(
        "Original",
        fontsize=12
    )

    axes[1, 0].set_ylabel(
        "Baseline",
        fontsize=12
    )

    plt.tight_layout()

    grid_path = os.path.join(
        OUTPUT_DIR,
        "baseline_grid.png"
    )

    plt.savefig(
        grid_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nDone.")
    print("Grid:", grid_path)

    print("\nSelected samples:")

    for i, (f, t) in enumerate(metadata):
        print(i, f, "frame", t)


if __name__ == "__main__":
    main()
