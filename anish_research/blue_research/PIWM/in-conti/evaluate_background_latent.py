import os
import glob
import random
import numpy as np
import torch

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

NUM_TRAJECTORIES = 200
PAIRS_PER_TRAJECTORY = 5
SEED = 42


def load_frame(path, t):
    d = np.load(path)
    image = d["image"][t].astype(np.float32) / 255.0
    image = torch.from_numpy(image).permute(2, 0, 1)
    return image


def main():

    random.seed(SEED)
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
        weights_only=False,
    )

    latent_dim = checkpoint.get("latent_dim", 128)
    state_dim = checkpoint.get("state_dim", 3)
    bg_dim = checkpoint.get("bg_dim", 32)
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
        state_dim=state_dim,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------
    # Get trajectory files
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

    rng = random.Random(SEED)

    selected = rng.sample(
        files,
        min(NUM_TRAJECTORIES, len(files))
    )

    same_distances = []
    different_distances = []

    # --------------------------------------------------
    # SAME-TRAJECTORY distances
    # --------------------------------------------------

    with torch.no_grad():

        for path in selected:

            d = np.load(path)
            T = len(d["image"])

            if T < 2:
                continue

            for _ in range(PAIRS_PER_TRAJECTORY):

                t1, t2 = rng.sample(
                    range(T),
                    2
                )

                img1 = load_frame(path, t1)
                img2 = load_frame(path, t2)

                batch = torch.stack(
                    [img1, img2]
                ).to(device)

                mu, _ = model.encode(batch)

                bg1 = mu[0, bg_start:]
                bg2 = mu[1, bg_start:]

                dist = torch.norm(
                    bg1 - bg2,
                    p=2
                ).item()

                same_distances.append(dist)

        # --------------------------------------------------
        # DIFFERENT-TRAJECTORY distances
        # --------------------------------------------------

        for _ in range(
            len(same_distances)
        ):

            path1, path2 = rng.sample(
                selected,
                2
            )

            d1 = np.load(path1)
            d2 = np.load(path2)

            t1 = rng.randrange(
                len(d1["image"])
            )

            t2 = rng.randrange(
                len(d2["image"])
            )

            img1 = load_frame(path1, t1)
            img2 = load_frame(path2, t2)

            batch = torch.stack(
                [img1, img2]
            ).to(device)

            mu, _ = model.encode(batch)

            bg1 = mu[0, bg_start:]
            bg2 = mu[1, bg_start:]

            dist = torch.norm(
                bg1 - bg2,
                p=2
            ).item()

            different_distances.append(dist)

    same = np.array(same_distances)
    diff = np.array(different_distances)

    print("\n========================================")
    print("BACKGROUND LATENT EVALUATION")
    print("========================================")

    print("\nSame trajectory:")
    print("Pairs:", len(same))
    print("Mean distance:", same.mean())
    print("Std:", same.std())
    print("Median:", np.median(same))

    print("\nDifferent trajectories:")
    print("Pairs:", len(diff))
    print("Mean distance:", diff.mean())
    print("Std:", diff.std())
    print("Median:", np.median(diff))

    ratio = (
        same.mean() / diff.mean()
        if diff.mean() > 0
        else float("inf")
    )

    print("\nSame / Different ratio:")
    print(ratio)

    print("\nInterpretation:")

    if diff.mean() < 1e-4:
        print(
            "WARNING: background latent may have collapsed."
        )

    elif same.mean() < diff.mean():
        print(
            "GOOD: background latent is more stable "
            "within trajectories than across trajectories."
        )

    else:
        print(
            "NOT SEPARATED YET: same-trajectory distance "
            "is not smaller than different-trajectory distance."
        )


if __name__ == "__main__":
    main()
