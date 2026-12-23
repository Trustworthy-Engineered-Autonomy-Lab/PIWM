import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from evaluate_reconstruction_quality import (
    load_models,
    image_to_tensor,
    encode_mu,
    decode_latent,
    tensor_to_hwc,
    make_lander_mask,
    PHYS_START,
    PHYS_END,
    EDIT_START,
    EDIT_END,
    BG_START,
    BG_END,
)

# ============================================================
# SETTINGS
# ============================================================

METRICS_PATH = (
    "./reconstruction_quality_50/metrics.npy"
)

OUTPUT_DIR = (
    "./vae_worst_cases"
)

NUM_WORST = 10

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


# ============================================================
# LOAD METRICS
# ============================================================

metrics = np.load(
    METRICS_PATH,
    allow_pickle=True,
).tolist()


# ============================================================
# SORT BY VAE MASK IoU
#
# Lowest IoU = worst Original -> Initial overlap
# ============================================================

valid = [
    m
    for m in metrics
    if np.isfinite(
        m["orig_init_iou"]
    )
]

worst = sorted(
    valid,
    key=lambda m: m["orig_init_iou"],
)[:NUM_WORST]


print(
    "\nWorst VAE cases by Original -> Initial IoU"
)

for rank, m in enumerate(
    worst,
    start=1,
):
    print(
        f"{rank:02d}. "
        f"example={os.path.basename(m['save_path'])} | "
        f"IoU={m['orig_init_iou']:.4f} | "
        f"areaΔ={m['orig_init_area_change_pct']:.2f}% | "
        f"centroid={m['orig_init_centroid_shift_px']:.2f}px"
    )


# ============================================================
# LOAD VAE
# ============================================================

models = load_models()

vae = models[
    "vae"
]


# ============================================================
# RECONSTRUCT WORST CASES
# ============================================================

for rank, m in enumerate(
    worst,
    start=1,
):

    traj_file = m[
        "traj_file"
    ]

    frame_idx = m[
        "frame_idx"
    ]


    d = np.load(
        traj_file,
        allow_pickle=False,
    )


    original = (
        d["image"][
            frame_idx
        ]
        .astype(
            np.float32
        )
        / 255.0
    )


    original_t = image_to_tensor(
        original
    )


    mu = encode_mu(
        vae,
        original_t,
    )


    z_phys = mu[
        :,
        PHYS_START:PHYS_END
    ]

    z_edit = mu[
        :,
        EDIT_START:EDIT_END
    ]

    z_bg = mu[
        :,
        BG_START:BG_END
    ]


    recon_t = decode_latent(
        vae,
        z_phys,
        z_edit,
        z_bg,
    )


    recon = tensor_to_hwc(
        recon_t
    )


    original_mask = make_lander_mask(
        original
    )

    recon_mask = make_lander_mask(
        recon
    )


    # ========================================================
    # VISUALIZATION
    # ========================================================

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(
            16,
            4,
        ),
    )


    axes[0].imshow(
        np.clip(
            original,
            0,
            1,
        )
    )

    axes[0].set_title(
        "Original"
    )

    axes[0].axis(
        "off"
    )


    axes[1].imshow(
        np.clip(
            recon,
            0,
            1,
        )
    )

    axes[1].set_title(
        "Initial VAE reconstruction"
    )

    axes[1].axis(
        "off"
    )


    axes[2].imshow(
        original_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[2].set_title(
        "Original lander mask"
    )

    axes[2].axis(
        "off"
    )


    axes[3].imshow(
        recon_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[3].set_title(
        "Reconstructed lander mask"
    )

    axes[3].axis(
        "off"
    )


    fig.suptitle(
        (
            f"Rank {rank} | "
            f"IoU={m['orig_init_iou']:.3f} | "
            f"Area Δ={m['orig_init_area_change_pct']:.1f}% | "
            f"Centroid shift="
            f"{m['orig_init_centroid_shift_px']:.2f}px"
        ),
        fontsize=14,
    )


    fig.tight_layout()


    save_path = os.path.join(
        OUTPUT_DIR,
        f"vae_worst_{rank:02d}.png",
    )


    fig.savefig(
        save_path,
        dpi=240,
        bbox_inches="tight",
        facecolor="white",
    )


    plt.close(
        fig
    )


print()
print(
    f"Saved {NUM_WORST} diagnostic figures to:"
)

print(
    OUTPUT_DIR
)
