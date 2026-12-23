import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

IN_CONTI_DIR = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "in-conti",
    )
)

if IN_CONTI_DIR not in sys.path:
    sys.path.insert(
        0,
        IN_CONTI_DIR,
    )


# ============================================================
# IMPORT HIGH-RES VAE
# ============================================================

from train_lunar_aadesh_highres_vae import IntrinsicVAE


# ============================================================
# SETTINGS
# ============================================================

OLD_METRICS_PATH = (
    "/blue/iruchkin/anish.mannem/PIWM/vq/"
    "reconstruction_quality_50/metrics.npy"
)

HIGHRES_CHECKPOINT = (
    "/blue/iruchkin/anish.mannem/PIWM/"
    "in-conti/checkpoints/"
    "intrinsic_aadesh_highres/best.pt"
)

OUTPUT_DIR = (
    "/blue/iruchkin/anish.mannem/PIWM/vq/"
    "highres_vae_eval_50"
)

LATENT_DIM = 128
STATE_DIM = 3

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using device:",
    device,
)


# ============================================================
# IMAGE HELPERS
# ============================================================

def image_to_tensor(
    image,
):

    return (
        torch.tensor(
            image,
            dtype=torch.float32,
            device=device,
        )
        .permute(
            2,
            0,
            1,
        )
        .unsqueeze(0)
    )


def tensor_to_hwc(
    image,
):

    return (
        image[0]
        .detach()
        .cpu()
        .permute(
            1,
            2,
            0,
        )
        .numpy()
    )


# ============================================================
# LANDER MASK
# ============================================================

def make_lander_mask(
    image,
):

    r = image[
        ...,
        0
    ]

    g = image[
        ...,
        1
    ]

    b = image[
        ...,
        2
    ]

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
    )


# ============================================================
# MASK METRICS
# ============================================================

def mask_iou(
    a,
    b,
):

    intersection = np.logical_and(
        a,
        b,
    ).sum()

    union = np.logical_or(
        a,
        b,
    ).sum()

    if union == 0:
        return float(
            "nan"
        )

    return float(
        intersection
        / union
    )


def mask_centroid(
    mask,
):

    ys, xs = np.where(
        mask
    )

    if len(xs) == 0:
        return (
            float("nan"),
            float("nan"),
        )

    return (
        float(
            xs.mean()
        ),
        float(
            ys.mean()
        ),
    )


def centroid_shift(
    a,
    b,
):

    ax, ay = mask_centroid(
        a
    )

    bx, by = mask_centroid(
        b
    )

    values = [
        ax,
        ay,
        bx,
        by,
    ]

    if not all(
        np.isfinite(v)
        for v in values
    ):
        return float(
            "nan"
        )

    return float(
        np.sqrt(
            (bx - ax) ** 2
            +
            (by - ay) ** 2
        )
    )


# ============================================================
# COMPARISON
# ============================================================

def compare_lander(
    original,
    reconstruction,
):

    mask_original = make_lander_mask(
        original
    )

    mask_recon = make_lander_mask(
        reconstruction
    )

    area_original = int(
        mask_original.sum()
    )

    area_recon = int(
        mask_recon.sum()
    )

    if area_original > 0:

        area_change = (
            100.0
            * abs(
                area_recon
                - area_original
            )
            / area_original
        )

    else:

        area_change = float(
            "nan"
        )

    iou = mask_iou(
        mask_original,
        mask_recon,
    )

    shift = centroid_shift(
        mask_original,
        mask_recon,
    )

    return {
        "original_area":
            area_original,

        "recon_area":
            area_recon,

        "area_change_pct":
            float(
                area_change
            ),

        "iou":
            float(
                iou
            ),

        "centroid_shift_px":
            float(
                shift
            ),

        "original_mask":
            mask_original,

        "recon_mask":
            mask_recon,
    }


# ============================================================
# LOAD EXACT SAME 50 EXAMPLES
# ============================================================

old_metrics = np.load(
    OLD_METRICS_PATH,
    allow_pickle=True,
).tolist()

print(
    f"Loaded {len(old_metrics)} "
    f"reference examples"
)


# ============================================================
# LOAD HIGH-RES VAE
# ============================================================

vae = IntrinsicVAE(
    latent_dim=LATENT_DIM,
    state_dim=STATE_DIM,
).to(
    device
)


checkpoint = torch.load(
    HIGHRES_CHECKPOINT,
    map_location=device,
    weights_only=False,
)


vae.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

vae.eval()


for parameter in vae.parameters():

    parameter.requires_grad_(
        False
    )


print(
    "Loaded high-res checkpoint:"
)

print(
    HIGHRES_CHECKPOINT
)

print(
    "Checkpoint epoch:",
    checkpoint.get(
        "epoch"
    ),
)

print(
    "Checkpoint loss:",
    checkpoint.get(
        "loss"
    ),
)


# ============================================================
# EVALUATE
# ============================================================

results = []


for example_id, item in enumerate(
    old_metrics
):

    traj_file = item[
        "traj_file"
    ]

    frame_idx = int(
        item[
            "frame_idx"
        ]
    )


    data = np.load(
        traj_file,
        allow_pickle=False,
    )


    original = (
        data[
            "image"
        ][
            frame_idx
        ]
        .astype(
            np.float32
        )
        / 255.0
    )


    image_t = image_to_tensor(
        original
    )


    # --------------------------------------------------------
    # IMPORTANT:
    # Evaluation uses encoder MEAN, not stochastic sampling.
    #
    # This matches our previous reconstruction evaluation and
    # removes random VAE sampling noise.
    # --------------------------------------------------------

    with torch.no_grad():

        mu, logvar = vae.encode(
            image_t
        )

        recon_t = vae.decode(
            mu
        )


    reconstruction = tensor_to_hwc(
        recon_t
    )


    quality = compare_lander(
        original,
        reconstruction,
    )


    save_path = os.path.join(
        OUTPUT_DIR,
        f"highres_example_{example_id:02d}.png"
    )


    # ========================================================
    # FIGURE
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
            reconstruction,
            0,
            1,
        )
    )

    axes[1].set_title(
        "High-res VAE reconstruction"
    )

    axes[1].axis(
        "off"
    )


    axes[2].imshow(
        quality[
            "original_mask"
        ],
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
        quality[
            "recon_mask"
        ],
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
            f"Example {example_id:02d} | "
            f"Area Δ="
            f"{quality['area_change_pct']:.1f}% | "
            f"IoU="
            f"{quality['iou']:.3f} | "
            f"Centroid shift="
            f"{quality['centroid_shift_px']:.2f}px"
        ),
        fontsize=14,
    )


    fig.tight_layout()


    fig.savefig(
        save_path,
        dpi=240,
        bbox_inches="tight",
        facecolor="white",
    )


    plt.close(
        fig
    )


    result = {

        "example_id":
            example_id,

        "traj_file":
            traj_file,

        "frame_idx":
            frame_idx,

        "area_change_pct":
            quality[
                "area_change_pct"
            ],

        "iou":
            quality[
                "iou"
            ],

        "centroid_shift_px":
            quality[
                "centroid_shift_px"
            ],

        "save_path":
            save_path,
    }


    results.append(
        result
    )


    print(
        f"Example {example_id:02d} | "
        f"areaΔ="
        f"{quality['area_change_pct']:.2f}% | "
        f"IoU="
        f"{quality['iou']:.4f} | "
        f"centroid="
        f"{quality['centroid_shift_px']:.2f}px"
    )


# ============================================================
# SAVE METRICS
# ============================================================

metrics_path = os.path.join(
    OUTPUT_DIR,
    "metrics.npy",
)


np.save(
    metrics_path,
    results,
    allow_pickle=True,
)


# ============================================================
# SUMMARY
# ============================================================

areas = [
    r[
        "area_change_pct"
    ]
    for r in results
    if np.isfinite(
        r[
            "area_change_pct"
        ]
    )
]

ious = [
    r[
        "iou"
    ]
    for r in results
    if np.isfinite(
        r[
            "iou"
        ]
    )
]

centroids = [
    r[
        "centroid_shift_px"
    ]
    for r in results
    if np.isfinite(
        r[
            "centroid_shift_px"
        ]
    )
]


print()
print(
    "========================================"
)

print(
    "HIGH-RES VAE RECONSTRUCTION RESULTS"
)

print(
    "========================================"
)

print(
    f"Examples evaluated: "
    f"{len(results)}"
)

print(
    f"Mean lander area change: "
    f"{np.mean(areas):.2f}%"
)

print(
    f"Median lander area change: "
    f"{np.median(areas):.2f}%"
)

print(
    f"Worst lander area change: "
    f"{np.max(areas):.2f}%"
)

print(
    f"Mean mask IoU: "
    f"{np.mean(ious):.4f}"
)

print(
    f"Median mask IoU: "
    f"{np.median(ious):.4f}"
)

print(
    f"Worst mask IoU: "
    f"{np.min(ious):.4f}"
)

print(
    f"Mean centroid shift: "
    f"{np.mean(centroids):.2f} px"
)

print(
    f"Median centroid shift: "
    f"{np.median(centroids):.2f} px"
)

print(
    f"Worst centroid shift: "
    f"{np.max(centroids):.2f} px"
)

print()
print(
    "OLD VAE BASELINE"
)

print(
    "Mean area change:    13.93%"
)

print(
    "Mean mask IoU:        0.4551"
)

print(
    "Mean centroid shift:  3.06 px"
)

print()
print(
    "Saved figures to:"
)

print(
    OUTPUT_DIR
)

print(
    "Saved metrics to:"
)

print(
    metrics_path
)
