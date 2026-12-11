import os
import sys
import glob
import math
import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm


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

DYNAMIC_DIR = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "dynamic",
    )
)

LSGM_DIR = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "..",
        "LSGM",
    )
)

# Add dependencies first.
for path in [
    LSGM_DIR,
    DYNAMIC_DIR,
    IN_CONTI_DIR,
]:
    if path not in sys.path:
        sys.path.insert(
            0,
            path,
        )

# IMPORTANT:
# Put our local vq directory FIRST so differentiable_checker
# always comes from Anish's PIWM/vq folder.
if BASE_DIR in sys.path:
    sys.path.remove(
        BASE_DIR
    )

sys.path.insert(
    0,
    BASE_DIR
)


from score_sde.ncsnpp_linear import NCSNppLinear
from setup import DiffusionProcess
from constraint_checker import constraint_checker

from train_lunar_aadesh_background import IntrinsicVAE
from lunar_discrete import LunarLanderDynamicsDiscrete

# ------------------------------------------------------------
# Force-load OUR local differentiable_checker.py.
#
# This avoids Python reusing another lab member's module
# that may already have been loaded into sys.modules.
# ------------------------------------------------------------
import importlib.util

LOCAL_CHECKER_PATH = os.path.join(
    BASE_DIR,
    "differentiable_checker.py",
)

checker_spec = importlib.util.spec_from_file_location(
    "anish_local_differentiable_checker",
    LOCAL_CHECKER_PATH,
)

if checker_spec is None or checker_spec.loader is None:
    raise ImportError(
        f"Could not load local checker: {LOCAL_CHECKER_PATH}"
    )

local_checker = importlib.util.module_from_spec(
    checker_spec
)

checker_spec.loader.exec_module(
    local_checker
)

differentiable_constraint_loss = (
    local_checker.differentiable_constraint_loss
)

soft_lander_exclusion_mask = (
    local_checker.soft_lander_exclusion_mask
)

print(
    "Using differentiable_checker:",
    LOCAL_CHECKER_PATH,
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
    f"Using device: {device}"
)


# ============================================================
# LATENT LAYOUT
# ============================================================

LATENT_DIM = 128

PHYS_START = 0
PHYS_END = 3

EDIT_START = 3
EDIT_END = 96

BG_START = 96
BG_END = 128

EDIT_DIM = (
    EDIT_END
    - EDIT_START
)

BG_DIM = (
    BG_END
    - BG_START
)

COND_DIM = (
    3
    + BG_DIM
)


# ============================================================
# PHYSICAL SUCCESS TOLERANCES
#
# Important:
# We do NOT need to force the lander all the way to zero error.
# These are the actual tolerances used by our evaluation.
# ============================================================

EPS_X = 0.06
EPS_Y = 0.10

# ============================================================
# INFERENCE-TIME SAFETY CONSTRAINTS
# ============================================================

# Reject a proposed correction if the lander changes too much.
MAX_LANDER_AREA_CHANGE_PCT = 10.0

# Background is already protected by the differentiable loss.
# This adds a final hard safety guard.
MAX_BG_MAE = 0.00010

# ============================================================
# RAW -> NORMALIZED STATE
# ============================================================

X_SCALE = 0.1
X_OFFSET = -1.0

Y_SCALE = 0.15
Y_OFFSET = -0.59


def raw_to_normalized(
    x_raw,
    y_raw,
):

    x = (
        X_SCALE
        * x_raw
        + X_OFFSET
    )

    y = (
        Y_SCALE
        * y_raw
        + Y_OFFSET
    )

    return x, y


# ============================================================
# PATH HELPERS
# ============================================================

def resolve_first(
    paths,
    description,
):

    for path in paths:

        if os.path.exists(
            path
        ):

            return path

    raise FileNotFoundError(
        f"Could not find {description}.\n"
        f"Tried:\n"
        + "\n".join(paths)
    )


def load_npy_from_candidates(
    folder,
    candidates,
    desc,
):

    for name in candidates:

        path = os.path.join(
            folder,
            name
        )

        if os.path.exists(
            path
        ):

            arr = np.load(
                path
            )

            print(
                f"Loaded {desc}: "
                f"{path} "
                f"shape={arr.shape}"
            )

            return arr

    raise FileNotFoundError(
        f"Could not find {desc} "
        f"in {folder}. "
        f"Tried: {candidates}"
    )


# ============================================================
# IMAGE / LATENT HELPERS
# ============================================================

def decode_latent(
    vae,
    z_phys,
    z_edit,
    z_bg,
):

    z = torch.cat(
        [
            z_phys,
            z_edit,
            z_bg,
        ],
        dim=1,
    )

    with torch.no_grad():

        img = vae.decode(
            z
        )

    return img


def tensor_to_hwc(
    img_tensor,
):

    return (
        img_tensor[0]
        .detach()
        .cpu()
        .permute(
            1,
            2,
            0,
        )
        .numpy()
    )


def image_to_tensor(
    img_hwc,
):

    return (
        torch.tensor(
            img_hwc,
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


def encode_mu(
    vae,
    img_tensor,
):

    with torch.no_grad():

        h = vae.encoder(
            img_tensor
        )

        h = h.reshape(
            h.size(0),
            -1,
        )

        mu = vae.fc_mu(
            h
        )

    return mu


# ============================================================
# HARD LANDER MASK
# ============================================================

def dilate_mask(
    mask,
    radius=6,
):

    out = mask.copy()

    height, width = (
        mask.shape
    )

    ys, xs = np.where(
        mask > 0
    )

    for y, x in zip(
        ys,
        xs,
    ):

        y0 = max(
            0,
            y - radius,
        )

        y1 = min(
            height,
            y + radius + 1,
        )

        x0 = max(
            0,
            x - radius,
        )

        x1 = min(
            width,
            x + radius + 1,
        )

        out[
            y0:y1,
            x0:x1,
        ] = True

    return out


def make_lander_exclusion_mask(
    img_hwc,
    radius=8,
):

    """
    Hard evaluation mask.

    Returns:
        True  -> background pixel
        False -> lander/thruster/excluded pixel
    """

    r = img_hwc[
        ...,
        0
    ]

    g = img_hwc[
        ...,
        1
    ]

    b = img_hwc[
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


    lander_like = (
        purple
        |
        orange
    )


    lander_like = dilate_mask(
        lander_like,
        radius=radius,
    )


    return (
        ~lander_like
    )


# ============================================================
# JOINT INITIAL + FINAL BACKGROUND MASK
#
# A pixel is counted as background only if it is background in
# BOTH the initial reconstruction and final reconstruction.
#
# This prevents the moved lander from being incorrectly counted
# as a background change.
# ============================================================

def make_joint_background_mask(
    initial_hwc,
    final_hwc,
    radius=8,
):

    initial_bg = make_lander_exclusion_mask(
        initial_hwc,
        radius=radius,
    )


    final_bg = make_lander_exclusion_mask(
        final_hwc,
        radius=radius,
    )


    joint_bg = (
        initial_bg
        &
        final_bg
    )


    return joint_bg


# ============================================================
# BACKGROUND METRICS
# ============================================================

def compute_bg_metrics(
    initial_hwc,
    final_hwc,
    bg_mask,
):

    diff = np.abs(
        final_hwc
        - initial_hwc
    )


    diff_gray = diff.mean(
        axis=2
    )


    num_bg = int(
        bg_mask.sum()
    )


    if num_bg == 0:

        return {
            "bg_mae":
                float("nan"),

            "bg_mse":
                float("nan"),

            "bg_psnr":
                float("nan"),

            "changed_bg_pct":
                float("nan"),

            "diff_gray":
                diff_gray,

            "num_bg_pixels":
                0,
        }


    bg_values = diff[
        bg_mask
    ]


    bg_mae = float(
        bg_values.mean()
    )


    bg_mse = float(
        (
            bg_values ** 2
        ).mean()
    )


    bg_psnr = (
        10.0
        * math.log10(
            1.0
            /
            max(
                bg_mse,
                1e-12,
            )
        )
    )


    changed_bg_pct = (

        100.0

        * (
            (
                diff_gray
                > 0.05
            )
            &
            bg_mask
        ).sum()

        /

        num_bg

    )


    return {

        "bg_mae":
            bg_mae,

        "bg_mse":
            bg_mse,

        "bg_psnr":
            float(
                bg_psnr
            ),

        "changed_bg_pct":
            float(
                changed_bg_pct
            ),

        "diff_gray":
            diff_gray,

        "num_bg_pixels":
            num_bg,
    }


# ============================================================
# LANDER SIZE METRIC
#
# Simple diagnostic for professor's comment that we may be
# pushing/deforming the lander too hard.
# ============================================================

def lander_mask_area(
    img_hwc,
):

    r = img_hwc[
        ...,
        0
    ]

    g = img_hwc[
        ...,
        1
    ]

    b = img_hwc[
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


    return int(
        (
            purple
            |
            orange
        ).sum()
    )
# ============================================================
# LANDER RECONSTRUCTION QUALITY METRICS
# ============================================================

def make_lander_mask(
    img_hwc,
):

    r = img_hwc[
        ...,
        0
    ]

    g = img_hwc[
        ...,
        1
    ]

    b = img_hwc[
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


def mask_iou(
    mask_a,
    mask_b,
):

    intersection = np.logical_and(
        mask_a,
        mask_b,
    ).sum()

    union = np.logical_or(
        mask_a,
        mask_b,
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


def centroid_shift_px(
    mask_a,
    mask_b,
):

    ax, ay = mask_centroid(
        mask_a
    )

    bx, by = mask_centroid(
        mask_b
    )

    if (
        not np.isfinite(ax)
        or
        not np.isfinite(ay)
        or
        not np.isfinite(bx)
        or
        not np.isfinite(by)
    ):

        return float(
            "nan"
        )

    return float(
        np.sqrt(
            (
                bx - ax
            ) ** 2
            +
            (
                by - ay
            ) ** 2
        )
    )


def gradient_sharpness(
    img_hwc,
    lander_mask,
    dilation_radius=4,
):

    """
    Simple sharpness metric.

    Higher value = stronger local image gradients = sharper.

    We evaluate around the lander region instead of the
    entire image so terrain edges do not dominate.
    """

    gray = img_hwc.mean(
        axis=2
    )

    gy, gx = np.gradient(
        gray
    )

    gradient_magnitude = np.sqrt(
        gx ** 2
        +
        gy ** 2
    )

    region = dilate_mask(
        lander_mask,
        radius=dilation_radius,
    )

    if region.sum() == 0:

        return float(
            "nan"
        )

    return float(
        gradient_magnitude[
            region
        ].mean()
    )


def compare_lander_quality(
    reference_img,
    test_img,
):

    reference_mask = make_lander_mask(
        reference_img
    )

    test_mask = make_lander_mask(
        test_img
    )

    reference_area = int(
        reference_mask.sum()
    )

    test_area = int(
        test_mask.sum()
    )

    if reference_area > 0:

        area_change_pct = (
            100.0
            * abs(
                test_area
                - reference_area
            )
            / reference_area
        )

    else:

        area_change_pct = float(
            "nan"
        )

    iou = mask_iou(
        reference_mask,
        test_mask,
    )

    shift = centroid_shift_px(
        reference_mask,
        test_mask,
    )

    reference_sharpness = gradient_sharpness(
        reference_img,
        reference_mask,
    )

    test_sharpness = gradient_sharpness(
        test_img,
        test_mask,
    )

    if (
        np.isfinite(
            reference_sharpness
        )
        and
        reference_sharpness > 1e-12
    ):

        sharpness_ratio = (
            test_sharpness
            / reference_sharpness
        )

    else:

        sharpness_ratio = float(
            "nan"
        )

    return {

        "reference_area":
            reference_area,

        "test_area":
            test_area,

        "area_change_pct":
            float(
                area_change_pct
            ),

        "iou":
            float(
                iou
            ),

        "centroid_shift_px":
            float(
                shift
            ),

        "reference_sharpness":
            float(
                reference_sharpness
            ),

        "test_sharpness":
            float(
                test_sharpness
            ),

        "sharpness_ratio":
            float(
                sharpness_ratio
            ),
    }

# ============================================================
# QUALITATIVE FIGURE
# ============================================================

def save_qualitative_figure(
    save_path,
    original_hwc,
    init_hwc,
    final_hwc,
    diff_gray,
    bg_mask,
    title,
):

    heat = diff_gray.copy()


    # Do not show the lander region in the background heatmap.
    heat[
        ~bg_mask
    ] = 0.0


    fig, axes = plt.subplots(
        1,
        4,
        figsize=(
            20,
            5,
        ),
    )


    axes[0].imshow(
        np.clip(
            original_hwc,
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
            init_hwc,
            0,
            1,
        )
    )

    axes[1].set_title(
        "Initial reconstruction"
    )

    axes[1].axis(
        "off"
    )


    axes[2].imshow(
        np.clip(
            final_hwc,
            0,
            1,
        )
    )

    axes[2].set_title(
        "Background-preserved correction"
    )

    axes[2].axis(
        "off"
    )


    im = axes[3].imshow(
        heat,
        cmap="hot",
        vmin=0.0,
        vmax=0.01,
    )

    axes[3].set_title(
        "Background difference"
    )

    axes[3].axis(
        "off"
    )


    plt.colorbar(
        im,
        ax=axes[3],
        fraction=0.046,
        pad=0.04,
    )


    fig.suptitle(
        title,
        fontsize=15,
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


# ============================================================
# REVERSE DIFFUSION
#
# z_bg is structurally frozen.
#
# Improved preservation:
#
# 1. reference = initial VAE reconstruction
# 2. initial lander excluded using bg_mask_t
# 3. current lander excluded using differentiable soft mask
# 4. loss normalized only by actual background pixels
# 5. physical hinge uses actual success tolerances
# ============================================================

def reverse_diffusion_guided_bg_preserved(
    score_net,
    edit_noisy_norm,
    z_phys,
    z_bg,
    diffusion,
    vae,
    edit_mean_t,
    edit_std_t,
    bg_mean_t,
    bg_std_t,
    true_x,
    true_y,
    original_img_t,
    bg_mask_t,
    start_t=10,
    num_steps=100,
    guidance_scale=0.5,
    eps_x=EPS_X,
    eps_y=EPS_Y,
    preserve_weight=25.0,
):

    score_net.eval()


    l_t = (
        edit_noisy_norm
        .clone()
    )


    # --------------------------------------------------------
    # Freeze the dedicated background latent.
    # --------------------------------------------------------

    z_bg_fixed = (
        z_bg
        .detach()
        .clone()
    )


    bg_norm = (

        z_bg_fixed
        - bg_mean_t

    ) / bg_std_t


    condition = torch.cat(
        [
            z_phys,
            bg_norm,
        ],
        dim=1,
    )


    # Unique timesteps only.
    timesteps = torch.arange(
        start_t,
        -1,
        -1,
        device=device,
        dtype=torch.long,
    )


    for t_val in timesteps:

        t = t_val.expand(
            l_t.shape[0]
        )


        alpha_bar_t = (
            diffusion.alpha_bars[
                t_val
            ]
            .to(device)
        )


        if t_val.item() > 0:

            alpha_bar_prev = (
                diffusion.alpha_bars[
                    t_val - 1
                ]
                .to(device)
            )

        else:

            alpha_bar_prev = torch.tensor(
                1.0,
                device=device,
            )


        # ====================================================
        # STANDARD REVERSE DIFFUSION STEP
        # ====================================================

        with torch.no_grad():

            pred_noise = score_net(
                l_t,
                t,
                condition,
            )


            l0_pred = (

                l_t

                - torch.sqrt(
                    1.0
                    - alpha_bar_t
                )
                * pred_noise

            ) / (

                torch.sqrt(
                    alpha_bar_t
                )

                + 1e-8

            )


            if t_val.item() > 0:

                noise = torch.randn_like(
                    l_t
                )


                sigma_t = torch.sqrt(

                    (
                        1.0
                        - alpha_bar_prev
                    )

                    /

                    (
                        1.0
                        - alpha_bar_t
                    )

                    *

                    (
                        1.0

                        - alpha_bar_t
                        / alpha_bar_prev

                    )

                )


                variance_term = (

                    1.0

                    - alpha_bar_prev

                    - sigma_t ** 2

                )


                variance_term = torch.clamp(
                    variance_term,
                    min=0.0,
                )


                l_t_prev = (

                    torch.sqrt(
                        alpha_bar_prev
                    )
                    * l0_pred

                    +

                    torch.sqrt(
                        variance_term
                    )
                    * pred_noise

                    +

                    sigma_t
                    * noise

                )

            else:

                l_t_prev = (
                    l0_pred
                )


        # ====================================================
        # DIFFERENTIABLE GUIDANCE
        # ====================================================

        l_t_prev = (
            l_t_prev
            .detach()
            .requires_grad_(
                True
            )
        )


        z_edit_denoised = (

            l_t_prev
            * edit_std_t

            + edit_mean_t

        )


        z_full = torch.cat(
            [
                z_phys,
                z_edit_denoised,
                z_bg_fixed,
            ],
            dim=1,
        )


        img_decoded = vae.decode(
            z_full
        )


        # ----------------------------------------------------
        # PHYSICAL CONSTRAINT LOSS
        #
        # Using actual tolerance values prevents us from
        # unnecessarily forcing the lander toward zero error.
        # ----------------------------------------------------

        constraint_loss, _, _ = (
            differentiable_constraint_loss(
                img_decoded,
                true_x,
                true_y,
                eps_x=eps_x,
                eps_y=eps_y,
            )
        )


        # ====================================================
        # IMPROVED BACKGROUND PRESERVATION LOSS
        # ====================================================

        # Current lander exclusion mask.
        #
        # Shape:
        #   (B, 1, H, W)
        #
        # Near 0 = current lander area
        # Near 1 = current background
        current_bg_mask = (
            soft_lander_exclusion_mask(
                img_decoded,
                dilation_radius=8,
            )
        )


        # Fixed bg_mask_t already excludes the lander's
        # INITIAL location.
        #
        # Multiplication produces the intersection:
        #
        # background in initial image
        # AND
        # background in current image
        #
        # Therefore old and new lander regions are excluded.
        joint_bg_mask = (

            bg_mask_t
            * current_bg_mask

        )


        bg_difference = torch.abs(

            img_decoded
            - original_img_t

        )


        # ----------------------------------------------------
        # Proper masked L1 mean.
        #
        # OLD:
        #   (diff * mask).mean()
        #
        # That averaged masked zeros into the denominator.
        #
        # NEW:
        #   sum(background error)
        #   ---------------------
        #   number of bg values
        # ----------------------------------------------------

        numerator = (

            bg_difference
            * joint_bg_mask

        ).sum()


        denominator = (

            joint_bg_mask.sum()
            * img_decoded.shape[1]

            + 1e-8

        )


        bg_pres_loss = (

            numerator
            / denominator

        )


        # ====================================================
        # TOTAL GUIDANCE LOSS
        # ====================================================

        total_loss = (

            constraint_loss

            +

            preserve_weight
            * bg_pres_loss

        )


        grad = torch.autograd.grad(
            total_loss,
            l_t_prev,
        )[0]


        l_t = (

            l_t_prev

            - guidance_scale
            * grad

        ).detach()


    return l_t


# ============================================================
# MODEL LOADING
# ============================================================

def load_models():

    vae_ckpt_path = resolve_first(
        [
            os.path.join(
                BASE_DIR,
                "..",
                "in-conti",
                "checkpoints",
                "intrinsic_aadesh_background_supervised",
                "best.pt",
            ),
        ],
        "background-supervised VAE checkpoint",
    )


    score_dir = resolve_first(
        [
            os.path.join(
                BASE_DIR,
                "checkpoints",
                "score_intrinsic_background",
            ),
        ],
        "background-aware score checkpoint directory",
    )


    score_ckpt_path = os.path.join(
        score_dir,
        "best.pt",
    )


    dyn_ckpt_path = resolve_first(
        [
            os.path.join(
                BASE_DIR,
                "..",
                "dynamic",
                "checkpoints",
                "dynamics_discrete",
                "best.pt",
            ),

            os.path.join(
                BASE_DIR,
                "checkpoints",
                "dynamics_discrete",
                "best.pt",
            ),
        ],
        "dynamics checkpoint",
    )


    # IMPORTANT:
    # Use Aadesh's data.
    data_dir = resolve_first(
        [
            "/blue/iruchkin/a.toshniwal/"
            "tea_lab/tea_lab/PIWM/"
            "dynamic/data/lunar/"
            "lunar_discrete/train/"
            "shard_0029",

            os.path.join(
                BASE_DIR,
                "..",
                "dynamic",
                "data",
                "lunar",
                "lunar_discrete",
                "train",
                "shard_0029",
            ),
        ],
        "Aadesh shard_0029 test data",
    )


    # --------------------------------------------------------
    # VAE
    # --------------------------------------------------------

    print(
        "\nLoading VAE..."
    )


    vae = IntrinsicVAE(
        latent_dim=LATENT_DIM,
        state_dim=3,
    ).to(
        device
    )


    vae_ckpt = torch.load(
        vae_ckpt_path,
        map_location=device,
        weights_only=False,
    )


    vae.load_state_dict(
        vae_ckpt[
            "model_state_dict"
        ]
    )


    vae.eval()


    for parameter in vae.parameters():

        parameter.requires_grad_(
            False
        )


    print(
        f"VAE loaded: "
        f"epoch={vae_ckpt.get('epoch')} "
        f"loss={vae_ckpt.get('loss')}"
    )


    # --------------------------------------------------------
    # SCORE NETWORK
    # --------------------------------------------------------

    print(
        "\nLoading background-aware score network..."
    )


    score_net = NCSNppLinear(
        latent_dim=EDIT_DIM,
        physical_dim=COND_DIM,
        nf=128,
        ch_mult=(
            1,
            2,
            2,
        ),
        num_res_blocks=2,
        temb_dim=128,
    ).to(
        device
    )


    score_ckpt = torch.load(
        score_ckpt_path,
        map_location=device,
        weights_only=False,
    )


    score_key = None


    for key in [
        "score_net",
        "model_state_dict",
        "score_state_dict",
    ]:

        if key in score_ckpt:

            score_key = key
            break


    if score_key is None:

        raise KeyError(
            "Could not find score state dict "
            f"key in {score_ckpt_path}"
        )


    score_net.load_state_dict(
        score_ckpt[
            score_key
        ]
    )


    score_net.eval()


    for parameter in score_net.parameters():

        parameter.requires_grad_(
            False
        )


    print(
        f"Score network loaded: "
        f"epoch={score_ckpt.get('epoch')} "
        f"loss={score_ckpt.get('loss')}"
    )


    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------

    print(
        "\nLoading normalization statistics..."
    )


    edit_mean = load_npy_from_candidates(
        score_dir,
        [
            "edit_mean.npy",
            "z_edit_mean.npy",
            "editable_mean.npy",
            "z_unint_mean.npy",
            "visual_mean.npy",
        ],
        "editable mean",
    )


    edit_std = load_npy_from_candidates(
        score_dir,
        [
            "edit_std.npy",
            "z_edit_std.npy",
            "editable_std.npy",
            "z_unint_std.npy",
            "visual_std.npy",
        ],
        "editable std",
    )


    bg_mean = load_npy_from_candidates(
        score_dir,
        [
            "bg_mean.npy",
            "z_bg_mean.npy",
            "background_mean.npy",
        ],
        "background mean",
    )


    bg_std = load_npy_from_candidates(
        score_dir,
        [
            "bg_std.npy",
            "z_bg_std.npy",
            "background_std.npy",
        ],
        "background std",
    )


    edit_mean_t = torch.tensor(
        edit_mean,
        dtype=torch.float32,
        device=device,
    )


    edit_std_t = torch.tensor(
        edit_std,
        dtype=torch.float32,
        device=device,
    )


    bg_mean_t = torch.tensor(
        bg_mean,
        dtype=torch.float32,
        device=device,
    )


    bg_std_t = torch.tensor(
        bg_std,
        dtype=torch.float32,
        device=device,
    )


    # --------------------------------------------------------
    # DYNAMICS
    # --------------------------------------------------------

    print(
        "\nLoading dynamics..."
    )


    dynamics = LunarLanderDynamicsDiscrete(
        learnable=False
    ).to(
        device
    )


    dyn_ckpt = torch.load(
        dyn_ckpt_path,
        map_location=device,
        weights_only=False,
    )


    dynamics.load_state_dict(
        dyn_ckpt[
            "model_state_dict"
        ]
    )


    dynamics.eval()


    print(
        "Dynamics loaded!"
    )


    # --------------------------------------------------------
    # DIFFUSION
    # --------------------------------------------------------

    diffusion = DiffusionProcess(
        T=1000,
        device=device,
    )


    return {

        "vae":
            vae,

        "score_net":
            score_net,

        "dynamics":
            dynamics,

        "diffusion":
            diffusion,

        "edit_mean_t":
            edit_mean_t,

        "edit_std_t":
            edit_std_t,

        "bg_mean_t":
            bg_mean_t,

        "bg_std_t":
            bg_std_t,

        "data_dir":
            data_dir,
    }


# ============================================================
# HARD CANDIDATE SELECTION
# ============================================================

def collect_hard_candidates(
    models,
    scan_trajectories=200,
    hard_thresh=0.15,
):

    vae = models[
        "vae"
    ]

    dynamics = models[
        "dynamics"
    ]

    data_dir = models[
        "data_dir"
    ]


    test_files = sorted(
        glob.glob(
            os.path.join(
                data_dir,
                "*.npz",
            )
        )
    )[
        :scan_trajectories
    ]


    print(
        f"\nScanning "
        f"{len(test_files)} "
        f"trajectories for hard examples..."
    )


    candidates = []


    for traj_file in tqdm(
        test_files,
        desc="Scanning hard frames",
    ):

        d = np.load(
            traj_file,
            allow_pickle=False,
        )


        images = d[
            "image"
        ]

        lander_raws = d[
            "lander_raw"
        ]

        actions = d[
            "action"
        ]


        for i in range(
            len(actions) - 2
        ):

            # Dynamics V2 was trained with:
            #   s1 = state[i]
            #   s2 = state[i + 1]
            #   a  = action[i + 1]
            # and predicts state[i + 2].
            state_i = torch.tensor(
                lander_raws[
                    i
                ],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(
                0
            )

            state_i1 = torch.tensor(
                lander_raws[
                    i + 1
                ],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(
                0
            )


            action_i1 = torch.tensor(
                [
                    actions[
                        i + 1
                    ]
                ],
                dtype=torch.long,
                device=device,
            )


            with torch.no_grad():

                pred_next = dynamics(
                    state_i,
                    state_i1,
                    action_i1,
                )


            pred_x_norm, pred_y_norm = (
                raw_to_normalized(
                    pred_next[
                        0,
                        0
                    ].item(),
                    pred_next[
                        0,
                        1
                    ].item(),
                )
            )


            img = (
                images[
                    i
                ]
                .astype(
                    np.float32
                )
                / 255.0
            )


            img_t = image_to_tensor(
                img
            )


            mu = encode_mu(
                vae,
                img_t,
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


            recon_img = tensor_to_hwc(
                recon_t
            )


            result = constraint_checker(
                recon_img,
                pred_x_norm,
                pred_y_norm,
                0.0,
            )


            if not result[
                "visible"
            ]:

                continue


            x_err = float(
                result[
                    "x_err"
                ]
            )


            y_err = float(
                result[
                    "y_err"
                ]
            )


            hardness = (
                x_err
                + y_err
            )


            if (
                x_err >= hard_thresh
                or
                y_err >= hard_thresh
            ):

                candidates.append(
                    {

                        "traj_file":
                            traj_file,

                        "frame_idx":
                            i,

                        "pred_x_norm":
                            pred_x_norm,

                        "pred_y_norm":
                            pred_y_norm,

                        "x_err":
                            x_err,

                        "y_err":
                            y_err,

                        "hardness":
                            hardness,
                    }
                )


    candidates.sort(
        key=lambda x:
            x[
                "hardness"
            ],
        reverse=True,
    )


    print(
        f"\nFound "
        f"{len(candidates)} "
        f"hard candidate frames "
        f"with threshold >= "
        f"{hard_thresh}"
    )


    return candidates


# ============================================================
# EVALUATION
# ============================================================

def run_selected_examples(
    models,
    candidates,
    num_examples=10,
    max_iterations=5,
    reverse_steps=100,
    t_level=10,
    guidance_scale=0.5,
    preserve_weight=25.0,
    output_dir="./background_tuning_results",
):

    os.makedirs(
        output_dir,
        exist_ok=True,
    )


    vae = models[
        "vae"
    ]

    score_net = models[
        "score_net"
    ]

    diffusion = models[
        "diffusion"
    ]

    edit_mean_t = models[
        "edit_mean_t"
    ]

    edit_std_t = models[
        "edit_std_t"
    ]

    bg_mean_t = models[
        "bg_mean_t"
    ]

    bg_std_t = models[
        "bg_std_t"
    ]


    selected = candidates[
        :num_examples
    ]


    if len(selected) == 0:

        print(
            "No hard examples found."
        )

        return


    metrics = []


    print(
        f"\nRunning improved background preservation "
        f"on {len(selected)} hard examples..."
    )


    print(
        f"preserve_weight={preserve_weight}, "
        f"guidance_scale={guidance_scale}, "
        f"t_level={t_level}, "
        f"iterations={max_iterations}"
    )


    for ex_id, item in enumerate(
        selected
    ):
            # Deterministic noise for fair hyperparameter comparison.
        seed = 1000 + ex_id

        torch.manual_seed(
            seed
        )

        np.random.seed(
            seed
        )

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(
                seed
            )

        traj_file = item[
            "traj_file"
        ]

        frame_idx = item[
            "frame_idx"
        ]

        pred_x_norm = item[
            "pred_x_norm"
        ]

        pred_y_norm = item[
            "pred_y_norm"
        ]


        d = np.load(
            traj_file,
            allow_pickle=False,
        )


        img = (
            d["image"][
                frame_idx
            ]
            .astype(
                np.float32
            )
            / 255.0
        )


        img_t = image_to_tensor(
            img
        )


        mu = encode_mu(
            vae,
            img_t,
        )


        z_phys = mu[
            :,
            PHYS_START:PHYS_END
        ]


        z_edit = mu[
            :,
            EDIT_START:EDIT_END
        ]


        # IMPORTANT:
        # dedicated background latent remains structurally fixed.
        z_bg = (
            mu[
                :,
                BG_START:BG_END
            ]
            .detach()
            .clone()
        )


        # ----------------------------------------------------
        # INITIAL RECONSTRUCTION
        # ----------------------------------------------------

        init_recon_t = decode_latent(
            vae,
            z_phys,
            z_edit,
            z_bg,
        )


        init_recon = tensor_to_hwc(
            init_recon_t
        )


        init_result = constraint_checker(
            init_recon,
            pred_x_norm,
            pred_y_norm,
            0.0,
        )


        # Fixed initial-background mask.
        initial_bg_mask = (
            make_lander_exclusion_mask(
                init_recon,
                radius=8,
            )
        )


        initial_bg_mask_t = (
            torch.tensor(
                initial_bg_mask.astype(
                    np.float32
                ),
                dtype=torch.float32,
                device=device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )


        true_x_t = torch.tensor(
            [
                pred_x_norm
            ],
            dtype=torch.float32,
            device=device,
        )


        true_y_t = torch.tensor(
            [
                pred_y_norm
            ],
            dtype=torch.float32,
            device=device,
        )


        init_lander_area = (
            lander_mask_area(
                init_recon
            )
        )


        current_edit = (
            z_edit
            .detach()
            .clone()
        )


        # ----------------------------------------------------
        # CONSERVATIVE CORRECTION LOOP
        # ----------------------------------------------------

        iterations_used = 0

        accepted_proposals = 0
        rejected_visibility = 0
        rejected_shape = 0
        rejected_background = 0
        
        
        
        for iteration in range(
            max_iterations
        ):

            iterations_used = (
                iteration + 1
            )


            current_recon_t = decode_latent(
                vae,
                z_phys,
                current_edit,
                z_bg,
            )


            current_recon = tensor_to_hwc(
                current_recon_t
            )


            result = constraint_checker(
                current_recon,
                pred_x_norm,
                pred_y_norm,
                0.0,
            )


            # Stop immediately once the actual required
            # tolerances are satisfied.
            if result[
                "visible"
            ]:

                x_ok = (
                    result[
                        "x_err"
                    ]
                    <= EPS_X
                )

                y_ok = (
                    result[
                        "y_err"
                    ]
                    <= EPS_Y
                )


                if (
                    x_ok
                    and
                    y_ok
                ):

                    break


            current_edit_norm = (

                current_edit
                - edit_mean_t

            ) / edit_std_t


            t_batch = torch.tensor(
                [
                    t_level
                ],
                dtype=torch.long,
                device=device,
            )


            edit_noisy_norm, _ = (
                diffusion.add_noise(
                    current_edit_norm,
                    t_batch,
                )
            )


            corrected_norm = (
                reverse_diffusion_guided_bg_preserved(

                    score_net=
                        score_net,

                    edit_noisy_norm=
                        edit_noisy_norm,

                    z_phys=
                        z_phys,

                    z_bg=
                        z_bg,

                    diffusion=
                        diffusion,

                    vae=
                        vae,

                    edit_mean_t=
                        edit_mean_t,

                    edit_std_t=
                        edit_std_t,

                    bg_mean_t=
                        bg_mean_t,

                    bg_std_t=
                        bg_std_t,

                    true_x=
                        true_x_t,

                    true_y=
                        true_y_t,

                    original_img_t=
                        init_recon_t.detach(),

                    bg_mask_t=
                        initial_bg_mask_t,

                    start_t=
                        t_level,

                    num_steps=
                        reverse_steps,

                    guidance_scale=
                        guidance_scale,

                    eps_x=
                        EPS_X,

                    eps_y=
                        EPS_Y,

                    preserve_weight=
                        preserve_weight,
                )
            )



            # ============================================================
            # INFERENCE-TIME LANDER / BACKGROUND SAFETY GUARD
            # ============================================================

            candidate_edit = (
                corrected_norm
                * edit_std_t
                + edit_mean_t
            )

            # Decode the proposed correction BEFORE accepting it.
            candidate_recon_t = decode_latent(
                vae,
                z_phys,
                candidate_edit,
                z_bg,
            )

            candidate_recon = tensor_to_hwc(
                candidate_recon_t
            )

            candidate_result = constraint_checker(
                candidate_recon,
                pred_x_norm,
                pred_y_norm,
                0.0,
            )

# ------------------------------------------------------------
# HARD CONSTRAINT 1:
# lander must remain visible.
# ------------------------------------------------------------

            if not candidate_result["visible"]:

                rejected_visibility += 1

                print(
                    f"Example {ex_id:03d} "
                    f"iteration {iteration + 1}: "
                    f"REJECTED - lander invisible"
                )

                continue


# ------------------------------------------------------------
# HARD CONSTRAINT 2:
# lander area cannot change too much.
#
# This is translation-independent, so moving the lander does
# not itself trigger the constraint.
# ------------------------------------------------------------

            candidate_lander_area = lander_mask_area(
                candidate_recon
            )

            if init_lander_area > 0:

                candidate_area_change_pct = (
                    100.0
                    * abs(
                        candidate_lander_area
                        - init_lander_area
                    )
                    / init_lander_area
                )

            else:

                candidate_area_change_pct = float(
                    "inf"
                )


            if (
                candidate_area_change_pct
                > MAX_LANDER_AREA_CHANGE_PCT
            ):

                rejected_shape += 1

                print(
                    f"Example {ex_id:03d} "
                    f"iteration {iteration + 1}: "
                    f"REJECTED - lander area change "
                    f"{candidate_area_change_pct:.2f}%"
                )

                continue


# ------------------------------------------------------------
# HARD CONSTRAINT 3:
# background cannot exceed our stability threshold.
# ------------------------------------------------------------

            candidate_bg_mask = make_joint_background_mask(
                init_recon,
                candidate_recon,
                radius=8,
            )

            candidate_bg_stats = compute_bg_metrics(
                init_recon,
                candidate_recon,
                candidate_bg_mask,
            )


            if (
                candidate_bg_stats["bg_mae"]
                > MAX_BG_MAE
            ):
                rejected_background += 1

                print(
                    f"Example {ex_id:03d} "
                    f"iteration {iteration + 1}: "
                    f"REJECTED - BG MAE "
                    f"{candidate_bg_stats['bg_mae']:.6f}"
                )

                continue


# ------------------------------------------------------------
# Candidate passed every safety constraint.
# Only NOW do we modify the current latent.
# ------------------------------------------------------------

            current_edit = candidate_edit

            accepted_proposals += 1





        # ----------------------------------------------------
        # FINAL
        # ----------------------------------------------------

        final_recon_t = decode_latent(
            vae,
            z_phys,
            current_edit,
            z_bg,
        )


        final_recon = tensor_to_hwc(
            final_recon_t
        )


        final_result = constraint_checker(
            final_recon,
            pred_x_norm,
            pred_y_norm,
            0.0,
        )


        # ----------------------------------------------------
        # IMPORTANT:
        # Evaluation mask excludes BOTH old and new lander
        # regions.
        # ----------------------------------------------------

        joint_bg_mask = (
            make_joint_background_mask(
                init_recon,
                final_recon,
                radius=8,
            )
        )


        bg_stats = compute_bg_metrics(
            init_recon,
            final_recon,
            joint_bg_mask,
        )


        final_lander_area = (
            lander_mask_area(
                final_recon
            )
        )
        
        # ====================================================
        # LANDER QUALITY ANALYSIS
        #
        # 1. Original -> Initial reconstruction
        #    Measures VAE reconstruction degradation.
        #
        # 2. Initial reconstruction -> Final correction
        #    Measures additional diffusion/editing degradation.
        # ====================================================

        original_to_init = compare_lander_quality(
            img,
            init_recon,
        )

        init_to_final = compare_lander_quality(
            init_recon,
            final_recon,
        )

        if init_lander_area > 0:

            lander_area_ratio = (

                final_lander_area
                / init_lander_area

            )

            lander_area_change_pct = (

                100.0

                * abs(
                    final_lander_area
                    - init_lander_area
                )

                / init_lander_area

            )

        else:

            lander_area_ratio = (
                float("nan")
            )

            lander_area_change_pct = (
                float("nan")
            )


        # ----------------------------------------------------
        # FINAL PHYSICAL VALUES
        # ----------------------------------------------------

        if final_result[
            "visible"
        ]:

            final_x_err = float(
                final_result[
                    "x_err"
                ]
            )

            final_y_err = float(
                final_result[
                    "y_err"
                ]
            )

            final_x_text = (
                f"{final_x_err:.4f}"
            )

            final_y_text = (
                f"{final_y_err:.4f}"
            )

        else:

            final_x_err = None
            final_y_err = None

            final_x_text = "N/A"
            final_y_text = "N/A"


        xy_success = bool(

            final_result[
                "visible"
            ]

            and

            final_result[
                "x_err"
            ]
            <= EPS_X

            and

            final_result[
                "y_err"
            ]
            <= EPS_Y

        )


        # ----------------------------------------------------
        # QUALITATIVE FIGURE
        # ----------------------------------------------------

        title = (

            f"Example {ex_id:02d} | "

            f"w_bg={preserve_weight:g}, "
            f"g={guidance_scale:g}, "
            f"t={t_level} | "

            f"Init XY=("
            f"{init_result['x_err']:.4f}, "
            f"{init_result['y_err']:.4f}) | "

            f"Final XY=("
            f"{final_x_text}, "
            f"{final_y_text}) | "

            f"BG MAE="
            f"{bg_stats['bg_mae']:.5f} | "

            f"PSNR="
            f"{bg_stats['bg_psnr']:.2f} dB | "

            f"Lander Δarea="
            f"{lander_area_change_pct:.1f}%"

        )


        save_path = os.path.join(
            output_dir,
            f"hard_example_"
            f"{ex_id:02d}.png",
        )


        save_qualitative_figure(
            save_path=
                save_path,

            original_hwc=
                img,

            init_hwc=
                init_recon,

            final_hwc=
                final_recon,

            diff_gray=
                bg_stats[
                    "diff_gray"
                ],

            bg_mask=
                joint_bg_mask,

            title=
                title,
        )


        metrics.append(
            {
                
                # ============================================
                # ORIGINAL -> INITIAL
                # VAE reconstruction quality
                # ============================================

                "orig_init_area_change_pct":
                    original_to_init[
                        "area_change_pct"
                    ],

                "orig_init_iou":
                    original_to_init[
                        "iou"
                    ],

                "orig_init_centroid_shift_px":
                    original_to_init[
                        "centroid_shift_px"
                    ],

                "original_sharpness":
                    original_to_init[
                        "reference_sharpness"
                    ],

                "initial_sharpness":
                    original_to_init[
                        "test_sharpness"
                    ],

                "orig_init_sharpness_ratio":
                    original_to_init[
                        "sharpness_ratio"
                    ],


                # ============================================
                # INITIAL -> FINAL
                # diffusion/editing quality
                # ============================================

                "init_final_area_change_pct":
                    init_to_final[
                        "area_change_pct"
                    ],

                "init_final_iou":
                    init_to_final[
                        "iou"
                    ],

                "init_final_centroid_shift_px":
                    init_to_final[
                        "centroid_shift_px"
                    ],

                "final_sharpness":
                    init_to_final[
                        "test_sharpness"
                    ],

                "init_final_sharpness_ratio":
                    init_to_final[
                        "sharpness_ratio"
                    ],

            
                "accepted_proposals":
                    int(accepted_proposals),

                "rejected_visibility":
                    int(rejected_visibility),

                "rejected_shape":
                    int(rejected_shape),

                "rejected_background":
                   int(rejected_background),


                "traj_file":
                    traj_file,

                "frame_idx":
                    frame_idx,

                "preserve_weight":
                    float(
                        preserve_weight
                    ),

                "guidance_scale":
                    float(
                        guidance_scale
                    ),

                "t_level":
                    int(
                        t_level
                    ),

                "max_iterations":
                    int(
                        max_iterations
                    ),

                "iterations_used":
                    int(
                        iterations_used
                    ),

                "init_x_err":
                    float(
                        init_result[
                            "x_err"
                        ]
                    )
                    if
                    init_result[
                        "visible"
                    ]
                    else None,

                "init_y_err":
                    float(
                        init_result[
                            "y_err"
                        ]
                    )
                    if
                    init_result[
                        "visible"
                    ]
                    else None,

                "final_x_err":
                    final_x_err,

                "final_y_err":
                    final_y_err,

                "final_visible":
                    bool(
                        final_result[
                            "visible"
                        ]
                    ),

                "xy_success":
                    xy_success,

                "bg_mae":
                    bg_stats[
                        "bg_mae"
                    ],

                "bg_mse":
                    bg_stats[
                        "bg_mse"
                    ],

                "bg_psnr":
                    bg_stats[
                        "bg_psnr"
                    ],

                "changed_bg_pct":
                    bg_stats[
                        "changed_bg_pct"
                    ],

                "num_bg_pixels":
                    bg_stats[
                        "num_bg_pixels"
                    ],

                "init_lander_area":
                    init_lander_area,

                "final_lander_area":
                    final_lander_area,

                "lander_area_ratio":
                    lander_area_ratio,

                "lander_area_change_pct":
                    lander_area_change_pct,

                "save_path":
                    save_path,
            }
        )


        print(
            f"Example {ex_id:02d} | "
            f"visible="
            f"{final_result['visible']} | "
            f"success="
            f"{xy_success} | "
            f"BG MAE="
            f"{bg_stats['bg_mae']:.6f} | "
            f"changed="
            f"{bg_stats['changed_bg_pct']:.3f}% | "
            f"lander Δarea="
            f"{lander_area_change_pct:.1f}%"
           
        )
        print(
            f"    VAE: "
            f"areaΔ="
            f"{original_to_init['area_change_pct']:.1f}% | "
            f"IoU="
            f"{original_to_init['iou']:.3f} | "
            f"centroid="
            f"{original_to_init['centroid_shift_px']:.2f}px | "
            f"sharpness ratio="
            f"{original_to_init['sharpness_ratio']:.3f}"
        )

        print(
            f"    Diffusion: "
            f"areaΔ="
            f"{init_to_final['area_change_pct']:.1f}% | "
            f"IoU="
            f"{init_to_final['iou']:.3f} | "
            f"centroid="
            f"{init_to_final['centroid_shift_px']:.2f}px | "
            f"sharpness ratio="
            f"{init_to_final['sharpness_ratio']:.3f}"
        ) 
        
        


    # ========================================================
    # SAVE METRICS
    # ========================================================

    metrics_path = os.path.join(
        output_dir,
        "metrics.npy",
    )


    np.save(
        metrics_path,
        metrics,
        allow_pickle=True,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "BACKGROUND TUNING RUN COMPLETE"
    )

    print(
        "========================================"
    )


    print(
        f"Saved figures to: "
        f"{output_dir}"
    )


    print(
        f"Saved metrics to: "
        f"{metrics_path}"
    )


    if len(metrics) == 0:

        return


    init_x = [
        m[
            "init_x_err"
        ]
        for m in metrics
        if m[
            "init_x_err"
        ] is not None
    ]


    init_y = [
        m[
            "init_y_err"
        ]
        for m in metrics
        if m[
            "init_y_err"
        ] is not None
    ]


    final_x = [
        m[
            "final_x_err"
        ]
        for m in metrics
        if m[
            "final_x_err"
        ] is not None
    ]


    final_y = [
        m[
            "final_y_err"
        ]
        for m in metrics
        if m[
            "final_y_err"
        ] is not None
    ]


    bg_mae = [
        m[
            "bg_mae"
        ]
        for m in metrics
    ]


    bg_psnr = [
        m[
            "bg_psnr"
        ]
        for m in metrics
    ]


    bg_changed = [
        m[
            "changed_bg_pct"
        ]
        for m in metrics
    ]


    lander_change = [
        m[
            "lander_area_change_pct"
        ]
        for m in metrics
        if np.isfinite(
            m[
                "lander_area_change_pct"
            ]
        )
    ]


    visible_count = sum(
        m[
            "final_visible"
        ]
        for m in metrics
    )


    xy_success = sum(
        m[
            "xy_success"
        ]
        for m in metrics
    )


    print(
        f"Configuration: "
        f"w_bg={preserve_weight:g}, "
        f"guidance={guidance_scale:g}, "
        f"t={t_level}, "
        f"iterations={max_iterations}"
    )


    print(
        f"Examples evaluated: "
        f"{len(metrics)}"
    )


    print(
        f"Final visible: "
        f"{visible_count}/"
        f"{len(metrics)} "
        f"("
        f"{100.0 * visible_count / len(metrics):.1f}%"
        f")"
    )


    print(
        f"Mean init X error: "
        f"{np.mean(init_x):.4f}"
    )


    print(
        f"Mean init Y error: "
        f"{np.mean(init_y):.4f}"
    )


    print(
        f"Mean final X error: "
        f"{np.mean(final_x):.4f}"
    )


    print(
        f"Mean final Y error: "
        f"{np.mean(final_y):.4f}"
    )


    print(
        f"XY success: "
        f"{xy_success}/"
        f"{len(metrics)} "
        f"("
        f"{100.0 * xy_success / len(metrics):.1f}%"
        f")"
    )


    print(
        f"Mean BG MAE: "
        f"{np.mean(bg_mae):.6f}"
    )


    print(
        f"Worst BG MAE: "
        f"{np.max(bg_mae):.6f}"
    )


    print(
        f"Mean BG PSNR: "
        f"{np.mean(bg_psnr):.2f} dB"
    )


    print(
        f"Mean changed BG pixels (>0.05): "
        f"{np.mean(bg_changed):.3f}%"
    )


    if len(
        lander_change
    ) > 0:

        print(
            f"Mean lander area change: "
            f"{np.mean(lander_change):.2f}%"
        )

        print(
            f"Median lander area change: "
            f"{np.median(lander_change):.2f}%"
        )

        print(
            f"Worst lander area change: "
            f"{np.max(lander_change):.2f}%"
        )
        
        # ========================================================
    # VAE VS DIFFUSION LANDER QUALITY SUMMARY
    # ========================================================

    orig_init_area = [
        m["orig_init_area_change_pct"]
        for m in metrics
        if np.isfinite(
            m["orig_init_area_change_pct"]
        )
    ]

    orig_init_iou = [
        m["orig_init_iou"]
        for m in metrics
        if np.isfinite(
            m["orig_init_iou"]
        )
    ]

    orig_init_centroid = [
        m["orig_init_centroid_shift_px"]
        for m in metrics
        if np.isfinite(
            m["orig_init_centroid_shift_px"]
        )
    ]

    orig_init_sharpness = [
        m["orig_init_sharpness_ratio"]
        for m in metrics
        if np.isfinite(
            m["orig_init_sharpness_ratio"]
        )
    ]


    init_final_area = [
        m["init_final_area_change_pct"]
        for m in metrics
        if np.isfinite(
            m["init_final_area_change_pct"]
        )
    ]

    init_final_iou = [
        m["init_final_iou"]
        for m in metrics
        if np.isfinite(
            m["init_final_iou"]
        )
    ]

    init_final_centroid = [
        m["init_final_centroid_shift_px"]
        for m in metrics
        if np.isfinite(
            m["init_final_centroid_shift_px"]
        )
    ]

    init_final_sharpness = [
        m["init_final_sharpness_ratio"]
        for m in metrics
        if np.isfinite(
            m["init_final_sharpness_ratio"]
        )
    ]


    print(
        "\n========================================"
    )

    print(
        "LANDER QUALITY ANALYSIS"
    )

    print(
        "========================================"
    )


    print(
        "\nORIGINAL -> INITIAL RECONSTRUCTION "
        "(VAE)"
    )

    print(
        f"Mean lander area change: "
        f"{np.mean(orig_init_area):.2f}%"
    )

    print(
        f"Mean mask IoU: "
        f"{np.mean(orig_init_iou):.4f}"
    )

    print(
        f"Mean centroid shift: "
        f"{np.mean(orig_init_centroid):.2f} px"
    )

    print(
        f"Mean sharpness ratio: "
        f"{np.mean(orig_init_sharpness):.4f}"
    )


    print(
        "\nINITIAL RECONSTRUCTION -> CORRECTED "
        "(DIFFUSION)"
    )

    print(
        f"Mean lander area change: "
        f"{np.mean(init_final_area):.2f}%"
    )

    print(
        f"Mean mask IoU: "
        f"{np.mean(init_final_iou):.4f}"
    )

    print(
        f"Mean centroid shift: "
        f"{np.mean(init_final_centroid):.2f} px"
    )

    print(
        f"Mean sharpness ratio: "
        f"{np.mean(init_final_sharpness):.4f}"
    )
        
    # ========================================================
    # INFERENCE-TIME SAFETY GUARD SUMMARY
    # ========================================================

    total_accepted = sum(
        m["accepted_proposals"]
        for m in metrics
    )

    total_rejected_visibility = sum(
        m["rejected_visibility"]
        for m in metrics
    )

    total_rejected_shape = sum(
        m["rejected_shape"]
        for m in metrics
    )

    total_rejected_background = sum(
        m["rejected_background"]
        for m in metrics
    )

    print(
        f"Accepted proposals: "
        f"{total_accepted}"
    )

    print(
        f"Rejected - invisible lander: "
        f"{total_rejected_visibility}"
    )

    print(
        f"Rejected - lander distortion: "
        f"{total_rejected_shape}"
    )

    print(
        f"Rejected - background: "
        f"{total_rejected_background}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--scan-trajectories",
        type=int,
        default=200,
    )


    parser.add_argument(
        "--num-examples",
        type=int,
        default=10,
    )


    parser.add_argument(
        "--hard-thresh",
        type=float,
        default=0.15,
    )


    # More conservative defaults than the previous stress test.
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
    )


    parser.add_argument(
        "--reverse-steps",
        type=int,
        default=100,
    )


    parser.add_argument(
        "--t-level",
        type=int,
        default=10,
    )


    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=0.5,
    )


    parser.add_argument(
        "--preserve-weight",
        type=float,
        default=25.0,
    )


    parser.add_argument(
        "--output-dir",
        type=str,
        default=(
            "./background_tuning_results"
        ),
    )


    args = parser.parse_args()


    print(
        "\n========================================"
    )

    print(
        "BACKGROUND PRESERVATION TUNING"
    )

    print(
        "========================================"
    )


    print(
        "scan_trajectories:",
        args.scan_trajectories,
    )

    print(
        "num_examples:",
        args.num_examples,
    )

    print(
        "hard_thresh:",
        args.hard_thresh,
    )

    print(
        "max_iterations:",
        args.max_iterations,
    )

    print(
        "reverse_steps:",
        args.reverse_steps,
    )

    print(
        "t_level:",
        args.t_level,
    )

    print(
        "guidance_scale:",
        args.guidance_scale,
    )

    print(
        "preserve_weight:",
        args.preserve_weight,
    )

    print(
        "physical tolerances:",
        EPS_X,
        EPS_Y,
    )

    print(
        "output_dir:",
        args.output_dir,
    )


    models = load_models()


    candidates = collect_hard_candidates(

        models,

        scan_trajectories=
            args.scan_trajectories,

        hard_thresh=
            args.hard_thresh,

    )


    if len(
        candidates
    ) == 0:

        print(
            "No candidates found "
            "at that threshold."
        )

        return


    run_selected_examples(

        models=
            models,

        candidates=
            candidates,

        num_examples=
            args.num_examples,

        max_iterations=
            args.max_iterations,

        reverse_steps=
            args.reverse_steps,

        t_level=
            args.t_level,

        guidance_scale=
            args.guidance_scale,

        preserve_weight=
            args.preserve_weight,

        output_dir=
            args.output_dir,

    )


if __name__ == "__main__":

    main()