import sys
import glob
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

sys.path.insert(0, "./")
sys.path.insert(0, "../../LSGM")
sys.path.insert(0, "../in-conti")
sys.path.insert(0, "../dynamic")


from score_sde.ncsnpp_linear import NCSNppLinear
from setup import DiffusionProcess
from constraint_checker import constraint_checker
from differentiable_checker import (
    differentiable_constraint_loss,
    soft_purple_mask,
)
from train_lunar_aadesh_background import IntrinsicVAE
from lunar_discrete import LunarLanderDynamicsDiscrete


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# SETTINGS
# ============================================================

LATENT_DIM = 128

EDIT_START = 3
EDIT_END = 96

BG_START = 96

EDIT_DIM = 93
BG_DIM = 32
COND_DIM = 35

TARGET_FRAMES = 100

MAX_ITERATIONS = 10

T_LEVEL = 20

GUIDANCE_SCALE = 1.2
BG_GUIDANCE_WEIGHT = 10.0

EPS_X = 0.06
EPS_Y = 0.10

BAD_X_THRESH = 0.20
BAD_Y_THRESH = 0.30

GUIDANCE_EPS_X = 0.00
GUIDANCE_EPS_Y = 0.00


# ============================================================
# PHYSICAL CONVERSION
# ============================================================

X_SCALE = 0.1
X_OFFSET = -1.0

Y_SCALE = 0.15
Y_OFFSET = -0.59


def raw_to_normalized(x_raw, y_raw):

    x = X_SCALE * x_raw + X_OFFSET
    y = Y_SCALE * y_raw + Y_OFFSET

    return x, y


# ============================================================
# LOAD VAE
# ============================================================

vae = IntrinsicVAE(
    latent_dim=128,
    state_dim=3
).to(device)


vae_ckpt = torch.load(
    "../in-conti/checkpoints/"
    "intrinsic_aadesh_background_supervised/best.pt",
    map_location=device,
    weights_only=False,
)


vae.load_state_dict(
    vae_ckpt["model_state_dict"]
)

vae.eval()

for p in vae.parameters():
    p.requires_grad_(False)


print(
    "VAE loaded:",
    vae_ckpt.get("epoch"),
    vae_ckpt.get("loss")
)


# ============================================================
# LOAD SCORE NETWORK
# ============================================================

score_net = NCSNppLinear(
    latent_dim=EDIT_DIM,
    physical_dim=COND_DIM,
    nf=128,
    ch_mult=(1, 2, 2),
    num_res_blocks=2,
    temb_dim=128,
).to(device)


score_ckpt = torch.load(
    "./checkpoints/score_intrinsic_background/best.pt",
    map_location=device,
    weights_only=False,
)


score_net.load_state_dict(
    score_ckpt["score_net"]
)

score_net.eval()


print(
    "Score network:",
    score_ckpt["epoch"],
    score_ckpt["loss"]
)


# ============================================================
# NORMALIZATION
# ============================================================

STAT_DIR = "./checkpoints/score_intrinsic_background"


edit_mean_t = torch.tensor(
    np.load(f"{STAT_DIR}/edit_mean.npy"),
    dtype=torch.float32,
    device=device,
)

edit_std_t = torch.tensor(
    np.load(f"{STAT_DIR}/edit_std.npy"),
    dtype=torch.float32,
    device=device,
)

bg_mean_t = torch.tensor(
    np.load(f"{STAT_DIR}/bg_mean.npy"),
    dtype=torch.float32,
    device=device,
)

bg_std_t = torch.tensor(
    np.load(f"{STAT_DIR}/bg_std.npy"),
    dtype=torch.float32,
    device=device,
)


# ============================================================
# DYNAMICS
# ============================================================

dynamics = LunarLanderDynamicsDiscrete(
    learnable=False
).to(device)


dyn_ckpt = torch.load(
    "../dynamic/checkpoints/"
    "dynamics_discrete/best.pt",
    map_location=device,
    weights_only=False,
)


dynamics.load_state_dict(
    dyn_ckpt["model_state_dict"]
)

dynamics.eval()


# ============================================================
# DIFFUSION
# ============================================================

diffusion = DiffusionProcess(
    T=1000,
    device=device,
)


# ============================================================
# FAST REVERSE DIFFUSION
#
# IMPORTANT:
# Uses the 21 UNIQUE integer timesteps:
#
# 20, 19, ..., 0
#
# rather than torch.linspace(20,0,100).long(),
# which repeated timesteps.
# ============================================================
# ============================================================
# DIFFERENTIABLE BACKGROUND PRESERVATION LOSS
#
# Penalizes changes to sky / terrain while excluding:
#   - original lander position
#   - current lander position
#
# The mask is detached so optimization cannot "cheat"
# by changing the segmentation mask itself.
# ============================================================

def background_preservation_loss(
    reference_img,
    current_img,
):

    with torch.no_grad():

        reference_lander = soft_purple_mask(
            reference_img
        )

        current_lander = soft_purple_mask(
            current_img
        )


        if reference_lander.ndim == 3:
            reference_lander = (
                reference_lander.unsqueeze(1)
            )

        if current_lander.ndim == 3:
            current_lander = (
                current_lander.unsqueeze(1)
            )


        # Exclude both old and new lander positions

        lander_union = torch.maximum(
            reference_lander,
            current_lander
        )


        lander_union = (
            lander_union > 0.20
        ).float()


        # Dilate lander region so edges and movement
        # are not treated as background.

        lander_union = F.max_pool2d(
            lander_union,
            kernel_size=11,
            stride=1,
            padding=5,
        )


        background_mask = (
            1.0 - lander_union
        ).detach()


    squared_difference = (
        current_img
        - reference_img
    ) ** 2


    # Mask is [B,1,H,W] and broadcasts over RGB.

    denominator = (
        background_mask.sum()
        * current_img.shape[1]
    ).clamp_min(1.0)


    loss = (
        squared_difference
        * background_mask
    ).sum() / denominator


    return loss
def reverse_diffusion_guided(
    edit_noisy_norm,
    physical,
    background,
    reference_img,
    true_x,
    true_y,
):

    l_t = edit_noisy_norm.clone()

    background_fixed = (
        background
        .detach()
        .clone()
    )

    bg_norm = (
        background_fixed
        - bg_mean_t
    ) / bg_std_t

    condition = torch.cat(
        [
            physical,
            bg_norm
        ],
        dim=1
    )

    timesteps = torch.arange(
        T_LEVEL,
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
            diffusion.alpha_bars[t_val]
            .to(device)
        )

        if t_val.item() > 0:

            alpha_bar_prev = (
                diffusion.alpha_bars[
                    t_val - 1
                ].to(device)
            )

        else:

            alpha_bar_prev = torch.tensor(
                1.0,
                device=device
            )


        # ----------------------------------------------------
        # DENOISING
        # ----------------------------------------------------

        with torch.no_grad():

            predicted_noise = score_net(
                l_t,
                t,
                condition
            )

            l_0_pred = (
                l_t
                - torch.sqrt(
                    1 - alpha_bar_t
                ) * predicted_noise
            ) / (
                torch.sqrt(
                    alpha_bar_t
                ) + 1e-8
            )

            if t_val.item() > 0:

                noise = torch.randn_like(
                    l_t
                )

                sigma_t = torch.sqrt(

                    (
                        1 - alpha_bar_prev
                    )
                    /
                    (
                        1 - alpha_bar_t
                    )
                    *
                    (
                        1
                        - alpha_bar_t
                        / alpha_bar_prev
                    )
                )

                variance_term = (
                    1
                    - alpha_bar_prev
                    - sigma_t ** 2
                )

                variance_term = torch.clamp(
                    variance_term,
                    min=0.0
                )

                l_t_prev = (
                    torch.sqrt(
                        alpha_bar_prev
                    )
                    * l_0_pred
                    +
                    torch.sqrt(
                        variance_term
                    )
                    * predicted_noise
                    +
                    sigma_t
                    * noise
                )

            else:

                l_t_prev = l_0_pred


        # ----------------------------------------------------
        # GUIDANCE
        # ----------------------------------------------------

        l_t_prev = (
            l_t_prev
            .detach()
            .requires_grad_(True)
        )

        editable = (
            l_t_prev
            * edit_std_t
            + edit_mean_t
        )

        z = torch.cat(
            [
                physical,
                editable,
                background_fixed,
            ],
            dim=1
        )

        decoded = vae.decode(z)

        constraint_loss, _, _ = (
            differentiable_constraint_loss(
                decoded,
                true_x,
                true_y,
                eps_x=GUIDANCE_EPS_X,
                eps_y=GUIDANCE_EPS_Y,
            )
        )


        bg_loss = background_preservation_loss(
            reference_img,
            decoded,
        )


        total_guidance_loss = (
            constraint_loss
            + BG_GUIDANCE_WEIGHT
            * bg_loss
        )


        grad = torch.autograd.grad(
           total_guidance_loss,
            l_t_prev
        )[0]


        l_t = (
           l_t_prev
           - GUIDANCE_SCALE
           * grad
        ).detach()

    return l_t


# ============================================================
# LANDER MASK
#
# Exclude the lander from the background metric.
#
# We use the UNION of:
#   initial lander mask
#   final lander mask
#
# and dilate it so movement of the lander is not incorrectly
# counted as background distortion.
# ============================================================

def make_background_mask(
    initial_img,
    final_img,
):

    with torch.no_grad():

        initial_mask = soft_purple_mask(
            initial_img
        )

        final_mask = soft_purple_mask(
            final_img
        )

        if initial_mask.ndim == 3:
            initial_mask = initial_mask.unsqueeze(1)

        if final_mask.ndim == 3:
            final_mask = final_mask.unsqueeze(1)


        lander_union = torch.maximum(
            initial_mask,
            final_mask
        )


        # Hard mask around likely lander pixels

        lander_union = (
            lander_union > 0.20
        ).float()


        # Dilate around lander to exclude its edges/motion

        lander_union = F.max_pool2d(
            lander_union,
            kernel_size=11,
            stride=1,
            padding=5,
        )


        background_mask = (
            1.0 - lander_union
        )


    return background_mask


# ============================================================
# IMAGE METRICS
# ============================================================

def background_metrics(
    initial_img,
    final_img,
):

    bg_mask = make_background_mask(
        initial_img,
        final_img,
    )


    difference = torch.abs(
        final_img
        - initial_img
    )


    pixel_difference = (
        difference.mean(
            dim=1,
            keepdim=True
        )
    )


    valid_pixels = (
        bg_mask.sum()
        .clamp_min(1.0)
    )


    bg_mae = (
        (
            pixel_difference
            * bg_mask
        ).sum()
        /
        valid_pixels
    ).item()


    squared = (
        (
            final_img
            - initial_img
        ) ** 2
    ).mean(
        dim=1,
        keepdim=True
    )


    bg_mse = (
        (
            squared
            * bg_mask
        ).sum()
        /
        valid_pixels
    ).item()


    if bg_mse > 0:

        bg_psnr = (
            10.0
            * math.log10(
                1.0 / bg_mse
            )
        )

    else:

        bg_psnr = float("inf")


    changed = (
        pixel_difference > 0.05
    ).float()


    changed_fraction = (
        (
            changed
            * bg_mask
        ).sum()
        /
        valid_pixels
    ).item()


    full_mae = (
        difference.mean()
        .item()
    )


    return {
        "background_mae":
            bg_mae,

        "background_mse":
            bg_mse,

        "background_psnr":
            bg_psnr,

        "background_changed_fraction":
            changed_fraction,

        "full_image_mae":
            full_mae,
    }


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = (
    "./background_pixel_evaluation_bg_preserved_iter10"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# DATA
# ============================================================

TEST_DIR = (
    "/blue/iruchkin/a.toshniwal/"
    "tea_lab/tea_lab/PIWM/"
    "dynamic/data/lunar/"
    "lunar_discrete/train/"
    "shard_0029"
)


test_files = sorted(
    glob.glob(
        f"{TEST_DIR}/*.npz"
    )
)


# ============================================================
# RUN
# ============================================================

records = []

saved_examples = 0


print("\n========================================")
print("BACKGROUND PIXEL DISTORTION EVALUATION")
print("========================================")

print(
    "Target valid frames:",
    TARGET_FRAMES
)

print(
    "Iterations:",
    MAX_ITERATIONS
)

print(
    "Unique diffusion steps:",
    T_LEVEL + 1
)


for traj_file in tqdm(
    test_files,
    desc="Trajectories"
):

    if len(records) >= TARGET_FRAMES:
        break


    data = np.load(
        traj_file,
        allow_pickle=False
    )

    images = data["image"]
    lander_raws = data["lander_raw"]
    actions = data["action"]


    for i in range(
        len(actions) - 1
    ):

        if len(records) >= TARGET_FRAMES:
            break


        # ----------------------------------------------------
        # DYNAMICS TARGET
        # ----------------------------------------------------

        state_i1 = torch.tensor(
            lander_raws[i + 1],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)


        action_i1 = torch.tensor(
            [
                actions[i + 1]
            ],
            dtype=torch.long,
            device=device,
        )


        with torch.no_grad():

            pred_next = dynamics(
                state_i1,
                action_i1
            )


        pred_x, pred_y = raw_to_normalized(

            pred_next[
                0,
                0
            ].item(),

            pred_next[
                0,
                1
            ].item(),
        )


        true_x = torch.tensor(
            [pred_x],
            dtype=torch.float32,
            device=device,
        )

        true_y = torch.tensor(
            [pred_y],
            dtype=torch.float32,
            device=device,
        )


        # ----------------------------------------------------
        # ENCODE
        # ----------------------------------------------------

        img = (
            images[i]
            .astype(
                np.float32
            )
            / 255.0
        )


        img_t = torch.tensor(
            img,
            dtype=torch.float32,
            device=device,
        ).permute(
            2,
            0,
            1
        ).unsqueeze(0)


        with torch.no_grad():

            h = vae.encoder(
                img_t
            )

            h = h.reshape(
                h.shape[0],
                -1
            )

            mu = vae.fc_mu(
                h
            )


        physical = mu[:, :3]

        editable = mu[
            :,
            EDIT_START:EDIT_END
        ]

        background = (
            mu[
                :,
                BG_START:
            ]
            .detach()
            .clone()
        )


        # ----------------------------------------------------
        # INITIAL RECONSTRUCTION
        # ----------------------------------------------------

        with torch.no_grad():

            initial_recon = vae.decode(

                torch.cat(
                    [
                        physical,
                        editable,
                        background
                    ],
                    dim=1
                )
            )


        initial_np = (
            initial_recon[0]
            .permute(
                1,
                2,
                0
            )
            .cpu()
            .numpy()
        )


        initial_check = constraint_checker(
            initial_np,
            pred_x,
            pred_y,
            0.0
        )


        if not initial_check["visible"]:
            continue


        if (
            initial_check["x_err"]
            > BAD_X_THRESH
            or
            initial_check["y_err"]
            > BAD_Y_THRESH
        ):
            continue


        # ----------------------------------------------------
        # CORRECT EDITABLE LATENT
        # ----------------------------------------------------

        initial_x_err = (
            initial_check["x_err"]
        )

        initial_y_err = (
            initial_check["y_err"]
        )


        for iteration in range(
            MAX_ITERATIONS
        ):

            editable_norm = (
                editable
                - edit_mean_t
            ) / edit_std_t


            t_batch = torch.tensor(
                [T_LEVEL],
                dtype=torch.long,
                device=device,
            )


            noisy, _ = diffusion.add_noise(
                editable_norm,
                t_batch
            )


            corrected_norm = (
                reverse_diffusion_guided(
                    noisy,
                    physical,
                    background,
                    initial_recon.detach(),
                    true_x,
                    true_y,
                )
            )


            editable = (
                corrected_norm
                * edit_std_t
                + edit_mean_t
            )


        # ----------------------------------------------------
        # FINAL RECONSTRUCTION
        # ----------------------------------------------------

        with torch.no_grad():

            final_recon = vae.decode(

                torch.cat(
                    [
                        physical,
                        editable,
                        background
                    ],
                    dim=1
                )
            )


        final_np = (
            final_recon[0]
            .permute(
                1,
                2,
                0
            )
            .cpu()
            .numpy()
        )


        final_check = constraint_checker(
            final_np,
            pred_x,
            pred_y,
            0.0
        )


        # ----------------------------------------------------
        # BACKGROUND METRICS
        # ----------------------------------------------------

        metric = background_metrics(
            initial_recon,
            final_recon,
        )


        record = {
            "trajectory":
                traj_file,

            "frame":
                i,

            "initial_x_err":
                initial_x_err,

            "initial_y_err":
                initial_y_err,

            "final_x_err":
                (
                    final_check["x_err"]
                    if final_check["visible"]
                    else np.nan
                ),

            "final_y_err":
                (
                    final_check["y_err"]
                    if final_check["visible"]
                    else np.nan
                ),

            **metric
        }


        records.append(
            record
        )


        # ----------------------------------------------------
        # SAVE FIRST 8 VISUAL EXAMPLES
        # ----------------------------------------------------

        if saved_examples < 8:

            fig, axes = plt.subplots(
                1,
                3,
                figsize=(12, 4)
            )


            axes[0].imshow(
                img
            )

            axes[0].set_title(
                "Original"
            )


            axes[1].imshow(
                np.clip(
                    initial_np,
                    0,
                    1
                )
            )

            axes[1].set_title(
                "Initial reconstruction"
            )


            axes[2].imshow(
                np.clip(
                    final_np,
                    0,
                    1
                )
            )

            axes[2].set_title(
                "Frozen BG + preservation"
            )


            for ax in axes:
                ax.axis("off")


            fig.suptitle(
                f"BG MAE={metric['background_mae']:.4f} | "
                f"PSNR={metric['background_psnr']:.2f} dB"
            )


            fig.tight_layout()


            fig.savefig(
                f"{OUTPUT_DIR}/"
                f"comparison_{saved_examples:02d}.png",
                dpi=150,
                bbox_inches="tight"
            )


            plt.close(
                fig
            )


            saved_examples += 1


# ============================================================
# SUMMARY
# ============================================================

if not records:

    raise RuntimeError(
        "No valid frames evaluated."
    )


bg_mae = np.array([
    r["background_mae"]
    for r in records
])


bg_mse = np.array([
    r["background_mse"]
    for r in records
])


bg_psnr = np.array([
    r["background_psnr"]
    for r in records
])


changed_fraction = np.array([
    r["background_changed_fraction"]
    for r in records
])


full_mae = np.array([
    r["full_image_mae"]
    for r in records
])


initial_x = np.array([
    r["initial_x_err"]
    for r in records
])


initial_y = np.array([
    r["initial_y_err"]
    for r in records
])


final_x = np.array([
    r["final_x_err"]
    for r in records
])


final_y = np.array([
    r["final_y_err"]
    for r in records
])


np.save(
    f"{OUTPUT_DIR}/metrics.npy",
    records
)


print("\n========================================")
print("RESULTS")
print("========================================")

print(
    "Frames evaluated:",
    len(records)
)

print("\nBackground distortion:")

print(
    "MAE mean:",
    float(
        np.mean(bg_mae)
    )
)

print(
    "MAE median:",
    float(
        np.median(bg_mae)
    )
)

print(
    "MSE mean:",
    float(
        np.mean(bg_mse)
    )
)

print(
    "PSNR mean:",
    float(
        np.mean(bg_psnr)
    )
)

print(
    "Changed background pixels (>0.05):",
    float(
        np.mean(changed_fraction)
        * 100.0
    ),
    "%"
)

print(
    "Full-image MAE:",
    float(
        np.mean(full_mae)
    )
)


print("\nXY errors:")

print(
    "Initial X mean:",
    float(
        np.mean(initial_x)
    )
)

print(
    "Final X mean:",
    float(
        np.nanmean(final_x)
    )
)

print(
    "Initial Y mean:",
    float(
        np.mean(initial_y)
    )
)

print(
    "Final Y mean:",
    float(
        np.nanmean(final_y)
    )
)


final_success = np.mean(
    (
        final_x <= EPS_X
    )
    &
    (
        final_y <= EPS_Y
    )
)


print(
    "Final XY success:",
    float(
        final_success * 100.0
    ),
    "%"
)


print(
    "\nImages saved to:",
    OUTPUT_DIR
)

print("\nDone.")
