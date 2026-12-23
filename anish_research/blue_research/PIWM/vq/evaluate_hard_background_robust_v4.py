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

sys.path.insert(
    0,
    BASE_DIR
)

sys.path.insert(
    0,
    os.path.join(
        BASE_DIR,
        "..",
        "in-conti"
    )
)

sys.path.insert(
    0,
    os.path.join(
        BASE_DIR,
        "..",
        "dynamic"
    )
)

sys.path.insert(
    0,
    os.path.join(
        BASE_DIR,
        "..",
        "..",
        "LSGM"
    )
)


from score_sde.ncsnpp_linear import NCSNppLinear
from setup import DiffusionProcess
from constraint_checker import constraint_checker
from differentiable_checker import differentiable_constraint_loss
from train_lunar_aadesh_background import IntrinsicVAE
from lunar_discrete import LunarLanderDynamicsDiscrete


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
# RAW -> NORMALIZED STATE
# ============================================================

X_SCALE = 0.1
X_OFFSET = -1.0

Y_SCALE = 0.15
Y_OFFSET = -0.59


def raw_to_normalized(
    x_raw,
    y_raw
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
    description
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
    desc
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
        f"in {folder}.\n"
        f"Tried: {candidates}"
    )


# ============================================================
# IMAGE / LATENT HELPERS
# ============================================================

def decode_latent(
    vae,
    z_phys,
    z_edit,
    z_bg
):

    z = torch.cat(
        [
            z_phys,
            z_edit,
            z_bg
        ],
        dim=1
    )

    with torch.no_grad():

        img = vae.decode(
            z
        )

    return img


def tensor_to_hwc(
    img_tensor
):

    return (
        img_tensor[0]
        .detach()
        .cpu()
        .permute(
            1,
            2,
            0
        )
        .numpy()
    )


def image_to_tensor(
    img_hwc
):

    return (
        torch.tensor(
            img_hwc,
            dtype=torch.float32,
            device=device
        )
        .permute(
            2,
            0,
            1
        )
        .unsqueeze(0)
    )


def encode_mu(
    vae,
    img_tensor
):

    with torch.no_grad():

        h = vae.encoder(
            img_tensor
        )

        h = h.reshape(
            h.size(0),
            -1
        )

        mu = vae.fc_mu(
            h
        )

    return mu


# ============================================================
# LANDER/BACKGROUND MASK HELPERS
# ============================================================

def dilate_mask(
    mask,
    radius=6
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
        xs
    ):

        y0 = max(
            0,
            y - radius
        )

        y1 = min(
            height,
            y + radius + 1
        )

        x0 = max(
            0,
            x - radius
        )

        x1 = min(
            width,
            x + radius + 1
        )

        out[
            y0:y1,
            x0:x1
        ] = True

    return out


def make_lander_exclusion_mask(
    img_hwc,
    radius=8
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


    lander_like = (
        purple
        |
        orange
    )


    lander_like = dilate_mask(
        lander_like,
        radius=radius
    )


    bg_mask = (
        ~lander_like
    )


    return bg_mask


# ============================================================
# BACKGROUND METRICS
# ============================================================

def compute_bg_metrics(
    initial_hwc,
    final_hwc,
    bg_mask
):

    diff = np.abs(
        final_hwc
        - initial_hwc
    )


    diff_gray = diff.mean(
        axis=2
    )


    if bg_mask.sum() == 0:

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
                diff_gray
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
                1e-12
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
        bg_mask.sum()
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
            diff_gray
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
    title
):

    heat = diff_gray.copy()

    heat[
        ~bg_mask
    ] = 0.0


    fig, axes = plt.subplots(
        1,
        4,
        figsize=(
            20,
            5
        )
    )


    axes[0].imshow(
        np.clip(
            original_hwc,
            0,
            1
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
            1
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
            1
        )
    )

    axes[2].set_title(
        "Robust frozen BG"
    )

    axes[2].axis(
        "off"
    )


    im = axes[3].imshow(
        heat,
        cmap="hot"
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
        pad=0.04
    )


    fig.suptitle(
        title,
        fontsize=14
    )


    fig.tight_layout()


    fig.savefig(
        save_path,
        dpi=240,
        bbox_inches="tight",
        facecolor="white"
    )


    plt.close(
        fig
    )


# ============================================================
# REVERSE DIFFUSION
#
# Same frozen background + preservation mechanism.
# Uses unique integer timesteps:
# 20, 19, ..., 0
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
    start_t=20,
    num_steps=100,
    guidance_scale=1.2,
    eps_x=0.06,
    eps_y=0.10,
    preserve_weight=10.0,
    x_weight=1.0,
    y_weight=1.0
):

    score_net.eval()


    l_t = (
        edit_noisy_norm.clone()
    )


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
            bg_norm
        ],
        dim=1
    )


    timesteps = torch.arange(
        start_t,
        -1,
        -1,
        device=device,
        dtype=torch.long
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
                device=device
            )


        # ----------------------------------------------------
        # DENOISING
        # ----------------------------------------------------

        with torch.no_grad():

            pred_noise = score_net(
                l_t,
                t,
                condition
            )


            l0_pred = (

                l_t

                - torch.sqrt(
                    1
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
                        1
                        - alpha_bar_prev
                    )

                    /

                    (
                        1
                        - alpha_bar_t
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


        # ----------------------------------------------------
        # DIFFERENTIABLE GUIDANCE
        # ----------------------------------------------------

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
                z_bg_fixed
            ],
            dim=1
        )


        img_decoded = vae.decode(
            z_full
        )


        constraint_loss, _, _ = (
            differentiable_constraint_loss(
                img_decoded,
                true_x,
                true_y,
                eps_x=eps_x,
                eps_y=eps_y,
                x_weight=x_weight,
                y_weight=y_weight

            )
        )


        bg_difference = torch.abs(

            img_decoded
            - original_img_t

        )


        bg_pres_loss = (

            bg_difference

            * bg_mask_t

        ).mean()


        total_loss = (

            constraint_loss

            +

            preserve_weight
            * bg_pres_loss

        )


        grad = torch.autograd.grad(
            total_loss,
            l_t_prev
        )[0]


        l_t = (

            l_t_prev

            - guidance_scale
            * grad

        ).detach()


    return l_t


# ============================================================
# LOAD MODELS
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
                "best.pt"
            )
        ],
        "background-supervised VAE checkpoint"
    )


    score_dir = resolve_first(
        [
            os.path.join(
                BASE_DIR,
                "checkpoints",
                "score_intrinsic_background"
            )
        ],
        "background-aware score checkpoint directory"
    )


    score_ckpt_path = os.path.join(
        score_dir,
        "best.pt"
    )


    dyn_ckpt_path = resolve_first(
        [
            os.path.join(
                BASE_DIR,
                "..",
                "dynamic",
                "checkpoints",
                "dynamics_discrete",
                "best.pt"
            )
        ],
        "dynamics checkpoint"
    )


    data_dir = resolve_first(
        [
            "/blue/iruchkin/a.toshniwal/"
            "tea_lab/tea_lab/PIWM/"
            "dynamic/data/lunar/"
            "lunar_discrete/train/"
            "shard_0029"
        ],
        "Aadesh shard_0029 data"
    )


    # --------------------------------------------------------
    # VAE
    # --------------------------------------------------------

    print(
        "\nLoading VAE..."
    )


    vae = IntrinsicVAE(
        latent_dim=128,
        state_dim=3
    ).to(
        device
    )


    vae_ckpt = torch.load(
        vae_ckpt_path,
        map_location=device,
        weights_only=False
    )


    vae.load_state_dict(
        vae_ckpt[
            "model_state_dict"
        ]
    )


    vae.eval()


    for p in vae.parameters():

        p.requires_grad_(
            False
        )


    print(
        "VAE loaded:",
        vae_ckpt.get(
            "epoch"
        ),
        vae_ckpt.get(
            "loss"
        )
    )


    # --------------------------------------------------------
    # SCORE NETWORK
    # --------------------------------------------------------

    print(
        "\nLoading score network..."
    )


    score_net = NCSNppLinear(
        latent_dim=EDIT_DIM,
        physical_dim=COND_DIM,
        nf=128,
        ch_mult=(
            1,
            2,
            2
        ),
        num_res_blocks=2,
        temb_dim=128
    ).to(
        device
    )


    score_ckpt = torch.load(
        score_ckpt_path,
        map_location=device,
        weights_only=False
    )


    score_net.load_state_dict(
        score_ckpt[
            "score_net"
        ]
    )


    score_net.eval()


    print(
        "Score network loaded:",
        score_ckpt.get(
            "epoch"
        ),
        score_ckpt.get(
            "loss"
        )
    )


    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------

    print(
        "\nLoading normalization..."
    )


    edit_mean = load_npy_from_candidates(
        score_dir,
        [
            "edit_mean.npy"
        ],
        "editable mean"
    )


    edit_std = load_npy_from_candidates(
        score_dir,
        [
            "edit_std.npy"
        ],
        "editable std"
    )


    bg_mean = load_npy_from_candidates(
        score_dir,
        [
            "bg_mean.npy"
        ],
        "background mean"
    )


    bg_std = load_npy_from_candidates(
        score_dir,
        [
            "bg_std.npy"
        ],
        "background std"
    )


    edit_mean_t = torch.tensor(
        edit_mean,
        dtype=torch.float32,
        device=device
    )


    edit_std_t = torch.tensor(
        edit_std,
        dtype=torch.float32,
        device=device
    )


    bg_mean_t = torch.tensor(
        bg_mean,
        dtype=torch.float32,
        device=device
    )


    bg_std_t = torch.tensor(
        bg_std,
        dtype=torch.float32,
        device=device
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
        weights_only=False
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
        device=device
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
            data_dir
    }


# ============================================================
# COLLECT HARD CANDIDATES
# ============================================================

def collect_hard_candidates(
    models,
    scan_trajectories=200,
    hard_thresh=0.15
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
                "*.npz"
            )
        )
    )[
        :scan_trajectories
    ]


    print(
        f"\nScanning "
        f"{len(test_files)} "
        f"trajectories..."
    )


    candidates = []


    for traj_file in tqdm(
        test_files,
        desc="Scanning hard frames"
    ):

        d = np.load(
            traj_file,
            allow_pickle=False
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
            len(actions) - 1
        ):

            state_i1 = torch.tensor(

                lander_raws[
                    i + 1
                ],

                dtype=torch.float32,

                device=device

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

                device=device

            )


            with torch.no_grad():

                pred_next = dynamics(
                    state_i1,
                    action_i1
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
                    ].item()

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
                img_t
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
                z_bg
            )


            recon_img = tensor_to_hwc(
                recon_t
            )


            result = constraint_checker(

                recon_img,

                pred_x_norm,

                pred_y_norm,

                0.0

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

                x_err
                >= hard_thresh

                or

                y_err
                >= hard_thresh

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
                            hardness

                    }
                )


    candidates.sort(
        key=lambda x:
            x[
                "hardness"
            ],
        reverse=True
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
# ROBUST HARD EVALUATION
# ============================================================

def run_selected_examples(
    models,
    candidates,
    num_examples=50,
    max_iterations=15,
    reverse_steps=100,
    t_level=20,
    guidance_scale=1.2,
    preserve_weight=10.0,
    output_dir="./qualitative_hard_background_robust_v4"
):

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    vae = models["vae"]
    score_net = models["score_net"]
    diffusion = models["diffusion"]

    edit_mean_t = models["edit_mean_t"]
    edit_std_t = models["edit_std_t"]

    bg_mean_t = models["bg_mean_t"]
    bg_std_t = models["bg_std_t"]


    # ========================================================
    # V3 SETTINGS
    # ========================================================

    GUIDANCE_SCALES = [
        2.0,
        1.6,
        1.2,
        0.8,
        0.5,
        0.3,
        0.15
    ]

    # Normal search starts here.
    MAIN_T_LEVEL = 20

    # Rescue search uses increasingly local perturbations.
    RESCUE_T_LEVELS = [
        15,
        10,
        5,
        3
    ]

    # Independent stochastic proposals at each rescue level.
    RESCUE_PROPOSALS = 4

    # Number of complete rescue passes.
    RESCUE_ROUNDS = 3

    MAX_BG_MAE = 0.0020
    MAX_CHANGED_BG_PCT = 1.0

    EPS_X = 0.06
    EPS_Y = 0.10

    metrics = []

    selected = candidates[
        :num_examples
    ]


    print(
        "\n========================================"
    )
    print(
        "ROBUST HARD BACKGROUND STRESS TEST V4"
    )
    print(
        "========================================"
    )

    print(
        "Examples:",
        len(selected)
    )

    print(
        "Guidance scales:",
        GUIDANCE_SCALES
    )

    print(
        "Main t-level:",
        MAIN_T_LEVEL
    )

    print(
        "Rescue t-levels:",
        RESCUE_T_LEVELS
    )

    print(
        "Rescue proposals:",
        RESCUE_PROPOSALS
    )

    print(
        "Rescue rounds:",
        RESCUE_ROUNDS
    )

    print(
        "BG MAE limit:",
        MAX_BG_MAE
    )

    print(
        "Changed BG limit:",
        MAX_CHANGED_BG_PCT
    )

    print(
        "XY thresholds:",
        EPS_X,
        EPS_Y
    )


    # ========================================================
    # HELPER: SCORE
    # ========================================================

    def physical_score(
        x_err,
        y_err
    ):

        return max(
            x_err / EPS_X,
            y_err / EPS_Y
        )


    # ========================================================
    # SAME 50 HARD EXAMPLES
    # ========================================================

    for ex_id, item in enumerate(
        selected
    ):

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


        print(
            "\n========================================"
        )

        print(
            f"EXAMPLE {ex_id:02d}"
        )

        print(
            "========================================"
        )


        d = np.load(
            traj_file,
            allow_pickle=False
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
            img_t
        )


        z_phys = mu[
            :,
            PHYS_START:PHYS_END
        ]


        z_edit = mu[
            :,
            EDIT_START:EDIT_END
        ]


        z_bg = (
            mu[
                :,
                BG_START:BG_END
            ]
            .detach()
            .clone()
        )


        # ====================================================
        # INITIAL RECONSTRUCTION
        # ====================================================

        init_recon_t = decode_latent(
            vae,
            z_phys,
            z_edit,
            z_bg
        )


        init_recon = tensor_to_hwc(
            init_recon_t
        )


        init_result = constraint_checker(
            init_recon,
            pred_x_norm,
            pred_y_norm,
            0.0
        )


        if not init_result[
            "visible"
        ]:

            print(
                f"Example {ex_id:02d}: "
                "initial lander not visible"
            )

            continue


        init_x_err = float(
            init_result[
                "x_err"
            ]
        )


        init_y_err = float(
            init_result[
                "y_err"
            ]
        )


        print(
            f"Initial XY=("
            f"{init_x_err:.4f}, "
            f"{init_y_err:.4f})"
        )


        # ====================================================
        # BACKGROUND REFERENCE
        # ====================================================

        bg_mask = make_lander_exclusion_mask(
            init_recon,
            radius=8
        )


        bg_mask_t = (
            torch.tensor(
                bg_mask.astype(
                    np.float32
                ),
                dtype=torch.float32,
                device=device
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )


        true_x_t = torch.tensor(
            [pred_x_norm],
            dtype=torch.float32,
            device=device
        )


        true_y_t = torch.tensor(
            [pred_y_norm],
            dtype=torch.float32,
            device=device
        )


        # ====================================================
        # BEST GLOBAL STATE
        # ====================================================

        best_edit = (
            z_edit
            .detach()
            .clone()
        )


        best_recon_t = (
            init_recon_t
            .detach()
            .clone()
        )


        best_recon = (
            init_recon.copy()
        )


        best_x_err = (
            init_x_err
        )


        best_y_err = (
            init_y_err
        )


        best_xy_score = physical_score(
            best_x_err,
            best_y_err
        )


        best_iteration = 0
        best_scale = 0.0
        best_t_level = 0
        best_stage = "initial"


        # ====================================================
        # HELPER: TEST ONE PROPOSAL
        #
        # Important:
        # every guidance scale receives the SAME random seed.
        #
        # Therefore the scale comparison uses the same
        # diffusion-noise trajectory.
        # ====================================================

        def search_one_proposal(
            source_edit,
            source_x_err,
            source_y_err,
            search_t,
            seed,
            stage_name
        ):

            proposal_best = None


            for trial_scale in (
                GUIDANCE_SCALES
            ):

                # --------------------------------------------
                # Reset RNG.
                #
                # This makes every guidance scale use the
                # same initial and reverse diffusion noise.
                # --------------------------------------------

                torch.manual_seed(
                    seed
                )

                if torch.cuda.is_available():

                    torch.cuda.manual_seed_all(
                        seed
                    )


                source_edit_norm = (
                    source_edit
                    - edit_mean_t
                ) / edit_std_t


                t_batch = torch.tensor(
                    [search_t],
                    dtype=torch.long,
                    device=device
                )


                edit_noisy_norm, _ = (
                    diffusion.add_noise(
                        source_edit_norm,
                        t_batch
                    )
                )


                # --------------------------------------------
                # AXIS-AWARE GUIDANCE
                #
                # If one physical axis is already valid,
                # focus the differentiable guidance on the
                # remaining failing axis.
                # --------------------------------------------

                if (
                    source_x_err > EPS_X
                    and
                    source_y_err <= EPS_Y
                ):

                    x_weight = 4.0
                    y_weight = 0.25


                elif (
                    source_x_err <= EPS_X
                    and
                    source_y_err > EPS_Y
                ):

                    x_weight = 0.25
                    y_weight = 4.0


                else:

                    x_ratio = (
                        source_x_err
                        / EPS_X
                    )

                    y_ratio = (
                        source_y_err
                        / EPS_Y
                    )


                    if x_ratio > y_ratio:

                        x_weight = 2.5
                        y_weight = 1.0


                    elif y_ratio > x_ratio:

                        x_weight = 1.0
                        y_weight = 2.5


                    else:

                        x_weight = 1.0
                        y_weight = 1.0


                # --------------------------------------------
                # RUN GUIDED REVERSE DIFFUSION
                # --------------------------------------------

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
                            bg_mask_t,

                        start_t=
                            search_t,

                        num_steps=
                            reverse_steps,

                        guidance_scale=
                            trial_scale,

                        eps_x=
                            EPS_X,

                        eps_y=
                            EPS_Y,

                        preserve_weight=
                            preserve_weight,

                        x_weight=
                            x_weight,

                        y_weight=
                            y_weight
                    )
                )
                

                candidate_edit = (
                    corrected_norm
                    * edit_std_t
                    + edit_mean_t
                )


                candidate_recon_t = (
                    decode_latent(
                        vae,
                        z_phys,
                        candidate_edit,
                        z_bg
                    )
                )


                candidate_recon = (
                    tensor_to_hwc(
                        candidate_recon_t
                    )
                )


                candidate_result = (
                    constraint_checker(
                        candidate_recon,
                        pred_x_norm,
                        pred_y_norm,
                        0.0
                    )
                )


                # ===========================================
                # HARD CONSTRAINT:
                # LANDER MUST REMAIN VISIBLE
                # ===========================================

                if not candidate_result[
                    "visible"
                ]:

                    continue


                candidate_x_err = float(
                    candidate_result[
                        "x_err"
                    ]
                )


                candidate_y_err = float(
                    candidate_result[
                        "y_err"
                    ]
                )


                # ===========================================
                # AXIS PROTECTION
                #
                # Once an axis is valid, it cannot leave
                # the valid region.
                # ===========================================

                if (
                    source_x_err <= EPS_X
                    and
                    candidate_x_err > EPS_X
                ):

                    continue


                if (
                    source_y_err <= EPS_Y
                    and
                    candidate_y_err > EPS_Y
                ):

                    continue


                # ===========================================
                # BACKGROUND HARD CONSTRAINTS
                # ===========================================

                bg_stats = compute_bg_metrics(
                    init_recon,
                    candidate_recon,
                    bg_mask
                )


                if (
                    bg_stats[
                        "bg_mae"
                    ]
                    > MAX_BG_MAE
                ):

                    continue


                if (
                    bg_stats[
                        "changed_bg_pct"
                    ]
                    > MAX_CHANGED_BG_PCT
                ):

                    continue


                # ===========================================
                # PHYSICAL OBJECTIVE
                # ===========================================

                candidate_score = (
                    physical_score(
                        candidate_x_err,
                        candidate_y_err
                    )
                )


                # ===========================================
                # BEST CANDIDATE FOR THIS PROPOSAL
                # ===========================================

                if (
                    proposal_best is None
                    or
                    candidate_score
                    <
                    proposal_best[
                        "score"
                    ] - 1e-8
                    or
                    (
                        abs(
                            candidate_score
                            -
                            proposal_best[
                                "score"
                            ]
                        )
                        <= 1e-8
                        and
                        bg_stats[
                            "bg_mae"
                        ]
                        <
                        proposal_best[
                            "bg_mae"
                        ]
                    )
                ):

                    proposal_best = {

                        "edit":
                            candidate_edit
                            .detach()
                            .clone(),

                        "recon_t":
                            candidate_recon_t
                            .detach()
                            .clone(),

                        "recon":
                            candidate_recon
                            .copy(),

                        "x_err":
                            candidate_x_err,

                        "y_err":
                            candidate_y_err,

                        "score":
                            candidate_score,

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

                        "scale":
                            trial_scale,

                        "t_level":
                            search_t,

                        "stage":
                            stage_name,

                        "seed":
                            seed
                    }


            return proposal_best


        # ====================================================
        # STAGE 1:
        # NORMAL V3 SEARCH
        # ====================================================

        current_edit = (
            best_edit
            .detach()
            .clone()
        )


        for iteration in range(
            1,
            max_iterations + 1
        ):

            # Deterministic seed for reproducibility.
            seed = (
                100000
                +
                ex_id * 1000
                +
                iteration
            )


            iteration_best = (
                search_one_proposal(

                    source_edit=
                        current_edit,

                    source_x_err=
                        best_x_err,

                    source_y_err=
                        best_y_err,

                    search_t=
                        MAIN_T_LEVEL,

                    seed=
                        seed,

                    stage_name=
                        "main"
                )
            )


            if iteration_best is None:

                print(
                    f"Example {ex_id:02d} "
                    f"main iter {iteration:02d}: "
                    "all candidates rejected"
                )

                continue


            if (
                iteration_best[
                    "score"
                ]
                <
                best_xy_score
                - 1e-8
            ):

                best_edit = (
                    iteration_best[
                        "edit"
                    ]
                )

                best_recon_t = (
                    iteration_best[
                        "recon_t"
                    ]
                )

                best_recon = (
                    iteration_best[
                        "recon"
                    ]
                )

                best_x_err = (
                    iteration_best[
                        "x_err"
                    ]
                )

                best_y_err = (
                    iteration_best[
                        "y_err"
                    ]
                )

                best_xy_score = (
                    iteration_best[
                        "score"
                    ]
                )

                best_iteration = (
                    iteration
                )

                best_scale = (
                    iteration_best[
                        "scale"
                    ]
                )

                best_t_level = (
                    iteration_best[
                        "t_level"
                    ]
                )

                best_stage = (
                    "main"
                )

                current_edit = (
                    best_edit
                    .detach()
                    .clone()
                )


                print(
                    f"Example {ex_id:02d} "
                    f"main iter {iteration:02d}: "
                    f"ACCEPT "
                    f"t={MAIN_T_LEVEL} "
                    f"scale="
                    f"{best_scale:.2f} "
                    f"XY=("
                    f"{best_x_err:.4f}, "
                    f"{best_y_err:.4f}) "
                    f"score="
                    f"{best_xy_score:.3f} "
                    f"BG="
                    f"{iteration_best['bg_mae']:.6f}"
                )

            else:

                print(
                    f"Example {ex_id:02d} "
                    f"main iter {iteration:02d}: "
                    "rollback"
                )


            if (
                best_x_err <= EPS_X
                and
                best_y_err <= EPS_Y
            ):

                print(
                    f"Example {ex_id:02d}: "
                    f"SUCCESS in main stage "
                    f"at iteration "
                    f"{iteration}"
                )

                break


        # ====================================================
        # STAGE 2:
        # MULTI-TEMPERATURE RESCUE
        # ====================================================

        already_success = (
            best_x_err <= EPS_X
            and
            best_y_err <= EPS_Y
        )


        if not already_success:

            print(
                f"\nExample {ex_id:02d}: "
                "ENTERING RESCUE"
            )


            for rescue_round in range(
                1,
                RESCUE_ROUNDS + 1
            ):

                round_improved = False


                print(
                    f"Example {ex_id:02d}: "
                    f"rescue round "
                    f"{rescue_round}"
                )


                for rescue_t in (
                    RESCUE_T_LEVELS
                ):

                    t_best = None


                    for proposal_idx in range(
                        RESCUE_PROPOSALS
                    ):

                        seed = (
                            500000
                            +
                            ex_id * 10000
                            +
                            rescue_round * 1000
                            +
                            rescue_t * 10
                            +
                            proposal_idx
                        )


                        candidate = (
                            search_one_proposal(

                                source_edit=
                                    best_edit,

                                source_x_err=
                                    best_x_err,

                                source_y_err=
                                    best_y_err,

                                search_t=
                                    rescue_t,

                                seed=
                                    seed,

                                stage_name=
                                    "rescue"
                            )
                        )


                        if candidate is None:

                            continue


                        if (
                            t_best is None
                            or
                            candidate[
                                "score"
                            ]
                            <
                            t_best[
                                "score"
                            ] - 1e-8
                            or
                            (
                                abs(
                                    candidate[
                                        "score"
                                    ]
                                    -
                                    t_best[
                                        "score"
                                    ]
                                )
                                <= 1e-8
                                and
                                candidate[
                                    "bg_mae"
                                ]
                                <
                                t_best[
                                    "bg_mae"
                                ]
                            )
                        ):

                            t_best = (
                                candidate
                            )


                    if t_best is None:

                        print(
                            f"Example {ex_id:02d} "
                            f"rescue r"
                            f"{rescue_round} "
                            f"t={rescue_t}: "
                            "no valid candidate"
                        )

                        continue


                    if (
                        t_best[
                            "score"
                        ]
                        <
                        best_xy_score
                        - 1e-8
                    ):

                        best_edit = (
                            t_best[
                                "edit"
                            ]
                        )

                        best_recon_t = (
                            t_best[
                                "recon_t"
                            ]
                        )

                        best_recon = (
                            t_best[
                                "recon"
                            ]
                        )

                        best_x_err = (
                            t_best[
                                "x_err"
                            ]
                        )

                        best_y_err = (
                            t_best[
                                "y_err"
                            ]
                        )

                        best_xy_score = (
                            t_best[
                                "score"
                            ]
                        )

                        best_scale = (
                            t_best[
                                "scale"
                            ]
                        )

                        best_t_level = (
                            rescue_t
                        )

                        best_stage = (
                            "rescue"
                        )

                        round_improved = True


                        print(
                            f"Example {ex_id:02d} "
                            f"RESCUE ACCEPT "
                            f"round="
                            f"{rescue_round} "
                            f"t="
                            f"{rescue_t} "
                            f"scale="
                            f"{best_scale:.2f} "
                            f"XY=("
                            f"{best_x_err:.4f}, "
                            f"{best_y_err:.4f}) "
                            f"score="
                            f"{best_xy_score:.3f} "
                            f"BG="
                            f"{t_best['bg_mae']:.6f}"
                        )


                    if (
                        best_x_err <= EPS_X
                        and
                        best_y_err <= EPS_Y
                    ):

                        print(
                            f"Example {ex_id:02d}: "
                            "SUCCESS IN RESCUE"
                        )

                        break


                if (
                    best_x_err <= EPS_X
                    and
                    best_y_err <= EPS_Y
                ):

                    break


                if not round_improved:

                    print(
                        f"Example {ex_id:02d}: "
                        f"rescue round "
                        f"{rescue_round} "
                        "made no improvement"
                    )


        # ====================================================
        # FINAL = BEST STATE EVER FOUND
        # ====================================================

        final_recon_t = (
            best_recon_t
        )

        final_recon = (
            best_recon
        )


        final_result = constraint_checker(
            final_recon,
            pred_x_norm,
            pred_y_norm,
            0.0
        )


        final_visible = bool(
            final_result[
                "visible"
            ]
        )


        if final_visible:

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

        else:

            final_x_err = np.nan
            final_y_err = np.nan


        bg_stats = compute_bg_metrics(
            init_recon,
            final_recon,
            bg_mask
        )


        success = bool(
            final_visible
            and
            final_x_err <= EPS_X
            and
            final_y_err <= EPS_Y
        )


        # ====================================================
        # SAVE FIGURE
        # ====================================================

        title = (

            f"Robust V4 hard example "
            f"{ex_id:02d} | "

            f"Init XY=("
            f"{init_x_err:.4f}, "
            f"{init_y_err:.4f}) | "

            f"Final XY=("
            f"{final_x_err:.4f}, "
            f"{final_y_err:.4f}) | "

            f"BG MAE="
            f"{bg_stats['bg_mae']:.4f} | "

            f"PSNR="
            f"{bg_stats['bg_psnr']:.2f} dB"

        )


        save_path = os.path.join(
            output_dir,
            f"hard_example_"
            f"{ex_id:02d}.png"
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
                bg_mask,

            title=
                title
        )


        record = {

            "trajectory":
                traj_file,

            "frame":
                frame_idx,

            "initial_x_err":
                init_x_err,

            "initial_y_err":
                init_y_err,

            "final_x_err":
                final_x_err,

            "final_y_err":
                final_y_err,

            "success":
                success,

            "final_visible":
                final_visible,

            "best_iteration":
                best_iteration,

            "best_guidance_scale":
                best_scale,

            "best_t_level":
                best_t_level,

            "best_stage":
                best_stage,

            "final_xy_score":
                best_xy_score,

            "background_mae":
                bg_stats[
                    "bg_mae"
                ],

            "background_mse":
                bg_stats[
                    "bg_mse"
                ],

            "background_psnr":
                bg_stats[
                    "bg_psnr"
                ],

            "changed_bg_pct":
                bg_stats[
                    "changed_bg_pct"
                ],

            "save_path":
                save_path
        }


        metrics.append(
            record
        )


        print(
            f"\nExample "
            f"{ex_id:02d} FINAL | "
            f"success="
            f"{success} | "
            f"visible="
            f"{final_visible} | "
            f"stage="
            f"{best_stage} | "
            f"t="
            f"{best_t_level} | "
            f"scale="
            f"{best_scale:.2f} | "
            f"XY=("
            f"{final_x_err:.4f}, "
            f"{final_y_err:.4f}) | "
            f"score="
            f"{best_xy_score:.3f} | "
            f"BG MAE="
            f"{bg_stats['bg_mae']:.6f}"
        )


    # ========================================================
    # SAVE METRICS
    # ========================================================

    metrics_path = os.path.join(
        output_dir,
        "metrics.npy"
    )


    np.save(
        metrics_path,
        metrics,
        allow_pickle=True
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "ROBUST HARD TEST V4 COMPLETE"
    )

    print(
        "========================================"
    )


    print(
        "Examples evaluated:",
        len(metrics)
    )


    if len(metrics) == 0:

        return


    initial_x = np.array([
        m["initial_x_err"]
        for m in metrics
    ])


    initial_y = np.array([
        m["initial_y_err"]
        for m in metrics
    ])


    final_x = np.array([
        m["final_x_err"]
        for m in metrics
    ])


    final_y = np.array([
        m["final_y_err"]
        for m in metrics
    ])


    bg_mae = np.array([
        m["background_mae"]
        for m in metrics
    ])


    bg_psnr = np.array([
        m["background_psnr"]
        for m in metrics
    ])


    changed_bg = np.array([
        m["changed_bg_pct"]
        for m in metrics
    ])


    visible_count = sum(
        bool(
            m["final_visible"]
        )
        for m in metrics
    )


    x_success = sum(
        (
            np.isfinite(
                m["final_x_err"]
            )
            and
            m["final_x_err"]
            <= EPS_X
        )
        for m in metrics
    )


    y_success = sum(
        (
            np.isfinite(
                m["final_y_err"]
            )
            and
            m["final_y_err"]
            <= EPS_Y
        )
        for m in metrics
    )


    success_count = sum(
        bool(
            m["success"]
        )
        for m in metrics
    )


    rescue_count = sum(
        (
            m["best_stage"]
            ==
            "rescue"
        )
        for m in metrics
    )


    print(
        "Mean initial X error:",
        float(
            np.mean(
                initial_x
            )
        )
    )


    print(
        "Mean final X error:",
        float(
            np.nanmean(
                final_x
            )
        )
    )


    print(
        "Mean initial Y error:",
        float(
            np.mean(
                initial_y
            )
        )
    )


    print(
        "Mean final Y error:",
        float(
            np.nanmean(
                final_y
            )
        )
    )


    print(
        "Final visible:",
        f"{visible_count}/"
        f"{len(metrics)} "
        f"("
        f"{100.0 * visible_count / len(metrics):.1f}%"
        f")"
    )


    print(
        "X threshold success:",
        f"{x_success}/"
        f"{len(metrics)}"
    )


    print(
        "Y threshold success:",
        f"{y_success}/"
        f"{len(metrics)}"
    )


    print(
        "XY success:",
        f"{success_count}/"
        f"{len(metrics)} "
        f"("
        f"{100.0 * success_count / len(metrics):.1f}%"
        f")"
    )


    print(
        "Best state came from rescue:",
        f"{rescue_count}/"
        f"{len(metrics)}"
    )


    print(
        "Mean BG MAE:",
        float(
            np.mean(
                bg_mae
            )
        )
    )


    print(
        "Mean BG PSNR:",
        float(
            np.mean(
                bg_psnr
            )
        ),
        "dB"
    )


    print(
        "Mean changed BG pixels (>0.05):",
        float(
            np.mean(
                changed_bg
            )
        ),
        "%"
    )


    print(
        "Worst BG MAE:",
        float(
            np.max(
                bg_mae
            )
        )
    )


    print(
        "Output:",
        output_dir
    )
    
    

# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--scan-trajectories",
        type=int,
        default=200
    )


    parser.add_argument(
        "--num-examples",
        type=int,
        default=50
    )


    parser.add_argument(
        "--hard-thresh",
        type=float,
        default=0.15
    )


    parser.add_argument(
        "--max-iterations",
        type=int,
        default=15
    )


    parser.add_argument(
        "--reverse-steps",
        type=int,
        default=100
    )


    parser.add_argument(
        "--t-level",
        type=int,
        default=20
    )


    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.2
    )


    parser.add_argument(
        "--preserve-weight",
        type=float,
        default=10.0
    )


    parser.add_argument(
        "--output-dir",
        type=str,
        default=(
            "./qualitative_hard_background_robust"
        )
    )


    args = parser.parse_args()


    print(
        "\n========================================"
    )

    print(
        "ROBUST HARD BACKGROUND TEST"
    )

    print(
        "========================================"
    )


    print(
        "scan_trajectories:",
        args.scan_trajectories
    )


    print(
        "num_examples:",
        args.num_examples
    )


    print(
        "hard_thresh:",
        args.hard_thresh
    )


    print(
        "max_iterations:",
        args.max_iterations
    )


    print(
        "t_level:",
        args.t_level
    )


    print(
        "preserve_weight:",
        args.preserve_weight
    )


    print(
        "output_dir:",
        args.output_dir
    )


    models = load_models()


    candidates = collect_hard_candidates(

        models,

        scan_trajectories=
            args.scan_trajectories,

        hard_thresh=
            args.hard_thresh

    )


    if len(
        candidates
    ) == 0:

        print(
            "No hard candidates found."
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
            args.output_dir

    )


if __name__ == "__main__":

    main()