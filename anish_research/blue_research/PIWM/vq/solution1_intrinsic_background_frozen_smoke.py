import sys
import glob

import numpy as np
import torch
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
from differentiable_checker import differentiable_constraint_loss

from train_lunar_aadesh_background import IntrinsicVAE
from lunar_discrete import LunarLanderDynamicsDiscrete


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# ============================================================
# LATENT LAYOUT
#
# 0:3       physical
# 3:96      editable
# 96:128    background
#
# Diffusion operates ONLY on 3:96.
# Background 96:128 stays exactly frozen.
# ============================================================

LATENT_DIM = 128

PHYS_START = 0
PHYS_END = 3

EDIT_START = 3
EDIT_END = 96

BG_START = 96
BG_END = 128

EDIT_DIM = EDIT_END - EDIT_START
BG_DIM = BG_END - BG_START

COND_DIM = 3 + BG_DIM


print("\nLatent layout:")
print("Physical:       0:3")
print("Editable:       3:96")
print("Background:     96:128")

print(f"Editable dim:   {EDIT_DIM}")
print(f"Background dim: {BG_DIM}")
print(f"Condition dim:  {COND_DIM}")


# ============================================================
# GUIDANCE
# ============================================================

GUIDANCE_EPS_X = 0.00
GUIDANCE_EPS_Y = 0.00


# ============================================================
# RAW -> NORMALIZED POSITION
# ============================================================

X_SCALE = 0.1
X_OFFSET = -1.0

Y_SCALE = 0.15
Y_OFFSET = -0.59


def raw_to_normalized(x_raw, y_raw):

    x_norm = (
        X_SCALE * x_raw
        + X_OFFSET
    )

    y_norm = (
        Y_SCALE * y_raw
        + Y_OFFSET
    )

    return x_norm, y_norm


# ============================================================
# LOAD BACKGROUND-SEPARATED VAE
# ============================================================

vae = IntrinsicVAE(
    latent_dim=128,
    state_dim=3
).to(device)


VAE_CHECKPOINT = (
    "../in-conti/checkpoints/"
    "intrinsic_aadesh_background_supervised/"
    "best.pt"
)


ckpt_vae = torch.load(
    VAE_CHECKPOINT,
    map_location=device,
    weights_only=False
)


vae.load_state_dict(
    ckpt_vae["model_state_dict"]
)


vae.eval()


for parameter in vae.parameters():
    parameter.requires_grad_(False)


print("\nBackground-separated VAE loaded!")

print(
    "VAE epoch:",
    ckpt_vae.get("epoch")
)

print(
    "VAE loss:",
    ckpt_vae.get("loss")
)


# ============================================================
# LOAD 93-D EDITABLE SCORE NETWORK
# ============================================================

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

).to(device)


SCORE_CHECKPOINT = (
    "./checkpoints/"
    "score_intrinsic_background/"
    "best.pt"
)


score_ckpt = torch.load(
    SCORE_CHECKPOINT,
    map_location=device,
    weights_only=False
)


score_net.load_state_dict(
    score_ckpt["score_net"]
)


score_net.eval()


print("\nBackground-aware score network loaded!")

print(
    "Score epoch:",
    score_ckpt.get("epoch")
)

print(
    "Score loss:",
    score_ckpt.get("loss")
)

print(
    "Editable dim:",
    score_ckpt.get("editable_dim")
)

print(
    "Condition dim:",
    score_ckpt.get("condition_dim")
)

print(
    "BG start:",
    score_ckpt.get("bg_start")
)


# ============================================================
# SAFETY CHECK CHECKPOINT ARCHITECTURE
# ============================================================

assert score_ckpt["editable_dim"] == EDIT_DIM

assert score_ckpt["condition_dim"] == COND_DIM

assert score_ckpt["bg_start"] == BG_START


# ============================================================
# NORMALIZATION STATISTICS
# ============================================================

STAT_DIR = (
    "./checkpoints/"
    "score_intrinsic_background"
)


edit_mean = np.load(
    f"{STAT_DIR}/edit_mean.npy"
)

edit_std = np.load(
    f"{STAT_DIR}/edit_std.npy"
)

bg_mean = np.load(
    f"{STAT_DIR}/bg_mean.npy"
)

bg_std = np.load(
    f"{STAT_DIR}/bg_std.npy"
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


print("\nNormalization statistics loaded.")

print(
    "Editable mean/std:",
    tuple(edit_mean_t.shape),
    tuple(edit_std_t.shape)
)

print(
    "Background mean/std:",
    tuple(bg_mean_t.shape),
    tuple(bg_std_t.shape)
)


assert edit_mean_t.numel() == EDIT_DIM

assert edit_std_t.numel() == EDIT_DIM

assert bg_mean_t.numel() == BG_DIM

assert bg_std_t.numel() == BG_DIM


# ============================================================
# DYNAMICS MODEL
# ============================================================

dynamics = LunarLanderDynamicsDiscrete(
    learnable=False
).to(device)


DYNAMICS_CHECKPOINT = (
    "../dynamic/checkpoints/"
    "dynamics_discrete/"
    "best.pt"
)


dyn_ckpt = torch.load(
    DYNAMICS_CHECKPOINT,
    map_location=device,
    weights_only=False
)


dynamics.load_state_dict(
    dyn_ckpt["model_state_dict"]
)


dynamics.eval()


print("\nDynamics model loaded!")


# ============================================================
# DIFFUSION
# ============================================================

diffusion = DiffusionProcess(
    T=1000,
    device=device
)


# ============================================================
# SMOKE TEST DATA
#
# IMPORTANT:
# ONLY 2 TRAJECTORIES.
# AADESH DATA ONLY.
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
)[:2]


print("\n========================================")
print("SMOKE TEST")
print("========================================")

print(
    f"Loaded {len(test_files)} test trajectories"
)

print(
    f"Test directory: {TEST_DIR}"
)


if len(test_files) == 0:

    raise RuntimeError(
        "No test trajectories found."
    )


# ============================================================
# BACKGROUND-FROZEN REVERSE DIFFUSION
# ============================================================

def reverse_diffusion_guided(
    score_net,
    edit_noisy_norm,
    physical,
    background,
    diffusion,
    vae,
    edit_mean_t,
    edit_std_t,
    bg_mean_t,
    bg_std_t,
    true_x,
    true_y,
    start_t=20,
    num_steps=20,
    guidance_scale=1.2,
    guidance_eps_x=0.00,
    guidance_eps_y=0.00,
):

    score_net.eval()


    # ========================================================
    # ONLY 93 EDITABLE DIMENSIONS ENTER DIFFUSION
    # ========================================================

    l_t = edit_noisy_norm.clone()


    assert l_t.shape[1] == EDIT_DIM


    # ========================================================
    # FREEZE THE ORIGINAL BACKGROUND
    # ========================================================

    background_fixed = (
        background
        .detach()
        .clone()
    )


    assert (
        background_fixed.shape[1]
        == BG_DIM
    )


    # Background is normalized only as conditioning input.

    background_norm = (
        background_fixed
        - bg_mean_t
    ) / bg_std_t


    # Score network condition:
    #
    # 3 physical
    # +
    # 32 background
    # =
    # 35 dimensions

    condition = torch.cat(

        [
            physical,
            background_norm
        ],

        dim=1
    )


    assert condition.shape[1] == COND_DIM


    # ========================================================
    # SMOKE:
    # only 20 reverse steps
    # ========================================================

    timesteps = torch.linspace(
        start_t,
        0,
        num_steps
    ).long()


    for t_val in timesteps:

        t = t_val.expand(
            l_t.shape[0]
        ).to(device)


        alpha_bar_t = (
            diffusion.alpha_bars[
                t_val
            ].to(device)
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
                dtype=torch.float32,
                device=device
            )


        # ====================================================
        # SCORE DENOISING
        #
        # No background dimensions exist in l_t.
        # ====================================================

        with torch.no_grad():

            predicted_noise = score_net(
                l_t,
                t,
                condition
            )


            assert (
                predicted_noise.shape
                == l_t.shape
            )


            l_0_pred = (

                l_t

                - torch.sqrt(
                    1 - alpha_bar_t
                )

                * predicted_noise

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
                        1 - alpha_bar_prev
                    )

                    / (
                        1 - alpha_bar_t
                    )

                    * (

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


        # ====================================================
        # DIFFERENTIABLE XY GUIDANCE
        #
        # Gradient can ONLY modify editable dimensions.
        # ====================================================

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


        assert (
            editable.shape[1]
            == EDIT_DIM
        )


        # ====================================================
        # RECONSTRUCT COMPLETE LATENT
        #
        # physical   3
        # editable  93
        # background 32
        #
        # total = 128
        # ====================================================

        z_combined = torch.cat(

            [
                physical,
                editable,
                background_fixed
            ],

            dim=1

        )


        assert (
            z_combined.shape[1]
            == LATENT_DIM
        )


        img_decoded = vae.decode(
            z_combined
        )


        constraint_loss, _, _ = (
            differentiable_constraint_loss(

                img_decoded,

                true_x,
                true_y,

                eps_x=guidance_eps_x,
                eps_y=guidance_eps_y

            )
        )


        if constraint_loss.item() > 0:

            grad = torch.autograd.grad(

                constraint_loss,

                l_t_prev,

                retain_graph=False,
                create_graph=False

            )[0]


            l_t = (

                l_t_prev

                - guidance_scale
                * grad

            ).detach()


        else:

            l_t = (
                l_t_prev.detach()
            )


        # ====================================================
        # BACKGROUND SAFETY CHECK
        # ====================================================

        assert torch.equal(
            background,
            background_fixed
        )


    return l_t


# ============================================================
# SMOKE EVALUATION SETTINGS
# ============================================================

eps_x = 0.06
eps_y = 0.10


t_level = 20


# Only TWO correction iterations for smoke test

max_iterations = 2


guidance_scale = 1.2


BAD_X_THRESH = 0.20

BAD_Y_THRESH = 0.30


results = []

skipped = 0

background_change_values = []


print("\nSmoke configuration:")

print(
    f"trajectories={len(test_files)}"
)

print(
    f"max_iterations={max_iterations}"
)

print(
    "reverse_diffusion_steps=20"
)

print(
    f"guidance_scale={guidance_scale}"
)

print(
    f"t_level={t_level}"
)


# ============================================================
# EVALUATION LOOP
# ============================================================

for traj_file in tqdm(
    test_files,
    desc="Smoke trajectories"
):

    data = np.load(
        traj_file,
        allow_pickle=False
    )


    images = data[
        "image"
    ]


    lander_raws = data[
        "lander_raw"
    ]


    actions = data[
        "action"
    ]


    # ========================================================
    # Iterate through frames
    # ========================================================

    for i in range(
        len(actions) - 1
    ):


        # ====================================================
        # STEP 1:
        # DYNAMICS PREDICTION
        # ====================================================

        state_i1 = torch.tensor(

            lander_raws[i + 1],

            dtype=torch.float32,

            device=device

        ).unsqueeze(0)


        action_i1 = torch.tensor(

            [
                actions[i + 1]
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


        true_x_t = torch.tensor(

            [
                pred_x_norm
            ],

            dtype=torch.float32,

            device=device

        )


        true_y_t = torch.tensor(

            [
                pred_y_norm
            ],

            dtype=torch.float32,

            device=device

        )


        # ====================================================
        # STEP 2:
        # ENCODE CURRENT FRAME
        # ====================================================

        img = (
            images[i]
            .astype(np.float32)
            / 255.0
        )


        img_tensor = torch.tensor(

            img,

            dtype=torch.float32,

            device=device

        ).permute(
            2,
            0,
            1

        ).unsqueeze(
            0
        )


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


        assert (
            mu.shape[1]
            == LATENT_DIM
        )


        # ====================================================
        # SPLIT LATENT
        # ====================================================

        z_physical = mu[
            :,
            PHYS_START:PHYS_END
        ]


        z_edit = mu[
            :,
            EDIT_START:EDIT_END
        ]


        z_background = mu[
            :,
            BG_START:BG_END
        ]


        z_background_original = (

            z_background
            .detach()
            .clone()

        )


        assert (
            z_physical.shape[1]
            == 3
        )


        assert (
            z_edit.shape[1]
            == EDIT_DIM
        )


        assert (
            z_background.shape[1]
            == BG_DIM
        )


        # ====================================================
        # INITIAL RECONSTRUCTION
        # ====================================================

        with torch.no_grad():

            z_combined = torch.cat(

                [
                    z_physical,
                    z_edit,
                    z_background_original
                ],

                dim=1

            )


            recon = vae.decode(
                z_combined
            )


        recon_img = (

            recon[0]

            .permute(
                1,
                2,
                0
            )

            .cpu()
            .numpy()

        )


        result_init = constraint_checker(

            recon_img,

            pred_x_norm,
            pred_y_norm,

            0.0

        )


        # ====================================================
        # FILTER BAD INITIAL FRAMES
        # ====================================================

        if not result_init[
            "visible"
        ]:

            skipped += 1

            continue


        if (

            result_init[
                "x_err"
            ]
            > BAD_X_THRESH

            or

            result_init[
                "y_err"
            ]
            > BAD_Y_THRESH

        ):

            skipped += 1

            continue


        frame_history = []


        # ====================================================
        # CORRECTION ITERATIONS
        # ====================================================

        for iteration in range(
            max_iterations + 1
        ):


            # =================================================
            # CURRENT RECONSTRUCTION
            # =================================================

            with torch.no_grad():

                z_combined = torch.cat(

                    [
                        z_physical,
                        z_edit,
                        z_background_original
                    ],

                    dim=1

                )


                recon = vae.decode(
                    z_combined
                )


            recon_img = (

                recon[0]

                .permute(
                    1,
                    2,
                    0
                )

                .cpu()
                .numpy()

            )


            result = constraint_checker(

                recon_img,

                pred_x_norm,
                pred_y_norm,

                0.0

            )


            # =================================================
            # ERRORS
            # =================================================

            if result[
                "visible"
            ]:

                x_err = result[
                    "x_err"
                ]

                y_err = result[
                    "y_err"
                ]

            else:

                x_err = None

                y_err = None


            x_ok = (

                x_err is not None

                and

                x_err <= eps_x

            )


            y_ok = (

                y_err is not None

                and

                y_err <= eps_y

            )


            # =================================================
            # MEASURE BACKGROUND LATENT CHANGE
            # =================================================

            background_change = (

                torch.max(

                    torch.abs(

                        z_background

                        - z_background_original

                    )

                )

                .item()

            )


            background_change_values.append(
                background_change
            )


            frame_history.append({

                "iteration":
                    iteration,

                "x_err":
                    x_err,

                "y_err":
                    y_err,

                "x_ok":
                    x_ok,

                "y_ok":
                    y_ok,

                "xy_ok":
                    x_ok and y_ok,

                "background_latent_change":
                    background_change,

            })


            # =================================================
            # STOP
            # =================================================

            if iteration == max_iterations:

                break


            if x_ok and y_ok:

                break


            # =================================================
            # NORMALIZE ONLY THE EDITABLE LATENT
            # =================================================

            z_edit_norm = (

                z_edit
                - edit_mean_t

            ) / edit_std_t


            t_batch = torch.tensor(

                [
                    t_level
                ],

                dtype=torch.long,

                device=device

            )


            # =================================================
            # ADD NOISE ONLY TO 93 EDITABLE DIMS
            # =================================================

            edit_noisy_norm, _ = (
                diffusion.add_noise(

                    z_edit_norm,

                    t_batch

                )
            )


            assert (
                edit_noisy_norm.shape[1]
                == EDIT_DIM
            )


            # =================================================
            # REVERSE DIFFUSION
            #
            # SMOKE:
            # num_steps=20
            # =================================================

            edit_corrected_norm = (
                reverse_diffusion_guided(

                    score_net,

                    edit_noisy_norm,

                    z_physical,

                    z_background_original,

                    diffusion,

                    vae,

                    edit_mean_t,
                    edit_std_t,

                    bg_mean_t,
                    bg_std_t,

                    true_x_t,
                    true_y_t,

                    start_t=t_level,

                    num_steps=20,

                    guidance_scale=
                        guidance_scale,

                    guidance_eps_x=
                        GUIDANCE_EPS_X,

                    guidance_eps_y=
                        GUIDANCE_EPS_Y,

                )
            )


            # =================================================
            # UPDATE ONLY EDITABLE LATENT
            # =================================================

            z_edit = (

                edit_corrected_norm

                * edit_std_t

                + edit_mean_t

            )


            # =================================================
            # STRICT BACKGROUND CHECK
            # =================================================

            assert torch.equal(

                z_background,

                z_background_original

            ), (
                "ERROR: background "
                "latent changed!"
            )


        # ====================================================
        # PAD HISTORY
        # ====================================================

        while (

            len(frame_history)
            < max_iterations + 1

        ):

            padded = dict(
                frame_history[-1]
            )


            padded[
                "iteration"
            ] = len(
                frame_history
            )


            frame_history.append(
                padded
            )


        results.append({

            "trajectory":
                traj_file,

            "frame_index":
                i,

            "history":
                frame_history,

        })


# ============================================================
# SAVE SMOKE RESULTS
# ============================================================

RESULT_PATH = (
    "./results_"
    "solution1_intrinsic_"
    "background_frozen_smoke.npy"
)


np.save(
    RESULT_PATH,
    results
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("SMOKE TEST COMPLETE")
print("========================================")


print(
    f"Skipped frames: {skipped}"
)


print(
    f"Evaluated frames: {len(results)}"
)


print(
    f"Results: {RESULT_PATH}"
)


# ============================================================
# BACKGROUND FREEZE RESULT
# ============================================================

print("\n========================================")
print("BACKGROUND FREEZE CHECK")
print("========================================")


if background_change_values:

    maximum_bg_change = np.max(
        background_change_values
    )


    mean_bg_change = np.mean(
        background_change_values
    )


    print(
        f"Maximum background latent change: "
        f"{maximum_bg_change:.10f}"
    )


    print(
        f"Mean background latent change: "
        f"{mean_bg_change:.10f}"
    )


    if maximum_bg_change == 0.0:

        print(
            "PASS: background latent "
            "remained exactly frozen."
        )

    else:

        print(
            "FAIL: background latent changed."
        )


else:

    print(
        "No valid frames available "
        "for background check."
    )


# ============================================================
# XY PERFORMANCE
# ============================================================

print("\n========================================")
print("XY GUIDANCE RESULTS")
print("========================================")


if len(results) == 0:

    print(
        "No valid evaluation frames."
    )


else:

    for iteration in range(
        max_iterations + 1
    ):


        x_errs = [

            item["history"][
                iteration
            ]["x_err"]

            for item in results

            if (
                item["history"][
                    iteration
                ]["x_err"]

                is not None
            )

        ]


        y_errs = [

            item["history"][
                iteration
            ]["y_err"]

            for item in results

            if (
                item["history"][
                    iteration
                ]["y_err"]

                is not None
            )

        ]


        xy_ok = sum(

            item["history"][
                iteration
            ]["xy_ok"]

            for item in results

        )


        print(
            f"\nIteration {iteration}:"
        )


        if x_errs:

            print(

                "  x error: "

                f"mean="
                f"{np.mean(x_errs):.4f} "

                f"median="
                f"{np.median(x_errs):.4f}"

            )


        if y_errs:

            print(

                "  y error: "

                f"mean="
                f"{np.mean(y_errs):.4f} "

                f"median="
                f"{np.median(y_errs):.4f}"

            )


        print(

            "  x,y satisfied: "

            f"{xy_ok}/"
            f"{len(results)} "

            f"("
            f"{100.0 * xy_ok / len(results):.1f}%"
            f")"

        )


print("\nSmoke test finished.")