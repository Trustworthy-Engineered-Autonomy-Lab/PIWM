import sys
import torch
import numpy as np
import glob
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
# ============================================================
#
# Full intrinsic latent = 128 dimensions
#
#   0:3       physical state
#   3:96      editable / non-background latent
#   96:128    background latent
#
# Only dimensions 3:96 are diffused.
# Background dimensions 96:128 are NEVER modified.
# ============================================================

LATENT_DIM = 128

PHYS_START = 0
PHYS_END = 3

EDIT_START = 3
EDIT_END = 96

BG_START = 96
BG_END = 128

EDIT_DIM = EDIT_END - EDIT_START      # 93
BG_DIM = BG_END - BG_START            # 32

COND_DIM = 3 + BG_DIM                 # 35


print("\nLatent layout:")
print("Physical:       0:3")
print("Editable:       3:96")
print("Background:     96:128")
print(f"Editable dim:   {EDIT_DIM}")
print(f"Background dim: {BG_DIM}")
print(f"Condition dim:  {COND_DIM}")


# ============================================================
# GUIDANCE SETTINGS
# ============================================================

GUIDANCE_EPS_X = 0.00
GUIDANCE_EPS_Y = 0.00


# ============================================================
# RAW -> NORMALIZED POSITION CONVERSION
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
# LOAD BACKGROUND-SEPARATED INTRINSIC VAE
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


for p in vae.parameters():
    p.requires_grad_(False)


print("\nBackground-separated VAE loaded!")
print(f"Checkpoint: {VAE_CHECKPOINT}")
print(
    "VAE epoch:",
    ckpt_vae.get("epoch")
)


# ============================================================
# LOAD NEW BACKGROUND-AWARE SCORE NETWORK
# ============================================================

score_net = NCSNppLinear(

    # Diffusion operates ONLY on editable latent
    latent_dim=EDIT_DIM,

    # Condition:
    # 3 physical + 32 fixed background
    physical_dim=COND_DIM,

    nf=128,

    ch_mult=(
        1,
        2,
        2
    ),

    num_res_blocks=2,

    temb_dim=128,

).to(device)


SCORE_CHECKPOINT = (
    "./checkpoints/"
    "score_intrinsic_background/"
    "best.pt"
)


ckpt = torch.load(
    SCORE_CHECKPOINT,
    map_location=device,
    weights_only=False
)


score_net.load_state_dict(
    ckpt["score_net"]
)


score_net.eval()


print("\nBackground-aware score network loaded!")

print(
    f"Epoch: {ckpt['epoch']}"
)

print(
    f"Loss: {ckpt['loss']:.6f}"
)

print(
    "Editable dim:",
    ckpt.get("editable_dim")
)

print(
    "Condition dim:",
    ckpt.get("condition_dim")
)

print(
    "Background start:",
    ckpt.get("bg_start")
)


# ============================================================
# LOAD NORMALIZATION STATISTICS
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
    "Editable stats:",
    tuple(edit_mean_t.shape),
    tuple(edit_std_t.shape)
)

print(
    "Background stats:",
    tuple(bg_mean_t.shape),
    tuple(bg_std_t.shape)
)


# Safety checks

assert edit_mean_t.numel() == EDIT_DIM

assert edit_std_t.numel() == EDIT_DIM

assert bg_mean_t.numel() == BG_DIM

assert bg_std_t.numel() == BG_DIM


# ============================================================
# LOAD DYNAMICS MODEL
# ============================================================

dynamics = LunarLanderDynamicsDiscrete(
    learnable=False
).to(device)


DYNAMICS_CHECKPOINT = (
    "../dynamic/checkpoints/"
    "dynamics_discrete/"
    "best.pt"
)


ckpt_dyn = torch.load(
    DYNAMICS_CHECKPOINT,
    map_location=device,
    weights_only=False
)


dynamics.load_state_dict(
    ckpt_dyn["model_state_dict"]
)


dynamics.eval()


print("\nDynamics model loaded!")

print(
    "main_power:",
    ckpt_dyn.get("main_engine_power")
)

print(
    "side_power:",
    ckpt_dyn.get("side_engine_power")
)


# ============================================================
# DIFFUSION PROCESS
# ============================================================

diffusion = DiffusionProcess(
    T=1000,
    device=device
)


# ============================================================
# AADESH TEST DATA ONLY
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
)[:200]


print(
    f"\nLoaded {len(test_files)} "
    f"test trajectories"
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
    num_steps=100,
    guidance_scale=1.2,
    guidance_eps_x=0.00,
    guidance_eps_y=0.00,
):

    score_net.eval()


    # --------------------------------------------------------
    # Diffusion state contains ONLY editable dimensions
    # --------------------------------------------------------

    l_t = edit_noisy_norm.clone()


    # --------------------------------------------------------
    # Freeze original background
    # --------------------------------------------------------

    background_fixed = (
        background
        .detach()
        .clone()
    )


    # Background is normalized ONLY for conditioning.
    # It is not diffused.

    background_norm = (
        background_fixed
        - bg_mean_t
    ) / bg_std_t


    condition = torch.cat(

        [
            physical,
            background_norm
        ],

        dim=1
    )


    assert condition.shape[1] == COND_DIM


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
            diffusion.alpha_bars[t_val]
            .to(device)
        )


        if t_val > 0:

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


        # ====================================================
        # SCORE MODEL
        #
        # Only the 93 editable dimensions are processed.
        # ====================================================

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
                )

                * predicted_noise

            ) / torch.sqrt(
                alpha_bar_t
            )


            if t_val > 0:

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


                inside = (

                    1
                    - alpha_bar_prev
                    - sigma_t ** 2
                )


                inside = torch.clamp(
                    inside,
                    min=0.0
                )


                l_t_prev = (

                    torch.sqrt(
                        alpha_bar_prev
                    )

                    * l_0_pred

                    +

                    torch.sqrt(
                        inside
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
        # Gradient acts ONLY on editable latent.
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


        # ----------------------------------------------------
        # Reconstruct complete 128-D latent
        #
        # [ physical | editable | ORIGINAL background ]
        #
        # 3 + 93 + 32 = 128
        # ----------------------------------------------------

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


        constraint_loss, x_err, y_err = (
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


    # Return ONLY editable latent in normalized space

    return l_t


# ============================================================
# EVALUATION SETTINGS
# ============================================================

eps_x = 0.06
eps_y = 0.10


t_level = 20


max_iterations = 10


guidance_scale = 1.2


BAD_X_THRESH = 0.20

BAD_Y_THRESH = 0.30


results = []


skipped = 0


background_change_values = []


print(
    "\nRunning intrinsic background-frozen guidance..."
)

print(
    f"guidance_scale={guidance_scale}, "
    f"t_level={t_level}, "
    f"max_iterations={max_iterations}"
)


# ============================================================
# MAIN EVALUATION LOOP
# ============================================================

for traj_file in tqdm(
    test_files
):

    d = np.load(
        traj_file,
        allow_pickle=False
    )


    images = d["image"]

    lander_raws = d[
        "lander_raw"
    ]

    actions = d[
        "action"
    ]


    # Need i, i+1 and next-state dynamics.

    for i in range(
        len(actions) - 1
    ):


        # ====================================================
        # STEP 1:
        # Predict next physical state
        # ====================================================

        state_i = torch.tensor(

            lander_raws[i],

            dtype=torch.float32

        ).unsqueeze(0).to(device)


        state_i1 = torch.tensor(

            lander_raws[i + 1],

            dtype=torch.float32

        ).unsqueeze(0).to(device)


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
        # Encode frame using background-separated VAE
        # ====================================================

        img = (

            images[i]
            .astype(
                np.float32
            )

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


        # This is the background that must NEVER change.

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
            z_background_original.shape[1]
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


        result_init = (
            constraint_checker(

                recon_img,

                pred_x_norm,
                pred_y_norm,

                0.0

            )
        )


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
        # ITERATIVE DIFFUSION CORRECTION
        # ====================================================

        for iteration in range(
            max_iterations + 1
        ):


            # -----------------------------------------------
            # Decode current latent
            # -----------------------------------------------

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


            x_err = (

                result["x_err"]

                if result["visible"]

                else None

            )


            y_err = (

                result["y_err"]

                if result["visible"]

                else None

            )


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


            # -----------------------------------------------
            # Verify frozen background
            # -----------------------------------------------

            bg_difference = torch.max(

                torch.abs(

                    z_background
                    - z_background_original

                )

            ).item()


            background_change_values.append(
                bg_difference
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
                    bg_difference,

            })


            # -----------------------------------------------
            # Stop conditions
            # -----------------------------------------------

            if iteration == max_iterations:

                break


            if x_ok and y_ok:

                break


            # =================================================
            # NORMALIZE EDITABLE LATENT ONLY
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
            # ADD DIFFUSION NOISE ONLY TO EDITABLE LATENT
            # =================================================

            edit_noisy_norm, _ = (
                diffusion.add_noise(

                    z_edit_norm,

                    t_batch

                )
            )


            # =================================================
            # GUIDED REVERSE DIFFUSION
            #
            # Background passed as conditioning,
            # but NEVER modified.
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

                    num_steps=100,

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
            # STRICT BACKGROUND FREEZE CHECK
            # =================================================

            assert torch.equal(

                z_background,

                z_background_original

            ), (
                "ERROR: "
                "background latent changed!"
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
# SAVE RESULTS
# ============================================================

RESULT_PATH = (
    "./results_"
    "solution1_intrinsic_"
    "background_frozen.npy"
)


np.save(
    RESULT_PATH,
    results
)


print("\n========================================")
print("EVALUATION COMPLETE")
print("========================================")


print(
    f"Skipped: {skipped}"
)


print(
    f"Evaluated: {len(results)}"
)


print(
    f"Results saved: {RESULT_PATH}"
)


# ============================================================
# BACKGROUND FREEZE STATISTICS
# ============================================================

if background_change_values:

    print(
        "\nBackground latent change:"
    )

    print(
        "Maximum:",
        np.max(
            background_change_values
        )
    )

    print(
        "Mean:",
        np.mean(
            background_change_values
        )
    )


    if (
        np.max(
            background_change_values
        )
        == 0.0
    ):

        print(
            "PASS: background latent "
            "remained exactly frozen."
        )

    else:

        print(
            "WARNING: background latent "
            "changed unexpectedly."
        )


# ============================================================
# XY PERFORMANCE
# ============================================================

print(
    "\n"
    + "=" * 70
)


print(
    "INTRINSIC BACKGROUND-FROZEN "
    "DIFFUSION"
)


print(
    "=" * 70
)


if len(results) == 0:

    print(
        "No valid evaluation frames."
    )


else:

    for it in range(
        max_iterations + 1
    ):


        x_errs = [

            r["history"][it]["x_err"]

            for r in results

            if (
                r["history"][it]["x_err"]
                is not None
            )

        ]


        y_errs = [

            r["history"][it]["y_err"]

            for r in results

            if (
                r["history"][it]["y_err"]
                is not None
            )

        ]


        xy_ok = sum(

            r["history"][it][
                "xy_ok"
            ]

            for r in results

        )


        print(
            f"\nIteration {it} "
            f"({len(results)} frames):"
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
            f"{100 * xy_ok / len(results):.1f}%"
            f")"

        )


print(
    "\nDone."
)
