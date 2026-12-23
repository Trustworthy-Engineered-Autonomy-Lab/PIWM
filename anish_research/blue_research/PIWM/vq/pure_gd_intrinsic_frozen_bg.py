import os
import sys
import glob

import numpy as np
import torch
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

if IN_CONTI_DIR not in sys.path:
    sys.path.insert(
        0,
        IN_CONTI_DIR,
    )

if BASE_DIR not in sys.path:
    sys.path.insert(
        0,
        BASE_DIR,
    )


from train_lunar_aadesh_background import IntrinsicVAE
from constraint_checker import constraint_checker
from differentiable_checker import differentiable_constraint_loss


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
# PURE GD SETTINGS
#
# Match Aadesh's baseline first.
# ============================================================

GD_LR = 0.5

GD_STEPS_PER_ITER = 100

MAX_ITERATIONS = 10


# Guidance loss has zero dead-zone.
GUIDANCE_EPS_X = 0.00
GUIDANCE_EPS_Y = 0.00


# Evaluation tolerances.
EPS_X = 0.06
EPS_Y = 0.10
EPS_THETA = 0.30


# Same style of initial-frame filtering
# used by Aadesh.
BAD_X_THRESH = 0.20
BAD_Y_THRESH = 0.30


# Number of valid frames to evaluate.
NUM_EXAMPLES = 2556


# ============================================================
# DATA
#
# IMPORTANT:
# Use Aadesh Toshniwal's LunarLander data.
# ============================================================

DATA_DIR = (
    "/blue/iruchkin/a.toshniwal/"
    "tea_lab/tea_lab/PIWM/dynamic/data/"
    "lunar/lunar_discrete/train/"
)


# ============================================================
# MODEL
#
# Use our current background-supervised intrinsic VAE.
# ============================================================

VAE_CKPT = (
    "/blue/iruchkin/anish.mannem/PIWM/"
    "in-conti/checkpoints/"
    "intrinsic_aadesh_background_supervised/"
    "best.pt"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "pure_gd_intrinsic_frozen_bg_results",
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


# ============================================================
# LOAD VAE
# ============================================================

vae = IntrinsicVAE(
    latent_dim=128,
    state_dim=3,
).to(device)


ckpt = torch.load(
    VAE_CKPT,
    map_location=device,
    weights_only=False,
)


vae.load_state_dict(
    ckpt["model_state_dict"]
)


vae.eval()


print(
    "Loaded VAE:",
    VAE_CKPT,
)

print(
    "Checkpoint epoch:",
    ckpt.get("epoch"),
)

print(
    "\nNO SCORE NETWORK."
)

print(
    "Pure gradient descent on editable dims 3:96 with background dims 96:128 frozen."
)


# ============================================================
# PURE GRADIENT DESCENT
# ============================================================

def gradient_descent_correction(
    z_edit,
    z_phys,
    z_bg,
    true_x,
    true_y,
    lr=GD_LR,
    n_steps=GD_STEPS_PER_ITER,
):

    """
    Pure latent gradient descent with the background block frozen.

    z_phys:
        dimensions 0:3, frozen

    z_edit:
        dimensions 3:96, optimized

    z_bg:
        dimensions 96:128, frozen

    No diffusion.
    No score network.
    No noise schedule.
    """

    z = (
        z_edit
        .clone()
        .detach()
        .requires_grad_(True)
    )

    for _ in range(
        n_steps
    ):

        z_combined = torch.cat(
            [
                z_phys,
                z,
                z_bg,
            ],
            dim=1,
        )

        img_decoded = vae.decode(
            z_combined
        )

        (
            constraint_loss,
            _,
            _,
        ) = differentiable_constraint_loss(
            img_decoded,
            true_x,
            true_y,
            eps_x=GUIDANCE_EPS_X,
            eps_y=GUIDANCE_EPS_Y,
        )

        if (
            constraint_loss.item()
            <= 0.0
        ):
            break

        grad = torch.autograd.grad(
            constraint_loss,
            z,
        )[0]

        z = (
            z
            - lr * grad
        ).detach().requires_grad_(
            True
        )

    return z.detach()


# ============================================================
# COLLECT VALID TEST FRAMES
# ============================================================

def collect_examples():

    files = sorted(
        glob.glob(
            os.path.join(
                DATA_DIR,
		"shard_*",
                "*.npz",
            )
        )
    )


    print(
        f"\nFound {len(files)} trajectory files"
    )


    examples = []


    for path in files:

        if len(examples) >= NUM_EXAMPLES:
            break


        try:

            data = np.load(
                path
            )


            images = data["image"]

            states = data["state"]


            for t in range(
                len(images)
            ):

                if len(examples) >= NUM_EXAMPLES:
                    break


                true_x = float(
                    states[t, 0]
                )

                true_y = float(
                    states[t, 1]
                )

                true_theta = float(
                    states[t, 4]
                )


                # Same coarse visibility filter
                # used in Aadesh's baseline.
                if true_y >= 1.3:
                    continue


                img = (
                    images[t]
                    .astype(np.float32)
                    / 255.0
                )


                img_tensor = (
                    torch
                    .from_numpy(img)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device)
                )


                with torch.no_grad():

                    mu, _ = vae.encode(
                        img_tensor
                    )


                    recon = vae.decode(
                        mu
                    )


                recon_img = (
                    recon[0]
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )


                result = constraint_checker(
                    recon_img,
                    true_x,
                    true_y,
                    true_theta,
                )


                if not result["visible"]:
                    continue


                if (
                    result["x_err"]
                    > BAD_X_THRESH
                ):
                    continue


                if (
                    result["y_err"]
                    > BAD_Y_THRESH
                ):
                    continue


                examples.append(
                    {
                        "file": path,
                        "t": t,
                        "image": img,
                        "state": np.array(
                            [
                                true_x,
                                true_y,
                                true_theta,
                            ],
                            dtype=np.float32,
                        ),
                    }
                )


        except Exception as e:

            print(
                "Skipping:",
                path,
                e,
            )


    return examples


# ============================================================
# RUN BASELINE
# ============================================================

def main():

    examples = collect_examples()


    print(
        "\n========================================"
    )

    print(
        "PURE GD INTRINSIC — FROZEN BACKGROUND"
    )

    print(
        "========================================"
    )


    print(
        "Examples:",
        len(examples),
    )

    print(
        "GD LR:",
        GD_LR,
    )

    print(
        "GD steps / iteration:",
        GD_STEPS_PER_ITER,
    )

    print(
        "Max outer iterations:",
        MAX_ITERATIONS,
    )

    print(
        "Eval tolerances:",
        EPS_X,
        EPS_Y,
    )


    if len(examples) == 0:

        raise RuntimeError(
            "No valid evaluation examples found."
        )


    results = []


    for example_idx, example in enumerate(
        tqdm(
            examples,
            desc="Pure GD",
        )
    ):

        true_x = float(
            example["state"][0]
        )

        true_y = float(
            example["state"][1]
        )

        true_theta = float(
            example["state"][2]
        )


        true_x_t = torch.tensor(
            [true_x],
            dtype=torch.float32,
            device=device,
        )


        true_y_t = torch.tensor(
            [true_y],
            dtype=torch.float32,
            device=device,
        )


        img_tensor = (
            torch
            .from_numpy(
                example["image"]
            )
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(device)
        )


        with torch.no_grad():

            mu, _ = vae.encode(
                img_tensor
            )


        # --------------------------------------------
        # BACKGROUND-FROZEN LATENT SPLIT
        #
        # Freeze physical 0:3
        # Optimize editable 3:96
        # Freeze background 96:128
        # --------------------------------------------

        
        z_phys = mu[:, :3].clone().detach()
        z_edit = mu[:, 3:96].clone().detach()
        z_bg = mu[:, 96:128].clone().detach()


        z_edit_initial = (
            z_edit
            .clone()
            .detach()
        )

        history = []


        for iteration in range(
            MAX_ITERATIONS + 1
        ):

            with torch.no_grad():

                z_combined = torch.cat(
                    [
                        z_phys,
                        z_edit,
                        z_bg,
                    ],
                    dim=1,
                )


                recon = vae.decode(
                    z_combined
                )


            recon_img = (
                recon[0]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )


            result = constraint_checker(
                recon_img,
                true_x,
                true_y,
                true_theta,
            )


            visible = bool(
                result["visible"]
            )


            if visible:

                x_err = float(
                    result["x_err"]
                )

                y_err = float(
                    result["y_err"]
                )

            else:

                x_err = None
                y_err = None


            x_ok = (
                x_err is not None
                and x_err <= EPS_X
            )


            y_ok = (
                y_err is not None
                and y_err <= EPS_Y
            )


            xy_ok = (
                x_ok
                and y_ok
            )


            latent_displacement = float(
                torch.norm(
                    z_edit
                    - z_edit_initial
                ).item()
            )


            history.append(
                {
                    "iteration":
                        iteration,

                    "visible":
                        visible,

                    "x_err":
                        x_err,

                    "y_err":
                        y_err,

                    "x_ok":
                        x_ok,

                    "y_ok":
                        y_ok,

                    "xy_ok":
                        xy_ok,

                    "latent_displacement":
                        latent_displacement,
                }
            )


            if (
                xy_ok
                or iteration
                == MAX_ITERATIONS
            ):
                break


            z_edit = (
                gradient_descent_correction(
                    z_edit,
                    z_phys,
                    z_bg,
                    true_x_t,
                    true_y_t,
                )
            )


        # Forward-pad for iteration-by-iteration summary.
        while (
            len(history)
            < MAX_ITERATIONS + 1
        ):

            padded = dict(
                history[-1]
            )

            padded["iteration"] = (
                len(history)
            )

            history.append(
                padded
            )


        results.append(
            {
                "example_idx":
                    example_idx,

                "file":
                    example["file"],

                "t":
                    example["t"],

                "true_x":
                    true_x,

                "true_y":
                    true_y,

                "true_theta":
                    true_theta,

                "history":
                    history,
            }
        )


    # ========================================================
    # SAVE
    # ========================================================

    save_path = os.path.join(
        OUTPUT_DIR,
        "results.npy",
    )


    np.save(
        save_path,
        np.array(
            results,
            dtype=object,
        ),
        allow_pickle=True,
    )


    print(
        "\nSaved:",
        save_path,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "PURE GD FROZEN-BG RESULTS"
    )

    print(
        "========================================"
    )


    n = len(
        results
    )


    for it in range(
        MAX_ITERATIONS + 1
    ):

        x_errs = []

        y_errs = []

        latent_moves = []

        xy_ok_count = 0


        for r in results:

            h = r["history"][it]


            if (
                h["x_err"]
                is not None
            ):

                x_errs.append(
                    h["x_err"]
                )


            if (
                h["y_err"]
                is not None
            ):

                y_errs.append(
                    h["y_err"]
                )


            latent_moves.append(
                h[
                    "latent_displacement"
                ]
            )


            if h["xy_ok"]:

                xy_ok_count += 1


        print(
            f"\nIteration {it}"
        )


        if len(x_errs) > 0:

            print(
                "  X error:"
                f" mean={np.mean(x_errs):.4f}"
                f" median={np.median(x_errs):.4f}"
            )


        if len(y_errs) > 0:

            print(
                "  Y error:"
                f" mean={np.mean(y_errs):.4f}"
                f" median={np.median(y_errs):.4f}"
            )


        print(
            "  X,Y satisfied:"
            f" {xy_ok_count}/{n}"
            f" ({100.0 * xy_ok_count / n:.1f}%)"
        )


        print(
            "  Latent displacement:"
            f" mean={np.mean(latent_moves):.4f}"
        )


    print(
        "\n========================================"
    )

    print(
        "FINAL RESULT"
    )

    print(
        "========================================"
    )


    final_ok = sum(
        r["history"][-1]["xy_ok"]
        for r in results
    )


    final_moves = [
        r["history"][-1][
            "latent_displacement"
        ]
        for r in results
    ]


    print(
        f"Final X,Y satisfaction:"
        f" {final_ok}/{n}"
        f" ({100.0 * final_ok / n:.1f}%)"
    )


    print(
        "Mean final latent displacement:",
        f"{np.mean(final_moves):.4f}",
    )


    print(
        "========================================"
    )


if __name__ == "__main__":
    main()
