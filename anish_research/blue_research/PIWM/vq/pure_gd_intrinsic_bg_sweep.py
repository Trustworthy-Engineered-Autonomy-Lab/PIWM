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
from differentiable_checker import (
    differentiable_constraint_loss,
    soft_lander_exclusion_mask,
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
# PURE GD SETTINGS
#
# Match Aadesh's baseline first.
# ============================================================

GD_LR = 0.5

GD_STEPS_PER_ITER = 100

MAX_ITERATIONS = 10

# Background preservation settings carried over from the earlier
# image-space background-stability experiments.
BG_WEIGHTS = [50.0, 10.0, 1.0, 0.1]
BG_DILATION_RADIUS = 8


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
    "pure_gd_intrinsic_bg_sweep_results",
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
    "Pure GD background-preservation weight sweep on dims 3:96; BG 96:128 frozen."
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
    original_img_t,
    original_bg_mask,
    bg_preserve_weight,
    lr=GD_LR,
    n_steps=GD_STEPS_PER_ITER,
):

    """
    Pure latent gradient descent on editable dims 3:96.

    Frozen:
        z_phys = dims 0:3
        z_bg   = dims 96:128

    Objective:
        L_total = L_xy + bg_preserve_weight * L_bg

    L_bg is the same image-space masked background preservation idea used
    in the earlier background-stability work. It is anchored to the initial
    VAE reconstruction and excludes both the original and current lander.
    """

    z = (
        z_edit
        .clone()
        .detach()
        .requires_grad_(True)
    )

    for _ in range(n_steps):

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

        # Match the pure-GD stopping behavior: once X/Y reaches
        # zero differentiable constraint loss, stop editing.
        if constraint_loss.item() <= 0.0:
            break

        current_bg_mask = soft_lander_exclusion_mask(
            img_decoded,
            dilation_radius=BG_DILATION_RADIUS,
        )

        joint_bg_mask = (
            original_bg_mask
            * current_bg_mask
        )

        bg_difference = torch.abs(
            img_decoded
            - original_img_t
        )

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

        total_objective = (
            constraint_loss
            + bg_preserve_weight
            * bg_pres_loss
        )

        grad = torch.autograd.grad(
            total_objective,
            z,
        )[0]

        z = (
            z
            - lr * grad
        ).detach().requires_grad_(
            True
        )

    return z.detach()


def background_metrics(
    current_img_t,
    original_img_t,
    original_bg_mask,
):
    """
    Measure correction-induced visible background drift relative to the
    initial VAE reconstruction, using the same lander-excluded background mask.
    """

    with torch.no_grad():

        current_bg_mask = soft_lander_exclusion_mask(
            current_img_t,
            dilation_radius=BG_DILATION_RADIUS,
        )

        joint_bg_mask = (
            original_bg_mask
            * current_bg_mask
        )

        abs_diff = torch.abs(
            current_img_t
            - original_img_t
        )

        sq_diff = (
            current_img_t
            - original_img_t
        ) ** 2

        denom = (
            joint_bg_mask.sum()
            * current_img_t.shape[1]
            + 1e-8
        )

        bg_mae = (
            (abs_diff * joint_bg_mask).sum()
            / denom
        ).item()

        bg_mse = (
            (sq_diff * joint_bg_mask).sum()
            / denom
        ).item()

        if bg_mse <= 1e-12:
            bg_psnr = 100.0
        else:
            bg_psnr = float(
                10.0
                * np.log10(
                    1.0 / bg_mse
                )
            )

    return float(bg_mae), float(bg_psnr)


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

def run_one_weight(
    examples,
    bg_preserve_weight,
):

    weight_tag = str(bg_preserve_weight).replace(".", "p")

    weight_dir = os.path.join(
        OUTPUT_DIR,
        f"weight_{weight_tag}",
    )

    os.makedirs(
        weight_dir,
        exist_ok=True,
    )

    print(
        "\n\n========================================"
    )
    print(
        f"RUNNING BG WEIGHT = {bg_preserve_weight}"
    )
    print(
        "========================================"
    )

    results = []

    for example_idx, example in enumerate(
        tqdm(
            examples,
            desc=f"BG weight {bg_preserve_weight}",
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

        # 0:3 physical frozen
        # 3:96 editable optimized
        # 96:128 background frozen
        z_phys = (
            mu[:, :3]
            .clone()
            .detach()
        )

        z_edit = (
            mu[:, 3:96]
            .clone()
            .detach()
        )

        z_bg = (
            mu[:, 96:128]
            .clone()
            .detach()
        )

        z_edit_initial = (
            z_edit
            .clone()
            .detach()
        )

        # Anchor background preservation to the initial VAE reconstruction.
        with torch.no_grad():

            z_initial = torch.cat(
                [
                    z_phys,
                    z_edit,
                    z_bg,
                ],
                dim=1,
            )

            original_img_t = (
                vae.decode(
                    z_initial
                )
                .detach()
            )

            original_bg_mask = (
                soft_lander_exclusion_mask(
                    original_img_t,
                    dilation_radius=BG_DILATION_RADIUS,
                )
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

            bg_mae, bg_psnr = background_metrics(
                recon,
                original_img_t,
                original_bg_mask,
            )

            history.append(
                {
                    "iteration": iteration,
                    "visible": visible,
                    "x_err": x_err,
                    "y_err": y_err,
                    "x_ok": x_ok,
                    "y_ok": y_ok,
                    "xy_ok": xy_ok,
                    "latent_displacement": latent_displacement,
                    "bg_mae": bg_mae,
                    "bg_psnr": bg_psnr,
                }
            )

            if (
                xy_ok
                or iteration
                == MAX_ITERATIONS
            ):
                break

            z_edit = gradient_descent_correction(
                z_edit,
                z_phys,
                z_bg,
                true_x_t,
                true_y_t,
                original_img_t,
                original_bg_mask,
                bg_preserve_weight,
            )

        # Forward pad so each result has all 0..10 entries.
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
                "example_idx": example_idx,
                "file": example["file"],
                "t": example["t"],
                "true_x": true_x,
                "true_y": true_y,
                "true_theta": true_theta,
                "history": history,
            }
        )

    save_path = os.path.join(
        weight_dir,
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

    n = len(
        results
    )

    final_ok = sum(
        r["history"][-1]["xy_ok"]
        for r in results
    )

    final_moves = np.array(
        [
            r["history"][-1][
                "latent_displacement"
            ]
            for r in results
        ],
        dtype=np.float64,
    )

    final_bg_maes = np.array(
        [
            r["history"][-1][
                "bg_mae"
            ]
            for r in results
        ],
        dtype=np.float64,
    )

    final_bg_psnrs = np.array(
        [
            r["history"][-1][
                "bg_psnr"
            ]
            for r in results
        ],
        dtype=np.float64,
    )

    final_x_errs = np.array(
        [
            r["history"][-1]["x_err"]
            for r in results
            if r["history"][-1]["x_err"]
            is not None
        ],
        dtype=np.float64,
    )

    final_y_errs = np.array(
        [
            r["history"][-1]["y_err"]
            for r in results
            if r["history"][-1]["y_err"]
            is not None
        ],
        dtype=np.float64,
    )

    summary = {
        "weight":
            float(bg_preserve_weight),

        "n":
            int(n),

        "xy_ok":
            int(final_ok),

        "xy_pct":
            float(
                100.0
                * final_ok
                / n
            ),

        "mean_x_err":
            float(
                np.mean(
                    final_x_errs
                )
            ),

        "mean_y_err":
            float(
                np.mean(
                    final_y_errs
                )
            ),

        "latent_displacement":
            float(
                np.mean(
                    final_moves
                )
            ),

        "bg_mae":
            float(
                np.mean(
                    final_bg_maes
                )
            ),

        "bg_psnr":
            float(
                np.mean(
                    final_bg_psnrs
                )
            ),
    }

    print(
        "\n----------------------------------------"
    )
    print(
        f"FINAL FOR BG WEIGHT {bg_preserve_weight}"
    )
    print(
        "----------------------------------------"
    )
    print(
        f"X,Y satisfaction: "
        f"{summary['xy_ok']}/{summary['n']} "
        f"({summary['xy_pct']:.2f}%)"
    )
    print(
        f"Mean X error: "
        f"{summary['mean_x_err']:.4f}"
    )
    print(
        f"Mean Y error: "
        f"{summary['mean_y_err']:.4f}"
    )
    print(
        f"Mean latent displacement: "
        f"{summary['latent_displacement']:.4f}"
    )
    print(
        f"Mean background MAE: "
        f"{summary['bg_mae']:.6f}"
    )
    print(
        f"Mean background PSNR: "
        f"{summary['bg_psnr']:.2f} dB"
    )

    return summary


def main():

    examples = collect_examples()

    if len(examples) == 0:

        raise RuntimeError(
            "No valid evaluation examples found."
        )

    print(
        "\n========================================"
    )
    print(
        "PURE GD BACKGROUND WEIGHT SWEEP"
    )
    print(
        "========================================"
    )
    print(
        "Examples:",
        len(examples),
    )
    print(
        "Weights:",
        BG_WEIGHTS,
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
    print(
        "Background dilation radius:",
        BG_DILATION_RADIUS,
    )

    summaries = []

    for weight in BG_WEIGHTS:

        summary = run_one_weight(
            examples,
            weight,
        )

        summaries.append(
            summary
        )

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    # Save machine-readable sweep summary.
    np.save(
        os.path.join(
            OUTPUT_DIR,
            "sweep_summary.npy",
        ),
        np.array(
            summaries,
            dtype=object,
        ),
        allow_pickle=True,
    )

    # Save simple CSV.
    csv_path = os.path.join(
        OUTPUT_DIR,
        "sweep_summary.csv",
    )

    with open(
        csv_path,
        "w",
    ) as f:

        f.write(
            "weight,n,xy_ok,xy_pct,"
            "mean_x_err,mean_y_err,"
            "latent_displacement,bg_mae,bg_psnr\n"
        )

        for s in summaries:

            f.write(
                f"{s['weight']},"
                f"{s['n']},"
                f"{s['xy_ok']},"
                f"{s['xy_pct']:.6f},"
                f"{s['mean_x_err']:.6f},"
                f"{s['mean_y_err']:.6f},"
                f"{s['latent_displacement']:.6f},"
                f"{s['bg_mae']:.8f},"
                f"{s['bg_psnr']:.6f}\n"
            )

    print(
        "\n\n"
        + "=" * 100
    )
    print(
        "FINAL BACKGROUND-WEIGHT SWEEP COMPARISON"
    )
    print(
        "=" * 100
    )

    header = (
        f"{'Weight':>10} | "
        f"{'XY satisfied':>18} | "
        f"{'XY %':>8} | "
        f"{'X err':>8} | "
        f"{'Y err':>8} | "
        f"{'Latent Δ':>10} | "
        f"{'BG MAE':>10} | "
        f"{'BG PSNR':>10}"
    )

    print(
        header
    )
    print(
        "-" * len(
            header
        )
    )

    for s in summaries:

        print(
            f"{s['weight']:>10.1f} | "
            f"{s['xy_ok']:>7}/{s['n']:<7} | "
            f"{s['xy_pct']:>7.2f}% | "
            f"{s['mean_x_err']:>8.4f} | "
            f"{s['mean_y_err']:>8.4f} | "
            f"{s['latent_displacement']:>10.4f} | "
            f"{s['bg_mae']:>10.6f} | "
            f"{s['bg_psnr']:>8.2f} dB"
        )

    print(
        "=" * 100
    )
    print(
        "Frozen-BG no-image-loss reference from previous run:"
    )
    print(
        "  weight=0 reference -> "
        "2375/2556 = 92.9% XY, "
        "mean latent displacement = 1.5380"
    )
    print(
        "\nSaved summary:",
        csv_path,
    )


if __name__ == "__main__":
    main()
