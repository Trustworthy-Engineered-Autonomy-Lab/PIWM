import os
import sys
import glob

import numpy as np
import torch
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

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


from matplotlib.backends.backend_pdf import PdfPages

QUAL_WEIGHTS = [0.0, 1.0, 10.0]
QUAL_EXAMPLES = 50
QUAL_OUT_DIR = os.path.join(BASE_DIR, "pure_gd_qualitative_w0_w1_w10")
QUAL_PDF = os.path.join(
    QUAL_OUT_DIR,
    "pure_gd_background_comparison_w0_w1_w10_50examples.pdf",
)
os.makedirs(QUAL_OUT_DIR, exist_ok=True)


def run_single_setting(example, bg_weight):
    true_x = float(example["state"][0])
    true_y = float(example["state"][1])
    true_theta = float(example["state"][2])

    img_tensor = (
        torch.from_numpy(example["image"])
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .to(device)
    )

    with torch.no_grad():
        mu, _ = vae.encode(img_tensor)

    z_phys = mu[:, :3].clone().detach()
    z_edit = mu[:, 3:96].clone().detach()
    z_bg = mu[:, 96:128].clone().detach()
    z_edit_initial = z_edit.clone().detach()

    with torch.no_grad():
        z_initial = torch.cat([z_phys, z_edit, z_bg], dim=1)
        initial_img_t = vae.decode(z_initial).detach()
        initial_bg_mask = soft_lander_exclusion_mask(
            initial_img_t,
            dilation_radius=BG_DILATION_RADIUS,
        ).detach()

    true_x_t = torch.tensor([true_x], dtype=torch.float32, device=device)
    true_y_t = torch.tensor([true_y], dtype=torch.float32, device=device)

    final_img_t = initial_img_t
    final_result = None

    for iteration in range(MAX_ITERATIONS + 1):
        with torch.no_grad():
            z_combined = torch.cat([z_phys, z_edit, z_bg], dim=1)
            decoded = vae.decode(z_combined)

        decoded_np = decoded[0].permute(1, 2, 0).cpu().numpy()
        result = constraint_checker(decoded_np, true_x, true_y, true_theta)

        final_img_t = decoded
        final_result = result

        if result["visible"]:
            x_ok = float(result["x_err"]) <= EPS_X
            y_ok = float(result["y_err"]) <= EPS_Y
        else:
            x_ok = y_ok = False

        if (x_ok and y_ok) or iteration == MAX_ITERATIONS:
            break

        z_edit = gradient_descent_correction(
            z_edit,
            z_phys,
            z_bg,
            true_x_t,
            true_y_t,
            initial_img_t,
            initial_bg_mask,
            bg_weight,
        )

    mae, psnr = background_metrics(
        final_img_t,
        initial_img_t,
        initial_bg_mask,
    )

    final_np = final_img_t[0].permute(1, 2, 0).cpu().numpy()

    return {
        "image": final_np,
        "result": final_result,
        "bg_mae": float(mae),
        "bg_psnr": float(psnr),
        "latent_delta": float(torch.norm(z_edit - z_edit_initial).item()),
    }


def collect_qual_examples():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "shard_*", "*.npz")))
    examples = []

    for path in files:
        if len(examples) >= QUAL_EXAMPLES:
            break

        try:
            d = np.load(path)
            images = d["image"]
            states = d["state"]

            for t in range(len(images)):
                if len(examples) >= QUAL_EXAMPLES:
                    break

                true_x = float(states[t, 0])
                true_y = float(states[t, 1])
                true_theta = float(states[t, 4])

                if true_y >= 1.3:
                    continue

                img = images[t].astype(np.float32) / 255.0
                img_t = (
                    torch.from_numpy(img)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                    .to(device)
                )

                with torch.no_grad():
                    mu, _ = vae.encode(img_t)
                    initial_t = vae.decode(mu)

                initial_np = initial_t[0].permute(1, 2, 0).cpu().numpy()
                init_result = constraint_checker(
                    initial_np, true_x, true_y, true_theta
                )

                if not init_result["visible"]:
                    continue
                if init_result["x_err"] > BAD_X_THRESH:
                    continue
                if init_result["y_err"] > BAD_Y_THRESH:
                    continue

                examples.append({
                    "file": path,
                    "t": t,
                    "image": img,
                    "state": np.array([true_x, true_y, true_theta], dtype=np.float32),
                    "initial": initial_np,
                    "initial_result": init_result,
                })
        except Exception as e:
            print("Skipping:", path, e)

    return examples


def title_for(weight, rr):
    r = rr["result"]
    if r["visible"]:
        x = float(r["x_err"])
        y = float(r["y_err"])
        ok = x <= EPS_X and y <= EPS_Y
        return (
            f"GD w={weight:g}\n"
            f"x={x:.3f}, y={y:.3f}, XY={'OK' if ok else 'FAIL'}\n"
            f"BG MAE={rr['bg_mae']:.6f}, dz={rr['latent_delta']:.3f}"
        )
    return (
        f"GD w={weight:g}\n"
        f"lander not visible\n"
        f"BG MAE={rr['bg_mae']:.6f}, dz={rr['latent_delta']:.3f}"
    )


def main():
    examples = collect_qual_examples()
    print("Selected examples:", len(examples))

    with PdfPages(QUAL_PDF) as pdf:
        for start in range(0, len(examples), 2):
            page = examples[start:start+2]
            fig, axes = plt.subplots(2, 5, figsize=(19.2, 8.8), squeeze=False)

            for ax in axes.flat:
                ax.axis("off")

            for row, ex in enumerate(page):
                original = ex["image"]
                initial = ex["initial"]
                init_r = ex["initial_result"]

                axes[row, 0].imshow(np.clip(original, 0, 1))
                axes[row, 0].set_title(
                    f"Original\nTarget x={ex['state'][0]:.3f}, y={ex['state'][1]:.3f}",
                    fontsize=9,
                )

                axes[row, 1].imshow(np.clip(initial, 0, 1))
                axes[row, 1].set_title(
                    f"Initial VAE\nx={init_r['x_err']:.3f}, y={init_r['y_err']:.3f}",
                    fontsize=9,
                )

                for col, weight in zip([2, 3, 4], QUAL_WEIGHTS):
                    rr = run_single_setting(ex, weight)
                    axes[row, col].imshow(np.clip(rr["image"], 0, 1))
                    axes[row, col].set_title(title_for(weight, rr), fontsize=8)

            fig.suptitle(
                "Pure GD intrinsic: frozen background latent; compare BG weights 0, 1, 10",
                fontsize=13,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig, dpi=180, bbox_inches="tight")
            plt.close(fig)

            print(
                f"Completed examples {start+1}-"
                f"{min(start+2, len(examples))}"
            )

    print("\n========================================")
    print("QUALITATIVE PDF COMPLETE")
    print("========================================")
    print("PDF:", QUAL_PDF)
    print("Examples:", len(examples))
    print("Pages:", int(np.ceil(len(examples)/2)))
    print("========================================")


if __name__ == "__main__":
    main()
