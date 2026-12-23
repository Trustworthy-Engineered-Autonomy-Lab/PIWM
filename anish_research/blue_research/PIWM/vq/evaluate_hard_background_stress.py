import os
import sys
import glob
import math
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "..", "in-conti"))
sys.path.insert(0, os.path.join(BASE_DIR, "..", "dynamic"))
sys.path.insert(0, os.path.join(BASE_DIR, "..", "..", "LSGM"))

from score_sde.ncsnpp_linear import NCSNppLinear
from setup import DiffusionProcess
from constraint_checker import constraint_checker
from differentiable_checker import differentiable_constraint_loss
from train_lunar_aadesh_background import IntrinsicVAE
from lunar_discrete import LunarLanderDynamicsDiscrete

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ------------------------------------------------------------
# Constants (same latent layout as your successful model)
# ------------------------------------------------------------
LATENT_DIM = 128
PHYS_START = 0
PHYS_END = 3
EDIT_START = 3
EDIT_END = 96
BG_START = 96
BG_END = 128

EDIT_DIM = EDIT_END - EDIT_START   # 93
BG_DIM = BG_END - BG_START         # 32
COND_DIM = 3 + BG_DIM              # 35

# Raw -> normalized constants from your earlier guidance scripts
X_SCALE = 0.1
X_OFFSET = -1.0
Y_SCALE = 0.15
Y_OFFSET = -0.59

def raw_to_normalized(x_raw, y_raw):
    return X_SCALE * x_raw + X_OFFSET, Y_SCALE * y_raw + Y_OFFSET

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def resolve_first(paths, description):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find {description}. Tried:\n" + "\n".join(paths))

def load_npy_from_candidates(folder, candidates, desc):
    for name in candidates:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            arr = np.load(path)
            print(f"Loaded {desc}: {path} shape={arr.shape}")
            return arr
    raise FileNotFoundError(
        f"Could not find {desc} in {folder}. Tried: {candidates}"
    )

def decode_latent(vae, z_phys, z_edit, z_bg):
    z = torch.cat([z_phys, z_edit, z_bg], dim=1)
    with torch.no_grad():
        img = vae.decode(z)
    return img

def tensor_to_hwc(img_tensor):
    return img_tensor[0].detach().cpu().permute(1, 2, 0).numpy()

def image_to_tensor(img_hwc):
    return torch.FloatTensor(img_hwc).permute(2, 0, 1).unsqueeze(0).to(device)

def encode_mu(vae, img_tensor):
    with torch.no_grad():
        h = vae.encoder(img_tensor)
        h = h.reshape(h.size(0), -1)
        mu = vae.fc_mu(h)
    return mu

def dilate_mask(mask, radius=6):
    # simple numpy dilation without scipy
    out = mask.copy()
    H, W = mask.shape
    ys, xs = np.where(mask > 0)
    for y, x in zip(ys, xs):
        y0 = max(0, y - radius)
        y1 = min(H, y + radius + 1)
        x0 = max(0, x - radius)
        x1 = min(W, x + radius + 1)
        out[y0:y1, x0:x1] = True
    return out

def make_lander_exclusion_mask(img_hwc, radius=8):
    """
    Tries to exclude the lander + thruster region from background metrics.
    Returns bg_mask where True means "background".
    """
    r = img_hwc[..., 0]
    g = img_hwc[..., 1]
    b = img_hwc[..., 2]

    # very loose color rules for Lunar Lander visuals
    purple = (r > 0.20) & (b > 0.20) & (g < 0.55)
    orange = (r > 0.30) & (g > 0.05) & (g < 0.55) & (b < 0.35)

    lander_like = purple | orange
    lander_like = dilate_mask(lander_like, radius=radius)

    bg_mask = ~lander_like
    return bg_mask

def compute_bg_metrics(original_hwc, final_hwc, bg_mask):
    diff = np.abs(final_hwc - original_hwc)
    diff_gray = diff.mean(axis=2)

    if bg_mask.sum() == 0:
        return {
            "bg_mae": float("nan"),
            "bg_mse": float("nan"),
            "bg_psnr": float("nan"),
            "changed_bg_pct": float("nan"),
            "diff_gray": diff_gray,
        }

    bg_mae = diff[bg_mask].mean()
    bg_mse = (diff[bg_mask] ** 2).mean()
    bg_psnr = 10.0 * math.log10(1.0 / max(bg_mse, 1e-12))
    changed_bg_pct = 100.0 * ((diff_gray > 0.05) & bg_mask).sum() / bg_mask.sum()

    return {
        "bg_mae": float(bg_mae),
        "bg_mse": float(bg_mse),
        "bg_psnr": float(bg_psnr),
        "changed_bg_pct": float(changed_bg_pct),
        "diff_gray": diff_gray,
    }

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
    # zero out lander region in heatmap so the background change stands out
    heat[~bg_mask] = 0.0

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(np.clip(original_hwc, 0, 1))
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(np.clip(init_hwc, 0, 1))
    axes[1].set_title("Initial reconstruction")
    axes[1].axis("off")

    axes[2].imshow(np.clip(final_hwc, 0, 1))
    axes[2].set_title("Frozen BG + preservation")
    axes[2].axis("off")

    im = axes[3].imshow(heat, cmap="hot")
    axes[3].set_title("Background difference heatmap")
    axes[3].axis("off")
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=16)
    fig.tight_layout()
    fig.savefig(save_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ------------------------------------------------------------
# Reverse diffusion with frozen background + preservation
# ------------------------------------------------------------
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
    eps_x=0.00,
    eps_y=0.00,
    preserve_weight=10.0,
):
    score_net.eval()

    l_t = edit_noisy_norm.clone()

    z_bg_fixed = z_bg.detach().clone()
    bg_norm = (z_bg_fixed - bg_mean_t) / bg_std_t
    condition = torch.cat([z_phys, bg_norm], dim=1)

    timesteps = torch.arange(
        start_t,
        -1,
        -1,
        device=device,
        dtype=torch.long,
    )

    for t_val in timesteps:
        t = t_val.expand(l_t.shape[0]).to(device)
        alpha_bar_t = diffusion.alpha_bars[t_val].to(device)
        alpha_bar_prev = (
            diffusion.alpha_bars[t_val - 1].to(device)
            if t_val > 0
            else torch.tensor(1.0, device=device)
        )

        with torch.no_grad():
            pred_noise = score_net(l_t, t, condition)
            l0_pred = (l_t - torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)

            if t_val > 0:
                noise = torch.randn_like(l_t)
                sigma_t = torch.sqrt(
                    (1 - alpha_bar_prev) / (1 - alpha_bar_t) *
                    (1 - alpha_bar_t / alpha_bar_prev)
                )
                l_t_prev = (
                    torch.sqrt(alpha_bar_prev) * l0_pred
                    + torch.sqrt(1 - alpha_bar_prev - sigma_t ** 2) * pred_noise
                    + sigma_t * noise
                )
            else:
                l_t_prev = l0_pred

        l_t_prev = l_t_prev.detach().requires_grad_(True)

        z_edit_denoised = l_t_prev * edit_std_t + edit_mean_t
        z_full = torch.cat([z_phys, z_edit_denoised, z_bg_fixed], dim=1)
        img_decoded = vae.decode(z_full)

        constraint_loss, _, _ = differentiable_constraint_loss(
            img_decoded, true_x, true_y,
            eps_x=eps_x, eps_y=eps_y
        )

        # Preserve background pixels only
        bg_pres_loss = torch.abs(img_decoded - original_img_t)
        bg_pres_loss = (bg_pres_loss * bg_mask_t).mean()

        total_loss = constraint_loss + preserve_weight * bg_pres_loss

        if total_loss.item() > 0:
            grad = torch.autograd.grad(total_loss, l_t_prev)[0]
            l_t = (l_t_prev - guidance_scale * grad).detach()
        else:
            l_t = l_t_prev.detach()

    return l_t

# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------
def load_models():
    vae_ckpt_path = resolve_first(
        [
            os.path.join(BASE_DIR, "..", "in-conti", "checkpoints", "intrinsic_aadesh_background_supervised", "best.pt"),
        ],
        "background-supervised VAE checkpoint"
    )

    score_dir = resolve_first(
        [
            os.path.join(BASE_DIR, "checkpoints", "score_intrinsic_background"),
        ],
        "background-aware score checkpoint directory"
    )
    score_ckpt_path = os.path.join(score_dir, "best.pt")

    dyn_ckpt_path = resolve_first(
        [
            os.path.join(BASE_DIR, "..", "dynamic", "checkpoints", "dynamics_discrete", "best.pt"),
            os.path.join(BASE_DIR, "checkpoints", "dynamics_discrete", "best.pt"),
        ],
        "dynamics checkpoint"
    )

    data_dir = resolve_first(
        [
            "/blue/iruchkin/a.toshniwal/tea_lab/tea_lab/PIWM/dynamic/data/lunar/lunar_discrete/train/shard_0029",
            os.path.join(BASE_DIR, "..", "dynamic", "data", "lunar", "lunar_discrete", "train", "shard_0029"),
        ],
        "Aadesh shard_0029 test data"
    )

    print("\nLoading VAE...")
    vae = IntrinsicVAE(latent_dim=LATENT_DIM, state_dim=3).to(device)
    vae_ckpt = torch.load(vae_ckpt_path, map_location=device, weights_only=False)
    vae.load_state_dict(vae_ckpt["model_state_dict"])
    vae.eval()
    print(f"VAE loaded: epoch={vae_ckpt.get('epoch')} loss={vae_ckpt.get('loss')}")

    print("\nLoading background-aware score network...")
    score_net = NCSNppLinear(
        latent_dim=EDIT_DIM,
        physical_dim=COND_DIM,
        nf=128,
        ch_mult=(1, 2, 2),
        num_res_blocks=2,
        temb_dim=128
    ).to(device)

    score_ckpt = torch.load(score_ckpt_path, map_location=device, weights_only=False)
    score_key = None
    for k in ["score_net", "model_state_dict", "score_state_dict"]:
        if k in score_ckpt:
            score_key = k
            break
    if score_key is None:
        raise KeyError(f"Could not find score state dict key in {score_ckpt_path}")

    score_net.load_state_dict(score_ckpt[score_key])
    score_net.eval()
    print(
        f"Score network loaded: epoch={score_ckpt.get('epoch')} "
        f"loss={score_ckpt.get('loss')}"
    )

    print("\nLoading normalization statistics...")
    edit_mean = load_npy_from_candidates(
        score_dir,
        ["edit_mean.npy", "z_edit_mean.npy", "editable_mean.npy", "z_unint_mean.npy", "visual_mean.npy"],
        "editable mean"
    )
    edit_std = load_npy_from_candidates(
        score_dir,
        ["edit_std.npy", "z_edit_std.npy", "editable_std.npy", "z_unint_std.npy", "visual_std.npy"],
        "editable std"
    )
    bg_mean = load_npy_from_candidates(
        score_dir,
        ["z_bg_mean.npy", "bg_mean.npy", "background_mean.npy"],
        "background mean"
    )
    bg_std = load_npy_from_candidates(
        score_dir,
        ["z_bg_std.npy", "bg_std.npy", "background_std.npy"],
        "background std"
    )

    edit_mean_t = torch.FloatTensor(edit_mean).to(device)
    edit_std_t = torch.FloatTensor(edit_std).to(device)
    bg_mean_t = torch.FloatTensor(bg_mean).to(device)
    bg_std_t = torch.FloatTensor(bg_std).to(device)

    print("\nLoading dynamics...")
    dynamics = LunarLanderDynamicsDiscrete(learnable=False).to(device)
    dyn_ckpt = torch.load(dyn_ckpt_path, map_location=device, weights_only=False)
    dynamics.load_state_dict(dyn_ckpt["model_state_dict"])
    dynamics.eval()
    print("Dynamics loaded!")

    diffusion = DiffusionProcess(T=1000, device=device)

    return {
        "vae": vae,
        "score_net": score_net,
        "dynamics": dynamics,
        "diffusion": diffusion,
        "edit_mean_t": edit_mean_t,
        "edit_std_t": edit_std_t,
        "bg_mean_t": bg_mean_t,
        "bg_std_t": bg_std_t,
        "data_dir": data_dir,
    }

# ------------------------------------------------------------
# Candidate selection
# ------------------------------------------------------------
def collect_hard_candidates(models, scan_trajectories=200, hard_thresh=0.15):
    vae = models["vae"]
    dynamics = models["dynamics"]
    data_dir = models["data_dir"]

    test_files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))[:scan_trajectories]
    print(f"\nScanning {len(test_files)} trajectories for hard examples...")

    candidates = []

    for traj_file in tqdm(test_files, desc="Scanning hard frames"):
        d = np.load(traj_file, allow_pickle=False)
        images = d["image"]
        lander_raws = d["lander_raw"]
        actions = d["action"]

        for i in range(len(actions) - 1):
            state_i1 = torch.tensor(lander_raws[i + 1], dtype=torch.float32).unsqueeze(0).to(device)
            action_i1 = torch.tensor([actions[i + 1]], dtype=torch.long).to(device)

            with torch.no_grad():
                pred_next = dynamics(state_i1, action_i1)

            pred_x_norm, pred_y_norm = raw_to_normalized(
                pred_next[0, 0].item(),
                pred_next[0, 1].item()
            )

            img = images[i].astype(np.float32) / 255.0
            img_t = image_to_tensor(img)
            mu = encode_mu(vae, img_t)

            z_phys = mu[:, PHYS_START:PHYS_END]
            z_edit = mu[:, EDIT_START:EDIT_END]
            z_bg = mu[:, BG_START:BG_END]

            recon_t = decode_latent(vae, z_phys, z_edit, z_bg)
            recon_img = tensor_to_hwc(recon_t)

            result = constraint_checker(recon_img, pred_x_norm, pred_y_norm, 0.0)

            if not result["visible"]:
                continue

            x_err = result["x_err"]
            y_err = result["y_err"]
            hardness = x_err + y_err

            if (x_err >= hard_thresh) or (y_err >= hard_thresh):
                candidates.append({
                    "traj_file": traj_file,
                    "frame_idx": i,
                    "pred_x_norm": pred_x_norm,
                    "pred_y_norm": pred_y_norm,
                    "x_err": x_err,
                    "y_err": y_err,
                    "hardness": hardness,
                })

    candidates.sort(key=lambda x: x["hardness"], reverse=True)

    print(f"\nFound {len(candidates)} hard candidate frames with threshold >= {hard_thresh}")
    return candidates

# ------------------------------------------------------------
# Main evaluation on selected examples
# ------------------------------------------------------------
def run_selected_examples(
    models,
    candidates,
    num_examples=8,
    max_iterations=10,
    reverse_steps=100,
    t_level=20,
    guidance_scale=1.2,
    preserve_weight=10.0,
    output_dir="./qualitative_hard_background_stress",
):
    os.makedirs(output_dir, exist_ok=True)

    vae = models["vae"]
    score_net = models["score_net"]
    diffusion = models["diffusion"]
    edit_mean_t = models["edit_mean_t"]
    edit_std_t = models["edit_std_t"]
    bg_mean_t = models["bg_mean_t"]
    bg_std_t = models["bg_std_t"]

    selected = candidates[:num_examples]
    if len(selected) == 0:
        print("No hard examples found.")
        return

    metrics = []

    print(f"\nRunning frozen-BG + preservation on top {len(selected)} hard examples...")

    for ex_id, item in enumerate(selected):
        traj_file = item["traj_file"]
        frame_idx = item["frame_idx"]
        pred_x_norm = item["pred_x_norm"]
        pred_y_norm = item["pred_y_norm"]

        d = np.load(traj_file, allow_pickle=False)
        img = d["image"][frame_idx].astype(np.float32) / 255.0

        img_t = image_to_tensor(img)
        mu = encode_mu(vae, img_t)

        z_phys = mu[:, PHYS_START:PHYS_END]
        z_edit = mu[:, EDIT_START:EDIT_END]
        z_bg = mu[:, BG_START:BG_END]

        init_recon_t = decode_latent(vae, z_phys, z_edit, z_bg)
        init_recon = tensor_to_hwc(init_recon_t)

        init_result = constraint_checker(init_recon, pred_x_norm, pred_y_norm, 0.0)

        bg_mask = make_lander_exclusion_mask(init_recon,radius=8)
        bg_mask_t = torch.FloatTensor(bg_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

        true_x_t = torch.tensor([pred_x_norm], dtype=torch.float32, device=device)
        true_y_t = torch.tensor([pred_y_norm], dtype=torch.float32, device=device)

        current_edit = z_edit.clone()

        for iteration in range(max_iterations):
            current_recon_t = decode_latent(vae, z_phys, current_edit, z_bg)
            current_recon = tensor_to_hwc(current_recon_t)

            result = constraint_checker(current_recon, pred_x_norm, pred_y_norm, 0.0)
            if result["visible"]:
                x_ok = result["x_err"] <= 0.06
                y_ok = result["y_err"] <= 0.10
                if x_ok and y_ok:
                    break

            current_edit_norm = (current_edit - edit_mean_t) / edit_std_t
            t_batch = torch.tensor([t_level]).to(device)
            edit_noisy_norm, _ = diffusion.add_noise(current_edit_norm, t_batch)

            corrected_norm = reverse_diffusion_guided_bg_preserved(
                score_net=score_net,
                edit_noisy_norm=edit_noisy_norm,
                z_phys=z_phys,
                z_bg=z_bg,
                diffusion=diffusion,
                vae=vae,
                edit_mean_t=edit_mean_t,
                edit_std_t=edit_std_t,
                bg_mean_t=bg_mean_t,
                bg_std_t=bg_std_t,
                true_x=true_x_t,
                true_y=true_y_t,
                original_img_t=init_recon_t.detach(),
                bg_mask_t=bg_mask_t,
                start_t=t_level,
                num_steps=reverse_steps,
                guidance_scale=guidance_scale,
                eps_x=0.00,
                eps_y=0.00,
                preserve_weight=preserve_weight,
            )
            current_edit = corrected_norm * edit_std_t + edit_mean_t

        final_recon_t = decode_latent(vae, z_phys, current_edit, z_bg)
        final_recon = tensor_to_hwc(final_recon_t)
        final_result = constraint_checker(final_recon, pred_x_norm, pred_y_norm, 0.0)

        bg_stats = compute_bg_metrics(init_recon, final_recon, bg_mask)

        if final_result["visible"]:
            final_x_text = f"{final_result['x_err']:.4f}"
            final_y_text = f"{final_result['y_err']:.4f}"
        else:
            final_x_text = "N/A"
            final_y_text = "N/A"


        title = (
            f"Hard example {ex_id:02d} | "
            f"{os.path.basename(traj_file)} frame={frame_idx} | "
            f"Init XY=({init_result['x_err']:.4f}, "
            f"{init_result['y_err']:.4f}) | "
            f"Final XY=({final_x_text}, "
            f"{final_y_text}) | "
            f"BG MAE={bg_stats['bg_mae']:.4f} | "
            f"PSNR={bg_stats['bg_psnr']:.2f} dB"
        )


        save_path = os.path.join(output_dir, f"hard_example_{ex_id:02d}.png")
        save_qualitative_figure(
            save_path=save_path,
            original_hwc=img,
            init_hwc=init_recon,
            final_hwc=final_recon,
            diff_gray=bg_stats["diff_gray"],
            bg_mask=bg_mask,
            title=title,
        )

        xy_success = (
            final_result["visible"]
            and final_result["x_err"] <= 0.06
            and final_result["y_err"] <= 0.10
        )

        metrics.append({
            "traj_file": traj_file,
            "frame_idx": frame_idx,
            "init_x_err": float(init_result["x_err"]) if init_result["visible"] else None,
            "init_y_err": float(init_result["y_err"]) if init_result["visible"] else None,
            "final_x_err": float(final_result["x_err"]) if final_result["visible"] else None,
            "final_y_err": float(final_result["y_err"]) if final_result["visible"] else None,
            "xy_success": bool(xy_success),
            "bg_mae": bg_stats["bg_mae"],
            "bg_psnr": bg_stats["bg_psnr"],
            "changed_bg_pct": bg_stats["changed_bg_pct"],
            "save_path": save_path,
        })

        print(f"Saved {save_path}")

    metrics_path = os.path.join(output_dir, "metrics.npy")
    np.save(metrics_path, metrics, allow_pickle=True)

    print("\n========================================")
    print("HARD BACKGROUND STRESS TEST COMPLETE")
    print("========================================")
    print(f"Saved figures to: {output_dir}")
    print(f"Saved metrics to: {metrics_path}")

    init_x = [m["init_x_err"] for m in metrics if m["init_x_err"] is not None]
    init_y = [m["init_y_err"] for m in metrics if m["init_y_err"] is not None]
    final_x = [m["final_x_err"] for m in metrics if m["final_x_err"] is not None]
    final_y = [m["final_y_err"] for m in metrics if m["final_y_err"] is not None]
    bg_mae = [m["bg_mae"] for m in metrics]
    bg_psnr = [m["bg_psnr"] for m in metrics]
    bg_changed = [m["changed_bg_pct"] for m in metrics]
    xy_success = sum(m["xy_success"] for m in metrics)

    print(f"Examples evaluated: {len(metrics)}")
    print(f"Mean init X error:  {np.mean(init_x):.4f}")
    print(f"Mean init Y error:  {np.mean(init_y):.4f}")
    print(f"Mean final X error: {np.mean(final_x):.4f}")
    print(f"Mean final Y error: {np.mean(final_y):.4f}")
    print(f"XY success: {xy_success}/{len(metrics)} ({100.0 * xy_success / len(metrics):.1f}%)")
    print(f"Mean BG MAE: {np.mean(bg_mae):.6f}")
    print(f"Mean BG PSNR: {np.mean(bg_psnr):.2f} dB")
    print(f"Mean changed BG pixels (>0.05): {np.mean(bg_changed):.3f}%")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-trajectories", type=int, default=200)
    parser.add_argument("--num-examples", type=int, default=8)
    parser.add_argument("--hard-thresh", type=float, default=0.15)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--reverse-steps", type=int, default=100)
    parser.add_argument("--t-level", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=1.2)
    parser.add_argument("--preserve-weight", type=float, default=10.0)
    parser.add_argument("--output-dir", type=str, default="./qualitative_hard_background_stress")
    args = parser.parse_args()

    print("\n========================================")
    print("HARD BACKGROUND STRESS TEST")
    print("========================================")
    print(f"scan_trajectories: {args.scan_trajectories}")
    print(f"num_examples:      {args.num_examples}")
    print(f"hard_thresh:       {args.hard_thresh}")
    print(f"max_iterations:    {args.max_iterations}")
    print(f"reverse_steps:     {args.reverse_steps}")
    print(f"t_level:           {args.t_level}")
    print(f"guidance_scale:    {args.guidance_scale}")
    print(f"preserve_weight:   {args.preserve_weight}")
    print(f"output_dir:        {args.output_dir}")

    models = load_models()
    candidates = collect_hard_candidates(
        models,
        scan_trajectories=args.scan_trajectories,
        hard_thresh=args.hard_thresh,
    )

    if len(candidates) == 0:
        print("No candidates found at that threshold.")
        print("Try lowering --hard-thresh to 0.12 or 0.10")
        return

    run_selected_examples(
        models=models,
        candidates=candidates,
        num_examples=args.num_examples,
        max_iterations=args.max_iterations,
        reverse_steps=args.reverse_steps,
        t_level=args.t_level,
        guidance_scale=args.guidance_scale,
        preserve_weight=args.preserve_weight,
        output_dir=args.output_dir,
    )

if __name__ == "__main__":
    main()
