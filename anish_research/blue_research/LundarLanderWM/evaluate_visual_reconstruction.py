from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rle.data import load_cache, unpack_masks
from rle.demo import load_model
from rle.utils import get_device


CKPT = "runs/rotvae_v2/model_best.pt"
DATA = "pairs_192x128_c96_v4/pairs_val.npz"
OUT = Path("visual_recon_eval")
N = 50
SEED = 0


def to_tensor(img, device):
    return (
        torch.from_numpy(np.ascontiguousarray(img))
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
        .to(device)
    )


def centroid(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.mean(), ys.mean()], dtype=np.float32)


def psnr(mae_mse):
    if mae_mse <= 1e-12:
        return 100.0
    return 10.0 * np.log10(1.0 / mae_mse)


def main():
    OUT.mkdir(exist_ok=True)

    device = get_device("auto")
    model, ckpt = load_model(CKPT, device)
    model.eval()

    cache = load_cache(DATA)

    images = cache["images"]
    crops = cache["crops"]
    packed_masks = cache["masks"]

    masks = unpack_masks(packed_masks, cache["image_hw"])

    rng = np.random.default_rng(SEED)

    # only use scenes where variant 0 has a visible lander
    valid = []
    for i in range(len(images)):
        if masks[i, 0].sum() >= 20:
            valid.append(i)

    valid = np.asarray(valid)

    if len(valid) < N:
        chosen = valid
    else:
        chosen = rng.choice(valid, N, replace=False)

    ious = []
    area_changes = []
    centroid_shifts = []
    bg_maes = []
    bg_psnrs = []

    for k, scene_idx in enumerate(chosen):

        img_u8 = images[scene_idx, 0]
        crop_u8 = crops[scene_idx, 0]
        gt_mask = masks[scene_idx, 0]

        x = to_tensor(img_u8, device)
        crop = to_tensor(crop_u8, device)

        with torch.no_grad():
            post = model.encode(x, crop)
            z = model.mean_code(post)
            dec = model.decode(z)

            recon = torch.sigmoid(dec["rgb_logits"])[0]
            pred_mask = torch.sigmoid(dec["mask_logits"])[0, 0] > 0.5

        recon_np = recon.cpu().numpy().transpose(1, 2, 0)
        pred_mask_np = pred_mask.cpu().numpy()

        orig = img_u8.astype(np.float32) / 255.0

        # lander IoU
        inter = np.logical_and(gt_mask, pred_mask_np).sum()
        union = np.logical_or(gt_mask, pred_mask_np).sum()
        iou = inter / max(union, 1)
        ious.append(iou)

        # lander area change
        gt_area = gt_mask.sum()
        pred_area = pred_mask_np.sum()

        area_change = (
            abs(float(pred_area) - float(gt_area))
            / max(float(gt_area), 1.0)
            * 100.0
        )
        area_changes.append(area_change)

        # centroid shift
        c_gt = centroid(gt_mask)
        c_pred = centroid(pred_mask_np)

        if c_gt is not None and c_pred is not None:
            cshift = float(np.linalg.norm(c_gt - c_pred))
        else:
            cshift = np.nan

        centroid_shifts.append(cshift)

        # background = pixels outside true lander mask
        bg_mask = ~gt_mask

        diff = np.abs(recon_np - orig)

        bg_vals = diff[bg_mask]

        bg_mae = float(bg_vals.mean())
        bg_maes.append(bg_mae)

        bg_mse = float(
            ((recon_np[bg_mask] - orig[bg_mask]) ** 2).mean()
        )

        bg_psnr = psnr(bg_mse)
        bg_psnrs.append(bg_psnr)

        # visualization heatmap
        heat = diff.mean(axis=2)

        fig, axes = plt.subplots(1, 5, figsize=(20, 4))

        axes[0].imshow(orig)
        axes[0].set_title("Original")

        axes[1].imshow(recon_np.clip(0, 1))
        axes[1].set_title("Reconstruction")

        axes[2].imshow(gt_mask, cmap="gray")
        axes[2].set_title("GT Lander Mask")

        axes[3].imshow(pred_mask_np, cmap="gray")
        axes[3].set_title("Predicted Mask")

        axes[4].imshow(heat, cmap="hot", vmin=0.0, vmax=0.1)
        axes[4].set_title("Pixel Difference")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"Example {k+1} | "
            f"IoU={iou:.3f} | "
            f"Area Δ={area_change:.1f}% | "
            f"Centroid={cshift:.2f}px | "
            f"BG MAE={bg_mae:.6f}"
        )

        fig.tight_layout()

        fig.savefig(
            OUT / f"example_{k+1:03d}.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("\n===== LundarLanderWM Visual Reconstruction =====")
    print(f"Examples: {len(chosen)}")

    print(f"Mean lander IoU: "
          f"{np.nanmean(ious):.4f}")

    print(f"Mean lander area change: "
          f"{np.nanmean(area_changes):.2f}%")

    print(f"Mean centroid shift: "
          f"{np.nanmean(centroid_shifts):.2f} px")

    print(f"Mean background MAE: "
          f"{np.nanmean(bg_maes):.6f}")

    print(f"Mean background PSNR: "
          f"{np.nanmean(bg_psnrs):.2f} dB")

    np.savez(
        OUT / "metrics.npz",
        iou=np.asarray(ious),
        area_change=np.asarray(area_changes),
        centroid_shift=np.asarray(centroid_shifts),
        bg_mae=np.asarray(bg_maes),
        bg_psnr=np.asarray(bg_psnrs),
        scene_indices=np.asarray(chosen),
    )

    print(f"\nSaved results to: {OUT}")


if __name__ == "__main__":
    main()
