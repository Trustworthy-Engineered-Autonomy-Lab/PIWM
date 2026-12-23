#!/usr/bin/env python3
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HOME = Path.home()
ROOT = Path("/home/anish.mannem/tea-lab/PIWM")
BASE = Path("/blue/iruchkin/anish.mannem/spatial_comparison")
OUT = BASE / "v4_0_neural_generation"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "spatial_ae"))
from train_lander_spatial_ae_v2 import PoseAEV2, Lunar, purple_mask
from train_lander_spatial_ae import SpatialLanderAE

# Compatibility for older PyTorch checkpoints serialized with pathlib._local.
import pathlib
if "pathlib._local" not in sys.modules:
    mod = types.ModuleType("pathlib._local")
    for name in (
        "Path", "PurePath", "PosixPath", "WindowsPath",
        "PurePosixPath", "PureWindowsPath"
    ):
        setattr(mod, name, getattr(pathlib, name))
    sys.modules["pathlib._local"] = mod

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA = Path(
    "/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/"
    "lunar_train_intrinsic.npz"
)
SPLIT = BASE / "baseline_final_recovery_01/split_indices.npz"
BASELINE = BASE / "frozen_baseline/spatial_ae_epoch20.pt"
V24 = BASE / "spatial_ae_v2_4/v2_4_best.pt"


class SpatialSprite48(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Conv2d(16, 128, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 96, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(96, 64, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 4, 3, padding=1)
        )

    def forward(self, appearance):
        # Output is logits; PoseAEV2.decode applies sigmoid.
        sprite_logits = self.net(appearance)
        assert sprite_logits.shape[1:] == (4, 48, 48), (
            f"Unexpected sprite shape: {sprite_logits.shape}"
        )
        return sprite_logits.flatten(1)


def load_model():
    frozen = torch.load(BASELINE, map_location="cpu", weights_only=False)
    channels = frozen["model_state_dict"]["appearance_head.weight"].shape[0]
    baseline = SpatialLanderAE(channels)
    baseline.load_state_dict(frozen["model_state_dict"])

    model = PoseAEV2(baseline)

    old = torch.load(V24, map_location="cpu", weights_only=False)
    # V2.4 checkpoint uses sprite.logits rather than the
    # sprite architecture declared in the current PoseAEV2 class.
    # V4 replaces the sprite decoder, so exclude old sprite weights.
    checkpoint_state = old["model_state_dict"]
    compatible_state = {
        k: v for k, v in checkpoint_state.items()
        if not k.startswith("sprite.")
    }

    result = model.load_state_dict(compatible_state, strict=False)

    unexpected = list(result.unexpected_keys)
    missing_non_sprite = [
        k for k in result.missing_keys
        if not k.startswith("sprite.")
    ]

    if unexpected or missing_non_sprite:
        raise RuntimeError(
            f"Incompatible V2.4 weights: "
            f"unexpected={unexpected}, "
            f"missing_non_sprite={missing_non_sprite}"
        )

    print(
        "Loaded V2.4 encoder/background/pose weights; "
        "sprite decoder will be initialized for V4.",
        flush=True
    )

    # Preserve pretrained encoder, background and pose mapping.
    # Replace only the low-capacity 24x24 sprite generator.
    model.sprite = SpatialSprite48()

    # Existing PoseAEV2.decode hardcodes a 24x24 reshape.
    # Override decode to support 48x48 without changing shared code.
    def decode(state, appearance, return_parts=False):
        n = state.shape[0]
        bg = model.background(appearance)
        sprite = model.sprite(appearance).reshape(n, 4, 48, 48).sigmoid()

        xy = torch.tanh(model.xy_to_screen(state[:, :2]))
        theta = state[:, 2] * model.theta_sign + model.theta_bias
        c, s = torch.cos(theta), torch.sin(theta)

        scale = 5.0
        affine = torch.zeros(n, 2, 3, device=state.device, dtype=state.dtype)
        affine[:, 0, 0] = scale * c
        affine[:, 0, 1] = scale * s
        affine[:, 1, 0] = -scale * s
        affine[:, 1, 1] = scale * c
        affine[:, 0, 2] = -scale * (c * xy[:, 0] + s * xy[:, 1])
        affine[:, 1, 2] = scale * (s * xy[:, 0] - c * xy[:, 1])

        grid = F.affine_grid(
            affine, (n, 4, 96, 128), align_corners=False
        )
        placed = F.grid_sample(
            sprite, grid, align_corners=False, padding_mode="zeros"
        )

        alpha = placed[:, 3:4]
        result = bg * (1 - alpha) + placed[:, :3] * alpha

        if return_parts:
            return result, bg, alpha, xy
        return result

    model.decode = decode

    # Freeze pretrained encoder.
    for module in (model.encoder, model.appearance_head, model.state_head):
        for param in module.parameters():
            param.requires_grad_(False)

    # Keep calibrated pose parameters frozen for first ablation.
    for param in model.xy_to_screen.parameters():
        param.requires_grad_(False)
    model.theta_sign.requires_grad_(False)
    model.theta_bias.requires_grad_(False)

    return model.to(DEVICE)


def compute_loss(model, image, state):
    (_, appearance) = model.encode(image)
    pred, bg, alpha, _ = model.decode(state, appearance, True)

    mask = purple_mask(image)

    # Foreground-focused reconstruction.
    pixel_error = (pred - image).abs()
    weighted_recon = (pixel_error * (1 + 20 * mask)).mean()

    # Approximate segmentation supervision.
    alpha_loss = F.binary_cross_entropy(
        alpha.clamp(1e-5, 1 - 1e-5), mask
    )

    # Image edge loss, weighted toward foreground.
    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_true = image[:, :, :, 1:] - image[:, :, :, :-1]
    dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_true = image[:, :, 1:, :] - image[:, :, :-1, :]

    edge_loss = (
        ((dx_pred - dx_true).abs() *
         (1 + 10 * mask[:, :, :, 1:])).mean()
        +
        ((dy_pred - dy_true).abs() *
         (1 + 10 * mask[:, :, 1:, :])).mean()
    )

    bg_loss = ((bg - image).abs() * (1 - mask)).mean()

    loss = (
        weighted_recon
        + 0.3 * alpha_loss
        + 0.2 * edge_loss
        + 0.5 * bg_loss
    )

    return loss, pred


def main():
    model = load_model()

    with np.load(DATA) as data, np.load(SPLIT) as splits:
        train = Lunar(data, splits["train"])
        val = Lunar(data, splits["val"])

    train_loader = DataLoader(
        train, batch_size=64, shuffle=True,
        num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val, batch_size=64, shuffle=False,
        num_workers=2, pin_memory=True
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": model.sprite.parameters(), "lr": 3e-4},
            {"params": model.background.parameters(), "lr": 3e-5}
        ],
        weight_decay=1e-4
    )

    best = float("inf")
    history = []

    print("Device:", DEVICE, flush=True)
    print("Train:", len(train), "Validation:", len(val), flush=True)

    for epoch in range(1, 31):
        stats = {}

        for phase, loader in (
            ("train", train_loader),
            ("val", val_loader)
        ):
            model.train(phase == "train")
            total = 0.0
            count = 0

            for images, states in loader:
                images = images.to(DEVICE, non_blocking=True)
                states = states.to(DEVICE, non_blocking=True)

                with torch.set_grad_enabled(phase == "train"):
                    loss, _ = compute_loss(model, images, states)

                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 1.0
                        )
                        optimizer.step()

                total += loss.item() * len(images)
                count += len(images)

            stats[phase] = total / count

        history.append({"epoch": epoch, **stats})

        print(
            f"Epoch {epoch:02d}/30 "
            f"train={stats['train']:.6f} "
            f"val={stats['val']:.6f}",
            flush=True
        )

        if stats["val"] < best:
            best = stats["val"]
            torch.save(
                {
                    "architecture": "PoseAEV4_SpatialSprite48",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": best,
                    "history": history
                },
                OUT / "v4_best.pt"
            )

        (OUT / "history.json").write_text(
            json.dumps(history, indent=2)
        )

    print("Best validation objective:", best, flush=True)
    print("Checkpoint:", OUT / "v4_best.pt", flush=True)


if __name__ == "__main__":
    main()
