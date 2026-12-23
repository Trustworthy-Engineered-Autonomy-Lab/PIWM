#!/usr/bin/env python3
"""V2.1 experiment: pose-controlled canonical sprite + background suppression.

Keeps V1/V2 checkpoints untouched. Uses V2's pretrained background and xy map.
This is a hypothesis test, not a guaranteed orientation fix.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'spatial_ae'))
from train_lander_spatial_ae_v2 import (Lunar, PoseAEV2, purple_mask, DATA, CKPT, SPLIT, BASE)
from train_lander_spatial_ae import SpatialLanderAE

V2_CKPT = BASE / 'spatial_ae_v2_pose_v1/v2_best.pt'
OUT = BASE / 'spatial_ae_v2_1'


class CanonicalSprite(nn.Module):
    """One shared, learnable RGBA lander, independent of appearance/pose."""
    def __init__(self):
        super().__init__()
        h = w = 24
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        # Non-rotationally-symmetric initialization: body, roof and two legs.
        body = (abs(xx - 11.5) < 4.5) & (abs(yy - 11) < 4)
        roof = (yy >= 4) & (yy < 8) & (abs(xx - 11.5) < (yy - 2) * 0.8)
        legs = ((abs(xx - 5) < 1.5) | (abs(xx - 18) < 1.5)) & (yy >= 13) & (yy < 20)
        mask = (body | roof | legs).float()
        logits = torch.zeros(4, h, w)
        logits[0] = 0.3  # red
        logits[1] = -1.0 # green
        logits[2] = 1.1  # blue
        logits[3] = torch.where(mask > 0, torch.tensor(2.0), torch.tensor(-5.0))
        self.logits = nn.Parameter(logits)

    def forward(self, appearance):
        return self.logits.reshape(1, -1).expand(appearance.shape[0], -1)


class PoseAEV21(PoseAEV2):
    def __init__(self, baseline, v2_state):
        super().__init__(baseline)
        self.load_state_dict(v2_state, strict=True)
        self.sprite = CanonicalSprite()
        # Fix rotation magnitude/sign; learn only an angular calibration bias.
        self.theta_sign.requires_grad_(False)
        with torch.no_grad():
            self.theta_sign.fill_(1.0)


def masked_inpaint_target(image, mask, kernel=21):
    """Estimate local background color using only unmasked neighboring pixels."""
    # Mask expands to cover purple pixels plus antialiased edges.
    expanded = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
    valid = 1.0 - expanded
    num = F.avg_pool2d(image * valid, kernel, stride=1, padding=kernel // 2)
    den = F.avg_pool2d(valid, kernel, stride=1, padding=kernel // 2)
    estimate = num / den.clamp_min(0.05)
    return estimate.detach(), expanded


def losses(model, image, state):
    (output, bg, alpha, xy), _ = model(image, state)
    mask = purple_mask(image)
    bg_target, expanded = masked_inpaint_target(image, mask)
    # Small-object emphasis and direct mask supervision.
    foreground = (torch.abs(output - image) * mask).sum() / (mask.sum() * 3 + 1)
    global_recon = torch.abs(output - image).mean()
    bce = F.binary_cross_entropy(alpha.clamp(1e-5, 1 - 1e-5), mask, reduction='none')
    alpha_loss = (bce * (1 + 8 * mask)).mean()
    intersection = (alpha * mask).sum(dim=(1,2,3))
    dice = 1 - ((2 * intersection + 1) /
                (alpha.sum(dim=(1,2,3)) + mask.sum(dim=(1,2,3)) + 1)).mean()
    # Background must not paint the lander: supervise with estimated local inpainting.
    bg_outside = (torch.abs(bg - image) * (1 - expanded)).mean()
    bg_inside = (torch.abs(bg - bg_target) * expanded).mean()
    total = (global_recon + 2 * foreground + 0.4 * alpha_loss +
             0.2 * dice + 0.5 * bg_outside + 2 * bg_inside)
    return total, {'recon': global_recon.item(), 'fg': foreground.item(),
                   'alpha': alpha_loss.item(), 'dice': dice.item(),
                   'bg_inside': bg_inside.item()}


def create_model(device, v1_path=CKPT, v2_path=V2_CKPT):
    v1 = torch.load(v1_path, map_location='cpu', weights_only=False)
    channels = v1['model_state_dict']['appearance_head.weight'].shape[0]
    if channels != 16:
        raise ValueError(f'Expected 16 appearance channels, got {channels}')
    baseline = SpatialLanderAE(channels)
    baseline.load_state_dict(v1['model_state_dict'], strict=True)
    v2 = torch.load(v2_path, map_location='cpu', weights_only=False)
    if v2.get('architecture') != 'PoseAEV2':
        raise ValueError('Not a PoseAEV2 checkpoint')
    model = PoseAEV21(baseline, v2['model_state_dict']).to(device)
    return model


def smoke_test(model, device):
    model.eval()
    image = torch.rand(2, 3, 96, 128, device=device)
    state = torch.tensor([[0., 0., 0.], [0.2, 0.4, 1.]], device=device)
    with torch.no_grad():
        (out, bg, alpha, xy), _ = model(image, state)
        assert out.shape == bg.shape == image.shape, (out.shape, bg.shape)
        assert alpha.shape == (2, 1, 96, 128), alpha.shape
        _, app = model.encode(image)
        a = model.decode(state, app)
        changed = state.clone()
        changed[:, 2] += math.pi / 2
        b = model.decode(changed, app)
        rotation_mae = (a - b).abs().mean().item()
        print(f'Smoke test OK: images={tuple(out.shape)}, alpha={tuple(alpha.shape)}, '
              f'90deg_image_mae={rotation_mae:.6f}', flush=True)
    if rotation_mae < 1e-6:
        raise RuntimeError('Theta intervention produces no image change')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--split', type=Path, default=SPLIT)
    p.add_argument('--v1', type=Path, default=CKPT)
    p.add_argument('--v2', type=Path, default=V2_CKPT)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(device, args.v1, args.v2)
    smoke_test(model, device)
    if args.smoke_test:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.data) as data, np.load(args.split) as split:
        train = Lunar(data, split['train'])
        val = Lunar(data, split['val'])
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    history = []
    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        scores = {}
        for phase, loader in [('train', train_loader), ('val', val_loader)]:
            model.train(phase == 'train')
            summed = 0.0
            seen = 0
            for image, state in loader:
                image, state = image.to(device, non_blocking=True), state.to(device, non_blocking=True)
                with torch.set_grad_enabled(phase == 'train'):
                    loss, parts = losses(model, image, state)
                    if phase == 'train':
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                summed += loss.item() * len(image)
                seen += len(image)
            scores[phase] = summed / seen
        history.append({'epoch': epoch, **scores})
        print(f'Epoch {epoch:02d}/{args.epochs} train={scores["train"]:.6f} '
              f'val={scores["val"]:.6f}', flush=True)
        if scores['val'] < best:
            best = scores['val']
            torch.save({'architecture': 'PoseAEV21', 'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_loss': best, 'settings': vars(args)}, args.out / 'v2_1_best.pt')
        (args.out / 'history.json').write_text(json.dumps(history, indent=2))
    print(f'Finished. Best val={best:.6f}. Checkpoint: {args.out / "v2_1_best.pt"}', flush=True)
    print('Evaluate visual quality, theta interventions, and full validation before claiming improvement.', flush=True)


if __name__ == '__main__':
    main()
