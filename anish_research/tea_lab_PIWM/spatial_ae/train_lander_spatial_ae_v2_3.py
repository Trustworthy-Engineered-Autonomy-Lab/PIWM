#!/usr/bin/env python3
"""V2.3: fine-tune V2.1 sprite/placement on V2's frozen background.

Experimental foreground-mask supervision, not verified object segmentation.
Uses ground-truth pose for training and never modifies parent checkpoints.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_lander_spatial_ae_v2 import Lunar, DATA, SPLIT, CKPT, BASE, purple_mask
from train_lander_spatial_ae_v2_1 import create_model, V2_CKPT, OUT as V21_OUT

OUT = BASE / 'spatial_ae_v2_3'


def load_hybrid(device, v1, v2, v21):
    model = create_model(device, v1, v2)
    checkpoint = torch.load(v21, map_location='cpu', weights_only=False)
    if checkpoint.get('architecture') != 'PoseAEV21':
        raise ValueError('Expected PoseAEV21 checkpoint')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    parent = torch.load(v2, map_location='cpu', weights_only=False)
    if parent.get('architecture') != 'PoseAEV2':
        raise ValueError('Expected PoseAEV2 checkpoint')
    model.background.load_state_dict({k.removeprefix('background.'): v for k, v in parent['model_state_dict'].items() if k.startswith('background.')}, strict=True)
    model.xy_to_screen.load_state_dict({k.removeprefix('xy_to_screen.'): v for k, v in parent['model_state_dict'].items() if k.startswith('xy_to_screen.')}, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.sprite.logits.requires_grad_(True)
    for p in model.xy_to_screen.parameters():
        p.requires_grad_(True)
    model.theta_bias.requires_grad_(True)
    # Explicitly prevent theta_sign from collapsing toward zero.
    with torch.no_grad():
        model.theta_sign.fill_(1.0)
    model.theta_sign.requires_grad_(False)
    return model


def loss_fn(model, image, state):
    (out, bg, alpha, xy), _ = model(image, state)
    target = purple_mask(image)
    # Small-object masks can be noisy. Expand for a spatially tolerant foreground loss.
    region = F.max_pool2d(target, kernel_size=5, stride=1, padding=2)
    abs_error = (out - image).abs()
    fg = (abs_error * region).sum() / (3 * region.sum()).clamp_min(1)
    global_error = abs_error.mean()
    alpha_clamped = alpha.clamp(1e-5, 1 - 1e-5)
    bce = F.binary_cross_entropy(alpha_clamped, target)
    overlap = (alpha * target).sum((1, 2, 3))
    dice = 1 - ((2 * overlap + 1) / (alpha.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)).mean()
    # Supervise the predicted foreground center against the detected color centroid.
    b, _, h, w = target.shape
    yy, xx = torch.meshgrid(torch.linspace(-1+1/h, 1-1/h, h, device=image.device),
                            torch.linspace(-1+1/w, 1-1/w, w, device=image.device), indexing='ij')
    mass = target.sum((1, 2, 3))
    valid = mass >= 3
    target_x = (target[:, 0] * xx).sum((1, 2)) / mass.clamp_min(1)
    target_y = (target[:, 0] * yy).sum((1, 2)) / mass.clamp_min(1)
    if valid.any():
        center = (xy[valid] - torch.stack([target_x, target_y], dim=1)[valid]).abs().mean()
    else:
        center = xy.sum() * 0
    # Keep the frozen V2 background unchanged; penalize unwanted foreground away from target.
    outside = (alpha * (1 - F.max_pool2d(target, 7, 1, 3))).mean()
    total = global_error + 2.0 * fg + 0.25 * bce + 0.2 * dice + 0.8 * center + 0.5 * outside
    return total, {'global': global_error.detach(), 'foreground': fg.detach(),
                   'bce': bce.detach(), 'dice': dice.detach(), 'center': center.detach()}


def smoke(model, device):
    model.eval()
    img = torch.rand(2, 3, 96, 128, device=device)
    pose = torch.tensor([[0., 0., 0.], [0.2, -0.1, 0.7]], device=device)
    with torch.no_grad():
        (out, bg, alpha, xy), _ = model(img, pose)
        assert out.shape == bg.shape == img.shape
        assert alpha.shape == (2, 1, 96, 128)
        assert xy.shape == (2, 2)
        _, app = model.encode(img)
        rotated = pose.clone()
        rotated[:, 2] += math.pi / 2
        diff = (model.decode(rotated, app) - model.decode(pose, app)).abs().mean().item()
        assert diff > 1e-6, 'No theta response'
        print(f'Smoke test OK: image={tuple(out.shape)}, alpha={tuple(alpha.shape)}, theta90_MAE={diff:.6f}', flush=True)
    model.train()
    loss, _ = loss_fn(model, img, pose)
    loss.backward()
    assert model.sprite.logits.grad is not None
    assert all(p.grad is None for p in model.background.parameters())
    print('Gradient test OK: sprite trainable, background frozen', flush=True)
    model.zero_grad(set_to_none=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--split', type=Path, default=SPLIT)
    p.add_argument('--v1', type=Path, default=CKPT)
    p.add_argument('--v2', type=Path, default=V2_CKPT)
    p.add_argument('--v21', type=Path, default=V21_OUT / 'v2_1_best.pt')
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_hybrid(device, args.v1, args.v2, args.v21)
    smoke(model, device)
    if args.smoke_test:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.data) as data, np.load(args.split) as split:
        train = Lunar(data, split['train'])
        val = Lunar(data, split['val'])
    loaders = {'train': DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True),
               'val': DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    history, best = [], float('inf')
    for epoch in range(1, args.epochs + 1):
        scores = {}
        for phase, loader in loaders.items():
            model.train(phase == 'train')
            total, count = 0., 0
            for image, state in loader:
                image, state = image.to(device, non_blocking=True), state.to(device, non_blocking=True)
                with torch.set_grad_enabled(phase == 'train'):
                    loss, _ = loss_fn(model, image, state)
                    if phase == 'train':
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                total += loss.item() * len(image)
                count += len(image)
            scores[phase] = total / count
        history.append({'epoch': epoch, **scores})
        print(f'Epoch {epoch:02d}/{args.epochs} train={scores["train"]:.6f} val={scores["val"]:.6f}', flush=True)
        if scores['val'] < best:
            best = scores['val']
            torch.save({'architecture': 'PoseAEV23', 'epoch': epoch,
                        'model_state_dict': model.state_dict(), 'val_loss': best,
                        'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       args.out / 'v2_3_best.pt')
        (args.out / 'history.json').write_text(json.dumps(history, indent=2))
    print(f'Finished. Best val={best:.6f}. Checkpoint: {args.out / "v2_3_best.pt"}', flush=True)
    print('Compare full-image MSE, foreground MAE, alpha IoU and controlled rotation before drawing conclusions.', flush=True)


if __name__ == '__main__':
    main()
