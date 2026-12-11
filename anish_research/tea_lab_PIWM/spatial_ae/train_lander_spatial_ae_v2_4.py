
#!/usr/bin/env python3
"""V2.4: foreground-centroid alignment fine-tune from V2.3.

Same PoseAEV21 model structure, no architecture changes. Frozen encoder/background.
Purple masks are noisy proxies, not segmentation ground truth.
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
from train_lander_spatial_ae_v2_1 import create_model, V2_CKPT
from train_lander_spatial_ae_v2_3 import OUT as V23_OUT

OUT = BASE / 'spatial_ae_v2_4'


def load_v23(device, v1, v2, v23):
    model = create_model(device, v1, v2)
    checkpoint = torch.load(v23, map_location='cpu', weights_only=False)
    if checkpoint.get('architecture') != 'PoseAEV23':
        raise ValueError('Expected PoseAEV23 checkpoint')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.sprite.logits.requires_grad_(True)
    for p in model.xy_to_screen.parameters():
        p.requires_grad_(True)
    model.theta_bias.requires_grad_(True)
    if abs(float(model.theta_sign.detach().cpu()) - 1) > 1e-5:
        raise ValueError('Expected fixed theta_sign=1')
    return model


def center_of_mass(mask):
    n, _, h, w = mask.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1 + 1/h, 1 - 1/h, h, device=mask.device, dtype=mask.dtype),
        torch.linspace(-1 + 1/w, 1 - 1/w, w, device=mask.device, dtype=mask.dtype),
        indexing='ij')
    mass = mask.sum((1, 2, 3))
    center = torch.stack(((mask[:, 0] * xx).sum((1, 2)),
                          (mask[:, 0] * yy).sum((1, 2))), dim=1)
    return center / mass.clamp_min(1e-6)[:, None], mass


def objective(model, image, state, initial):
    (out, bg, alpha, xy), _ = model(image, state)
    target = purple_mask(image)
    region = F.max_pool2d(target, 5, 1, 2)
    abs_err = (out - image).abs()
    global_mae = abs_err.mean()
    foreground_mae = (abs_err * region).sum() / (3 * region.sum()).clamp_min(1)

    # Soft silhouette supervision: proxy is not full lander segmentation.
    intersection = (alpha * target).sum((1, 2, 3))
    dice = 1 - ((2 * intersection + 1) / (alpha.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)).mean()
    outside = (alpha * (1 - F.max_pool2d(target, 9, 1, 4))).mean()

    # Key change from V2.3: supervise actual rendered alpha centroid, not xy.
    alpha_center, alpha_mass = center_of_mass(alpha)
    target_center, target_mass = center_of_mass(target)
    valid = (target_mass >= 3) & (alpha_mass >= 1)
    centroid = F.smooth_l1_loss(alpha_center[valid], target_center[valid], reduction='mean') if valid.any() else alpha.sum() * 0

    # Anchor parameters to V2.3 to reduce catastrophic geometry drift.
    anchor = ((model.sprite.logits - initial['sprite.logits']) ** 2).mean()
    anchor = anchor + ((model.xy_to_screen.weight - initial['xy_to_screen.weight']) ** 2).mean()
    anchor = anchor + ((model.xy_to_screen.bias - initial['xy_to_screen.bias']) ** 2).mean()
    anchor = anchor + (model.theta_bias - initial['theta_bias']).square()

    # Avoid optimizing directly for proxy-mask equality; geometry has missing legs.
    loss = global_mae + 2.0 * foreground_mae + 0.2 * dice + 0.5 * outside + 1.5 * centroid + 0.1 * anchor
    terms = {'global_mae': global_mae, 'foreground_mae': foreground_mae,
             'dice': dice, 'centroid': centroid, 'outside': outside, 'anchor': anchor}
    return loss, {k: float(v.detach()) for k, v in terms.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--split', type=Path, default=SPLIT)
    p.add_argument('--v1', type=Path, default=CKPT)
    p.add_argument('--v2', type=Path, default=V2_CKPT)
    p.add_argument('--v23', type=Path, default=V23_OUT / 'v2_3_best.pt')
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_v23(device, args.v1, args.v2, args.v23)

    initial = {k: v.detach().clone() for k, v in model.state_dict().items() if k in
               ('sprite.logits', 'xy_to_screen.weight', 'xy_to_screen.bias', 'theta_bias')}
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 4, f'Unexpected trainable tensors: {len(trainable)}'

    with np.load(args.data) as data, np.load(args.split) as split:
        train = Lunar(data, split['train'])
        val = Lunar(data, split['val'])

    loaders = {
        'train': DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True),
        'val': DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True),
    }

    # Smoke check on real data, including gradient propagation.
    image, state = next(iter(loaders['train']))
    image, state = image[:2].to(device), state[:2].to(device)
    model.zero_grad(set_to_none=True)
    smoke_loss, _ = objective(model, image, state, initial)
    smoke_loss.backward()
    assert torch.isfinite(smoke_loss)
    assert model.sprite.logits.grad is not None and torch.isfinite(model.sprite.logits.grad).all()
    assert model.xy_to_screen.weight.grad is not None and torch.isfinite(model.xy_to_screen.weight.grad).all()
    assert all(p.grad is None for p in model.background.parameters())
    model.zero_grad(set_to_none=True)
    print(f'Smoke/gradient test OK, loss={smoke_loss.item():.6f}, trainable_tensors={len(trainable)}', flush=True)

    if args.smoke_test:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0)
    history, best = [], float('inf')

    for epoch in range(1, args.epochs + 1):
        scores = {}
        for phase, loader in loaders.items():
            model.train(phase == 'train')
            total, count = 0.0, 0
            for image, state in loader:
                image, state = image.to(device, non_blocking=True), state.to(device, non_blocking=True)
                with torch.set_grad_enabled(phase == 'train'):
                    loss, _ = objective(model, image, state, initial)
                    if phase == 'train':
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        optimizer.step()
                total += loss.item() * len(image)
                count += len(image)
            scores[phase] = total / count

        history.append({'epoch': epoch, **scores})
        print(f'Epoch {epoch:02d}/{args.epochs} train={scores["train"]:.6f} val={scores["val"]:.6f}', flush=True)
        if scores['val'] < best:
            best = scores['val']
            torch.save({'architecture': 'PoseAEV24', 'epoch': epoch,
                        'parent_checkpoint': str(args.v23), 'model_state_dict': model.state_dict(),
                        'val_loss': best,
                        'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       args.out / 'v2_4_best.pt')
        (args.out / 'history.json').write_text(json.dumps(history, indent=2))

    print(f'Finished. Best val={best:.6f}. Checkpoint: {args.out / "v2_4_best.pt"}', flush=True)
    print('Next: compare V2.4 to V2.3 on held-out MSE, proxy IoU and actual alpha centroid error.', flush=True)


if __name__ == '__main__':
    main()
