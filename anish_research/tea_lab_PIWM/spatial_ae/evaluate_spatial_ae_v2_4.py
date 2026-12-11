#!/usr/bin/env python3
"""Read-only, matched validation comparison of Lunar Spatial AE V2.3 vs V2.4.

Uses the same GT pose and indices for both. Color-derived purple masks are
imperfect foreground proxies, not true segmentation. Rotation magnitude alone
cannot establish physically correct rotation.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate_spatial_ae_v2_1 import load_models, batch_images, accumulate
from train_lander_spatial_ae_v2_1 import DATA, SPLIT, CKPT, V2_CKPT, OUT as V21_OUT, purple_mask
from train_lander_spatial_ae_v2_3 import OUT as V23_OUT
from train_lander_spatial_ae_v2_4 import OUT as V24_OUT


def centroid(mask):
    n, _, h, w = mask.shape
    ys = torch.linspace(-1 + 1/h, 1 - 1/h, h, device=mask.device, dtype=mask.dtype)
    xs = torch.linspace(-1 + 1/w, 1 - 1/w, w, device=mask.device, dtype=mask.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    mass = mask.sum((1, 2, 3))
    cx = (mask[:, 0] * xx).sum((1, 2)) / mass.clamp_min(1e-8)
    cy = (mask[:, 0] * yy).sum((1, 2)) / mass.clamp_min(1e-8)
    return torch.stack((cx, cy), 1), mass


def load_checkpoint(model, path, expected):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('architecture') != expected:
        raise ValueError(f'{path}: expected {expected}, got {checkpoint.get("architecture")}')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return checkpoint


def render_grid(path, images, states, models):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(images)
    panels = [images]
    labels = ['Original']
    for name, model in models.items():
        pose, app = model.encode(images)
        recon, bg, alpha, xy = model.decode(states, app, return_parts=True)
        pred_recon = model.decode(pose, app)
        panels.extend([recon, pred_recon, alpha.repeat(1, 3, 1, 1)])
        labels.extend([f'{name} GT pose', f'{name} predicted pose', f'{name} alpha'])
        for angle, label in [(-math.pi/2, '-90°'), (math.pi/2, '+90°')]:
            modified = states.clone()
            modified[:, 2] += angle
            panels.append(model.decode(modified, app))
            labels.append(f'{name} {label}')
    fig, axes = plt.subplots(n, len(panels), figsize=(2.4*len(panels), 2.2*n), squeeze=False)
    for i in range(n):
        for j, panel in enumerate(panels):
            axes[i, j].imshow(panel[i].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy())
            axes[i, j].axis('off')
            if i == 0:
                axes[i, j].set_title(labels[j], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--split', type=Path, default=SPLIT)
    parser.add_argument('--v1', type=Path, default=CKPT)
    parser.add_argument('--v2', type=Path, default=V2_CKPT)
    parser.add_argument('--v21', type=Path, default=V21_OUT / 'v2_1_best.pt')
    parser.add_argument('--v23', type=Path, default=V23_OUT / 'v2_3_best.pt')
    parser.add_argument('--v24', type=Path, default=V24_OUT / 'v2_4_best.pt')
    parser.add_argument('--out', type=Path, default=V24_OUT / 'evaluation')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--grid-count', type=int, default=10)
    parser.add_argument('--max-samples', type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base, _ = load_models(device, args.v1, args.v2, args.v21)
    v23 = copy.deepcopy(base['V2.1'])
    v24 = copy.deepcopy(base['V2.1'])
    ck23 = load_checkpoint(v23, args.v23, 'PoseAEV23')
    ck24 = load_checkpoint(v24, args.v24, 'PoseAEV24')
    models = {'V2.3': v23.eval(), 'V2.4': v24.eval()}
    stats = {name: {} for name in models}
    first_images = first_states = None
    with np.load(args.data) as data, np.load(args.split) as split, torch.inference_mode():
        ids = split['val']
        if args.max_samples > 0:
            ids = ids[:args.max_samples]
        for start in range(0, len(ids), args.batch_size):
            images, states = batch_images(data, ids[start:start + args.batch_size], device)
            if first_images is None:
                first_images = images[:args.grid_count].clone()
                first_states = states[:args.grid_count].clone()
            mask = purple_mask(images)
            target_center, target_mass = centroid(mask)
            valid = target_mass > 2
            for name, model in models.items():
                pred_pose, app = model.encode(images)
                recon, bg, alpha, xy = model.decode(states, app, return_parts=True)
                pred_recon = model.decode(pred_pose, app)
                accumulate(stats[name], 'full_mse_gt_pose', ((recon-images)**2).mean((1,2,3)))
                accumulate(stats[name], 'full_mse_predicted_pose', ((pred_recon-images)**2).mean((1,2,3)))
                if valid.any():
                    foreground = ((recon-images).abs()*mask).sum((1,2,3)) / (3*target_mass).clamp_min(1)
                    accumulate(stats[name], 'purple_foreground_mae', foreground[valid])
                    pm, gm = alpha > 0.5, mask > 0.5
                    intersection = (pm & gm).sum((1,2,3)).float()
                    union = (pm | gm).sum((1,2,3)).float()
                    accumulate(stats[name], 'alpha_proxy_iou', (intersection/union.clamp_min(1))[valid])
                    alpha_center, alpha_mass = centroid(alpha)
                    centroid_valid = valid & (alpha_mass >= 1)
                    center_error = torch.linalg.vector_norm(alpha_center-target_center, dim=1)
                    accumulate(stats[name], 'alpha_vs_purple_centroid_error_normalized', center_error[centroid_valid])
                    xy_error = torch.linalg.vector_norm(xy-target_center, dim=1)
                    accumulate(stats[name], 'xy_vs_purple_centroid_error_normalized', xy_error[valid])
                accumulate(stats[name], 'alpha_area_fraction', alpha.mean((1,2,3)))
                shifted = states.clone()
                shifted[:,2] += math.pi/2
                plus, plus_bg, plus_alpha, _ = model.decode(shifted, app, return_parts=True)
                alpha_area = alpha.sum((1,2,3))
                area_change = (plus_alpha.sum((1,2,3))-alpha_area).abs()/alpha_area.clamp_min(1e-8)
                accumulate(stats[name], 'theta_plus90_alpha_area_relative_change', area_change)
                accumulate(stats[name], 'theta_plus90_full_image_mae', (plus-recon).abs().mean((1,2,3)))
                accumulate(stats[name], 'theta_plus90_background_mae', (plus_bg-bg).abs().mean((1,2,3)))
            print(f'Validated {min(start+args.batch_size,len(ids))}/{len(ids)}', flush=True)
        if first_images is not None:
            render_grid(args.out/'comparison_and_theta.png', first_images, first_states, models)
    report = {
        'validation_samples': int(len(ids)),
        'checkpoint_epochs': {'V2.3': ck23.get('epoch'), 'V2.4': ck24.get('epoch')},
        'notes': [
            'GT-pose and predicted-pose reconstruction reported separately.',
            'Purple mask is a color-derived proxy, not full lander segmentation; excludes legs.',
            'Alpha IoU and centroid errors are proxy measures, not ground-truth geometry.',
            'Rotation area consistency does not establish physical rotation accuracy.',
            'All comparisons use the same validation indices.'
        ],
        'models': {name: {metric: {'mean': float(np.mean(values)), 'count': len(values)}
                          for metric, values in model_stats.items()}
                   for name, model_stats in stats.items()}
    }
    path = args.out/'metrics.json'
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print('Image:', args.out/'comparison_and_theta.png', flush=True)


if __name__ == '__main__':
    main()
