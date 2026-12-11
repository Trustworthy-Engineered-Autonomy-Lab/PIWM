#!/usr/bin/env python3
"""Evaluate V2, V2.1, V2.2 hybrid and trained V2.3 on the same Lunar validation split.

All pose-conditioned reconstructions use GT pose; purple mask is an imperfect proxy.
No training and no checkpoint writes.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate_spatial_ae_v2_1 import load_models, batch_images, predict, accumulate
from train_lander_spatial_ae_v2_1 import DATA, SPLIT, CKPT, V2_CKPT, OUT as V21_OUT, purple_mask
from train_lander_spatial_ae_v2_3 import OUT as V23_OUT


def summarize(stats):
    return {name: {metric: {'mean': float(np.mean(values)), 'count': len(values)}
                   for metric, values in measurements.items()}
            for name, measurements in stats.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--split', type=Path, default=SPLIT)
    p.add_argument('--v1', type=Path, default=CKPT)
    p.add_argument('--v2', type=Path, default=V2_CKPT)
    p.add_argument('--v21', type=Path, default=V21_OUT / 'v2_1_best.pt')
    p.add_argument('--v23', type=Path, default=V23_OUT / 'v2_3_best.pt')
    p.add_argument('--out', type=Path, default=V23_OUT / 'evaluation')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--grid-count', type=int, default=12)
    p.add_argument('--max-samples', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaded, _ = load_models(device, args.v1, args.v2, args.v21)
    v22 = copy.deepcopy(loaded['V2.1'])
    v22.background.load_state_dict(loaded['V2'].background.state_dict())
    v22.xy_to_screen.load_state_dict(loaded['V2'].xy_to_screen.state_dict())
    v23 = copy.deepcopy(loaded['V2.1'])
    ckpt = torch.load(args.v23, map_location='cpu', weights_only=False)
    if ckpt.get('architecture') != 'PoseAEV23':
        raise ValueError(f"Unexpected V2.3 checkpoint architecture: {ckpt.get('architecture')}")
    v23.load_state_dict(ckpt['model_state_dict'], strict=True)
    models = {'V2': loaded['V2'], 'V2.1': loaded['V2.1'],
              'V2.2 hybrid': v22, 'V2.3': v23}
    for model in models.values():
        model.eval()
    stats = {name: {} for name in models}
    first_images = first_states = None
    with np.load(args.data) as data, np.load(args.split) as split, torch.no_grad():
        ids = split['val']
        if args.max_samples > 0:
            ids = ids[:args.max_samples]
        for start in range(0, len(ids), args.batch_size):
            images, states = batch_images(data, ids[start:start + args.batch_size], device)
            if first_images is None:
                first_images = images[:args.grid_count].clone()
                first_states = states[:args.grid_count].clone()
            mask = purple_mask(images)
            area = mask.sum((1, 2, 3))
            valid = area > 2
            for name, model in models.items():
                recon, bg, alpha = predict(model, name, images, states)
                accumulate(stats[name], 'full_mse', ((recon-images)**2).mean((1,2,3)))
                if valid.any():
                    fg = ((recon-images).abs()*mask).sum((1,2,3))/(3*area).clamp_min(1)
                    accumulate(stats[name], 'purple_foreground_mae', fg[valid])
                    pm = alpha > 0.5
                    gm = mask > 0.5
                    iou = (pm & gm).sum((1,2,3)).float()/(pm | gm).sum((1,2,3)).clamp_min(1)
                    accumulate(stats[name], 'alpha_mask_iou', iou[valid])
                _, app = model.encode(images)
                shifted = states.clone()
                shifted[:,2] += math.pi/2
                plus, plus_bg, plus_alpha, _ = model.decode(shifted, app, return_parts=True)
                accumulate(stats[name], 'theta_plus90_full_image_mae', (plus-recon).abs().mean((1,2,3)))
                accumulate(stats[name], 'theta_plus90_alpha_mae', (plus_alpha-alpha).abs().mean((1,2,3)))
                accumulate(stats[name], 'theta_plus90_background_mae', (plus_bg-bg).abs().mean((1,2,3)))
            print(f'Validated {min(start+args.batch_size,len(ids))}/{len(ids)}', flush=True)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        n = min(args.grid_count, len(first_images))
        panels = [first_images[:n]]
        labels = ['Original']
        for name, model in models.items():
            panels.append(predict(model, name, first_images[:n], first_states[:n])[0])
            labels.append(name)
        _, app = v23.encode(first_images[:n])
        for angle, label in [(-math.pi/2,'V2.3 -90°'),(math.pi/2,'V2.3 +90°')]:
            pose = first_states[:n].clone()
            pose[:,2] += angle
            panels.append(v23.decode(pose, app))
            labels.append(label)
        panels.append(predict(v23,'V2.3',first_images[:n],first_states[:n])[2].repeat(1,3,1,1))
        labels.append('V2.3 alpha')
        fig, axes = plt.subplots(n, len(panels), figsize=(len(panels)*2.5,n*2.2),squeeze=False)
        for i in range(n):
            for j, panel in enumerate(panels):
                axes[i,j].imshow(panel[i].detach().cpu().permute(1,2,0).clamp(0,1).numpy())
                axes[i,j].axis('off')
                if i == 0:
                    axes[i,j].set_title(labels[j],fontsize=9)
        fig.tight_layout()
        fig.savefig(args.out/'comparison_and_theta.png',dpi=150,bbox_inches='tight')
        plt.close(fig)
    report = {
        'validation_samples': int(len(ids)),
        'v23_checkpoint_epoch': ckpt.get('epoch'),
        'notes': [
            'All models use identical validation indices and ground-truth pose.',
            'Purple foreground mask detects only selected purple pixels, not all lander geometry.',
            'Alpha IoU is against a color-based proxy mask, not ground-truth segmentation.',
            'Theta intervention magnitude is not evidence of geometrically correct rotation.',
            'Background MAE under theta change should be zero for this architecture.'
        ],
        'models': summarize(stats)
    }
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    print('Image:',args.out/'comparison_and_theta.png',flush=True)


if __name__ == '__main__':
    main()
