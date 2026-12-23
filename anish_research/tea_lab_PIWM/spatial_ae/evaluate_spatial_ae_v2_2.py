#!/usr/bin/env python3
"""Zero-training V2.2 test: frozen V2 background/placement + V2.1 canonical sprite."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate_spatial_ae_v2_1 import load_models, batch_images, predict, accumulate, save_grid
from train_lander_spatial_ae_v2_1 import DATA, SPLIT, CKPT, V2_CKPT, OUT, purple_mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--split', type=Path, default=SPLIT)
    p.add_argument('--v1', type=Path, default=CKPT)
    p.add_argument('--v2', type=Path, default=V2_CKPT)
    p.add_argument('--v21', type=Path, default=OUT / 'v2_1_best.pt')
    p.add_argument('--out', type=Path, default=OUT.parent / 'spatial_ae_v2_2' / 'evaluation')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--grid-count', type=int, default=12)
    p.add_argument('--max-samples', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models, _ = load_models(device, args.v1, args.v2, args.v21)
    hybrid = copy.deepcopy(models['V2.1'])
    hybrid.background.load_state_dict(models['V2'].background.state_dict())
    hybrid.xy_to_screen.load_state_dict(models['V2'].xy_to_screen.state_dict())
    # Preserve V2.1 sprite and angular calibration; test this composition without training.
    hybrid.eval()
    models = {'V2': models['V2'], 'V2.1': models['V2.1'], 'V2.2 hybrid': hybrid}
    stats = {name: {} for name in models}
    with np.load(args.data) as data, np.load(args.split) as split, torch.no_grad():
        ids = split['val']
        if args.max_samples:
            ids = ids[:args.max_samples]
        first_images = first_states = None
        for start in range(0, len(ids), args.batch_size):
            images, states = batch_images(data, ids[start:start+args.batch_size], device)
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
                    pred_mask = alpha > 0.5
                    target = mask > 0.5
                    iou = (pred_mask & target).sum((1,2,3)).float() / (pred_mask | target).sum((1,2,3)).clamp_min(1)
                    accumulate(stats[name], 'alpha_mask_iou', iou[valid])
                _, app = model.encode(images)
                rotated = states.clone()
                rotated[:,2] += math.pi/2
                plus = model.decode(rotated, app)
                accumulate(stats[name], 'theta_plus90_full_image_mae', (plus-recon).abs().mean((1,2,3)))
            print(f'Validated {min(start+args.batch_size,len(ids))}/{len(ids)}', flush=True)
        # The inherited save_grid expects V1 and specific names; use custom grid.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        n = min(args.grid_count, len(first_images))
        panels = [first_images[:n]]
        labels = ['Original']
        for name, model in models.items():
            recon, _, _ = predict(model, name, first_images[:n], first_states[:n])
            panels.append(recon)
            labels.append(name)
        _, app = hybrid.encode(first_images[:n])
        for delta, label in [(-math.pi/2,'V2.2 -90°'),(math.pi/2,'V2.2 +90°')]:
            pose = first_states[:n].clone()
            pose[:,2] += delta
            panels.append(hybrid.decode(pose, app))
            labels.append(label)
        fig, axes = plt.subplots(n,len(panels),figsize=(len(panels)*2.6,n*2.2),squeeze=False)
        for i in range(n):
            for j in range(len(panels)):
                axes[i,j].imshow(panels[j][i].detach().cpu().permute(1,2,0).clamp(0,1).numpy())
                axes[i,j].axis('off')
                if i == 0: axes[i,j].set_title(labels[j],fontsize=10)
        fig.tight_layout()
        fig.savefig(args.out/'comparison_and_theta.png',dpi=150,bbox_inches='tight')
        plt.close(fig)
    report = {'validation_samples':len(ids),'experiment':'zero-training hybrid: V2 background and xy_to_screen, V2.1 sprite and theta calibration', 'notes':['Ground-truth pose used for all reconstructions.','Purple mask covers only color-detected pixels.','Theta output change is not proof of correct rigid rotation.'], 'models':{name:{k:{'mean':float(np.mean(v)),'count':len(v)} for k,v in metrics.items()} for name,metrics in stats.items()}}
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    print('Image:',args.out/'comparison_and_theta.png',flush=True)

if __name__ == '__main__':
    main()
