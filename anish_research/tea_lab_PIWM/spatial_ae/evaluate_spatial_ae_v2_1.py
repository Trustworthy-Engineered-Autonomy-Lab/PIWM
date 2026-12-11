#!/usr/bin/env python3
"""Compare frozen Lunar Spatial AE V1, V2 and V2.1 on identical validation images."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE / 'spatial_ae', HERE.parent / 'spatial_ae'):
    if (candidate / 'train_lander_spatial_ae_v2_1.py').exists():
        sys.path.insert(0, str(candidate))
        break
from train_lander_spatial_ae_v2_1 import create_model, purple_mask, DATA, SPLIT, CKPT, V2_CKPT, OUT
from train_lander_spatial_ae_v2 import PoseAEV2
from train_lander_spatial_ae import SpatialLanderAE


def load_models(device, v1_path, v2_path, v21_path):
    v1_data = torch.load(v1_path, map_location='cpu', weights_only=False)
    channels = v1_data['model_state_dict']['appearance_head.weight'].shape[0]
    v1 = SpatialLanderAE(channels)
    v1.load_state_dict(v1_data['model_state_dict'], strict=True)
    v1 = v1.to(device).eval()
    v2_data = torch.load(v2_path, map_location='cpu', weights_only=False)
    v2 = PoseAEV2(v1)
    v2.load_state_dict(v2_data['model_state_dict'], strict=True)
    v2 = v2.to(device).eval()
    v21 = create_model(device, v1_path, v2_path)
    v21_data = torch.load(v21_path, map_location='cpu', weights_only=False)
    if v21_data.get('architecture') != 'PoseAEV21':
        raise ValueError('V2.1 checkpoint architecture mismatch')
    v21.load_state_dict(v21_data['model_state_dict'], strict=True)
    return {'V1': v1, 'V2': v2, 'V2.1': v21.to(device).eval()}, v21_data


def batch_images(data, ids, device):
    frames = data['frame'][ids]
    if frames.shape[-1] == 3:
        frames = np.transpose(frames, (0, 3, 1, 2))
    images = torch.as_tensor(np.array(frames, copy=True), device=device, dtype=torch.float32)
    if images.max().item() > 1.0:
        images = images / 255.0
    states = torch.as_tensor(np.array(data['state'][ids, :3], copy=True), device=device, dtype=torch.float32)
    return images, states


def predict(model, name, images, states):
    if name == 'V1':
        output, _ = model(images)
        return output, None, None
    (output, bg, alpha, xy), _ = model(images, states)
    return output, bg, alpha


def accumulate(stats, key, values):
    stats.setdefault(key, []).extend(values.detach().cpu().flatten().tolist())


def save_grid(path, images, states, models, count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = min(count, len(images))
    labels = ['Original', 'V1', 'V2', 'V2.1', 'V2.1 alpha', 'V2.1 θ -90°', 'V2.1 θ +90°']
    with torch.no_grad():
        outputs = {name: predict(model, name, images[:n], states[:n])[0] for name, model in models.items()}
        model = models['V2.1']
        _, appearance = model.encode(images[:n])
        left = states[:n].clone()
        right = states[:n].clone()
        left[:, 2] -= math.pi / 2
        right[:, 2] += math.pi / 2
        minus = model.decode(left, appearance)
        plus = model.decode(right, appearance)
        _, _, alpha = predict(model, 'V2.1', images[:n], states[:n])
    panels = [images[:n], outputs['V1'], outputs['V2'], outputs['V2.1'], alpha.repeat(1,3,1,1), minus, plus]
    fig, axes = plt.subplots(n, len(labels), figsize=(len(labels)*2.65, n*2.25), squeeze=False)
    for row in range(n):
        for col, label in enumerate(labels):
            axes[row, col].imshow(panels[col][row].detach().cpu().permute(1,2,0).clamp(0,1).numpy())
            axes[row, col].axis('off')
            if row == 0:
                axes[row, col].set_title(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--split', type=Path, default=SPLIT)
    parser.add_argument('--v1', type=Path, default=CKPT)
    parser.add_argument('--v2', type=Path, default=V2_CKPT)
    parser.add_argument('--v21', type=Path, default=OUT / 'v2_1_best.pt')
    parser.add_argument('--out', type=Path, default=OUT / 'evaluation')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--grid-count', type=int, default=12)
    parser.add_argument('--max-samples', type=int, default=0, help='0 means all 3077 validation frames')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models, checkpoint = load_models(device, args.v1, args.v2, args.v21)
    stats = {name: {} for name in models}
    with np.load(args.data) as data, np.load(args.split) as split, torch.no_grad():
        ids = split['val']
        if args.max_samples > 0:
            ids = ids[:args.max_samples]
        first_images = first_states = None
        for offset in range(0, len(ids), args.batch_size):
            images, states = batch_images(data, ids[offset:offset+args.batch_size], device)
            if first_images is None:
                first_images = images[:args.grid_count].clone()
                first_states = states[:args.grid_count].clone()
            mask = purple_mask(images)
            mask_area = mask.sum(dim=(1,2,3))
            valid = mask_area > 2
            for name, model in models.items():
                recon, bg, alpha = predict(model, name, images, states)
                accumulate(stats[name], 'full_mse', ((recon-images)**2).mean(dim=(1,2,3)))
                if valid.any():
                    foreground = (((recon-images).abs()*mask).sum(dim=(1,2,3)) /
                                  (3*mask_area).clamp_min(1))
                    accumulate(stats[name], 'purple_foreground_mae', foreground[valid])
                if alpha is not None:
                    binary = alpha > 0.5
                    target = mask > 0.5
                    intersection = (binary & target).sum(dim=(1,2,3)).float()
                    union = (binary | target).sum(dim=(1,2,3)).float()
                    iou = intersection / union.clamp_min(1)
                    if valid.any():
                        accumulate(stats[name], 'alpha_mask_iou', iou[valid])
                    _, appearance = model.encode(images)
                    plus_state = states.clone()
                    plus_state[:,2] += math.pi/2
                    changed = model.decode(plus_state, appearance)
                    accumulate(stats[name], 'theta_plus90_full_image_mae',
                               (changed-recon).abs().mean(dim=(1,2,3)))
                    # Foreground-only theta effect (not a rotation correctness score).
                    accumulate(stats[name], 'theta_plus90_change_on_gt_purple',
                               ((changed-recon).abs()*mask).sum(dim=(1,2,3)) /
                               (3*mask_area).clamp_min(1))
            print(f'Validated {min(offset+args.batch_size,len(ids))}/{len(ids)}', flush=True)
        save_grid(args.out / 'comparison_and_theta.png', first_images, first_states, models, args.grid_count)
    report = {'validation_samples': int(len(ids)), 'v21_checkpoint_epoch': checkpoint.get('epoch'),
              'notes': ['All models use the same validation split.',
                        'V2/V2.1 use ground-truth pose for reconstruction; V1 uses encoded pose.',
                        'Purple-mask MAE measures only detected purple pixels, not all lander parts.',
                        'Theta intervention magnitude does not prove geometrically correct rotation.'],
              'models': {name: {key: {'mean': float(np.mean(vals)), 'count': len(vals)}
                                for key, vals in measures.items() if vals}
                         for name, measures in stats.items()}}
    (args.out / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print(f'Images: {args.out / "comparison_and_theta.png"}', flush=True)
    print(f'Metrics: {args.out / "metrics.json"}', flush=True)

if __name__ == '__main__':
    main()
