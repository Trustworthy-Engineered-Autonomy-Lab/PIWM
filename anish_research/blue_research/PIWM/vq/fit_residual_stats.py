"""
Fits mean and std of the residual r = wm.residual(codes) over a batch of real
training images, for use with --residual_mean/--residual_std/--lambda_mahal in
solution1_extrinsic_discrete_guidedM.py.

Usage:
    python fit_residual_stats.py \
        --vq_checkpoint outputs/vq/best_model.pth \
        --ep_checkpoint outputs/ep/best_physical_encoder.pth \
        --dp_checkpoint outputs/dp/best_physical_decoder.pth \
        --dynamics_checkpoint outputs/dynamics/best.pt \
        --train_dir ../dynamic/data/lunar/lunar_discrete/train \
        --out_dir outputs/dp \
        --max_files 200
"""
import argparse
import glob
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, './')
sys.path.insert(0, '../../LSGM')
sys.path.insert(0, '../in-conti')
sys.path.insert(0, '../dynamic')
sys.path.insert(0, './')

# reuse the exact same wrapper the guided script uses, so wm.residual(...) is identical
from solution1_extrinsic_discrete_guidedM import DiscreteWM


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f'Using device: {device}')

    wm = DiscreteWM(args.vq_checkpoint, args.ep_checkpoint, args.dp_checkpoint,
                    args.dynamics_checkpoint, device)
    print(f'Discrete WM loaded. residual width (d_res) = {wm.d_res}')

    files = sorted(glob.glob(f'{args.train_dir}/**/*.npz', recursive=True))[:args.max_files]
    print(f'Fitting residual stats over {len(files)} trajectory files...')

    all_r = []
    for f in tqdm(files):
        d = np.load(f, allow_pickle=False)
        images = d['image']
        if images.ndim == 4 and images.shape[-1] in (1, 3):
            images_nchw = images.transpose(0, 3, 1, 2)
        else:
            images_nchw = images

        # sample a handful of frames per file rather than every frame, to keep this fast
        idxs = np.linspace(0, len(images_nchw) - 1, min(args.frames_per_file, len(images_nchw))).astype(int)
        for i in idxs:
            codes = wm.encode(images_nchw[i:i + 1])
            r = wm.residual(codes)              # (1, d_res)
            all_r.append(r.detach().cpu().numpy()[0])

    all_r = np.stack(all_r, axis=0)             # (N, d_res)
    print(f'Collected {all_r.shape[0]} residual samples, width {all_r.shape[1]}')

    r_mean = all_r.mean(axis=0).astype(np.float32)
    r_std = all_r.std(axis=0).astype(np.float32)

    print(f'mean range: [{r_mean.min():.4f}, {r_mean.max():.4f}]')
    print(f'std  range: [{r_std.min():.4f}, {r_std.max():.4f}]')
    if (r_std < 1e-6).any():
        print(f'WARNING: {int((r_std < 1e-6).sum())} dims have near-zero std -- '
              f'these will blow up in the Mahalanobis division. Consider a larger --frames_per_file '
              f'or --max_files, or the eps clamp in mahalanobis_diag will handle it but check these dims.')

    import os
    os.makedirs(args.out_dir, exist_ok=True)
    mean_path = f'{args.out_dir}/r_mean.npy'
    std_path = f'{args.out_dir}/r_std.npy'
    np.save(mean_path, r_mean)
    np.save(std_path, r_std)
    print(f'\nSaved: {mean_path}')
    print(f'Saved: {std_path}')
    print(f'\nUse these with:')
    print(f'  --residual_mean {mean_path} --residual_std {std_path} --lambda_mahal <value>')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Fit residual mean/std for Mahalanobis guidance')
    p.add_argument('--vq_checkpoint', required=True)
    p.add_argument('--ep_checkpoint', required=True)
    p.add_argument('--dp_checkpoint', required=True)
    p.add_argument('--dynamics_checkpoint', required=True)
    p.add_argument('--train_dir', required=True, help='directory of real training .npz trajectories')
    p.add_argument('--out_dir', default='outputs/dp', help='where to save r_mean.npy / r_std.npy')
    p.add_argument('--max_files', type=int, default=200)
    p.add_argument('--frames_per_file', type=int, default=20,
                   help='frames sampled per trajectory file (evenly spaced)')
    p.add_argument('--cpu', action='store_true')
    main(p.parse_args())
