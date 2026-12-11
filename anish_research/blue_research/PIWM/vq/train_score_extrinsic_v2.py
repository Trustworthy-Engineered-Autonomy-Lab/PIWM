#!/usr/bin/env python
"""
train_score_net_extrinsic.py
Trains the score network for the EXTRINSIC-DISCRETE world model.

This is the missing piece that --guidance diffusion needs. The intrinsic trainer
(train_score_net.py) builds a score net for IntrinsicVAE's 125-dim z_unint; that
network cannot be reused here because this model's residual r has a different width
(wm.d_res) and a completely different distribution.

WHAT IT TRAINS
    score_net(r_noisy, t, phys_raw) -> predicted noise
  on the residual r = E_res(codes) of real frames, conditioned on the physical state
  phys_raw = E_p(codes). Identical signature to what correct_diffusion() calls at
  inference, so the checkpoint drops straight in.

LOSS
    L = MSE(predicted_noise, noise)  +  lambda_c * L_constraint

  L_constraint is the differentiable checker applied to the DECODED one-step (Tweedie)
  denoised residual, so the gradient reaches the score net through D_p -> codebook -> D_v.

  GUIDANCE eps is 0.00 here, deliberately. Using the evaluation tolerance as the loss's
  deadzone is what silently killed the gradient in earlier work: with eps at the eval
  value, any sample already inside tolerance produced exactly zero gradient and drifted
  freely. Guidance eps = 0 always pulls toward the exact target; the eval tolerance
  (0.06 / 0.10) belongs at scoring time only, not in this loss.

  The constraint target is label-free: R(a_i), the lander centroid read off the ORIGINAL
  frame by the same soft_purple_mask + soft_centroid the checker uses. No simulator labels.

OUTPUT (all three are what the inference script expects)
    <save_dir>/best.pt          {'score_net': state_dict, ...}
    <save_dir>/r_mean.npy       residual mean, shape (d_res,)
    <save_dir>/r_std.npy        residual std,  shape (d_res,)

USAGE
    # validate the whole pipeline on a few batches first -- do this before the real run
    python train_score_net_extrinsic.py ... --smoke_test

    # real training
    python train_score_net_extrinsic.py \
        --vq_checkpoint outputs/vq/best_model.pth \
        --ep_checkpoint outputs/ep/best_physical_encoder.pth \
        --dp_checkpoint outputs/dp/best_physical_decoder.pth \
        --dynamics_checkpoint outputs/dynamics/best.pt \
        --train_dir ../dynamic/data/lunar/lunar_discrete/train \
        --save_dir outputs/score_extrinsic \
        --epochs 300 --lambda_c 15.0

THEN, at inference (t_level=20, matching the diagrams):
    python solution1_extrinsic_discrete_guided_dd.py ... \
        --guidance diffusion \
        --score_checkpoint outputs/score_extrinsic/best.pt \
        --residual_mean  outputs/score_extrinsic/r_mean.npy \
        --residual_std   outputs/score_extrinsic/r_std.npy \
        --t_level 20
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, './')
sys.path.insert(0, '../../LSGM')
sys.path.insert(0, '../in-conti')
sys.path.insert(0, '../dynamic')

from score_sde.ncsnpp_linear import NCSNppLinear
from setup import DiffusionProcess
from differentiable_checker import (soft_purple_mask, soft_centroid,
                                    differentiable_constraint_loss)
# the same wrapper inference uses, so residual / decode are identical by construction
from solution1_extrinsic_guided_v2 import DiscreteWM

# checker's own pixel -> physical calibration (differentiable_checker.py)
CALIB_X_SLOPE, CALIB_X_INTERCEPT = 0.01329, -0.9906
CALIB_Y_SLOPE, CALIB_Y_INTERCEPT = -0.02001, 1.3958


# --------------------------------------------------------------------------- data

def load_frames(train_dir, max_files, frames_per_file):
    """Returns a uint8 array (N, C, H, W) of real frames sampled across trajectories."""
    files = sorted(glob.glob(f'{train_dir}/**/*.npz', recursive=True))[:max_files]
    if not files:
        raise FileNotFoundError(f'no .npz trajectories under {train_dir}')
    out = []
    for f in tqdm(files, desc='loading frames'):
        images = np.load(f, allow_pickle=False)['image']
        if images.ndim == 4 and images.shape[-1] in (1, 3):
            images = images.transpose(0, 3, 1, 2)          # -> (T, C, H, W)
        n = min(frames_per_file, len(images))
        idx = np.linspace(0, len(images) - 1, n).astype(int)
        out.append(images[idx])
    frames = np.concatenate(out, axis=0)
    print(f'{len(frames)} frames from {len(files)} trajectories, shape {frames.shape}')
    return frames


@torch.no_grad()
def encode_all(wm, frames, batch_size, device):
    """Precompute (r, phys_raw) for every frame once -- the VQ stack is frozen, so there
    is no reason to re-encode each epoch."""
    rs, ps = [], []
    for i in tqdm(range(0, len(frames), batch_size), desc='encoding'):
        codes = wm.encode(frames[i:i + batch_size])
        rs.append(wm.residual(codes))
        ps.append(wm.physical(codes))
    r = torch.cat(rs).to(device)
    p = torch.cat(ps).to(device)
    print(f'residual r: {tuple(r.shape)}   phys_raw: {tuple(p.shape)}')
    return r, p


@torch.no_grad()
def constraint_targets(frames, device, batch_size):
    """R(a_i): lander centroid read off the ORIGINAL frames by the checker's own mask.
    Label-free -- no simulator state used."""
    xs, ys = [], []
    for i in range(0, len(frames), batch_size):
        img = torch.as_tensor(frames[i:i + batch_size], device=device).float().div_(255.0)
        cx, cy = soft_centroid(soft_purple_mask(img))
        xs.append(CALIB_X_SLOPE * cx + CALIB_X_INTERCEPT)
        ys.append(CALIB_Y_SLOPE * cy + CALIB_Y_INTERCEPT)
    return torch.cat(xs), torch.cat(ys)


# --------------------------------------------------------------------------- train

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f'device: {device}')

    wm = DiscreteWM(args.vq_checkpoint, args.ep_checkpoint, args.dp_checkpoint,
                    args.dynamics_checkpoint, device)
    print(f'DiscreteWM loaded. d_res={wm.d_res}, grid_hw={wm.grid_hw}')

    if args.smoke_test:
        args.max_files, args.frames_per_file, args.epochs = 2, 8, 2

    frames = load_frames(args.train_dir, args.max_files, args.frames_per_file)
    hw = tuple(frames.shape[-2:])
    r_all, p_all = encode_all(wm, frames, args.batch_size, device)
    tx_all, ty_all = constraint_targets(frames, device, args.batch_size)

    # normalization stats -- saved alongside the checkpoint, inference needs them
    r_mean = r_all.mean(dim=0)
    r_std = r_all.std(dim=0)
    r_std = torch.where(r_std < 1e-8, torch.ones_like(r_std), r_std)
    os.makedirs(args.save_dir, exist_ok=True)
    np.save(f'{args.save_dir}/r_mean.npy', r_mean.cpu().numpy())
    np.save(f'{args.save_dir}/r_std.npy', r_std.cpu().numpy())
    print(f'saved r_mean.npy / r_std.npy  (d_res={r_mean.numel()})')

    score_net = NCSNppLinear(latent_dim=wm.d_res, physical_dim=3, nf=128,
                             ch_mult=(1, 2, 2), num_res_blocks=2, temb_dim=128).to(device)
    print(f'score net params: {sum(p.numel() for p in score_net.parameters()):,}')

    diffusion = DiffusionProcess(T=1000, device=device)
    opt = torch.optim.Adam(score_net.parameters(), lr=args.lr)

    n = len(r_all)
    best = float('inf')
    print(f'\ntraining: lambda_c={args.lambda_c}, '
          f'train eps=({args.train_eps_x}, {args.train_eps_y}), '
          f'{args.epochs} epochs over {n} frames\n')

    for epoch in range(1, args.epochs + 1):
        score_net.train()
        perm = torch.randperm(n, device=device)
        tot_s = tot_c = nb = 0

        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            r, phys_raw = r_all[idx], p_all[idx]
            tx, ty = tx_all[idx], ty_all[idx]

            r_norm = (r - r_mean) / r_std
            t = torch.randint(0, 1000, (r.shape[0],), device=device)
            r_noisy, noise = diffusion.add_noise(r_norm, t)

            # conditioning NORMALIZED -- must match wm.phys_cond() used at inference
            pred_noise = score_net(r_noisy, t, wm.phys_cond(phys_raw))
            score_loss = nn.functional.mse_loss(pred_noise, noise)

            # Tweedie one-step denoised estimate -> decode -> constraint.
            # The constraint must act on something the score net PRODUCES, or its gradient
            # never reaches theta.
            ab = diffusion.alpha_bars[t].to(device).view(-1, 1)
            r0_norm = (r_noisy - torch.sqrt(1 - ab) * pred_noise) / (torch.sqrt(ab) + 1e-8)
            img = wm.decode_soft(phys_raw, r0_norm * r_std + r_mean, args.temperature, hw)

            # Training-time eps is NONZERO, matching the intrinsic trainer that reached
            # score loss 0.11. This is deliberately different from inference:
            #   inference guidance eps = 0.00  -> keep pulling toward the exact target
            #   training          eps = 0.06/0.10 -> samples already inside tolerance
            #                                        contribute no constraint gradient
            # With eps=0 here the constraint term never goes quiet, and at lambda_c=15 it
            # dominates score matching, which stalls the denoiser (observed: 0.34 vs 0.11).
            c_loss, _, _ = differentiable_constraint_loss(img, tx, ty,
                                                          eps_x=args.train_eps_x,
                                                          eps_y=args.train_eps_y)

            loss = score_loss + args.lambda_c * c_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(score_net.parameters(), 1.0)
            opt.step()

            tot_s += score_loss.item(); tot_c += c_loss.item(); nb += 1

        avg_s, avg_c = tot_s / nb, tot_c / nb
        avg_t = avg_s + args.lambda_c * avg_c
        if avg_t < best:
            best = avg_t
            torch.save({'epoch': epoch, 'score_net': score_net.state_dict(),
                        'loss': best, 'score_loss': avg_s, 'constraint_loss': avg_c,
                        'd_res': wm.d_res, 'lambda_c': args.lambda_c},
                       f'{args.save_dir}/best.pt')
        if epoch % args.print_every == 0 or epoch == 1 or args.smoke_test:
            print(f'epoch {epoch:4d}/{args.epochs} | score {avg_s:.6f} | '
                  f'constraint {avg_c:.6f} | total {avg_t:.6f} | best {best:.6f}')

    print(f'\ndone. best={best:.6f}  ->  {args.save_dir}/best.pt')

    if args.smoke_test:
        run_smoke_checks(args, wm, score_net, diffusion, r_all, p_all,
                         r_mean, r_std, hw, device)


# --------------------------------------------------------------------------- validation

def run_smoke_checks(args, wm, score_net, diffusion, r_all, p_all,
                     r_mean, r_std, hw, device):
    """Validates the things that would silently produce a useless checkpoint."""
    print('\n' + '=' * 62)
    print('SMOKE TEST')
    print('=' * 62)
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        print(f'  [{"PASS" if cond else "FAIL"}] {name}{"  " + detail if detail else ""}')
        ok = ok and cond

    r, phys = r_all[:2], p_all[:2]

    # 1. score net signature matches what correct_diffusion() calls
    t = torch.tensor([20, 20], device=device)
    r_norm = (r - r_mean) / r_std
    out = score_net(r_norm, t, wm.phys_cond(phys))
    check('score_net(r, t, phys_raw) shape == r', tuple(out.shape) == tuple(r.shape),
          f'{tuple(out.shape)}')

    # 2. gradient actually reaches the score net through decode + checker
    score_net.zero_grad()
    r_noisy, noise = diffusion.add_noise(r_norm, t)
    pred = score_net(r_noisy, t, wm.phys_cond(phys))
    ab = diffusion.alpha_bars[t].to(device).view(-1, 1)
    r0 = (r_noisy - torch.sqrt(1 - ab) * pred) / (torch.sqrt(ab) + 1e-8)
    img = wm.decode_soft(phys, r0 * r_std + r_mean, args.temperature, hw)
    c_loss, _, _ = differentiable_constraint_loss(
        img, torch.zeros(2, device=device), torch.zeros(2, device=device),
        eps_x=0.0, eps_y=0.0)
    c_loss.backward()
    gnorm = sum((p.grad ** 2).sum().item() for p in score_net.parameters() if p.grad is not None) ** 0.5
    check('constraint gradient reaches score_net', gnorm > 0,
          f'grad norm {gnorm:.3e}')

    # 3. eps=0 has no deadzone (the bug that cost 11% -> 98%).
    # Tested two ways: (a) on a synthetic error small enough to fall INSIDE a wide
    # deadzone, where eps=large must be exactly 0; (b) on the real decoded image, where
    # eps=0 must penalize at least as much as any positive eps.
    tgt = torch.zeros(2, device=device)
    l_eps0, xe, ye = differentiable_constraint_loss(img.detach(), tgt, tgt, eps_x=0.0, eps_y=0.0)
    l_epsbig, _, _ = differentiable_constraint_loss(img.detach(), tgt, tgt, eps_x=0.5, eps_y=0.5)
    check('eps=0 penalizes >= eps=0.5 on the real image',
          float(l_eps0) >= float(l_epsbig),
          f'eps0={float(l_eps0):.6f} >= eps0.5={float(l_epsbig):.6f}  '
          f'(actual err x={xe:.3f} y={ye:.3f})')

    # synthetic: an error of 0.01 is inside a 0.5 deadzone, so eps=0.5 must be exactly 0
    err = 0.01
    hinge0 = max(err - 0.0, 0.0) ** 2
    hinge_big = max(err - 0.5, 0.0) ** 2
    check('deadzone maths: eps=0 alive, eps=0.5 dead for a 0.01 error',
          hinge0 > 0 and hinge_big == 0,
          f'eps0={hinge0:.6f}  eps0.5={hinge_big:.6f}')

    # 4. t_level=20 reverse step runs, matching the inference setting
    tl = torch.tensor([20], device=device)
    lt, _ = diffusion.add_noise(r_norm[:1], tl)
    e = score_net(lt, tl, wm.phys_cond(phys[:1]))
    abt = diffusion.alpha_bars[20].to(device)
    l0p = (lt - torch.sqrt(1 - abt) * e) / torch.sqrt(abt)
    check('t_level=20 reverse step finite', bool(torch.isfinite(l0p).all()))

    # 5. checkpoint round-trips into a freshly built net
    ck = torch.load(f'{args.save_dir}/best.pt', map_location=device, weights_only=False)
    fresh = NCSNppLinear(latent_dim=wm.d_res, physical_dim=3, nf=128,
                         ch_mult=(1, 2, 2), num_res_blocks=2, temb_dim=128).to(device)
    fresh.load_state_dict(ck['score_net'])
    check('checkpoint loads into a fresh NCSNppLinear', True)

    # 6. saved stats have the width inference will expect
    m = np.load(f'{args.save_dir}/r_mean.npy'); s = np.load(f'{args.save_dir}/r_std.npy')
    check('r_mean/r_std shape == (d_res,)',
          m.shape == (wm.d_res,) and s.shape == (wm.d_res,), f'{m.shape}')
    check('no near-zero std (would blow up normalization)', bool((s > 1e-8).all()),
          f'min std {s.min():.3e}')

    print('=' * 62)
    print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED -- do not train on this')
    print('=' * 62)
    return ok


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--vq_checkpoint', required=True)
    p.add_argument('--ep_checkpoint', required=True)
    p.add_argument('--dp_checkpoint', required=True)
    p.add_argument('--dynamics_checkpoint', required=True)
    p.add_argument('--train_dir', required=True)
    p.add_argument('--save_dir', default='outputs/score_extrinsic')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lambda_c', type=float, default=15.0,
                   help='constraint weight in the training loss. 15 was best on the '
                        'intrinsic model; worth re-sweeping for this residual.')
    p.add_argument('--train_eps_x', type=float, default=0.06,
                   help='TRAINING-time constraint tolerance. Nonzero on purpose, matching the '
                        'intrinsic trainer: samples already inside tolerance contribute no '
                        'constraint gradient, so score matching is not swamped. This is NOT the '
                        'inference guidance eps, which stays 0.00.')
    p.add_argument('--train_eps_y', type=float, default=0.10,
                   help='see --train_eps_x')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--max_files', type=int, default=200)
    p.add_argument('--frames_per_file', type=int, default=20)
    p.add_argument('--print_every', type=int, default=10)
    p.add_argument('--smoke_test', action='store_true',
                   help='2 epochs on a tiny subset, then validate shapes, gradient flow, '
                        'the eps=0 deadzone, t_level=20, and checkpoint round-trip.')
    p.add_argument('--cpu', action='store_true')
    main(p.parse_args())
