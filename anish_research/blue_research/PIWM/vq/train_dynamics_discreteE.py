#!/usr/bin/env python
"""
train_dynamics_discreteE.py -- stage 3, adapted from the lab's train_dynamics_discrete.py

WHAT IS UNCHANGED (deliberately, to stay faithful to the lab's fit)
  * the physics model itself: LunarLanderDynamicsDiscrete from lunar_discrete.py
  * learnable=True, i.e. ALL THREE constants are fitted (main_engine_power, side_engine_power,
    gravity) -- the lab's script does this and so does this one
  * fits on GROUND-TRUTH lander_raw triples (i, i+1, i+2) with action[i+1]
  * plain MSE over the full 6-D next state, Adam

WHAT IS ADAPTED (so it fits the rest of the pipeline and this dataset's size)
  * --data_dir / --save_dir instead of hardcoded relative paths
  * triples are built as vectorised numpy index arrays instead of a Python list of ~1.2M tuples,
    which otherwise costs many GB of RAM and a very slow first epoch
  * triples never cross a trajectory boundary (the original builds them per file, which is already
    safe; this keeps that guarantee explicitly when files are concatenated)
  * an episode-level train/val split, so the reported fit is on unseen trajectories
  * the checkpoint stores the fitted constants in a form rollout_piwmE.py can load directly

    python train_dynamics_discreteE.py \
        --data_dir /path/to/lunar_discrete/train \
        --save_dir outputs/dynamics
"""

import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from lunar_discrete import LunarLanderDynamicsDiscrete


class TripleDataset(Dataset):
    """(lander_raw[i], lander_raw[i+1], action[i+1]) -> lander_raw[i+2], as flat arrays."""

    def __init__(self, states, actions, i0):
        self.states, self.actions, self.i0 = states, actions, np.asarray(i0, dtype=np.int64)

    def __len__(self):
        return len(self.i0)

    def __getitem__(self, k):
        i = self.i0[k]
        return (torch.from_numpy(self.states[i]), torch.from_numpy(self.states[i + 1]),
                torch.tensor(float(self.actions[i + 1])), torch.from_numpy(self.states[i + 2]))


def load_triples(data_dir, max_files=None, verbose=True):
    """Concatenate lander_raw / action over all trajectory files and return the valid triple starts.
    A triple is valid only if i, i+1, i+2 lie inside the same trajectory AND action[i+1] exists."""
    files = sorted(glob.glob(os.path.join(data_dir, '**', '*.npz'), recursive=True))
    if not files:
        raise FileNotFoundError(f'no .npz under {data_dir}')
    if max_files:
        files = files[:max_files]
    if verbose:
        print(f'Loading {len(files)} trajectory files...')

    states_list, actions_list, starts, offset = [], [], [], 0
    for f in tqdm(files, desc='reading', disable=None):
        try:
            d = np.load(f, allow_pickle=False)
            s = d['lander_raw'].astype(np.float32)
            a = d['action'].astype(np.int64)
        except Exception:
            continue
        T = len(s)
        n_valid = min(T - 2, len(a) - 1)          # need s[i+2] and a[i+1]
        if n_valid > 0:
            starts.append(np.arange(n_valid, dtype=np.int64) + offset)
        # pad actions to the state length so a single flat index works for both
        if len(a) < T:
            a = np.concatenate([a, np.zeros(T - len(a), dtype=np.int64)])
        states_list.append(s); actions_list.append(a[:T]); offset += T

    states = np.concatenate(states_list, 0)
    actions = np.concatenate(actions_list, 0)
    i0 = np.concatenate(starts, 0) if starts else np.zeros(0, np.int64)
    if verbose:
        print(f'Total triplets: {len(i0)}   (states {states.shape}, actions {actions.shape})')
    return states, actions, i0


def episode_split(i0, states_len, files_boundaries=None, val_ratio=0.1, seed=42):
    """Split triples so a trajectory is entirely in train or entirely in val. Trajectory identity is
    recovered from gaps in the triple starts (each trajectory contributes a contiguous run)."""
    if len(i0) == 0:
        return i0, i0
    gaps = np.flatnonzero(np.diff(i0) != 1)
    seg_starts = np.concatenate([[0], gaps + 1])
    seg_ends = np.concatenate([gaps + 1, [len(i0)]])
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(seg_starts))
    n_val = max(1, int(round(val_ratio * len(seg_starts))))
    val_segs = set(order[:n_val].tolist())
    tr, va = [], []
    for k, (a, b) in enumerate(zip(seg_starts, seg_ends)):
        (va if k in val_segs else tr).append(i0[a:b])
    return (np.concatenate(tr) if tr else np.zeros(0, np.int64),
            np.concatenate(va) if va else np.zeros(0, np.int64))


def evaluate(model, loader, device):
    model.eval()
    tot, count, se = 0.0, 0, None
    with torch.no_grad():
        for s1, s2, a, s3 in loader:
            s1, s2, a, s3 = s1.to(device), s2.to(device), a.to(device), s3.to(device)
            pred = model(s1, s2, a)
            tot += nn.functional.mse_loss(pred, s3, reduction='sum').item()
            d = ((pred - s3) ** 2).sum(0)
            se = d if se is None else se + d
            count += len(s3)
    mse = tot / max(count * 6, 1)
    per_dim = torch.sqrt(se / max(count, 1)).cpu().numpy() if se is not None else np.zeros(6)
    return mse, per_dim


def main():
    p = argparse.ArgumentParser(description='Stage 3: fit phi_theta on ground-truth lander_raw triples')
    p.add_argument('--data_dir', type=str, default='./data/lunar/lunar_discrete/train')
    p.add_argument('--save_dir', type=str, default='./outputs/dynamics')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--val_ratio', type=float, default=0.1)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--max_files', type=int, default=None, help='use only the first N trajectories (debug)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f'Using device: {device}')

    states, actions, i0 = load_triples(args.data_dir, args.max_files)
    tr_i0, va_i0 = episode_split(i0, len(states), val_ratio=args.val_ratio, seed=args.seed)
    print(f'train triplets {len(tr_i0)}   val triplets {len(va_i0)}')
    print(f'lander_raw ranges: x [{states[:,0].min():.2f}, {states[:,0].max():.2f}]  '
          f'theta [{states[:,4].min():.2f}, {states[:,4].max():.2f}] rad')
    u, c = np.unique(actions, return_counts=True)
    print(f'action counts: {dict(zip(u.tolist(), c.tolist()))}  (0 noop, 1 left, 2 main, 3 right)\n')

    pin = device.type == 'cuda'
    train_loader = DataLoader(TripleDataset(states, actions, tr_i0), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(TripleDataset(states, actions, va_i0), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    # learnable=True -> main_engine_power, side_engine_power AND gravity are fitted (lab behaviour)
    model = LunarLanderDynamicsDiscrete(learnable=True).to(device)
    init = {n: float(v.detach()) for n, v in model.named_parameters()}
    print(f'fitting {tuple(init)}\ninitial values: {init}\n')
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    log = os.path.join(args.save_dir, 'dynamics_log.csv')
    with open(log, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'val_mse'] + list(init))

    best_loss, best = float('inf'), None
    for epoch in range(args.epochs):
        model.train()
        total, nb = 0.0, 0
        for s1, s2, a, s3 in tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}', disable=None, leave=False):
            s1, s2, a, s3 = s1.to(device), s2.to(device), a.to(device), s3.to(device)
            optimizer.zero_grad()
            loss = criterion(model(s1, s2, a), s3)
            loss.backward()
            optimizer.step()
            total += loss.item(); nb += 1
        avg = total / max(nb, 1)
        val_mse, per_dim = evaluate(model, val_loader, device)
        cur = {n: float(v.detach()) for n, v in model.named_parameters()}
        print(f"Epoch [{epoch+1}/{args.epochs}] loss {avg:.6f} | val mse {val_mse:.6f} | "
              + ' | '.join(f'{k} {v:.4f}' for k, v in cur.items()))
        with open(log, 'a', newline='') as f:
            csv.writer(f).writerow([epoch + 1, avg, val_mse] + [cur[k] for k in init])
        if avg < best_loss:
            best_loss = avg
            best = {'epoch': epoch + 1, 'model_state_dict': {k: v.detach().cpu().clone()
                                                             for k, v in model.state_dict().items()},
                    'loss': avg, 'val_mse': val_mse,
                    'val_rmse_per_dim': per_dim.tolist(), 'theta': cur}
            torch.save(dict(best, init_theta=init, args=vars(args),
                            state_layout='[x, y, x_dot, y_dot, theta, theta_dot]'),
                       os.path.join(args.save_dir, 'best.pt'))

    print(f'\nTraining complete!\nBest loss: {best_loss:.6f}  (epoch {best["epoch"]})')
    for k, v in best['theta'].items():
        print(f'  learned {k}: {v:.4f}   (init {init[k]:.4f})')
    print(f'  val RMSE per dim [x, y, x_dot, y_dot, theta, theta_dot]: '
          f'{np.round(best["val_rmse_per_dim"], 4).tolist()}')
    json.dump({'best_epoch': best['epoch'], 'best_train_loss': best_loss, 'val_mse': best['val_mse'],
               'init_theta': init, 'learned_theta': best['theta'],
               'val_rmse_per_dim': best['val_rmse_per_dim'], 'args': vars(args)},
              open(os.path.join(args.save_dir, 'dynamics_result.json'), 'w'), indent=2)
    print(f'Saved to {args.save_dir}/best.pt')


if __name__ == '__main__':
    main()
