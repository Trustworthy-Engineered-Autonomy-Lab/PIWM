#!/usr/bin/env python
"""
dynamics.py -- Stage 3 of the extrinsic-discrete PIWM (Mao et al., Fig. 7)

Fits the partially-known dynamics model phi_theta (LunarLanderDynamicsDiscrete): the physics
equations and gravity (known = 10.0) are fixed; the learnable theta is the two uncertain thrust
constants main_engine_power and side_engine_power (add --learn_gravity to also fit gravity).  phi_theta maps two consecutive physical states + the action between them
to the next state:

        x_hat_{i+2} = phi_theta( x_i, x_{i+1}, a_{i+1} )

so velocity is implicit in the two-state window -- this is the "two-step" prediction.

phi_theta is written in RAW Box2D units and DISCRETE integer actions (it does `a == 2` etc.).
This script refuses to train unless the data it is given is actually raw + discrete, because a
unit or action mismatch runs cleanly and produces garbage.  It first runs a self-consistency
check: feeding ground-truth raw triples through phi_theta with the default constants must
reproduce the recorded next state to near machine precision.

Two input modes
    --source raw   (default) train on the recorded raw states directly (tests phi_theta / theta
                   in isolation, no encoders needed)
    --source ep    train on E_p's predicted states from extractor.py's stage2_export.npz
                   (the real world-model path: pixels -> codes -> E_p -> phi_theta)

Typical use
    # 1. verify units/actions line up and (optionally) fit theta on the ground-truth raw states
    python dynamics.py --data_path /path/to/lunar_discrete/train --source raw

    # 2. once E_p is trained, fit/evaluate on its predictions
    python dynamics.py --export outputs/ep/stage2_export.npz \
                       --data_path /path/to/lunar_discrete/train --source ep

Requires lunar_discrete_v2.py (defining LunarLanderDynamicsDiscrete) next to this file.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from lunar_discrete_v2 import LunarLanderDynamicsDiscrete, TAU

# vq.py provides the same tolerant loader stages 1-2 use (keys auto-detected, shards concatenated,
# episode ids recovered from done flags / shard boundaries).
try:
    from vqE import load_raw_arrays, describe_arrays, safe_torch_load
    _HAVE_VQ = True
except Exception:
    _HAVE_VQ = False

    def safe_torch_load(path, map_location='cpu'):
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)


# ======================================================================== data plumbing

RAW_STATE_KEYS = ('lander_raw', 'raw_state', 'raw_states', 'state_raw', 'physics_state', 'raw')
DISC_ACTION_KEYS = ('action', 'actions', 'act', 'acts', 'a', 'u')
DONE_KEYS = ('done', 'dones', 'terminal', 'terminals', 'terminated', 'episode_end', 'ends')
EPISODE_KEYS = ('episode', 'episodes', 'episode_id', 'episode_ids', 'ep', 'ep_id', 'traj', 'traj_id')


def _load_arrays(path):
    if _HAVE_VQ:
        arrays, shard_lengths = load_raw_arrays(path)
        return arrays, shard_lengths
    # minimal fallback if vq.py is not importable
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob('*.npz')) or sorted(p.rglob('*.npz'))
    if not files:
        raise FileNotFoundError(f'no .npz under {path}')
    if len(files) == 1:
        with np.load(files[0], allow_pickle=True) as d:
            return {k: d[k] for k in d.files}, None
    shards = []
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            shards.append({k: d[k] for k in d.files})
    keys = set.intersection(*[set(s) for s in shards])
    arrays, lengths = {}, {}
    for k in sorted(keys):
        parts = [np.asarray(s[k]) for s in shards]
        if parts[0].dtype == object or parts[0].ndim == 0:
            continue
        arrays[k] = np.concatenate(parts, 0)
        lengths[k] = [len(p_) for p_ in parts]
    return arrays, lengths


def _pick(arrays, candidates, override, what, ndims=None):
    if override is not None:
        if override not in arrays:
            raise KeyError(f'--{what}_key {override!r} not in data. Keys: {sorted(arrays)}')
        return override
    for k in candidates:
        if k in arrays and (ndims is None or np.asarray(arrays[k]).ndim in ndims):
            return k
    return None


def _episode_ids(arrays, n, shard_lengths, ref_key):
    for k in EPISODE_KEYS:
        if k in arrays and np.asarray(arrays[k]).size == n:
            return np.asarray(arrays[k]).reshape(n).astype(np.int64)
    for k in DONE_KEYS:
        if k in arrays and np.asarray(arrays[k]).size == n:
            done = np.asarray(arrays[k]).reshape(n).astype(bool)
            return np.concatenate([[0], np.cumsum(done)[:-1]]).astype(np.int64)
    if shard_lengths and ref_key in shard_lengths:
        return np.repeat(np.arange(len(shard_lengths[ref_key])), shard_lengths[ref_key])[:n].astype(np.int64)
    return np.zeros(n, np.int64)


def to_discrete_actions(a):
    """Return (actions_int (N,), is_discrete). phi_theta needs integer engine ids (0..3)."""
    a = np.asarray(a)
    if a.ndim == 1 or (a.ndim == 2 and a.shape[1] == 1):
        a = a.reshape(-1)
        is_int = np.allclose(a, np.round(a)) and a.min() >= 0 and a.max() <= 3
        return np.round(a).astype(np.int64), bool(is_int)
    return np.zeros(len(a), np.int64), False  # (N,2) continuous -> not usable as discrete


def build_triples(episode_ids, n_actions=None):
    """Indices (i, i+1, i+2) within one episode; clip so action index i+1 is valid."""
    ep = np.asarray(episode_ids)
    n = len(ep)
    i = np.arange(n - 2)
    ok = (ep[i] == ep[i + 1]) & (ep[i + 1] == ep[i + 2])
    if n_actions is not None:
        ok &= (i + 1) < n_actions
    i = i[ok]
    return i, i + 1, i + 2


# ============================================================================= checks

RAW_STATE_LAYOUT = '[x, y, x_dot, y_dot, theta, theta_dot]'


def self_consistency(raw_states, actions_int, triples, device='cpu'):
    """Feed ground-truth raw triples through phi_theta (default constants). If the data really is
    raw + correctly-aligned discrete actions, the prediction reproduces the recorded next state to
    near machine precision. Returns (per-dim max abs error, mean abs error)."""
    i0, i1, i2 = triples
    phi = LunarLanderDynamicsDiscrete(learnable=False).to(device)
    z1 = torch.as_tensor(raw_states[i0], dtype=torch.float32, device=device)
    z2 = torch.as_tensor(raw_states[i1], dtype=torch.float32, device=device)
    a = torch.as_tensor(actions_int[i1], dtype=torch.float32, device=device)  # action[i+1]
    with torch.no_grad():
        pred = phi(z1, z2, a).cpu().numpy()
    tgt = raw_states[i2]
    err = np.abs(pred - tgt)
    return err.max(0), float(err.mean())


# =========================================================================== training

def scatter_to_6d(xyt, template=None):
    """(N,3) [x,y,theta] -> (N,6) with velocity slots 0. If template (N,6) is given, keep its
    velocity columns (2,3,5) so phi_theta's finite-difference sees real velocities."""
    n = len(xyt)
    out = np.zeros((n, 6), np.float32) if template is None else np.asarray(template, np.float32).copy()
    out[:, 0], out[:, 1], out[:, 4] = xyt[:, 0], xyt[:, 1], xyt[:, 2]
    return out


def get_states(args):
    """Returns (raw_states (N,6), actions_int (N,), episode_ids (N,), meta). Loads recorded raw
    states, and -- for --source ep -- overlays E_p's predicted [x,y,theta] from stage2_export."""
    arrays, shard_lengths = _load_arrays(args.data_path)
    if not arrays:
        raise ValueError(f'no arrays in {args.data_path}')
    rk = _pick(arrays, RAW_STATE_KEYS, args.raw_state_key, 'raw_state', ndims=(2,))
    if rk is None:
        desc = describe_arrays(arrays) if _HAVE_VQ else '\n'.join(f'  {k}: {np.asarray(v).shape}'
                                                                  for k, v in arrays.items())
        raise SystemExit(
            f'\nERROR: no raw physical-state array found (looked for {RAW_STATE_KEYS}).\n'
            f'phi_theta needs raw Box2D states {RAW_STATE_LAYOUT}, NOT the normalized observation.\n'
            'This looks like the continuous/normalized dataset. Point --data_path at the discrete\n'
            'collection that stores raw states, or pass --raw_state_key <name>.\n'
            f'Arrays present:\n{desc}')
    raw = np.asarray(arrays[rk], np.float32)
    if raw.shape[1] < 6:
        raise ValueError(f'raw state {rk!r} has {raw.shape[1]} dims; expected >= 6 {RAW_STATE_LAYOUT}')
    raw = raw[:, :6]
    n = len(raw)

    ak = _pick({k: v for k, v in arrays.items() if k != rk}, DISC_ACTION_KEYS, args.action_key, 'action')
    if ak is None:
        raise KeyError(f'No action array found (looked for {DISC_ACTION_KEYS}); pass --action_key')
    actions_int, is_disc = to_discrete_actions(arrays[ak])
    if not is_disc:
        raise SystemExit(
            f'\nERROR: action array {ak!r} (shape {np.asarray(arrays[ak]).shape}) is not discrete '
            'integers 0..3.\nphi_theta is a DISCRETE-action model. This looks like the continuous '
            'dataset -- point\n--data_path at the discrete collection, or pass --action_key to the '
            'right array.')

    episode_ids = _episode_ids(arrays, n, shard_lengths, rk)
    meta = dict(raw_key=rk, action_key=ak, n=int(n), n_episodes=int(len(np.unique(episode_ids))),
                x_range=[float(raw[:, 0].min()), float(raw[:, 0].max())],
                theta_range=[float(raw[:, 4].min()), float(raw[:, 4].max())])

    if args.source == 'ep':
        if not args.export:
            raise ValueError('--source ep requires --export path to stage2_export.npz')
        ex = np.load(args.export, allow_pickle=True)
        if len(ex['x_hat']) != n:
            raise ValueError(f'export has {len(ex["x_hat"])} frames but data has {n}; mismatched runs')
        sd = ex['state_dims'].tolist() if 'state_dims' in ex else [0, 1, 4]
        xh = ex['x_hat']
        if sd == [0, 1, 4] and xh.shape[1] == 3:
            xyt = xh
        else:  # extract x,y,theta from whatever dims E_p predicted
            col = {d: j for j, d in enumerate(sd)}
            if not all(d in col for d in (0, 1, 4)):
                raise ValueError(f'E_p predicted dims {sd}; need 0,1,4 (x,y,theta). Re-run stage 2 '
                                 'with --state_dims 0 1 4.')
            xyt = xh[:, [col[0], col[1], col[4]]]
        states = scatter_to_6d(xyt, template=raw)  # keep raw velocities for the finite-difference
        meta['source'] = 'ep (E_p predicted x,y,theta; velocities from raw)'
    else:
        states = raw
        meta['source'] = 'raw (recorded ground-truth states)'
    return states, actions_int, episode_ids, raw, meta


def split_triples(triples, episode_ids, train_ratio, seed):
    """Split whole episodes so no episode straddles train/val."""
    i0 = triples[0]
    ep_of_triple = episode_ids[i0]
    eps = np.unique(ep_of_triple)
    rng = np.random.RandomState(seed)
    rng.shuffle(eps)
    n_train = max(1, int(round(train_ratio * len(eps))))
    train_eps = set(eps[:n_train].tolist())
    mask = np.array([e in train_eps for e in ep_of_triple])
    tr = tuple(t[mask] for t in triples)
    va = tuple(t[~mask] for t in triples)
    return tr, va


def evaluate(phi, states, raw, triples, device):
    i0, i1, i2 = triples
    z1 = torch.as_tensor(states[i0], dtype=torch.float32, device=device)
    z2 = torch.as_tensor(states[i1], dtype=torch.float32, device=device)
    a = torch.as_tensor(_ACT[i1], dtype=torch.float32, device=device)
    tgt = torch.as_tensor(raw[i2], dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = phi(z1, z2, a)
        per_dim = torch.sqrt(((pred - tgt) ** 2).mean(0)).cpu().numpy()
        rmse = float(torch.sqrt(((pred - tgt) ** 2).mean()).cpu())
    return rmse, per_dim


_ACT = None  # module-level handle so evaluate() sees the integer actions without replumbing


def main(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    print(f'Using device: {device}')

    states, actions_int, episode_ids, raw, meta = get_states(args)
    global _ACT; _ACT = actions_int
    print(f"\nRaw state key {meta['raw_key']!r}, action key {meta['action_key']!r}")
    print(f"  {meta['n']} frames, {meta['n_episodes']} episodes, source = {meta['source']}")
    print(f"  x range {np.round(meta['x_range'], 3)}  theta range {np.round(meta['theta_range'], 3)} "
          f"(expect x ~ +/-10 and theta in radians for raw Box2D units)")

    triples = build_triples(episode_ids, n_actions=len(actions_int))
    print(f'  {len(triples[0])} within-episode (i, i+1, i+2) triples\n')
    if len(triples[0]) == 0:
        raise ValueError('no valid triples; check episode ids / done flags')

    # ---- self-consistency on ground-truth raw states (uses default constants)
    max_err, mean_err = self_consistency(raw, actions_int, triples, device)
    print('Self-consistency check (ground-truth raw triples through phi_theta, default constants):')
    print(f'  per-dim max abs error {RAW_STATE_LAYOUT}:\n    {np.round(max_err, 6).tolist()}')
    print(f'  mean abs error: {mean_err:.3e}')
    tol = args.consistency_tol
    if mean_err > tol:
        msg = (f'\nSelf-consistency FAILED (mean abs error {mean_err:.3e} > tol {tol:.0e}).\n'
               'phi_theta with default constants does not reproduce the recorded next state, so one of:\n'
               '  * states are not raw Box2D units (normalized/observation instead)\n'
               '  * actions are misaligned (phi wants action[i+1]) or not the discrete engine ids\n'
               '  * theta really differs from the sim defaults (then re-run with --allow_inconsistent\n'
               '    to fit it, but confirm units first)\n'
               'Refusing to train on mismatched data. Fix the input or pass --allow_inconsistent.')
        if not args.allow_inconsistent:
            raise SystemExit(msg)
        print(msg + '\n[continuing because --allow_inconsistent]\n')
    else:
        print('  -> units and action alignment look correct.\n')

    if not args.fit:
        print('Verification only (--no_fit); not training theta. phi_theta reproduces the data with '
              'its default constants above.')
        with open(out / 'consistency.json', 'w') as f:
            json.dump(dict(meta=meta, mean_abs_error=mean_err,
                           max_abs_error=np.round(max_err, 6).tolist(), tol=tol), f, indent=2)
        return

    # ---- fit theta (and optionally evaluate E_p-driven predictions)
    (tr, va) = split_triples(triples, episode_ids, args.train_ratio, args.seed)
    print(f'Fitting theta on {len(tr[0])} train / {len(va[0])} val triples')
    # gravity is KNOWN and stays fixed; by default only main/side engine power are fitted.
    learn = None if args.learn_gravity else ("main_engine_power", "side_engine_power")
    phi = LunarLanderDynamicsDiscrete(learnable=(True if args.learn_gravity else learn)).to(device)
    fitted = phi.learnable_params
    init = {n_: float(p.detach()) for n_, p in phi.named_parameters()}
    fixed = {n_: float(b.detach()) for n_, b in phi.named_buffers()}
    print(f'  fitting {fitted}')
    print(f'  initial values: {init}   (fixed: {fixed})')

    opt = torch.optim.Adam(phi.parameters(), lr=args.lr)
    z1 = torch.as_tensor(states[tr[0]], dtype=torch.float32, device=device)
    z2 = torch.as_tensor(states[tr[1]], dtype=torch.float32, device=device)
    a_tr = torch.as_tensor(actions_int[tr[1]], dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(raw[tr[2]], dtype=torch.float32, device=device)

    log = out / 'dynamics_log.csv'
    with open(log, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_rmse', 'val_rmse'] + list(fitted))

    best_val, best_state = float('inf'), None
    for epoch in range(1, args.epochs + 1):
        phi.train()
        opt.zero_grad()
        pred = phi(z1, z2, a_tr)
        loss = nn.functional.mse_loss(pred, y_tr)
        loss.backward()
        opt.step()
        phi.eval()
        tr_rmse, _ = evaluate(phi, states, raw, tr, device)
        va_rmse, va_per = evaluate(phi, states, raw, va, device)
        cur = {n_: float(p.detach()) for n_, p in phi.named_parameters()}
        if epoch % args.log_interval == 0 or epoch == 1 or epoch == args.epochs:
            vals = '  '.join(f'{k} {cur[k]:.4f}' for k in fitted)
            print(f'  epoch {epoch:4d}  train RMSE {tr_rmse:.5f}  val RMSE {va_rmse:.5f}  {vals}')
        with open(log, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, tr_rmse, va_rmse] + [cur[k] for k in fitted])
        if va_rmse < best_val:
            best_val = va_rmse
            best_state = {'state_dict': {k: v.detach().cpu().clone() for k, v in phi.state_dict().items()},
                          'theta': cur, 'epoch': epoch, 'val_rmse': va_rmse, 'val_rmse_per_dim': va_per.tolist()}

    torch.save(dict(best_state, meta=meta, args=vars(args), init_theta=init,
                    state_layout=RAW_STATE_LAYOUT), out / 'dynamics_best.pth')
    print(f"\nBest val RMSE {best_val:.5f} at epoch {best_state['epoch']}")
    print(f"  fitted theta: {best_state['theta']}")
    print(f"  per-dim val RMSE {RAW_STATE_LAYOUT}: {np.round(best_state['val_rmse_per_dim'], 5).tolist()}")
    with open(out / 'dynamics_result.json', 'w') as f:
        json.dump(dict(meta=meta, init_theta=init, fitted_theta=best_state['theta'],
                       best_val_rmse=best_val, best_epoch=best_state['epoch'],
                       val_rmse_per_dim=best_state['val_rmse_per_dim']), f, indent=2)
    print(f'Saved dynamics_best.pth and results to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Stage 3: fit phi_theta physical parameters (dynamics)')
    p.add_argument('--data_path', type=str, required=True,
                   help='dataset with raw states + discrete actions (the DISCRETE collection)')
    p.add_argument('--source', choices=['raw', 'ep'], default='raw',
                   help='raw: train on recorded raw states; ep: use E_p predictions from --export')
    p.add_argument('--export', type=str, default=None, help='stage2_export.npz (required for --source ep)')
    p.add_argument('--output_dir', type=str, default='./outputs/dynamics')
    p.add_argument('--raw_state_key', type=str, default=None, help='override raw-state array name')
    p.add_argument('--action_key', type=str, default=None, help='override action array name')

    p.add_argument('--fit', dest='fit', action='store_true', default=True,
                   help='fit theta (default). Use --no_fit to only run the consistency check.')
    p.add_argument('--no_fit', dest='fit', action='store_false')
    p.add_argument('--allow_inconsistent', action='store_true',
                   help='train even if the self-consistency check fails (understand why first)')
    p.add_argument('--learn_gravity', action='store_true',
                   help='also fit gravity (off by default: gravity is known = 10.0 and stays fixed)')
    p.add_argument('--consistency_tol', type=float, default=1e-3,
                   help='max mean abs error for the raw/default-constant self-consistency check')

    p.add_argument('--train_ratio', type=float, default=0.9, help='fraction of episodes used to fit theta')
    p.add_argument('--epochs', type=int, default=2000)
    p.add_argument('--lr', type=float, default=5e-2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log_interval', type=int, default=100)
    p.add_argument('--cpu', action='store_true', help='force CPU (this fit is tiny; CPU is fine)')
    main(p.parse_args())
