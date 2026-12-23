#!/usr/bin/env python
"""
extractor.py -- Stage 2 of the extrinsic-discrete PIWM (Mao et al., Fig. 7)

Trains the physical encoder E_p that maps the discrete latent z_t* to the static physical state
x_hat_t (position, angle).  The VQ-VAE from stage 1 (vq.py) is frozen; every frame is encoded
once to its (Hq x Wq) grid of codebook indices, and E_p is a transformer over that token grid:

    codebook indices -> codebook vectors -> linear -> +pos-emb -> [CLS]+tokens -> Transformer -> MLP -> x_hat

    python extractor.py --vq_checkpoint outputs/vq/best_model.pth --output_dir outputs/ep \
                        --state_dims 0 1 4      # x, y, angle for an 8-D gym LunarLander state

The train / val / test split, image size and data path are taken from the VQ checkpoint so that
E_p is evaluated on frames the VQ-VAE never saw either.

Outputs (in --output_dir)
    codes_cache.npz            (N,Hq,Wq) int32 codebook indices for every frame (reused on re-runs)
    best_physical_encoder.pth  weights + config + state normalisation (see load_physical_encoder)
    train_log.csv, test_results.txt / .json, test_predictions.npz
    stage2_export.npz          codes, x_hat for all frames, gt states, actions, episode ids, split
                               -> input for the dynamics stage (x_hat_t, x_hat_t+1, a_t -> x_hat_t+2)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from vqE import load_data, make_split, load_vqvae, frames_to_tensor, safe_torch_load


# ================================================================================= model

class PhysicalEncoder(nn.Module):
    """E_p: transformer over the grid of discrete latents -> static physical state."""

    def __init__(self, codebook, grid_hw, d_model=128, nhead=4, num_layers=3, dim_feedforward=512,
                 dropout=0.1, output_dim=2, token_source='codebook', pool='cls'):
        super().__init__()
        K, D = codebook.shape
        self.grid_hw, self.pool, self.token_source = tuple(grid_hw), pool, token_source
        if token_source == 'learned':                    # fresh embedding per code index
            self.token_embed = nn.Embedding(K, d_model)
            self.input_proj = nn.Identity()
        else:                                            # the VQ codebook vectors themselves
            self.token_embed = nn.Embedding.from_pretrained(codebook.detach().clone().float(),
                                                            freeze=(token_source == 'codebook'))
            self.input_proj = nn.Linear(D, d_model)
        L = self.grid_hw[0] * self.grid_hw[1]
        self.pos_embed = nn.Parameter(torch.zeros(1, L, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_model // 2, output_dim))

    def forward(self, codes):
        """codes: (B,Hq,Wq) long -> (B, output_dim) normalised state"""
        B = codes.shape[0]
        x = self.input_proj(self.token_embed(codes.reshape(B, -1))) + self.pos_embed
        if self.pool == 'cls':
            x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = self.encoder(x)
        x = x[:, 0] if self.pool == 'cls' else x.mean(dim=1)
        return self.head(self.norm(x))


def load_physical_encoder(ckpt_path, vq_model, device='cpu'):
    """Rebuild E_p from best_physical_encoder.pth. Returns (model, state_mean, state_std, ckpt);
    predictions must be de-normalised as pred * state_std + state_mean."""
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    cfg = ckpt['ep_config']
    model = PhysicalEncoder(vq_model.codebook, cfg['grid_hw'], d_model=cfg['d_model'], nhead=cfg['nhead'],
                            num_layers=cfg['num_layers'], dim_feedforward=cfg['dim_feedforward'],
                            dropout=cfg['dropout'], output_dim=cfg['output_dim'],
                            token_source=cfg['token_source'], pool=cfg['pool'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    return model, np.asarray(ckpt['state_mean'], np.float32), np.asarray(ckpt['state_std'], np.float32), ckpt


# ================================================================================== data

@torch.no_grad()
def encode_all_frames(vq_model, frames_uint8, image_size, device, batch_size=256):
    """Every frame -> (Hq,Wq) grid of codebook indices, int32."""
    out = []
    for i in tqdm(range(0, len(frames_uint8), batch_size), desc='encoding frames', disable=None):
        x = frames_to_tensor(frames_uint8[i:i + batch_size], image_size, device)
        out.append(vq_model.encode_indices(x).to(torch.int32).cpu().numpy())
    return np.concatenate(out, axis=0)


def get_codes(vq_model, vq_ckpt_path, data, image_size, device, cache_path, recompute=False, batch_size=256):
    meta = dict(vq_checkpoint=str(Path(vq_ckpt_path).resolve()),
                vq_mtime=float(Path(vq_ckpt_path).stat().st_mtime),
                data_path=str(data.info['path']), n=int(len(data)),
                image_size=list(image_size) if image_size else None)
    if cache_path.exists() and not recompute:
        try:
            with np.load(cache_path, allow_pickle=True) as c:
                if json.loads(str(c['meta'])) == meta:
                    print(f'Loaded cached codes from {cache_path}')
                    return c['codes']
            print('Code cache does not match this VQ checkpoint / data; recomputing')
        except Exception as e:  # corrupt cache
            print(f'Could not read code cache ({e}); recomputing')
    codes = encode_all_frames(vq_model, data.frames, image_size, device, batch_size)
    np.savez_compressed(cache_path, codes=codes, meta=json.dumps(meta))
    print(f'Cached codes to {cache_path}')
    return codes


class CodeStateDataset(Dataset):
    def __init__(self, codes, states_norm, indices):
        self.codes, self.states, self.indices = codes, states_norm, np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return torch.from_numpy(self.codes[j].astype(np.int64)), torch.from_numpy(self.states[j])


# =============================================================================== metrics

def compute_metrics(pred, tgt):
    err = pred - tgt
    ss_res = (err ** 2).sum(0)
    ss_tot = ((tgt - tgt.mean(0)) ** 2).sum(0)
    corr = []
    for d in range(tgt.shape[1]):
        corr.append(float(np.corrcoef(tgt[:, d], pred[:, d])[0, 1])
                    if tgt[:, d].std() > 0 and pred[:, d].std() > 0 else float('nan'))
    return dict(rmse=float(np.sqrt((err ** 2).mean())),
                rmse_per_dim=np.sqrt((err ** 2).mean(0)).tolist(),
                mae_per_dim=np.abs(err).mean(0).tolist(),
                r2_per_dim=(1.0 - ss_res / np.maximum(ss_tot, 1e-12)).tolist(),
                corr_per_dim=corr)


def fmt_metrics(m, names):
    lines = [f'  total RMSE {m["rmse"]:.6f}']
    for i, nm in enumerate(names):
        lines.append(f'  {nm:>10s}: RMSE {m["rmse_per_dim"][i]:.6f}  MAE {m["mae_per_dim"][i]:.6f}  '
                     f'R2 {m["r2_per_dim"][i]:.4f}  corr {m["corr_per_dim"][i]:.4f}')
    return '\n'.join(lines)


# ============================================================================== training

def train_epoch(model, loader, optimizer, device, grad_clip):
    model.train()
    total, count = 0.0, 0
    pbar = tqdm(loader, desc='train', disable=None, leave=False)
    for codes, y in pbar:
        codes, y = codes.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(codes), y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * len(y); count += len(y)
        pbar.set_postfix(loss=f'{loss.item():.5f}')
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, device, mean, std):
    """Returns (normalised mse, metrics in original units, predictions, targets)."""
    model.eval()
    total, count, preds, tgts = 0.0, 0, [], []
    for codes, y in tqdm(loader, desc='eval', disable=None, leave=False):
        codes, y = codes.to(device, non_blocking=True), y.to(device, non_blocking=True)
        p = model(codes)
        total += F.mse_loss(p, y).item() * len(y); count += len(y)
        preds.append(p.cpu().numpy()); tgts.append(y.cpu().numpy())
    preds = np.concatenate(preds) * std + mean
    tgts = np.concatenate(tgts) * std + mean
    return total / max(count, 1), compute_metrics(preds, tgts), preds, tgts


@torch.no_grad()
def predict_all(model, codes, device, mean, std, batch_size=512):
    model.eval()
    out = []
    for i in range(0, len(codes), batch_size):
        c = torch.from_numpy(codes[i:i + batch_size].astype(np.int64)).to(device)
        out.append(model(c).cpu().numpy())
    return np.concatenate(out) * std + mean


def main(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}\n')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- stage-1 model (frozen)
    print(f'Loading VQ-VAE from {args.vq_checkpoint}')
    vq_model, vq_ckpt = load_vqvae(args.vq_checkpoint, device)
    vq_cfg = vq_ckpt['model_config']
    image_size = tuple(vq_ckpt['image_size']) if vq_ckpt.get('image_size') else None
    print(f'  hidden_dims={vq_cfg["hidden_dims"]} latent_dim={vq_cfg["latent_dim"]} K={vq_cfg["num_embeddings"]} '
          f'(epoch {vq_ckpt.get("epoch")}, image_size={image_size})\n')

    # ---- data (defaults to whatever the VQ-VAE was trained on)
    vq_data = vq_ckpt.get('data', {})
    data_path = args.data_path or vq_data.get('path')
    if data_path is None:
        raise ValueError('pass --data_path (the VQ checkpoint does not record one)')
    data = load_data(data_path, frame_key=args.frame_key or vq_data.get('frame_key'),
                     state_key=args.state_key or vq_data.get('state_key'),
                     action_key=args.action_key or vq_data.get('action_key'),
                     need_states=True, max_samples=args.max_samples or vq_data.get('max_samples'))
    n = len(data)

    # ---- split: reuse the VQ-VAE's so the test frames are unseen by both stages
    split = vq_ckpt.get('split')
    if split is not None and split.get('n_samples') == n:
        def _to_idx(v):
            return v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        train_idx, val_idx, test_idx = (_to_idx(split[k]) for k in ('train', 'val', 'test'))
        print(f'Using the train/val/test split stored in the VQ checkpoint ({split["mode"]})')
    else:
        print('WARNING: VQ checkpoint has no matching split; building one from --split/--train_ratio/--seed')
        train_idx, val_idx, test_idx = make_split(n, args.train_ratio, args.val_ratio, args.split, args.seed,
                                                  data.episode_ids)
    print(f'  train {len(train_idx)}  val {len(val_idx)}  test {len(test_idx)}\n')

    # ---- discrete latents z* for every frame
    codes = get_codes(vq_model, args.vq_checkpoint, data, image_size, device,
                      cache_path=Path(args.codes_cache) if args.codes_cache else output_dir / 'codes_cache.npz',
                      recompute=args.recompute_codes, batch_size=args.encode_batch_size)
    grid_hw = tuple(int(s) for s in codes.shape[1:])
    K = vq_cfg['num_embeddings']
    used = np.unique(codes[train_idx])
    print(f'Discrete latent grid {grid_hw[0]}x{grid_hw[1]} = {grid_hw[0] * grid_hw[1]} tokens/frame; '
          f'{len(used)}/{K} codes occur in the training frames\n')

    # ---- targets: static physical state dims
    state_dims = list(args.state_dims)
    if max(state_dims) >= data.states.shape[1]:
        raise ValueError(f'--state_dims {state_dims} but states have {data.states.shape[1]} dims')
    names = args.state_names if args.state_names else [f'state[{d}]' for d in state_dims]
    if len(names) != len(state_dims):
        raise ValueError('--state_names must have one entry per --state_dims')
    targets = data.states[:, state_dims].astype(np.float32)
    if args.normalize_states:
        mean = targets[train_idx].mean(0).astype(np.float32)
        std = np.maximum(targets[train_idx].std(0), 1e-6).astype(np.float32)
    else:
        mean = np.zeros(len(state_dims), np.float32); std = np.ones(len(state_dims), np.float32)
    targets_norm = ((targets - mean) / std).astype(np.float32)
    print(f'Static state dims {state_dims} -> {names}  (train mean {[round(float(v), 4) for v in mean]}, '
          f'std {[round(float(v), 4) for v in std]})')
    if data.states.shape[1] == 8 and state_dims == [0, 1]:
        print('  hint: for the 8-D gym LunarLander state (x, y, vx, vy, angle, ang_vel, leg1, leg2) the static '
              'representation of the PIWM figure (position + angle) is --state_dims 0 1 4')
    print()

    if len(train_idx) < args.batch_size:
        raise ValueError(f'only {len(train_idx)} training frames but --batch_size {args.batch_size}')
    pin = torch.cuda.is_available()
    train_loader = DataLoader(CodeStateDataset(codes, targets_norm, train_idx), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(CodeStateDataset(codes, targets_norm, val_idx), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(CodeStateDataset(codes, targets_norm, test_idx), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    # ---- E_p
    ep_config = dict(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
                     dim_feedforward=args.dim_feedforward, dropout=args.dropout, output_dim=len(state_dims),
                     token_source=args.token_source, pool=args.pool, grid_hw=list(grid_hw),
                     num_embeddings=K, embedding_dim=vq_cfg['latent_dim'])
    model = PhysicalEncoder(vq_model.codebook, grid_hw, d_model=args.d_model, nhead=args.nhead,
                            num_layers=args.num_layers, dim_feedforward=args.dim_feedforward, dropout=args.dropout,
                            output_dim=len(state_dims), token_source=args.token_source, pool=args.pool).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Physical encoder E_p: tokens={args.token_source} d_model={args.d_model} nhead={args.nhead} '
          f'layers={args.num_layers} ffn={args.dim_feedforward} pool={args.pool} '
          f'-> {len(state_dims)} outputs ({n_params:,} trainable parameters)\n')

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    def checkpoint(path, epoch, metrics):
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(), 'ep_config': ep_config,
                    'state_dims': state_dims, 'state_names': names, 'state_mean': mean.tolist(),
                    'state_std': std.tolist(), 'vq_checkpoint': str(Path(args.vq_checkpoint).resolve()),
                    'image_size': list(image_size) if image_size else None, 'metrics': metrics,
                    'args': vars(args)}, path)

    log_path = output_dir / 'train_log.csv'
    fields = ['epoch', 'train_mse_norm', 'val_mse_norm', 'val_rmse'] + [f'val_rmse_{nm}' for nm in names] + \
             ['lr', 'seconds']
    with open(log_path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    best_rmse, best_epoch, best_metrics = float('inf'), -1, None
    print('Starting training...\n')
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device, args.grad_clip)
        val_loss, val_m, _, _ = evaluate(model, val_loader, device, mean, std)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]['lr']
        dt = time.time() - t0
        per_dim = '  '.join(f'{nm} {r:.5f}' for nm, r in zip(names, val_m['rmse_per_dim']))
        print(f'Epoch {epoch}/{args.epochs} ({dt:.0f}s, lr {lr:.2e})  train mse {train_loss:.5f}  '
              f'val mse {val_loss:.5f}  val RMSE {val_m["rmse"]:.5f}  [{per_dim}]')
        with open(log_path, 'a', newline='') as f:
            row = dict(epoch=epoch, train_mse_norm=train_loss, val_mse_norm=val_loss, val_rmse=val_m['rmse'],
                       lr=lr, seconds=round(dt, 1))
            row.update({f'val_rmse_{nm}': r for nm, r in zip(names, val_m['rmse_per_dim'])})
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        if val_m['rmse'] < best_rmse:
            best_rmse, best_epoch, best_metrics = val_m['rmse'], epoch, val_m
            checkpoint(output_dir / 'best_physical_encoder.pth', epoch, {'val': val_m})
            print(f'  saved best model (val RMSE {best_rmse:.6f})')
        if epoch % args.save_interval == 0:
            checkpoint(output_dir / f'physical_encoder_epoch_{epoch:03d}.pth', epoch, {'val': val_m})

    # ---- final evaluation with the best checkpoint on the held-out test frames
    print('\n' + '=' * 60 + '\nFinal evaluation on the test set\n' + '=' * 60)
    best = safe_torch_load(output_dir / 'best_physical_encoder.pth', map_location=device)
    model.load_state_dict(best['model_state_dict'])
    print(f'Best epoch {best_epoch}  (val RMSE {best_rmse:.6f})')
    print('Validation:\n' + fmt_metrics(best_metrics, names))
    if len(test_idx) > 0:
        test_loss, test_m, test_pred, test_tgt = evaluate(model, test_loader, device, mean, std)
        print(f'Test (normalised mse {test_loss:.6f}):\n' + fmt_metrics(test_m, names))
    else:
        test_m, test_pred, test_tgt = None, np.zeros((0, len(state_dims)), np.float32), np.zeros((0, len(state_dims)), np.float32)
        print('No test frames (train_ratio = 1.0)')

    results = dict(best_epoch=best_epoch, val=best_metrics, test=test_m, state_dims=state_dims, state_names=names,
                   n_train=int(len(train_idx)), n_val=int(len(val_idx)), n_test=int(len(test_idx)),
                   grid_hw=list(grid_hw), vq_checkpoint=str(args.vq_checkpoint), ep_config=ep_config,
                   trainable_params=n_params, args=vars(args))
    with open(output_dir / 'test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    with open(output_dir / 'test_results.txt', 'w') as f:
        f.write('Physical encoder E_p on discrete VQ latents\n')
        f.write(f'VQ checkpoint: {args.vq_checkpoint}\nGrid: {grid_hw[0]}x{grid_hw[1]}  K={K}  '
                f'tokens={args.token_source}\nStatic state dims: {state_dims} {names}\n')
        f.write(f'Trainable parameters: {n_params:,}\nBest epoch: {best_epoch}\n\n')
        f.write('Validation:\n' + fmt_metrics(best_metrics, names) + '\n\n')
        if test_m is not None:
            f.write(f'Test ({len(test_idx)} frames):\n' + fmt_metrics(test_m, names) + '\n')
    np.savez_compressed(output_dir / 'test_predictions.npz', pred=test_pred, target=test_tgt,
                        indices=test_idx, state_dims=np.asarray(state_dims))

    # ---- export for the dynamics stage: z*, x_hat, ground truth, actions, episodes, split
    x_hat = predict_all(model, codes, device, mean, std)
    export = dict(codes=codes, x_hat=x_hat.astype(np.float32), state_static=targets,
                  state_full=data.states.astype(np.float32), state_dims=np.asarray(state_dims),
                  train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, grid_hw=np.asarray(grid_hw))
    if data.actions is not None:
        export['actions'] = data.actions
    if data.episode_ids is not None:
        export['episode_ids'] = data.episode_ids
    np.savez_compressed(output_dir / 'stage2_export.npz', **export)
    print(f'\nSaved results, predictions and stage2_export.npz (codes + x_hat for all {n} frames) to {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 2: train the physical encoder E_p on discrete VQ latents')
    parser.add_argument('--vq_checkpoint', type=str, required=True, help='best_model.pth written by vq.py')
    parser.add_argument('--data_path', type=str, default=None, help='defaults to the path stored in the VQ checkpoint')
    parser.add_argument('--output_dir', type=str, default='./outputs/physical_encoder')
    parser.add_argument('--frame_key', type=str, default=None)
    parser.add_argument('--state_key', type=str, default=None)
    parser.add_argument('--action_key', type=str, default=None)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--codes_cache', type=str, default=None, help='defaults to <output_dir>/codes_cache.npz')
    parser.add_argument('--recompute_codes', action='store_true')
    parser.add_argument('--encode_batch_size', type=int, default=256)

    parser.add_argument('--state_dims', type=int, nargs='+', default=[0, 1],
                        help='indices of the static physical state to predict (e.g. 0 1 4 = x, y, angle)')
    parser.add_argument('--state_names', type=str, nargs='+', default=None, help='labels for --state_dims')
    parser.add_argument('--normalize_states', dest='normalize_states', action='store_true', default=True,
                        help='z-score targets with train statistics (metrics are always in original units)')
    parser.add_argument('--no_normalize_states', dest='normalize_states', action='store_false')

    # only used when the VQ checkpoint carries no split
    parser.add_argument('--split', choices=['chrono', 'random'], default='chrono')
    parser.add_argument('--train_ratio', type=float, default=0.9)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--token_source', choices=['codebook', 'codebook_ft', 'learned'], default='codebook',
                        help='codebook: frozen VQ vectors; codebook_ft: VQ vectors fine-tuned; learned: new embedding')
    parser.add_argument('--pool', choices=['cls', 'mean'], default='cls')
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--dim_feedforward', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--save_interval', type=int, default=10)
    main(parser.parse_args())
