#!/usr/bin/env python
"""
physical_decoderE.py -- the physical decoder D_p of the extrinsic-discrete PIWM (Mao et al., Fig. 7)

Stage 2 (extractorE.py) trains only the physical ENCODER E_p:  z*  ->  x_hat = (x, y, theta).
That map throws almost everything away: a 12x16 grid of 512-way codes (terrain, flags, lander
appearance, background) is compressed to three numbers. It therefore cannot be inverted on its own
-- three numbers do not determine 192 code indices.

So D_p is trained here as the decoder half of a *split latent*, exactly the PIWM structure:

        z*  --E_p-->      x_hat   (3 dims, supervised, interpretable)
        z*  --E_res-->    r       (d_res dims, unsupervised "residual" / z_unint)
        (x_hat, r)  --D_p-->  z*   (192 x 512 logits, i.e. the code grid back)

The physical part stays interpretable because it is supervised by E_p / ground truth; the residual
carries the scene content E_p discarded so a full frame can be reconstructed. At rollout time the
physical part comes from the DYNAMICS (predicted x_hat_{i+2}) while the residual is carried over
from the last observed frame -- terrain and background barely change over two steps.

Training (reconstruct the code grid of each frame from its own physical state + residual):
    python physical_decoderE.py \
        --vq_checkpoint outputs/vq/best_model.pth \
        --ep_checkpoint outputs/ep/best_physical_encoder.pth \
        --export outputs/ep/stage2_export.npz \
        --output_dir outputs/dp

Outputs
    best_physical_decoder.pth   D_p + residual encoder weights, config, normalisation
    train_log.csv               per-epoch code accuracy / loss
    test_results.txt            held-out code accuracy and (optional) pixel reconstruction error

Import from rollout code:
    from physical_decoderE import load_physical_decoder
    dp, res_enc, cfg = load_physical_decoder('outputs/dp/best_physical_decoder.pth', vq_model, device)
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

from vqE import load_vqvae, safe_torch_load


# ================================================================================= models

class ResidualEncoder(nn.Module):
    """E_res: z* -> r. The unconstrained half of the latent (PIWM's z_unint): whatever the physical
    encoder did not keep. Same token-transformer shape as E_p so the two halves are symmetric."""

    def __init__(self, codebook, grid_hw, d_model=128, nhead=4, num_layers=2, dim_feedforward=512,
                 dropout=0.1, d_res=32, token_source='codebook'):
        super().__init__()
        K, D = codebook.shape
        self.grid_hw, self.d_res = tuple(grid_hw), d_res
        if token_source == 'learned':
            self.token_embed = nn.Embedding(K, d_model)
            self.input_proj = nn.Identity()
        else:
            self.token_embed = nn.Embedding.from_pretrained(codebook.detach().clone().float(),
                                                            freeze=(token_source == 'codebook'))
            self.input_proj = nn.Linear(D, d_model)
        L = self.grid_hw[0] * self.grid_hw[1]
        self.pos_embed = nn.Parameter(torch.zeros(1, L, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_res)

    def forward(self, codes):
        B = codes.shape[0]
        x = self.input_proj(self.token_embed(codes.reshape(B, -1))) + self.pos_embed
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))          # (B, d_res)


class PhysicalDecoder(nn.Module):
    """D_p: (x_hat, r) -> logits over the code grid.

    The conditioning vector [physical | residual] is broadcast to every grid position, added to a
    learned positional embedding, run through a transformer, and projected to K logits per cell.
    Predicting code INDICES (cross-entropy) rather than regressing codebook vectors keeps the output
    on the codebook manifold, so D_v always receives valid codes."""

    def __init__(self, grid_hw, num_embeddings, state_dim=3, d_res=32, d_model=128, nhead=4,
                 num_layers=3, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.grid_hw, self.K = tuple(grid_hw), num_embeddings
        self.state_dim, self.d_res = state_dim, d_res
        L = self.grid_hw[0] * self.grid_hw[1]
        self.cond_proj = nn.Sequential(nn.Linear(state_dim + d_res, d_model), nn.GELU(),
                                       nn.Linear(d_model, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, L, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_embeddings)

    def forward(self, physical, residual):
        """physical: (B, state_dim) NORMALISED state. residual: (B, d_res). -> (B, L, K) logits."""
        B = physical.shape[0]
        cond = self.cond_proj(torch.cat([physical, residual], dim=1))        # (B, d_model)
        x = cond.unsqueeze(1) + self.pos_embed                               # broadcast to grid
        x = self.decoder(x)
        return self.head(self.norm(x))

    @torch.no_grad()
    def predict_codes(self, physical, residual, sample=False, temperature=1.0):
        """-> (B, H, W) long code indices ready for the codebook / D_v."""
        logits = self(physical, residual)
        if sample:
            probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
            idx = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(logits.shape[:2])
        else:
            idx = logits.argmax(-1)
        return idx.view(-1, self.grid_hw[0], self.grid_hw[1])


def load_physical_decoder(ckpt_path, vq_model, device='cpu'):
    """Rebuild D_p + E_res from a checkpoint. Returns (decoder, residual_encoder, ckpt)."""
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    c = ckpt['dp_config']
    dec = PhysicalDecoder(c['grid_hw'], c['num_embeddings'], state_dim=c['state_dim'], d_res=c['d_res'],
                          d_model=c['d_model'], nhead=c['nhead'], num_layers=c['num_layers'],
                          dim_feedforward=c['dim_feedforward'], dropout=c['dropout'])
    res = ResidualEncoder(vq_model.codebook, c['grid_hw'], d_model=c['d_model'], nhead=c['nhead'],
                          num_layers=c['res_layers'], dim_feedforward=c['dim_feedforward'],
                          dropout=c['dropout'], d_res=c['d_res'], token_source=c['token_source'])
    dec.load_state_dict(ckpt['decoder_state_dict'])
    res.load_state_dict(ckpt['residual_state_dict'])
    dec.to(device).eval(); res.to(device).eval()
    return dec, res, ckpt


# ================================================================================== data

class CodeReconDataset(Dataset):
    """One frame: its code grid (input to E_res and target for D_p) + its normalised physical state."""

    def __init__(self, codes, states_norm, indices):
        self.codes, self.states = codes, states_norm
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return (torch.from_numpy(self.codes[j].astype(np.int64)),
                torch.from_numpy(self.states[j].astype(np.float32)))


# ============================================================================== training

def run_epoch(dec, res_enc, loader, device, optimizer=None, residual_dropout=0.0):
    """Returns (mean CE loss, code accuracy). optimizer=None -> eval."""
    train = optimizer is not None
    dec.train(train); res_enc.train(train)
    tot_loss = tot_correct = tot_tokens = 0
    pbar = tqdm(loader, desc='train' if train else 'eval', disable=None, leave=False)
    for codes, phys in pbar:
        codes, phys = codes.to(device, non_blocking=True), phys.to(device, non_blocking=True)
        B = codes.shape[0]
        target = codes.reshape(B, -1)
        with torch.set_grad_enabled(train):
            r = res_enc(codes)
            if train and residual_dropout > 0:
                # randomly blank the residual so the decoder cannot ignore the physical input
                mask = (torch.rand(B, 1, device=device) > residual_dropout).float()
                r = r * mask
            logits = dec(phys, r)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(dec.parameters()) + list(res_enc.parameters()), 1.0)
            optimizer.step()
        tot_loss += loss.item() * target.numel()
        tot_correct += (logits.argmax(-1) == target).sum().item()
        tot_tokens += target.numel()
        pbar.set_postfix(loss=f'{loss.item():.4f}', acc=f'{tot_correct/max(tot_tokens,1):.3f}')
    return tot_loss / max(tot_tokens, 1), tot_correct / max(tot_tokens, 1)


@torch.no_grad()
def pixel_check(dec, res_enc, vq_model, codes, states_norm, indices, device, n=64):
    """Decode predicted codes through D_v and compare with decoding the TRUE codes: how much image
    error does D_p add on top of the VQ-VAE's own reconstruction error?"""
    sel = np.asarray(indices)[:n]
    c = torch.from_numpy(codes[sel].astype(np.int64)).to(device)
    p = torch.from_numpy(states_norm[sel].astype(np.float32)).to(device)
    r = res_enc(c)
    pred_codes = dec.predict_codes(p, r)
    img_true = vq_model.decode_indices(c)
    img_pred = vq_model.decode_indices(pred_codes)
    return float(F.mse_loss(img_pred, img_true).item()), img_true.cpu(), img_pred.cpu()


def save_pair_grid(true_imgs, pred_imgs, path, max_images=8):
    t = true_imgs[:max_images].float().clamp(0, 1)
    p = pred_imgs[:max_images].float().clamp(0, 1)
    grid = torch.cat([torch.cat(list(t), dim=2), torch.cat(list(p), dim=2)], dim=1)
    arr = (grid.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = arr[..., 0]
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except Exception:
        np.save(str(path).replace('.png', '.npy'), arr)


def main(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    print(f'Using device: {device}')

    # ---- stage 1 (frozen) gives the codebook + D_v for the pixel check
    vq_model, vq_ckpt = load_vqvae(args.vq_checkpoint, device)
    K = vq_ckpt['model_config']['num_embeddings']

    # ---- stage 2's export supplies the codes for every frame and E_p's normalisation
    ex = np.load(args.export, allow_pickle=True)
    codes = ex['codes']
    grid_hw = tuple(int(s) for s in codes.shape[1:])
    ep_ckpt = safe_torch_load(args.ep_checkpoint, map_location='cpu')
    mean = np.asarray(ep_ckpt['state_mean'], np.float32)
    std = np.asarray(ep_ckpt['state_std'], np.float32)
    state_names = ep_ckpt.get('state_names', ['x', 'y', 'theta'])

    # Physical conditioning uses the GROUND-TRUTH static state (normalised exactly as E_p does), so
    # D_p learns the clean state -> codes map; at rollout the dynamics' prediction takes its place.
    if args.physical_source == 'true':
        phys_raw = ex['state_static'].astype(np.float32)
    else:
        phys_raw = ex['x_hat'].astype(np.float32)
    states_norm = ((phys_raw - mean) / std).astype(np.float32)
    n = len(codes)
    print(f'{n} frames, code grid {grid_hw[0]}x{grid_hw[1]} = {grid_hw[0]*grid_hw[1]} tokens, K={K}')
    print(f'Physical conditioning: {args.physical_source} {state_names} '
          f'(mean {np.round(mean,3).tolist()}, std {np.round(std,3).tolist()})')

    train_idx, val_idx, test_idx = (np.asarray(ex[k]) for k in ('train_idx', 'val_idx', 'test_idx'))
    print(f'Split reused from stage 2: train {len(train_idx)}  val {len(val_idx)}  test {len(test_idx)}\n')

    pin = device.type == 'cuda'
    mk = lambda idx, sh: DataLoader(CodeReconDataset(codes, states_norm, idx), batch_size=args.batch_size,
                                    shuffle=sh, num_workers=args.num_workers, pin_memory=pin, drop_last=sh)
    train_loader, val_loader, test_loader = mk(train_idx, True), mk(val_idx, False), mk(test_idx, False)

    dp_config = dict(grid_hw=list(grid_hw), num_embeddings=K, state_dim=states_norm.shape[1],
                     d_res=args.d_res, d_model=args.d_model, nhead=args.nhead,
                     num_layers=args.num_layers, res_layers=args.res_layers,
                     dim_feedforward=args.dim_feedforward, dropout=args.dropout,
                     token_source=args.token_source)
    dec = PhysicalDecoder(grid_hw, K, state_dim=states_norm.shape[1], d_res=args.d_res,
                          d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
                          dim_feedforward=args.dim_feedforward, dropout=args.dropout).to(device)
    res_enc = ResidualEncoder(vq_model.codebook, grid_hw, d_model=args.d_model, nhead=args.nhead,
                              num_layers=args.res_layers, dim_feedforward=args.dim_feedforward,
                              dropout=args.dropout, d_res=args.d_res,
                              token_source=args.token_source).to(device)
    n_par = sum(p.numel() for p in dec.parameters() if p.requires_grad) + \
            sum(p.numel() for p in res_enc.parameters() if p.requires_grad)
    print(f'D_p: d_model={args.d_model} layers={args.num_layers} | E_res: layers={args.res_layers} '
          f'd_res={args.d_res} | {n_par:,} trainable parameters')
    print(f'residual_dropout={args.residual_dropout} (keeps the decoder honest about the physical input)\n')

    opt = torch.optim.AdamW(list(dec.parameters()) + list(res_enc.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)

    log = out / 'train_log.csv'
    with open(log, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr', 'seconds'])

    best_val, best_epoch = float('inf'), -1
    print('Starting training...\n')
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(dec, res_enc, train_loader, device, opt, args.residual_dropout)
        va_loss, va_acc = run_epoch(dec, res_enc, val_loader, device)
        sched.step(va_loss)
        lr = opt.param_groups[0]['lr']; dt = time.time() - t0
        print(f'Epoch {epoch}/{args.epochs} ({dt:.0f}s, lr {lr:.2e})  '
              f'train loss {tr_loss:.4f} acc {tr_acc:.4f}  |  val loss {va_loss:.4f} acc {va_acc:.4f}')
        with open(log, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, tr_loss, tr_acc, va_loss, va_acc, lr, round(dt, 1)])
        if va_loss < best_val:
            best_val, best_epoch = va_loss, epoch
            torch.save({'epoch': epoch, 'decoder_state_dict': dec.state_dict(),
                        'residual_state_dict': res_enc.state_dict(), 'dp_config': dp_config,
                        'state_mean': mean.tolist(), 'state_std': std.tolist(),
                        'state_names': state_names, 'val_loss': va_loss, 'val_acc': va_acc,
                        'vq_checkpoint': str(Path(args.vq_checkpoint).resolve()),
                        'ep_checkpoint': str(Path(args.ep_checkpoint).resolve()),
                        'args': vars(args)}, out / 'best_physical_decoder.pth')
            print(f'  saved best model (val loss {va_loss:.4f}, code acc {va_acc:.4f})')

    # ---- final evaluation
    best = safe_torch_load(out / 'best_physical_decoder.pth', map_location=device)
    dec.load_state_dict(best['decoder_state_dict']); res_enc.load_state_dict(best['residual_state_dict'])
    te_loss, te_acc = run_epoch(dec, res_enc, test_loader, device)
    px, img_t, img_p = pixel_check(dec, res_enc, vq_model, codes, states_norm, test_idx, device)
    save_pair_grid(img_t, img_p, out / 'dp_recon_test.png')
    print(f'\nBest epoch {best_epoch}  |  test code accuracy {te_acc:.4f}  (loss {te_loss:.4f})')
    print(f'Pixel MSE of D_p-decoded frames vs decoding the true codes: {px:.6f}')
    with open(out / 'test_results.txt', 'w') as f:
        f.write('Physical decoder D_p (state + residual -> discrete codes)\n')
        f.write(f'grid {grid_hw[0]}x{grid_hw[1]}  K={K}  d_res={args.d_res}  '
                f'physical={args.physical_source} {state_names}\n')
        f.write(f'best epoch {best_epoch}\nval  loss {best["val_loss"]:.4f}  acc {best["val_acc"]:.4f}\n')
        f.write(f'test loss {te_loss:.4f}  acc {te_acc:.4f}\n')
        f.write(f'pixel MSE vs true-code decode: {px:.6f}\n')
    json.dump({'best_epoch': best_epoch, 'test_code_acc': te_acc, 'test_loss': te_loss,
               'pixel_mse_vs_true_codes': px, 'dp_config': dp_config, 'args': vars(args)},
              open(out / 'test_results.json', 'w'), indent=2)
    print(f'Saved D_p to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Train the physical decoder D_p (state + residual -> codes)')
    p.add_argument('--vq_checkpoint', type=str, required=True, help='stage 1 best_model.pth')
    p.add_argument('--ep_checkpoint', type=str, required=True, help='stage 2 best_physical_encoder.pth')
    p.add_argument('--export', type=str, required=True, help='stage 2 stage2_export.npz (codes + states)')
    p.add_argument('--output_dir', type=str, default='./outputs/dp')
    p.add_argument('--physical_source', choices=['true', 'ep'], default='true',
                   help="'true': condition on ground-truth x,y,theta (recommended); 'ep': on E_p's predictions")

    p.add_argument('--d_res', type=int, default=32, help='residual (z_unint) width; keep modest so the '
                                                         'decoder must actually use the physical input')
    p.add_argument('--residual_dropout', type=float, default=0.1,
                   help='probability of blanking the residual during training')
    p.add_argument('--d_model', type=int, default=128)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--num_layers', type=int, default=3, help='D_p transformer layers')
    p.add_argument('--res_layers', type=int, default=2, help='residual-encoder transformer layers')
    p.add_argument('--dim_feedforward', type=int, default=512)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--token_source', choices=['codebook', 'codebook_ft', 'learned'], default='codebook')

    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu', action='store_true')
    main(p.parse_args())
