#!/usr/bin/env python
"""
rollout_piwmE.py -- the full extrinsic-discrete PIWM loop (Mao et al., Fig. 7)

Links every trained stage and produces a PREDICTED FRAME i+2 from two observed frames i, i+1:

    y_i, y_{i+1}
        --E_v-->        continuous latent
        --codebook-->   discrete latent z*_i, z*_{i+1}
        --E_p-->        static physical states x_hat_i, x_hat_{i+1}   (x, y, theta)
        --phi_theta-->  predicted physical state x_hat_{i+2}          (with action a_{i+1})
        --D_p-->        discrete latent z*_{i+2}                      (+ residual from frame i+1)
        --codebook-->   continuous latent
        --D_v-->        PREDICTED FRAME y_{i+2}

The residual (z_unint) is taken from frame i+1: E_p keeps only x, y, theta, so terrain, flags and
background have to come from somewhere for a full frame to be drawn. Over two steps (0.16 s) the
scene content is essentially static, so carrying frame i+1's residual forward is the natural choice.
Use --residual_source true_next to see the ceiling (residual taken from the true frame i+2).

phi_theta reads only indices 0, 1, 4 of its 6-D input and recomputes the velocities by
finite-differencing them, so E_p's three outputs are scattered into [x, y, _, _, theta, _] and the
velocity slots are never touched.

    python rollout_piwmE.py \
        --vq_checkpoint outputs/vq/best_model.pth \
        --ep_checkpoint outputs/ep/best_physical_encoder.pth \
        --dp_checkpoint outputs/dp/best_physical_decoder.pth \
        --dynamics_checkpoint outputs/dynamics/best.pt \
        --data_path /path/to/lunar_discrete/train \
        --output_dir outputs/rollout --num_samples 8

Outputs
    rollout_predictions.png   rows: frame i | frame i+1 | TRUE i+2 | PREDICTED i+2 | VQ ceiling
    rollout_metrics.json      pixel MSE / PSNR, code accuracy, physical-state error
    predicted_frames.npz      the raw predicted frames and states, for downstream use
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vqE import load_vqvae, frames_to_tensor, safe_torch_load
from extractorE import load_physical_encoder
from physical_decoderE import load_physical_decoder
from lunar_discrete import LunarLanderDynamicsDiscrete

PHYS_SLOTS = [0, 1, 4]          # where x, y, theta live in the 6-D lander_raw layout


class PIWMRollout:
    """Every trained component of the extrinsic-discrete PIWM, wired into one predict() call."""

    def __init__(self, vq_ckpt, ep_ckpt, dp_ckpt, dyn_ckpt, device='cpu'):
        self.device = torch.device(device)
        self.vq, self.vq_meta = load_vqvae(vq_ckpt, self.device)
        self.ep, self.mean, self.std, self.ep_meta = load_physical_encoder(ep_ckpt, self.vq, self.device)
        self.dp, self.res_enc, self.dp_meta = load_physical_decoder(dp_ckpt, self.vq, self.device)

        self.phi = LunarLanderDynamicsDiscrete(learnable=False).to(self.device)
        ck = safe_torch_load(dyn_ckpt, map_location=self.device)
        sd = ck.get('model_state_dict', ck)
        # the fitted constants are Parameters in the checkpoint but buffers here; copy by value
        with torch.no_grad():
            for name in ('main_engine_power', 'side_engine_power', 'gravity'):
                if name in sd:
                    getattr(self.phi, name).copy_(torch.as_tensor(sd[name]).to(self.device).reshape(()))
        self.phi.eval()
        self.theta = {n: float(getattr(self.phi, n)) for n in
                      ('main_engine_power', 'side_engine_power', 'gravity')}

        self.image_size = tuple(self.vq_meta['image_size']) if self.vq_meta.get('image_size') else None
        self.mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=self.device)
        self.std_t = torch.as_tensor(self.std, dtype=torch.float32, device=self.device)
        self.state_dims = self.ep_meta.get('state_dims', PHYS_SLOTS)

    # ------------------------------------------------------------------ pieces of the loop
    @torch.no_grad()
    def encode(self, frames_uint8):
        """frames (B,C,H,W) uint8 -> discrete latent z* (B,Hq,Wq)"""
        x = frames_to_tensor(frames_uint8, self.image_size, self.device)
        return self.vq.encode_indices(x)

    @torch.no_grad()
    def to_physical(self, codes):
        """z* -> physical state in RAW units (B, 3) = (x, y, theta)"""
        return self.ep(codes) * self.std_t + self.mean_t

    @staticmethod
    def scatter6(xyt):
        """(B,3) x,y,theta -> (B,6) [x, y, 0, 0, theta, 0]; phi_theta never reads the velocity slots."""
        z = torch.zeros(xyt.shape[0], 6, dtype=xyt.dtype, device=xyt.device)
        z[:, 0], z[:, 1], z[:, 4] = xyt[:, 0], xyt[:, 1], xyt[:, 2]
        return z

    @torch.no_grad()
    def step_dynamics(self, xyt_i, xyt_i1, action):
        """(x_hat_i, x_hat_{i+1}, a_{i+1}) -> predicted 6-D state at i+2 (raw units)"""
        return self.phi(self.scatter6(xyt_i), self.scatter6(xyt_i1),
                        torch.as_tensor(action, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def decode_physical(self, xyt_next, residual_codes, sample=False):
        """(predicted x,y,theta, codes to take the residual from) -> predicted z*_{i+2}"""
        phys_norm = (xyt_next - self.mean_t) / self.std_t
        r = self.res_enc(residual_codes)
        return self.dp.predict_codes(phys_norm, r, sample=sample)

    @torch.no_grad()
    def rollout(self, frame_i, frame_i1, actions, horizon=1, out_hw=None, residual_codes=None,
                sample=False):
        """Autoregressive multi-step prediction.

        Observes frames i, i+1 once, then closes the loop: phi_theta's own output becomes its next
        input, so nothing after the first two frames is ever observed again.

            x_hat_{i+2+k} = phi_theta( x_hat_{i+k}, x_hat_{i+1+k}, a_{i+1+k} )

        actions: (B, horizon) the real action sequence a_{i+1} ... a_{i+horizon} (the world model has
        no policy, so the dataset's actions are replayed).
        Returns dict with per-step states (B, horizon, 6), codes and frames.
        """
        codes_i = self.encode(frame_i)
        codes_i1 = self.encode(frame_i1)
        prev = self.to_physical(codes_i)      # x_hat_i
        cur = self.to_physical(codes_i1)      # x_hat_{i+1}
        res_src = codes_i1 if residual_codes is None else residual_codes
        r = self.res_enc(res_src)             # residual is fixed from the last OBSERVED frame

        states, frames, codes_out = [], [], []
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if actions.ndim == 1:
            actions = actions.unsqueeze(1)
        for k in range(horizon):
            nxt6 = self.phi(self.scatter6(prev), self.scatter6(cur), actions[:, k])
            xyt = nxt6[:, PHYS_SLOTS]
            phys_norm = (xyt - self.mean_t) / self.std_t
            c = self.dp.predict_codes(phys_norm, r, sample=sample)
            states.append(nxt6); codes_out.append(c)
            frames.append(self.decode_image(c, out_hw))
            prev, cur = cur, xyt          # close the loop: predictions become the next inputs
        return dict(states=torch.stack(states, 1), codes=torch.stack(codes_out, 1),
                    frames=torch.stack(frames, 1), xyt_i=self.to_physical(codes_i),
                    xyt_i1=self.to_physical(codes_i1))

    @torch.no_grad()
    def decode_image(self, codes, out_hw=None):
        """z* -> frame, via the codebook and D_v"""
        return self.vq.decode_indices(codes, out_hw)

    # ------------------------------------------------------------------ the whole loop
    @torch.no_grad()
    def predict(self, frame_i, frame_i1, action_i1, out_hw=None, residual_codes=None, sample=False):
        """frames (B,C,H,W) uint8 + action[i+1] -> dict with the predicted frame i+2 and everything
        computed on the way there."""
        codes_i = self.encode(frame_i)
        codes_i1 = self.encode(frame_i1)
        xyt_i = self.to_physical(codes_i)
        xyt_i1 = self.to_physical(codes_i1)
        state_next6 = self.step_dynamics(xyt_i, xyt_i1, action_i1)
        xyt_next = state_next6[:, PHYS_SLOTS]
        res_src = codes_i1 if residual_codes is None else residual_codes
        codes_next = self.decode_physical(xyt_next, res_src, sample=sample)
        frame_next = self.decode_image(codes_next, out_hw)
        return dict(codes_i=codes_i, codes_i1=codes_i1, xyt_i=xyt_i, xyt_i1=xyt_i1,
                    state_next6=state_next6, xyt_next=xyt_next,
                    codes_next=codes_next, frame_next=frame_next)


# ==================================================================================== utils

def psnr(a, b):
    mse = float(F.mse_loss(a, b).item())
    return (10.0 * np.log10(1.0 / max(mse, 1e-12))), mse


def save_rows(rows, labels, path, max_cols=8):
    """rows: list of (B,C,H,W) tensors in [0,1]; stacks them as labelled rows of a single PNG."""
    n = min(max_cols, rows[0].shape[0])
    strips = [torch.cat(list(r[:n].float().clamp(0, 1)), dim=2) for r in rows]
    grid = torch.cat(strips, dim=1)
    arr = (grid.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = arr[..., 0]
    try:
        from PIL import Image, ImageDraw
        img = Image.fromarray(arr)
        h = arr.shape[0] // len(rows)
        d = ImageDraw.Draw(img)
        for k, lab in enumerate(labels):
            d.text((3, k * h + 3), lab, fill=(255, 255, 0) if arr.ndim == 3 else 255)
        img.save(path)
    except Exception:
        np.save(str(path).replace('.png', '.npy'), arr)


def load_few_trajectories(data_path, n_files=40, frame_key=None, state_key=None, action_key=None):
    """Read only the first n_files trajectory .npz files. The rollout needs a handful of consecutive
    frames, so it must never pull the whole dataset into RAM (30k shards will not fit in a small
    interactive session)."""
    import glob as _glob
    p = Path(data_path)
    if p.is_file():
        files = [str(p)]
    else:
        files = sorted(_glob.glob(str(p / '*.npz')))
        if not files:
            files = sorted(_glob.glob(str(p / '**' / '*.npz'), recursive=True))
    if not files:
        raise SystemExit(f'no .npz under {data_path}')
    files = files[:max(1, n_files)]

    FK = [frame_key] if frame_key else ['image', 'frame', 'imgs', 'frames', 'obs']
    SK = [state_key] if state_key else ['lander_raw', 'state', 'states']
    AK = [action_key] if action_key else ['action', 'actions', 'acts']
    frames, states, actions, ep_ids = [], [], [], []
    for k, f in enumerate(files):
        with np.load(f, allow_pickle=False) as d:
            fk = next((x for x in FK if x in d.files), None)
            sk = next((x for x in SK if x in d.files), None)
            ak = next((x for x in AK if x in d.files), None)
            if fk is None or sk is None or ak is None:
                continue
            img = np.asarray(d[fk])
            if img.ndim == 4 and img.shape[-1] in (1, 3, 4):      # NHWC -> NCHW
                img = img.transpose(0, 3, 1, 2)
            if img.dtype != np.uint8:
                img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            s = np.asarray(d[sk], np.float32)
            a_raw = np.asarray(d[ak])
            a = a_raw.reshape(len(a_raw), -1)[:, 0]      # actions are one SHORTER than states
            m = min(len(img), len(s), len(a))
            frames.append(img[:m]); states.append(s[:m]); actions.append(a[:m])
            ep_ids.append(np.full(m, k, np.int64))
    if not frames:
        raise SystemExit(f'could not read frames/states/actions from {files[:3]}')
    print(f'[data] read {len(frames)} trajectory files from {data_path}  '
          f'({sum(len(x) for x in frames)} frames)')
    return (np.concatenate(frames), np.concatenate(states),
            np.concatenate(actions), np.concatenate(ep_ids))


def main(args):
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    print(f'Using device: {device}')

    print('Loading the trained PIWM components...')
    piwm = PIWMRollout(args.vq_checkpoint, args.ep_checkpoint, args.dp_checkpoint,
                       args.dynamics_checkpoint, device)
    print(f'  phi_theta constants: {piwm.theta}')
    print(f'  E_p predicts dims {piwm.state_dims} (x, y, theta), image size {piwm.image_size}')

    frames, states, acts, ep_ids = load_few_trajectories(
        args.data_path, n_files=args.num_files, frame_key=args.frame_key,
        state_key=args.state_key, action_key=args.action_key)


    # ---------------------------------------------------------------- multi-step horizon
    if args.horizon > 1:
        H = args.horizon
        ok = np.ones(len(frames) - (H + 1), bool)
        for k in range(H + 2):                       # whole window must stay in one episode
            ok &= ep_ids[k:len(ok) + k] == ep_ids[:len(ok)]
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            raise SystemExit(f'no episode is long enough for horizon {H}')
        rng = np.random.RandomState(args.seed)
        sel = np.sort(rng.choice(cand, size=min(args.num_samples, len(cand)), replace=False))
        print(f'  {len(cand)} windows long enough; rolling {len(sel)} of them {H} steps\n')

        hw = tuple(frames.shape[-2:])
        acts_seq = np.stack([acts[sel + 1 + k] for k in range(H)], 1)      # a_{i+1} ... a_{i+H}
        r = piwm.rollout(frames[sel], frames[sel + 1], acts_seq, horizon=H, out_hw=hw,
                         sample=args.sample)

        # per-step accuracy against the true trajectory
        true_states = np.stack([states[sel + 2 + k] for k in range(H)], 1)     # (B, H, 6)
        pred_xyt = r['states'][:, :, PHYS_SLOTS].cpu().numpy()
        true_xyt = true_states[:, :, PHYS_SLOTS]
        step_rmse = np.sqrt(((pred_xyt - true_xyt) ** 2).mean(axis=(0, 2)))    # (H,)
        per_dim = np.sqrt(((pred_xyt - true_xyt) ** 2).mean(axis=0))           # (H, 3)

        print('=' * 62)
        print('step |  state RMSE  |    x        y      theta   | frame MSE')
        frame_mse = []
        for k in range(H):
            t = frames_to_tensor(frames[sel + 2 + k], piwm.image_size, device)
            m = float(F.mse_loss(r['frames'][:, k], t).item())
            frame_mse.append(m)
            print(f'{k+1:4d} |  {step_rmse[k]:10.4f}  | {per_dim[k,0]:7.3f} {per_dim[k,1]:7.3f} '
                  f'{per_dim[k,2]:7.3f}  | {m:.6f}')
        print('=' * 62)
        print(f'drift: step 1 RMSE {step_rmse[0]:.4f} -> step {H} RMSE {step_rmse[-1]:.4f}')

        # one row of true frames, one row of predictions, across the horizon (first sample)
        s0 = 0
        true_row = torch.stack([frames_to_tensor(frames[sel[s0] + 2 + k][None], piwm.image_size, device)[0]
                                for k in range(H)])
        pred_row = r['frames'][s0]
        save_rows([true_row, pred_row], [f'TRUE i+2..i+{H+1}', f'PRED i+2..i+{H+1}'],
                  out / f'rollout_horizon{H}.png', max_cols=H)

        np.savez_compressed(out / 'rollout_horizon.npz', pred_frames=r['frames'].cpu().numpy(),
                            pred_states=r['states'].cpu().numpy(), true_states=true_states,
                            step_rmse=step_rmse, frame_mse=np.asarray(frame_mse), indices=sel)
        json.dump(dict(horizon=H, step_rmse=step_rmse.tolist(), frame_mse=frame_mse,
                       per_dim_rmse=per_dim.tolist(), theta=piwm.theta,
                       n_samples=int(len(sel))), open(out / 'rollout_horizon_metrics.json', 'w'), indent=2)
        print(f'Saved rollout_horizon{H}.png and metrics to {out}')
        return

    # single-step: pick triples (i, i+1, i+2) inside one episode
    ok = (ep_ids[:-2] == ep_ids[1:-1]) & (ep_ids[1:-1] == ep_ids[2:])
    cand = np.flatnonzero(ok)
    if args.start_index is not None:
        cand = cand[cand >= args.start_index]
    if len(cand) == 0:
        raise SystemExit('no valid within-episode triples found')
    rng = np.random.RandomState(args.seed)
    sel = np.sort(rng.choice(cand, size=min(args.num_samples, len(cand)), replace=False))
    print(f'  {len(cand)} valid triples; predicting {len(sel)} of them\n')

    f_i = frames[sel]; f_i1 = frames[sel + 1]; f_i2 = frames[sel + 2]
    a_i1 = acts[sel + 1]
    hw = tuple(frames.shape[-2:])

    res_codes = None
    if args.residual_source == 'true_next':          # ceiling: residual from the true future frame
        res_codes = piwm.encode(f_i2)
    r = piwm.predict(f_i, f_i1, a_i1, out_hw=hw, residual_codes=res_codes, sample=args.sample)

    true_i2 = frames_to_tensor(f_i2, piwm.image_size, device)
    true_codes_i2 = piwm.encode(f_i2)
    vq_ceiling = piwm.decode_image(true_codes_i2, hw)     # what D_v can do with the TRUE codes

    p_psnr, p_mse = psnr(r['frame_next'], true_i2)
    c_psnr, c_mse = psnr(vq_ceiling, true_i2)
    code_acc = float((r['codes_next'] == true_codes_i2).float().mean().item())

    # physical-state accuracy of the dynamics step itself
    true_xyt = torch.as_tensor(states[sel + 2][:, piwm.state_dims], dtype=torch.float32, device=device)
    state_rmse = torch.sqrt(((r['xyt_next'] - true_xyt) ** 2).mean(0)).cpu().numpy()

    print('=' * 62)
    print(f'predicted frame i+2 vs true : MSE {p_mse:.6f}   PSNR {p_psnr:.2f} dB')
    print(f'VQ ceiling (true codes)     : MSE {c_mse:.6f}   PSNR {c_psnr:.2f} dB')
    print(f'code accuracy of D_p        : {code_acc:.4f}')
    print(f'physical state RMSE (x, y, theta): {np.round(state_rmse, 4).tolist()}')
    print('=' * 62)

    save_rows([frames_to_tensor(f_i, piwm.image_size, device),
               frames_to_tensor(f_i1, piwm.image_size, device),
               true_i2, r['frame_next'], vq_ceiling],
              ['i', 'i+1', 'TRUE i+2', 'PRED i+2', 'VQ ceiling'],
              out / 'rollout_predictions.png', max_cols=args.num_samples)

    np.savez_compressed(out / 'predicted_frames.npz',
                        pred_frame=r['frame_next'].cpu().numpy(),
                        true_frame=true_i2.cpu().numpy(),
                        pred_codes=r['codes_next'].cpu().numpy(),
                        true_codes=true_codes_i2.cpu().numpy(),
                        pred_state6=r['state_next6'].cpu().numpy(),
                        true_state=states[sel + 2], indices=sel)
    json.dump(dict(pred_mse=p_mse, pred_psnr=p_psnr, vq_ceiling_mse=c_mse, vq_ceiling_psnr=c_psnr,
                   code_accuracy=code_acc, state_rmse=state_rmse.tolist(),
                   theta=piwm.theta, residual_source=args.residual_source,
                   n_samples=int(len(sel))), open(out / 'rollout_metrics.json', 'w'), indent=2)
    print(f'Saved rollout_predictions.png, predicted_frames.npz and rollout_metrics.json to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Full PIWM loop: two frames in, predicted frame i+2 out')
    p.add_argument('--vq_checkpoint', type=str, required=True)
    p.add_argument('--ep_checkpoint', type=str, required=True)
    p.add_argument('--dp_checkpoint', type=str, required=True)
    p.add_argument('--dynamics_checkpoint', type=str, required=True)
    p.add_argument('--data_path', type=str, required=True)
    p.add_argument('--output_dir', type=str, default='./outputs/rollout')
    p.add_argument('--num_samples', type=int, default=8)
    p.add_argument('--horizon', type=int, default=1,
                   help='steps to predict autoregressively; >1 feeds phi_theta its own output back in')
    p.add_argument('--start_index', type=int, default=None, help='only use triples at or after this frame')
    p.add_argument('--num_files', type=int, default=40,
                   help='how many trajectory .npz files to read (keep small: the rollout only needs '
                        'a few consecutive frames)')
    p.add_argument('--frame_key', type=str, default=None)
    p.add_argument('--state_key', type=str, default=None, help="default tries lander_raw first")
    p.add_argument('--action_key', type=str, default=None)
    p.add_argument('--residual_source', choices=['prev', 'true_next'], default='prev',
                   help="'prev': residual from frame i+1 (the real setting); "
                        "'true_next': from the true frame i+2 (upper bound on D_p)")
    p.add_argument('--sample', action='store_true', help='sample codes instead of argmax')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cpu', action='store_true')
    main(p.parse_args())
