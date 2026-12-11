#!/usr/bin/env python
"""Paired denoising/position-guidance diagnostic derived from the uploaded PIWM scripts."""
import argparse
import json
import inspect
import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

# Run from PIWM/vq, as for the original scripts.
for directory in ('../../LSGM', '../in-conti', '../dynamic', './'):
    sys.path.insert(0, directory)
from vqE import load_vqvae, safe_torch_load
from extractorE import load_physical_encoder
from physical_decoderE import load_physical_decoder
from old_discrete_dynamics import LunarLanderDynamicsDiscrete
from constraint_checker import constraint_checker
from differentiable_checker import differentiable_constraint_loss
from setup import DiffusionProcess
from score_sde.ncsnpp_linear import NCSNppLinear
PHYS_SLOTS = [0, 1, 4]
def raw_to_normalized(x, y):
    return 0.1 * x - 1.0, 0.15 * y - 0.59

class DiscreteWM:
    """E_v + codebook + E_p + E_res + D_p + D_v + phi_theta, with a differentiable decode path."""

    def __init__(self, vq_ckpt, ep_ckpt, dp_ckpt, dyn_ckpt, device):
        self.device = device
        self.vq, self.vq_meta = load_vqvae(vq_ckpt, device)
        self.ep, mean, std, self.ep_meta = load_physical_encoder(ep_ckpt, self.vq, device)
        self.dp, self.res_enc, self.dp_meta = load_physical_decoder(dp_ckpt, self.vq, device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
        self.grid_hw = tuple(self.dp_meta['dp_config']['grid_hw'])
        self.d_res = self.dp_meta['dp_config']['d_res']
        self.image_size = tuple(self.vq_meta['image_size']) if self.vq_meta.get('image_size') else None
        self.phi = LunarLanderDynamicsDiscrete(learnable=False).to(device)
        ck = safe_torch_load(dyn_ckpt, map_location=device)
        sd = ck.get('model_state_dict', ck)
        with torch.no_grad():
            for n in ('main_engine_power', 'side_engine_power', 'gravity'):
                if n in sd:
                    getattr(self.phi, n).copy_(torch.as_tensor(sd[n]).to(device).reshape(()))
        self.phi.eval()
        self.theta = {n: float(getattr(self.phi, n)) for n in ('main_engine_power', 'side_engine_power', 'gravity')}

    @torch.no_grad()
    def encode(self, img_uint8_nchw):
        x = torch.as_tensor(img_uint8_nchw, device=self.device).float().div_(255.0)
        if self.image_size and tuple(x.shape[-2:]) != self.image_size:
            x = F.interpolate(x, size=self.image_size, mode='bilinear', align_corners=False)
        return self.vq.encode_indices(x)

    @torch.no_grad()
    def physical(self, codes):
        """-> raw-unit (x, y, theta)"""
        return self.ep(codes) * self.std + self.mean

    def phys_cond(self, phys_raw):
        """Conditioning signal for the score network, NORMALIZED.

        phys_raw is in raw Box2D units (std ~5.7, absmax ~13.5) while the residual the
        score net denoises is normalized to N(0,1). Feeding conditioning ~18x larger than
        the input makes the first layer either swamp or ignore it. Normalizing with the
        same mean/std E_p was trained against puts both on comparable scale.

        Used by BOTH the trainer and the guidance loop -- they must agree exactly or the
        checkpoint will not match inference."""
        return (phys_raw - self.mean) / self.std

    @torch.no_grad()
    def residual(self, codes):
        return self.res_enc(codes)

    @staticmethod
    def scatter6(xyt):
        z = torch.zeros(xyt.shape[0], 6, dtype=xyt.dtype, device=xyt.device)
        z[:, 0], z[:, 1], z[:, 4] = (xyt[:, 0], xyt[:, 1], xyt[:, 2])
        return z

    @torch.no_grad()
    def dynamics_step(self, xyt_i, xyt_i1, action):
        return self.phi(self.scatter6(xyt_i), self.scatter6(xyt_i1), torch.as_tensor(action, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def dynamics_step_full(self, s6_i, s6_i1, action):
        """v29's behaviour: pass the FULL 6D states straight through, velocities included.
        scatter6() zero-fills velocity, which silently breaks Euler integration
        (x_next = x + tau * x_dot is a no-op when x_dot = 0)."""
        return self.phi(s6_i, s6_i1, torch.as_tensor(action, dtype=torch.float32, device=self.device))

    def decode_soft(self, phys_raw, r, temperature=1.0, out_hw=None):
        """(physical raw, residual) -> image, DIFFERENTIABLE w.r.t. r.
        softmax over code logits then a probability-weighted codebook lookup replaces argmax."""
        phys_norm = (phys_raw - self.mean) / self.std
        logits = self.dp(phys_norm, r)
        probs = F.softmax(logits / max(temperature, 1e-06), dim=-1)
        z = probs @ self.vq.codebook
        B, L, D = z.shape
        z = z.view(B, self.grid_hw[0], self.grid_hw[1], D).permute(0, 3, 1, 2).contiguous()
        return self.vq.decode(z, out_hw)

    @torch.no_grad()
    def decode_hard(self, phys_raw, r, out_hw=None):
        """the real discrete path: argmax codes -> codebook -> D_v"""
        phys_norm = (phys_raw - self.mean) / self.std
        codes = self.dp.predict_codes(phys_norm, r)
        return (self.vq.decode_indices(codes, out_hw), codes)

def finite(x, label):
    if not torch.isfinite(x).all():
        raise RuntimeError(f"Nonfinite values in {label}")
    return x


@torch.no_grad()
def pictures(wm, phys, r, hw, temperature):
    soft = wm.decode_soft(phys, r, temperature, hw)
    hard, _ = wm.decode_hard(phys, r, hw)
    return [finite(x, 'decoded image')[0].detach().cpu() for x in (soft, hard)]


def panel(path, frames, labels, columns=6):
    # Native-resolution tiles: labels sit above, never over the pixels.
    h, w = frames[0].shape[-2:]
    tw, th = max(w, 220), h + 36
    canvas = Image.new('RGB', (columns * tw, math.ceil(len(frames)/columns) * th), '#222222')
    draw = ImageDraw.Draw(canvas)
    for k, (frame, label) in enumerate(zip(frames, labels)):
        arr = (frame.clamp(0, 1).permute(1, 2, 0).numpy()*255).round().astype('uint8')
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        x, y = (k % columns)*tw, (k // columns)*th
        canvas.paste(Image.fromarray(arr), (x, y+36))
        draw.text((x+3, y+3), label, fill='white')
    canvas.save(path)


def reverse_step(score, diffusion, z, phys_cond, t_value, noise):
    t = torch.full((z.shape[0],), t_value, device=z.device, dtype=torch.long)
    ab = diffusion.alpha_bars[t_value].to(z.device)
    previous = diffusion.alpha_bars[t_value-1].to(z.device) if t_value > 0 else z.new_tensor(1.)
    with torch.no_grad():
        eps = score(z, t, phys_cond)
        clean = (z - (1-ab).sqrt()*eps)/ab.sqrt()
        if t_value == 0:
            result = clean
        else:
            sigma = ((1-previous)/(1-ab)*(1-ab/previous)).sqrt()
            result = previous.sqrt()*clean + (1-previous-sigma.square()).clamp(min=0).sqrt()*eps + sigma*noise
    return finite(result, 'reverse diffusion').detach()


def correction(wm, score, diffusion, pure, guided, phys, tx, ty, mean, std,
               hw, args, detail_path=None):
    # Identical random draws in the two branches, without sharing latent updates.
    t_batch = torch.full((pure.shape[0],), args.t_level, device=pure.device, dtype=torch.long)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(pure.device) if pure.is_cuda else None
    pure, _ = diffusion.add_noise((pure-mean)/std, t_batch)
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, guided.device)
    guided, _ = diffusion.add_noise((guided-mean)/std, t_batch)
    condition = wm.phys_cond(phys)
    timesteps = torch.linspace(args.t_level, 0, args.num_steps).long().tolist()
    frames, labels = [], []
    selected = {0, len(timesteps)//2, len(timesteps)-1}
    for step, t in enumerate(timesteps):
        capture = detail_path is not None and step in selected
        if capture:
            frames.extend(pictures(wm, phys, guided*std+mean, hw, args.temperature))
            labels.extend([f'inner {step}, t={t}\ninput {kind}' for kind in ('soft', 'hard')])
        noise = torch.randn_like(guided) if t > 0 else torch.zeros_like(guided)
        pure = reverse_step(score, diffusion, pure, condition, t, noise)
        before = reverse_step(score, diffusion, guided, condition, t, noise)
        # This is BEFORE the current gradient, but can contain earlier guidance.
        if capture:
            frames.extend(pictures(wm, phys, before*std+mean, hw, args.temperature))
            labels.extend([f'inner {step}, t={t}\nafter denoise {kind}' for kind in ('soft', 'hard')])
        variable = before.detach().requires_grad_(True)
        image = wm.decode_soft(phys, variable*std+mean, args.temperature, hw)
        loss, _, _ = differentiable_constraint_loss(image, tx, ty, eps_x=0., eps_y=0.)
        finite(loss, 'position loss')
        if float(loss.detach()) > 0:
            gradient = finite(torch.autograd.grad(loss, variable)[0], 'position gradient')
            guided = (variable-args.guidance_scale*gradient).detach()
        else:
            guided = variable.detach()
        finite(guided, 'guided residual')
        if capture:
            frames.extend(pictures(wm, phys, guided*std+mean, hw, args.temperature))
            labels.extend([f'inner {step}, t={t}\nafter position {kind}' for kind in ('soft', 'hard')])
    if detail_path is not None:
        panel(detail_path, frames, labels, columns=6)
    return pure*std+mean, guided*std+mean, before*std+mean


def main(args):
    for name in ('vq_checkpoint', 'ep_checkpoint', 'dp_checkpoint', 'dynamics_checkpoint',
                 'score_checkpoint', 'residual_mean', 'residual_std'):
        path = Path(getattr(args, name))
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'{name}: {path}')
    files = sorted(Path(args.test_dir).rglob('*.npz'))[:args.max_files]
    if not files:
        raise RuntimeError('No NPZ trajectories found')
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use a GPU allocation or explicitly pass --cpu')
    device = torch.device('cpu' if args.cpu else 'cuda')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wm = DiscreteWM(args.vq_checkpoint, args.ep_checkpoint, args.dp_checkpoint,
                    args.dynamics_checkpoint, device)
    inspect.signature(wm.phi.forward).bind(None, None, None)
    for model in (wm.vq, wm.ep, wm.dp, wm.res_enc, wm.phi):
        model.eval()
        model.requires_grad_(False)
    score = NCSNppLinear(latent_dim=wm.d_res, physical_dim=3, nf=128,
                        ch_mult=(1, 2, 2), num_res_blocks=2, temb_dim=128).to(device)
    score.load_state_dict(safe_torch_load(args.score_checkpoint, map_location=device)['score_net'])
    score.eval().requires_grad_(False)
    mean = torch.as_tensor(np.load(args.residual_mean, allow_pickle=False), device=device, dtype=torch.float32).reshape(-1)
    std = torch.as_tensor(np.load(args.residual_std, allow_pickle=False), device=device, dtype=torch.float32).reshape(-1)
    if mean.numel() != wm.d_res or std.numel() != wm.d_res or not (std > 0).all():
        raise RuntimeError('Residual statistics must match d_res and std must be positive')
    finite(mean, 'mean'); finite(std, 'std'); finite(wm.std, 'physical std')
    if not (wm.std > 0).all():
        raise RuntimeError('Physical std must be positive')
    diffusion = DiffusionProcess(T=1000, device=device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out/'config.json').write_text(json.dumps(vars(args), indent=2))
    completed = 0
    print(f'Loaded models: residual width {wm.d_res}; output {out}', flush=True)
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            images, states, actions = data['image'], data['lander_raw'], data['action']
        if images.ndim != 4 or states.ndim != 2 or states.shape[1] != 6:
            raise RuntimeError(f'Invalid image/state shapes: {path}')
        if images.shape[-1] in (1, 3):
            images = images.transpose(0, 3, 1, 2)
        if images.shape[1] != 3 or images.dtype != np.uint8:
            raise RuntimeError(f'Expected uint8 RGB frames: {path}')
        count = min(len(actions)-1, len(images)-2)
        if len(states) < count+1 or actions[:count+1].size != count+1:
            raise RuntimeError(f'Misaligned states/actions: {path}')
        for i in range(count):
            if completed >= args.max_frames:
                break
            # No initial visibility/error filtering: iteration-0 failures are diagnostic too.
            torch.manual_seed(args.seed+completed)
            s1 = torch.as_tensor(states[i:i+1], dtype=torch.float32, device=device)
            s2 = torch.as_tensor(states[i+1:i+2], dtype=torch.float32, device=device)
            prediction = finite(wm.dynamics_step_full(s1, s2, [float(actions[i+1].item())]), 'dynamics')
            phys = prediction[:, PHYS_SLOTS]
            x, y = raw_to_normalized(float(prediction[0, 0]), float(prediction[0, 1]))
            tx, ty = phys.new_tensor([x]), phys.new_tensor([y])
            residual = wm.residual(wm.encode(images[i+2:i+3]))
            pure, guided = residual.clone(), residual.clone()
            hw = tuple(images.shape[-2:])
            folder = out/f'frame_{completed:04d}'
            folder.mkdir()
            reference = torch.as_tensor(images[i+2].copy()).float()/255.
            initial = pictures(wm, phys, residual, hw, args.temperature)
            tracks = {(name, kind): [reference, initial[k]]
                      for name in ('denoise_only', 'pre_position', 'post_position')
                      for k, kind in enumerate(('soft', 'hard'))}
            records = []
            (folder/'source.json').write_text(json.dumps({'trajectory': str(path), 'i': i,
                'target_xy': [x, y], 'seed': args.seed+completed}, indent=2))
            for iteration in range(1, args.max_iterations+1):
                detail = folder/f'inner_outer_{iteration:02d}.png' if completed < args.detail_frames else None
                pure, guided, before = correction(wm, score, diffusion, pure, guided, phys,
                                                  tx, ty, mean, std, hw, args, detail)
                for name, latent in (('denoise_only', pure), ('pre_position', before), ('post_position', guided)):
                    pair = pictures(wm, phys, latent, hw, args.temperature)
                    for kind, picture in zip(('soft', 'hard'), pair):
                        tracks[name, kind].append(picture)
                        result = constraint_checker(picture.permute(1, 2, 0).numpy(), x, y, 0.)
                        records.append({'iteration': iteration, 'branch': name, 'decode': kind,
                                        'visible': bool(result['visible']),
                                        'x_err': float(result['x_err']) if result['visible'] else None,
                                        'y_err': float(result['y_err']) if result['visible'] else None})
                print(f'frame {completed+1}/{args.max_frames}, outer {iteration}/{args.max_iterations}', flush=True)
            labels = ['Real I+2', 'Initial reconstruction'] + [f'Outer {k}' for k in range(1, args.max_iterations+1)]
            for (name, kind), frames in tracks.items():
                panel(folder/f'{name}_{kind}.png', frames, labels)
            (folder/'metrics.json').write_text(json.dumps(records, indent=2))
            completed += 1
            (out/'progress.json').write_text(json.dumps({'completed_frames': completed, 'requested_frames': args.max_frames}))
        if completed >= args.max_frames:
            break
    if completed == 0:
        raise RuntimeError('No usable frame triplets found')
    print(f'Finished {completed} frames. Images: {out}', flush=True)
    if completed < args.max_frames:
        print('Dataset/file limit exhausted before requested frame count.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('vq_checkpoint', 'ep_checkpoint', 'dp_checkpoint', 'dynamics_checkpoint',
                 'score_checkpoint', 'residual_mean', 'residual_std', 'test_dir', 'out_dir'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--max_frames', type=int, default=200)
    p.add_argument('--max_files', type=int, default=200)
    p.add_argument('--max_iterations', type=int, default=25)
    p.add_argument('--detail_frames', type=int, default=5)
    p.add_argument('--t_level', type=int, default=20)
    p.add_argument('--num_steps', type=int, default=100)
    p.add_argument('--guidance_scale', type=float, default=5.)
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    if min(args.max_frames, args.max_files, args.max_iterations, args.num_steps) < 1:
        p.error('Frame/file/iteration/step counts must be positive')
    if not 0 <= args.t_level < 1000 or args.detail_frames < 0 or args.temperature <= 0:
        p.error('Invalid t_level, detail_frames, or temperature')
    main(args)
