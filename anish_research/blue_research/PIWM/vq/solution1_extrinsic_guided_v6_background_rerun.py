#!/usr/bin/env python
"""
solution1_extrinsic_discrete_guided.py
Adapted from solution1_intrinsic_dynamics_guided_v1.py (v29) for the EXTRINSIC-DISCRETE world model.

WHAT CHANGED vs v29 -------------------------------------------------------------------------
v29 (intrinsic, continuous)                  this file (extrinsic, discrete)
  IntrinsicVAE, latent 128                     VQ-VAE (E_v, codebook, D_v)
  z_fixed  = mu[:, :3]      (physical)         x_hat = E_p(z*)          -> physical, 3 dims
  z_unint  = mu[:, 3:]      (125 dims)         r     = E_res(z*)        -> residual, d_res dims
  vae.decode(cat(z_fixed, z_unint))            D_p(x_hat, r) -> code logits -> codebook -> D_v
  dynamics on GROUND-TRUTH lander_raw[i,i+1]   dynamics on E_p's OWN predictions from images i,i+1

Two things that genuinely had to be solved, not just renamed:

1. DIFFERENTIABILITY. v29 back-propagates the constraint loss through vae.decode into the latent.
   Here the decode path goes through argmax over 512 codes, which has no gradient. So guidance uses a
   SOFT decode -- softmax over the code logits, then a probability-weighted codebook lookup -- which
   is differentiable end to end back to r. Evaluation still uses the hard argmax decode, so the
   reported numbers describe the real discrete model. (Measured soft-vs-hard image MSE ~5e-4, i.e.
   the surrogate the gradient sees is very close to the frame actually scored.)

2. WHAT GETS CORRECTED. In v29 the corrected variable is z_unint (125 dims of a continuous VAE).
   Here it is the residual r (d_res dims from physical_decoderE.py). A score network trained on
   v29's z_unint therefore CANNOT be used here -- different model, different width. Two modes:
     --guidance direct     gradient descent on r against the constraint loss (no score net needed)
     --guidance diffusion  the v29 noise -> guided-reverse-diffusion loop, which requires a score
                           network trained on THIS model's residual (see --score_checkpoint)

    python solution1_extrinsic_discrete_guided.py \
        --vq_checkpoint outputs/vq/best_model.pth \
        --ep_checkpoint outputs/ep/best_physical_encoder.pth \
        --dp_checkpoint outputs/dp/best_physical_decoder.pth \
        --dynamics_checkpoint outputs/dynamics/best.pt \
        --test_dir ./data/lunar/lunar_discrete/train/shard_0029 \
        --guidance direct
"""

import argparse
import glob
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, './')
sys.path.insert(0, '../../LSGM')
sys.path.insert(0, '../in-conti')
sys.path.insert(0, '../dynamic')
sys.path.insert(0, './')

from vqE import load_vqvae, safe_torch_load
from extractorE import load_physical_encoder
from physical_decoderE import load_physical_decoder
from old_discrete_dynamics import LunarLanderDynamicsDiscrete

# these come from the existing repo and are used unchanged
from constraint_checker import constraint_checker
from differentiable_checker import differentiable_constraint_loss, soft_purple_mask

PHYS_SLOTS = [0, 1, 4]

# raw -> normalized conversion, unchanged from v29
X_SCALE, X_OFFSET = 0.1, -1.0
Y_SCALE, Y_OFFSET = 0.15, -0.59


def raw_to_normalized(x_raw, y_raw):
    return X_SCALE * x_raw + X_OFFSET, Y_SCALE * y_raw + Y_OFFSET


# ============================================================ the discrete world model wrapper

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
        self.theta = {n: float(getattr(self.phi, n)) for n in
                      ('main_engine_power', 'side_engine_power', 'gravity')}

    # ---- perception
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
        z[:, 0], z[:, 1], z[:, 4] = xyt[:, 0], xyt[:, 1], xyt[:, 2]
        return z

    @torch.no_grad()
    def dynamics_step(self, xyt_i, xyt_i1, action):
        return self.phi(self.scatter6(xyt_i), self.scatter6(xyt_i1),
                        torch.as_tensor(action, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def dynamics_step_full(self, s6_i, s6_i1, action):
        """v29's behaviour: pass the FULL 6D states straight through, velocities included.
        scatter6() zero-fills velocity, which silently breaks Euler integration
        (x_next = x + tau * x_dot is a no-op when x_dot = 0)."""
        return self.phi(s6_i, s6_i1,
                        torch.as_tensor(action, dtype=torch.float32, device=self.device))

    # ---- decode: soft (differentiable, for guidance) and hard (discrete, for scoring)
    def decode_soft(self, phys_raw, r, temperature=1.0, out_hw=None):
        """(physical raw, residual) -> image, DIFFERENTIABLE w.r.t. r.
        softmax over code logits then a probability-weighted codebook lookup replaces argmax."""
        phys_norm = (phys_raw - self.mean) / self.std
        logits = self.dp(phys_norm, r)                                   # (B, L, K)
        probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
        z = probs @ self.vq.codebook                                     # (B, L, D)
        B, L, D = z.shape
        z = z.view(B, self.grid_hw[0], self.grid_hw[1], D).permute(0, 3, 1, 2).contiguous()
        return self.vq.decode(z, out_hw)

    def decode_soft_masked(self, phys_raw, r, keep_grid, ref_probs, temperature=1.0, out_hw=None):
        """Differential-Diffusion-style spatial blend, applied at the CODE GRID.

        r is a flat (B, d_res) vector with no spatial axes, so a per-pixel change map
        cannot be applied to it directly. The first place spatial structure exists is the
        code logits (B, L, K) with L = grid_h * grid_w -- so the blend happens there.

            keep_grid : (1, L, 1) in [0,1]. 1 = use the guided codes (editable, i.e. the
                        lander region), 0 = pin to the reference codes (frozen background).
            ref_probs : (B, L, K) code probabilities of the reference (pre-guidance) decode.

        Because frozen positions are replaced rather than penalized, no gradient flows
        back through them -- the background is not merely discouraged from changing, it
        is structurally unable to. That is the key difference from a background loss."""
        phys_norm = (phys_raw - self.mean) / self.std
        logits = self.dp(phys_norm, r)                                   # (B, L, K)
        probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
        probs = keep_grid * probs + (1.0 - keep_grid) * ref_probs        # spatial blend
        z = probs @ self.vq.codebook                                     # (B, L, D)
        B, L, D = z.shape
        z = z.view(B, self.grid_hw[0], self.grid_hw[1], D).permute(0, 3, 1, 2).contiguous()
        return self.vq.decode(z, out_hw)

    def code_probs(self, phys_raw, r, temperature=1.0):
        """Code probabilities (B, L, K) for a given residual -- used to build the reference."""
        phys_norm = (phys_raw - self.mean) / self.std
        logits = self.dp(phys_norm, r)
        return F.softmax(logits / max(temperature, 1e-6), dim=-1)

    @torch.no_grad()
    def decode_hard_masked(self, phys_raw, r, keep_grid, ref_probs, temperature=1.0, out_hw=None):
        """Discrete decode with the same spatial blend as decode_soft_masked, so the image
        that gets SCORED matches the one guidance was shaping."""
        phys_norm = (phys_raw - self.mean) / self.std
        logits = self.dp(phys_norm, r)
        probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
        probs = keep_grid * probs + (1.0 - keep_grid) * ref_probs
        # argmax over the codebook gives FLAT (B, L); decode_indices expects the 2D grid
        # (B, gh, gw), which is what dp.predict_codes returns in the unmasked path.
        codes = probs.argmax(dim=-1).view(-1, self.grid_hw[0], self.grid_hw[1])
        return self.vq.decode_indices(codes, out_hw), codes

    @torch.no_grad()
    def decode_hard(self, phys_raw, r, out_hw=None):
        """the real discrete path: argmax codes -> codebook -> D_v"""
        phys_norm = (phys_raw - self.mean) / self.std
        codes = self.dp.predict_codes(phys_norm, r)
        return self.vq.decode_indices(codes, out_hw), codes


def build_change_map(img, grid_hw, radius, softness, device):
    """Differential-Diffusion 'change map': how much each location is allowed to change.

    1.0 at the lander, falling smoothly to 0.0 past `radius`. Built at the CODE GRID
    resolution (grid_hw), since that is where the spatial blend happens.

    The center comes from the checker's own soft purple mask, so 'lander' means exactly
    what the constraint checker already considers the lander.

    Returns (1, L, 1) with L = grid_h * grid_w, ready to broadcast against (B, L, K).
    """
    gh, gw = grid_hw
    with torch.no_grad():
        mask = soft_purple_mask(img)                       # (B, H, W), from the real checker
        B, H, W = mask.shape
        ys = torch.arange(H, dtype=torch.float32, device=device).view(1, H, 1)
        xs = torch.arange(W, dtype=torch.float32, device=device).view(1, 1, W)
        total = mask.sum(dim=[1, 2]) + 1e-8
        cy = (mask * ys).sum(dim=[1, 2]) / total           # lander centroid, image pixels
        cx = (mask * xs).sum(dim=[1, 2]) / total

        # express the centroid in grid coordinates
        gy = cy / H * gh
        gx = cx / W * gw

        gys = torch.arange(gh, dtype=torch.float32, device=device).view(1, gh, 1)
        gxs = torch.arange(gw, dtype=torch.float32, device=device).view(1, 1, gw)
        dist = torch.sqrt((gys - gy.view(-1, 1, 1)) ** 2 + (gxs - gx.view(-1, 1, 1)) ** 2)
        change = torch.sigmoid((radius - dist) / max(softness, 1e-6))    # (B, gh, gw)
    return change.view(change.shape[0], gh * gw, 1)        # (B, L, 1)


def correct_diffusion_dd(wm, score_net, diffusion, r, phys_raw, true_x, true_y, r_mean, r_std,
                         change_map, ref_probs,
                         t_level=20, num_steps=100, guidance_scale=1.2, temperature=1.0,
                         eps_x=0.0, eps_y=0.0, out_hw=None, dd_sweep=True):
    """Guided reverse diffusion with a Differential-Diffusion spatial change map.

    Instead of PENALIZING background drift (a competing gradient the position term can
    out-push), background code positions are REPLACED with the reference each step, so
    they cannot drift at all and cost the position gradient nothing.

    change_map / ref_probs are computed ONCE per frame in main() and held fixed across all
    outer iterations, so the anchor cannot itself drift (and a corrupted frame can never
    become the reference for the next one).

    dd_sweep=True reproduces Differential Diffusion's dynamic threshold: the change map is
    binarized against a threshold that sweeps 0 -> 1 across the reverse process, so
    intermediate change-map values participate in only part of the trajectory and
    therefore change by an intermediate amount. dd_sweep=False uses the soft map directly.
    """
    r_norm = (r - r_mean) / r_std
    t_batch = torch.tensor([t_level], device=r.device).expand(r.shape[0])
    l_t, _ = diffusion.add_noise(r_norm, t_batch)
    timesteps = torch.linspace(t_level, 0, num_steps).long()

    for step_i, t_val in enumerate(timesteps):
        t = t_val.expand(l_t.shape[0]).to(r.device)
        ab_t = diffusion.alpha_bars[t_val].to(r.device)
        ab_prev = diffusion.alpha_bars[t_val - 1].to(r.device) if t_val > 0 else torch.tensor(1.0, device=r.device)
        with torch.no_grad():
            eps = score_net(l_t, t, wm.phys_cond(phys_raw))
            l0 = (l_t - torch.sqrt(1 - ab_t) * eps) / torch.sqrt(ab_t)
            if t_val > 0:
                sigma = torch.sqrt((1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev))
                l_prev = (torch.sqrt(ab_prev) * l0
                          + torch.sqrt(torch.clamp(1 - ab_prev - sigma ** 2, min=0)) * eps
                          + sigma * torch.randn_like(l_t))
            else:
                l_prev = l0

        # dynamic threshold sweep: high change-map values stay editable for many steps,
        # low values drop out early and spend most of the trajectory pinned to the reference
        if dd_sweep:
            # cap below 1.0: at threshold exactly 1.0 nothing at all would be editable
            # (no change-map value exceeds 1), so the final step would be a pure no-op.
            thresh = 0.95 * step_i / max(num_steps - 1, 1)
            keep = (change_map > thresh).float()
        else:
            keep = change_map

        l_prev = l_prev.detach().requires_grad_(True)
        img = wm.decode_soft_masked(phys_raw, l_prev * r_std + r_mean,
                                    keep, ref_probs, temperature, out_hw)
        loss, _, _ = differentiable_constraint_loss(img, true_x, true_y, eps_x=eps_x, eps_y=eps_y)
        if float(loss) > 0:
            if step_i % 20 == 0 or step_i == num_steps - 1:
                print(f"    [debug dd {step_i}] c_loss={loss.item():.6f}  "
                      f"thresh={(0.95 * step_i / max(num_steps - 1, 1)):.3f}  "
                      f"editable_frac={keep.mean().item():.3f}")
            g = torch.autograd.grad(loss, l_prev)[0]
            l_t = (l_prev - guidance_scale * g).detach()
        else:
            l_t = l_prev.detach()
    return (l_t * r_std + r_mean).detach()


# ==================================================================== guidance on the residual

def mahalanobis_diag(r, r_mean, r_std, eps=1e-6):
    """Diagonal Mahalanobis distance (squared), NORMALIZED by dimension count so a
    typical point scores ~1 regardless of d_res, making lambda_mahal interpretable
    as roughly 'how many average squared z-scores' of penalty per dimension.
    r: (B, d_res). r_mean, r_std: (d_res,)."""
    return (((r - r_mean) / (r_std + eps)) ** 2).sum(dim=-1) / r.shape[-1]


def background_loss(img_current, img_reference, eps=1e-6):
    """Penalize the NON-lander region for drifting away from a reference image.

    Uses the checker's own soft_purple_mask, so 'lander' here means exactly what the
    constraint checker already considers the lander -- no second, inconsistent definition.

        M       = soft_purple_mask(img)   ~1 on the lander, ~0 on background
        (1 - M) = background weight       ~0 on the lander, ~1 on background

    Multiplying the squared pixel difference by (1-M) zeroes out the lander (free to move)
    while keeping full weight on the background (penalized if it changes). Normalized by
    the total background weight so the value means 'average squared error per background
    pixel' regardless of how much background a given frame happens to have.

    img_current, img_reference: (B, 3, H, W) in [0, 1].
    """
    mask = soft_purple_mask(img_current).unsqueeze(1)   # (B,H,W) -> (B,1,H,W) to broadcast over RGB
    bg_weight = 1.0 - mask
    sq_diff = (img_current - img_reference) ** 2
    return (bg_weight * sq_diff).sum() / (bg_weight.sum() + eps)


def correct_direct(wm, r, phys_raw, true_x, true_y, steps=50, lr=0.05, temperature=1.0,
                   eps_x=0.0, eps_y=0.0, out_hw=None, r_mean=None, r_std=None, lambda_mahal=0.0,
                   lambda_bg=0.0):
    """Plain gradient descent on the residual against the differentiable constraint loss.
    No score network required -- the correction comes purely from the constraint.
    If lambda_mahal > 0, a diagonal Mahalanobis penalty toward (r_mean, r_std) is added to
    the backprop target; the early-stop condition still checks the constraint loss alone,
    so stopping behavior is unchanged from the original.
    If lambda_bg > 0, a background-preservation penalty holds the non-lander pixels to the
    step-0 (pre-guidance) decode, which is clean by construction."""
    r = r.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([r], lr=lr)

    img_ref = None
    if lambda_bg > 0.0:
        with torch.no_grad():
            img_ref = wm.decode_soft(phys_raw, r, temperature, out_hw).detach()

    for step in range(steps):
        img = wm.decode_soft(phys_raw, r, temperature, out_hw)
        c_loss, _, _ = differentiable_constraint_loss(img, true_x, true_y, eps_x=eps_x, eps_y=eps_y)
        if float(c_loss) <= 0:
            break
        total_loss = c_loss
        if lambda_mahal > 0.0:
            mahal_val = mahalanobis_diag(r, r_mean, r_std).sum()
            weighted = lambda_mahal * mahal_val
            if step % 10 == 0 or step == steps - 1:
                print(f"    [debug step {step}] c_loss={c_loss.item():.6f}  "
                      f"mahal_raw={mahal_val.item():.6f}  mahal_weighted={weighted.item():.6f}")
            total_loss = total_loss + weighted
        if lambda_bg > 0.0:
            bg_val = background_loss(img, img_ref)
            bg_weighted = lambda_bg * bg_val
            if step % 10 == 0 or step == steps - 1:
                print(f"    [debug step {step}] c_loss={c_loss.item():.6f}  "
                      f"bg_raw={bg_val.item():.8f}  bg_weighted={bg_weighted.item():.8f}")
            total_loss = total_loss + bg_weighted
        opt.zero_grad(); total_loss.backward(); opt.step()
    return r.detach()


def correct_diffusion(wm, score_net, diffusion, r, phys_raw, true_x, true_y, r_mean, r_std,
                      t_level=20, num_steps=100, guidance_scale=1.2, temperature=1.0,
                      eps_x=0.0, eps_y=0.0, out_hw=None, lambda_mahal=0.0, lambda_bg=0.0):
    """v29's noise-then-guided-reverse-diffusion loop, applied to the residual instead of z_unint.
    Requires a score network trained on THIS model's residual distribution.
    If lambda_mahal > 0, a diagonal Mahalanobis penalty toward (r_mean, r_std) is added
    to the gradient step; whether a step guides at all is still decided by the constraint
    loss alone, matching the original behavior.
    If lambda_bg > 0, a background-preservation penalty holds the non-lander pixels to the
    pre-noising decode, which is clean by construction."""
    img_ref = None
    if lambda_bg > 0.0:
        with torch.no_grad():
            img_ref = wm.decode_soft(phys_raw, r, temperature, out_hw).detach()

    r_norm = (r - r_mean) / r_std
    t_batch = torch.tensor([t_level], device=r.device).expand(r.shape[0])
    l_t, _ = diffusion.add_noise(r_norm, t_batch)
    timesteps = torch.linspace(t_level, 0, num_steps).long()

    for step_i, t_val in enumerate(timesteps):
        t = t_val.expand(l_t.shape[0]).to(r.device)
        ab_t = diffusion.alpha_bars[t_val].to(r.device)
        ab_prev = diffusion.alpha_bars[t_val - 1].to(r.device) if t_val > 0 else torch.tensor(1.0, device=r.device)
        with torch.no_grad():
            eps = score_net(l_t, t, wm.phys_cond(phys_raw))
            l0 = (l_t - torch.sqrt(1 - ab_t) * eps) / torch.sqrt(ab_t)
            if t_val > 0:
                sigma = torch.sqrt((1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev))
                l_prev = (torch.sqrt(ab_prev) * l0
                          + torch.sqrt(torch.clamp(1 - ab_prev - sigma ** 2, min=0)) * eps
                          + sigma * torch.randn_like(l_t))
            else:
                l_prev = l0
        l_prev = l_prev.detach().requires_grad_(True)
        img = wm.decode_soft(phys_raw, l_prev * r_std + r_mean, temperature, out_hw)
        loss, _, _ = differentiable_constraint_loss(img, true_x, true_y, eps_x=eps_x, eps_y=eps_y)
        if float(loss) > 0:
            total_loss = loss
            if lambda_mahal > 0.0:
                mahal_val = mahalanobis_diag(l_prev * r_std + r_mean, r_mean, r_std).sum()
                weighted = lambda_mahal * mahal_val
                if step_i % 20 == 0 or step_i == num_steps - 1:
                    print(f"    [debug rev {step_i}] c_loss={loss.item():.6f}  "
                          f"mahal_raw={mahal_val.item():.6f}  mahal_weighted={weighted.item():.6f}")
                total_loss = total_loss + weighted
            if lambda_bg > 0.0:
                bg_val = background_loss(img, img_ref)
                bg_weighted = lambda_bg * bg_val
                if step_i % 20 == 0 or step_i == num_steps - 1:
                    print(f"    [debug rev {step_i}] c_loss={loss.item():.6f}  "
                          f"bg_raw={bg_val.item():.8f}  bg_weighted={bg_weighted.item():.8f}")
                total_loss = total_loss + bg_weighted
            g = torch.autograd.grad(total_loss, l_prev)[0]
            l_t = (l_prev - guidance_scale * g).detach()
        else:
            l_t = l_prev.detach()
    return (l_t * r_std + r_mean).detach()


# ============================================================================== main loop

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f'Using device: {device}')

    wm = DiscreteWM(args.vq_checkpoint, args.ep_checkpoint, args.dp_checkpoint,
                    args.dynamics_checkpoint, device)
    print(f'Discrete WM loaded. phi_theta: {wm.theta}')
    print(f'  code grid {wm.grid_hw}, residual width {wm.d_res}')

    score_net = diffusion = r_mean = r_std = None
    if args.guidance in ('diffusion', 'dd'):
        from setup import DiffusionProcess
        from score_sde.ncsnpp_linear import NCSNppLinear
        score_net = NCSNppLinear(latent_dim=wm.d_res, physical_dim=3, nf=128, ch_mult=(1, 2, 2),
                                 num_res_blocks=2, temb_dim=128).to(device)
        ck = safe_torch_load(args.score_checkpoint, map_location=device)
        score_net.load_state_dict(ck['score_net'])
        score_net.eval()
        r_mean = torch.as_tensor(np.load(args.residual_mean), dtype=torch.float32, device=device)
        r_std = torch.as_tensor(np.load(args.residual_std), dtype=torch.float32, device=device)
        diffusion = DiffusionProcess(T=1000, device=device)
        print(f'Score network loaded for residual width {wm.d_res}')

    # only touched when Mahalanobis guidance is requested (--lambda_mahal > 0); diffusion mode
    # already loaded r_mean/r_std above, so this only fires for direct-mode + lambda_mahal>0
    if args.lambda_mahal > 0.0 and r_mean is None:
        if not args.residual_mean or not args.residual_std:
            raise ValueError('--lambda_mahal > 0 requires --residual_mean and --residual_std')
        r_mean = torch.as_tensor(np.load(args.residual_mean), dtype=torch.float32, device=device)
        r_std = torch.as_tensor(np.load(args.residual_std), dtype=torch.float32, device=device)
        print(f'Loaded residual mean/std for Mahalanobis guidance (lambda={args.lambda_mahal})')

    files = sorted(glob.glob(f'{args.test_dir}/**/*.npz', recursive=True))[:args.max_files]
    print(f'Loaded {len(files)} test trajectories from {args.test_dir}\n')
    print(f'guidance={args.guidance}, max_iterations={args.max_iterations}, '
          f'eps_x={args.eps_x}, eps_y={args.eps_y}')

    results, skipped = [], 0
    for f in tqdm(files):
        d = np.load(f, allow_pickle=False)
        images, lander_raws, actions = d['image'], d['lander_raw'], d['action']
        if images.ndim == 4 and images.shape[-1] in (1, 3):
            images_nchw = images.transpose(0, 3, 1, 2)
        else:
            images_nchw = images
        hw = tuple(images_nchw.shape[-2:])

        for i in range(min(len(actions) - 1, len(images_nchw) - 2)):
            # ---- step 1: the physical states fed to the dynamics model.
            # The dynamics model Euler-integrates (x_next = x + tau * x_dot), so VELOCITY
            # MATTERS. Passing only (x, y, theta) and zero-filling the velocity slots makes
            # the integration a no-op and the prediction systematically wrong.
            codes_i = wm.encode(images_nchw[i:i + 1])
            codes_i1 = wm.encode(images_nchw[i + 1:i + 2])
            if args.physical_source == 'wm':
                # E_p only outputs (x, y, theta), so velocity is finite-differenced from the
                # two consecutive estimates -- the approach PIWM describes for exactly this.
                xyt_i = wm.physical(codes_i)
                xyt_i1 = wm.physical(codes_i1)
                tau = float(getattr(wm.phi, 'tau', 1.0 / 50.0))
                vel = (xyt_i1 - xyt_i) / tau                      # (dx, dy, dtheta)/dt
                s6_i = torch.zeros(1, 6, device=device)
                s6_i[:, 0], s6_i[:, 1], s6_i[:, 4] = xyt_i[:, 0], xyt_i[:, 1], xyt_i[:, 2]
                s6_i[:, 2], s6_i[:, 3], s6_i[:, 5] = vel[:, 0], vel[:, 1], vel[:, 2]
                s6_i1 = torch.zeros(1, 6, device=device)
                s6_i1[:, 0], s6_i1[:, 1], s6_i1[:, 4] = xyt_i1[:, 0], xyt_i1[:, 1], xyt_i1[:, 2]
                s6_i1[:, 2], s6_i1[:, 3], s6_i1[:, 5] = vel[:, 0], vel[:, 1], vel[:, 2]
            else:
                # 'true': v29's behaviour -- the FULL 6D logged state, velocities included
                s6_i = torch.tensor(lander_raws[i], dtype=torch.float32,
                                    device=device).unsqueeze(0)
                s6_i1 = torch.tensor(lander_raws[i + 1], dtype=torch.float32,
                                     device=device).unsqueeze(0)

            pred_next = wm.dynamics_step_full(s6_i, s6_i1, [float(actions[i + 1])])
            pred_x_norm, pred_y_norm = raw_to_normalized(float(pred_next[0, 0]), float(pred_next[0, 1]))
            true_x_t = torch.tensor([pred_x_norm], dtype=torch.float32, device=device)
            true_y_t = torch.tensor([pred_y_norm], dtype=torch.float32, device=device)

            # ---- step 2: the latent to correct. physical part is FIXED (the dynamics' prediction);
            # the residual carries the rest of the scene and is what guidance moves.
            #
            # WHICH FRAME the residual starts from decides what the experiment measures:
            #   'true_next' -> start from the GROUND-TRUTH frame i+2 and correct its reconstruction
            #                  toward the predicted state. Measures how much of the VQ/decoder error
            #                  guidance can remove, with no dynamics error in the starting point.
            #   'prev'      -> start from frame i+1 (the causal setting: i+2 is not observed).
            #   'first'     -> start from frame i, which is what v29 did.
            phys_raw = pred_next[:, PHYS_SLOTS]
            if args.residual_source == 'true_next':
                codes_i2 = wm.encode(images_nchw[i + 2:i + 3])
                r = wm.residual(codes_i2)
            elif args.residual_source == 'first':
                r = wm.residual(codes_i)
            else:
                r = wm.residual(codes_i1)

            img0, _ = wm.decode_hard(phys_raw, r, hw)
            recon_img = img0[0].permute(1, 2, 0).detach().cpu().numpy()
            init = constraint_checker(recon_img, pred_x_norm, pred_y_norm, 0.0)
            if not init['visible'] or init['x_err'] > args.bad_x or init['y_err'] > args.bad_y:
                skipped += 1
                continue

            history = []
            saved_frames = []

            # Differential-Diffusion setup: reference + change map computed ONCE per frame,
            # from the pre-guidance decode (clean by construction), then held fixed.
            dd_change_map = dd_ref_probs = None
            if args.guidance == 'dd':
                with torch.no_grad():
                    img_ref = wm.decode_soft(phys_raw, r, args.temperature, hw)
                    dd_ref_probs = wm.code_probs(phys_raw, r, args.temperature)
                    dd_change_map = build_change_map(img_ref, wm.grid_hw, args.dd_radius,
                                                     args.dd_softness, device)

            for it in range(args.max_iterations + 1):
                if args.guidance == 'dd':
                    img, _ = wm.decode_hard_masked(phys_raw, r, dd_change_map, dd_ref_probs,
                                                   args.temperature, hw)
                else:
                    img, _ = wm.decode_hard(phys_raw, r, hw)
                if args.save_images and len(results) < args.save_images:
                    saved_frames.append(img[0].detach().cpu())
                recon_img = img[0].permute(1, 2, 0).detach().cpu().numpy()
                res = constraint_checker(recon_img, pred_x_norm, pred_y_norm, 0.0)
                x_err = res['x_err'] if res['visible'] else None
                y_err = res['y_err'] if res['visible'] else None
                x_ok = x_err is not None and x_err <= args.eps_x
                y_ok = y_err is not None and y_err <= args.eps_y
                history.append({'iteration': it, 'x_err': x_err, 'y_err': y_err,
                                'x_ok': x_ok, 'y_ok': y_ok, 'xy_ok': x_ok and y_ok})
                if it == args.max_iterations or (x_ok and y_ok):
                    break

                if args.guidance == 'direct':
                    r = correct_direct(wm, r, phys_raw, true_x_t, true_y_t,
                                       steps=args.direct_steps, lr=args.direct_lr,
                                       temperature=args.temperature, out_hw=hw,
                                       r_mean=r_mean, r_std=r_std, lambda_mahal=args.lambda_mahal,
                                       lambda_bg=args.lambda_bg)
                elif args.guidance == 'dd':
                    r = correct_diffusion_dd(wm, score_net, diffusion, r, phys_raw,
                                             true_x_t, true_y_t, r_mean, r_std,
                                             dd_change_map, dd_ref_probs,
                                             t_level=args.t_level, num_steps=args.num_steps,
                                             guidance_scale=args.guidance_scale,
                                             temperature=args.temperature, out_hw=hw,
                                             dd_sweep=not args.dd_no_sweep)
                else:
                    r = correct_diffusion(wm, score_net, diffusion, r, phys_raw, true_x_t, true_y_t,
                                          r_mean, r_std, t_level=args.t_level,
                                          num_steps=args.num_steps,
                                          guidance_scale=args.guidance_scale,
                                          temperature=args.temperature, out_hw=hw,
                                          lambda_mahal=args.lambda_mahal,
                                          lambda_bg=args.lambda_bg)

            if args.save_images and len(results) < args.save_images and saved_frames:
                import os
                os.makedirs(args.image_dir, exist_ok=True)
                true_img = torch.as_tensor(images_nchw[i + 2], device='cpu').float() / 255.0
                rows = [true_img] + saved_frames
                labels = ['TRUE i+2'] + [f'iter {k}' for k in range(len(saved_frames))]
                strip = torch.cat([x.clamp(0, 1) for x in rows], dim=2)
                arr = (strip.permute(1, 2, 0).numpy() * 255).round().astype('uint8')
                try:
                    from PIL import Image, ImageDraw
                    im = Image.fromarray(arr if arr.shape[-1] == 3 else arr[..., 0])
                    d_ = ImageDraw.Draw(im)
                    w = arr.shape[1] // len(rows)
                    for k, lab in enumerate(labels):
                        d_.text((k * w + 3, 3), lab, fill=(255, 255, 0))
                    im.save(f'{args.image_dir}/frame_{len(results):04d}_'
                            f'x{history[0]["x_err"]:.3f}to{history[-1]["x_err"]:.3f}.png')
                except Exception as e:
                    np.save(f'{args.image_dir}/frame_{len(results):04d}.npy', arr)

            while len(history) < args.max_iterations + 1:
                pad = dict(history[-1]); pad['iteration'] = len(history); history.append(pad)
            results.append({'history': history})

        if args.max_frames and len(results) >= args.max_frames:
            break

    print(f'\nSkipped: {skipped}, Evaluated: {len(results)}')
    np.save(args.out, results)

    print('\n' + '=' * 65)
    print(f'extrinsic-discrete WM + {args.guidance} guidance on the residual')
    print('=' * 65)
    for it in range(args.max_iterations + 1):
        xs = [r['history'][it]['x_err'] for r in results if r['history'][it]['x_err'] is not None]
        ys = [r['history'][it]['y_err'] for r in results if r['history'][it]['y_err'] is not None]
        ok = sum(r['history'][it]['xy_ok'] for r in results)
        print(f'\nIteration {it} ({len(results)} frames):')
        if xs:
            print(f'  x error: mean={np.mean(xs):.4f} median={np.median(xs):.4f}')
        if ys:
            print(f'  y error: mean={np.mean(ys):.4f} median={np.median(ys):.4f}')
        if results:
            print(f'  x,y satisfied: {ok}/{len(results)} ({100 * ok / len(results):.1f}%)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Constraint-guided correction with the extrinsic-discrete WM')
    p.add_argument('--vq_checkpoint', required=True)
    p.add_argument('--ep_checkpoint', required=True)
    p.add_argument('--dp_checkpoint', required=True)
    p.add_argument('--dynamics_checkpoint', required=True)
    p.add_argument('--test_dir', default='./data/lunar/lunar_discrete/train/shard_0029')
    p.add_argument('--max_files', type=int, default=200)
    p.add_argument('--max_frames', type=int, default=None, help='stop after this many evaluated frames')
    p.add_argument('--out', default='./results_extrinsic_discrete_guided.npy')

    p.add_argument('--physical_source', choices=['wm', 'true'], default='wm',
                   help="'wm': dynamics runs on E_p's predictions from images (this WM); "
                        "'true': on ground-truth lander_raw, like v29")
    p.add_argument('--guidance', choices=['direct', 'diffusion', 'dd'], default='direct',
                   help="'dd' = Differential-Diffusion spatial change map: background code "
                        "positions are REPLACED with the reference rather than penalized, so "
                        "they cannot drift and cost the position gradient nothing.")
    p.add_argument('--dd_radius', type=float, default=4.0,
                   help='dd mode: radius (in CODE GRID units) of the fully-editable region '
                        'around the lander. Larger = more room for the lander to move.')
    p.add_argument('--dd_softness', type=float, default=1.0,
                   help='dd mode: how sharply the change map falls off past dd_radius. '
                        'Smaller = harder boundary.')
    p.add_argument('--dd_no_sweep', action='store_true',
                   help='dd mode: disable the dynamic threshold sweep and use the soft '
                        'change map directly at every step.')
    p.add_argument('--residual_source', choices=['true_next', 'prev', 'first'], default='true_next',
                   help="which frame the residual (the thing being corrected) starts from. "
                        "'true_next': the ground-truth frame i+2 -- correct its reconstruction toward "
                        "the predicted state (isolates VQ/decoder error). "
                        "'prev': frame i+1 (causal prediction). 'first': frame i, as in v29.")
    p.add_argument('--score_checkpoint', default=None, help='score net trained on THIS residual')
    p.add_argument('--residual_mean', default=None)
    p.add_argument('--residual_std', default=None)

    p.add_argument('--eps_x', type=float, default=0.06)
    p.add_argument('--eps_y', type=float, default=0.10)
    p.add_argument('--bad_x', type=float, default=0.20)
    p.add_argument('--bad_y', type=float, default=0.30)
    p.add_argument('--max_iterations', type=int, default=10)
    p.add_argument('--temperature', type=float, default=1.0, help='softmax temperature of the soft decode')
    p.add_argument('--direct_steps', type=int, default=50)
    p.add_argument('--direct_lr', type=float, default=0.05)
    p.add_argument('--t_level', type=int, default=20)
    p.add_argument('--num_steps', type=int, default=100)
    p.add_argument('--guidance_scale', type=float, default=1.2)
    p.add_argument('--lambda_mahal', type=float, default=0.0,
                   help='weight on a diagonal Mahalanobis penalty pulling the residual toward '
                        '(--residual_mean, --residual_std). 0 = disabled (default, unchanged '
                        'behavior). Requires --residual_mean/--residual_std to be set.')
    p.add_argument('--lambda_bg', type=float, default=0.0,
                   help='weight on a background-preservation penalty: holds the NON-lander '
                        'pixels (via the checker\'s soft purple mask) to the pre-guidance decode. '
                        '0 = disabled (default, unchanged behavior). Needs no extra files.')
    p.add_argument('--save_images', type=int, default=0,
                   help='save a before/after strip for the first N evaluated frames (0 = off)')
    p.add_argument('--image_dir', default='./guided_images')
    p.add_argument('--cpu', action='store_true')
    main(p.parse_args())
