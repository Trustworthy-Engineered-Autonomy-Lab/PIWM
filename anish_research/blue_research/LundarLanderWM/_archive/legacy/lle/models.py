"""Stage 1 (ConvVAE) and stage 2 (latent -> physical state) architectures."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Stage 1: convolutional VAE
# --------------------------------------------------------------------------- #
def _norm(c: int, groups: int = 8) -> nn.Module:
    return nn.GroupNorm(min(groups, c), c)


class ConvEncoder(nn.Module):
    """96x128 -> 6x8 feature map via four stride-2 convolutions."""

    def __init__(self, in_ch: int = 3, base: int = 32, depth: int = 4):
        super().__init__()
        layers = []
        c = in_ch
        chans = [base * 2**i for i in range(depth)]
        for out_c in chans:
            layers += [nn.Conv2d(c, out_c, 4, stride=2, padding=1), _norm(out_c), nn.SiLU()]
            c = out_c
        # one stride-1 block at full depth to add capacity without shrinking further
        layers += [nn.Conv2d(c, c, 3, stride=1, padding=1), _norm(c), nn.SiLU()]
        self.net = nn.Sequential(*layers)
        self.out_ch = c
        self.depth = depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvDecoder(nn.Module):
    """Mirror of ConvEncoder: 6x8 -> 96x128."""

    def __init__(self, out_ch: int = 3, base: int = 32, depth: int = 4):
        super().__init__()
        chans = [base * 2**i for i in range(depth)][::-1]  # e.g. 256,128,64,32
        layers = [nn.Conv2d(chans[0], chans[0], 3, 1, 1), _norm(chans[0]), nn.SiLU()]
        c = chans[0]
        for out_c in chans[1:]:
            layers += [nn.ConvTranspose2d(c, out_c, 4, stride=2, padding=1), _norm(out_c), nn.SiLU()]
            c = out_c
        layers += [nn.ConvTranspose2d(c, c, 4, stride=2, padding=1), _norm(c), nn.SiLU()]
        layers += [nn.Conv2d(c, out_ch, 3, 1, 1)]
        self.net = nn.Sequential(*layers)
        self.in_ch = chans[0]

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class ConvVAE(nn.Module):
    """Plain Gaussian VAE over single RGB frames. No physical supervision anywhere.

    The decoder emits logits; images live in [0, 1] and reconstruction uses a
    sigmoid.  `reconstruction` is summed over pixels and `kl` over latent dims,
    both averaged over the batch, so `beta` has its usual beta-VAE meaning.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        base: int = 32,
        depth: int = 4,
        in_hw: tuple[int, int] = (96, 128),
        in_ch: int = 3,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.in_hw = tuple(in_hw)
        self.encoder = ConvEncoder(in_ch, base, depth)
        self.decoder = ConvDecoder(in_ch, base, depth)
        h, w = in_hw[0] >> depth, in_hw[1] >> depth
        assert h << depth == in_hw[0] and w << depth == in_hw[1], \
            f"input {in_hw} must be divisible by 2**{depth}"
        self.feat_hw = (h, w)
        feat = self.encoder.out_ch * h * w
        self.to_latent = nn.Linear(feat, 2 * latent_dim)
        self.from_latent = nn.Linear(latent_dim, self.decoder.in_ch * h * w)

    # -- pieces ------------------------------------------------------------- #
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(1)
        mu, logvar = self.to_latent(h).chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 8.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        return mu + torch.randn_like(mu) * (0.5 * logvar).exp()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).view(-1, self.decoder.in_ch, *self.feat_hw)
        return self.decoder(h)  # logits

    def forward(self, x: torch.Tensor) -> dict:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return {"logits": self.decode(z), "mu": mu, "logvar": logvar, "z": z}

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(x)
        return torch.sigmoid(self.decode(mu))


def vae_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    free_bits: float = 0.0,
    pixel_weight: torch.Tensor | None = None,
) -> dict:
    """Summed-over-pixels MSE + beta * KL, both averaged over the batch.

    `free_bits` floors the per-dimension KL, which stops the small-but-informative
    dimensions (the lander occupies ~1% of pixels) from collapsing to the prior.
    `pixel_weight` optionally upweights parts of the image; it is off by default
    because it is a hand-placed prior, not something the data provides.
    """
    recon = torch.sigmoid(logits)
    se = (recon - target) ** 2
    if pixel_weight is not None:
        se = se * pixel_weight
    recon_loss = se.flatten(1).sum(1).mean()

    kl_per_dim = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)  # [B, D]
    kl_report = kl_per_dim.sum(1).mean()
    if free_bits > 0:
        kl_term = kl_per_dim.mean(0).clamp(min=free_bits).sum()
    else:
        kl_term = kl_report

    return {
        "loss": recon_loss + beta * kl_term,
        "recon": recon_loss,
        "kl": kl_report,
        "kl_per_dim": kl_per_dim.mean(0).detach(),
        "mse_per_pixel": se.mean().detach(),
    }


# --------------------------------------------------------------------------- #
# Stage 2: latents -> physical state
# --------------------------------------------------------------------------- #
class TransformerBlock(nn.Module):
    """Pre-norm block with SDPA attention and a GELU MLP."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)  # [B, heads, N, hd]
        a = a.transpose(1, 2).reshape(b, n, d)
        x = x + self.dropout(self.proj(a))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class LatentTransformerProbe(nn.Module):
    """Reads the physical state off a (stack of) VAE latent vector(s).

    Tokenisation: each frame's latent is split into `n_groups` contiguous chunks,
    every chunk becomes one token, and learned group + frame embeddings tell the
    model which slice of which frame it is looking at.  A single latent vector is
    not a sequence, so this is what gives attention something to attend over; the
    frame axis is what makes velocity recoverable when `n_frames > 1`.

    Outputs 6 standardised continuous dims and 2 contact logits.
    """

    def __init__(
        self,
        latent_dim: int,
        n_frames: int = 1,
        n_groups: int = 8,
        d_model: int = 192,
        depth: int = 4,
        n_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        n_continuous: int = 6,
        n_binary: int = 2,
    ):
        super().__init__()
        if latent_dim % n_groups != 0:
            raise ValueError(f"latent_dim {latent_dim} must be divisible by n_groups {n_groups}")
        self.latent_dim, self.n_frames, self.n_groups = latent_dim, n_frames, n_groups
        self.chunk = latent_dim // n_groups

        self.token_proj = nn.Linear(self.chunk, d_model)
        self.group_emb = nn.Parameter(torch.zeros(n_groups, d_model))
        self.frame_emb = nn.Parameter(torch.zeros(n_frames, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.group_emb, std=0.02)
        nn.init.trunc_normal_(self.frame_emb, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        # CLS and mean-pooled tokens carry different information; use both
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, n_continuous + n_binary)
        )
        self.n_continuous, self.n_binary = n_continuous, n_binary

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """z: [B, latent_dim] or [B, n_frames, latent_dim] -> (continuous, contact logits)."""
        if z.dim() == 2:
            z = z.unsqueeze(1)
        b, k, d = z.shape
        assert k == self.n_frames and d == self.latent_dim, f"expected [B,{self.n_frames},{self.latent_dim}]"

        tok = self.token_proj(z.view(b, k, self.n_groups, self.chunk))       # [B,K,G,D]
        tok = tok + self.group_emb.view(1, 1, self.n_groups, -1) + self.frame_emb.view(1, k, 1, -1)
        x = torch.cat([self.cls.expand(b, -1, -1), tok.reshape(b, k * self.n_groups, -1)], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        out = self.head(torch.cat([x[:, 0], x[:, 1:].mean(1)], dim=-1))
        return out[:, : self.n_continuous], out[:, self.n_continuous :]


class MLPProbe(nn.Module):
    """Baseline: flatten the latent stack and run an MLP. A 64-d vector is small
    enough that this is a serious competitor to the transformer, not a strawman."""

    def __init__(
        self,
        latent_dim: int,
        n_frames: int = 1,
        hidden: int = 512,
        depth: int = 3,
        dropout: float = 0.1,
        n_continuous: int = 6,
        n_binary: int = 2,
    ):
        super().__init__()
        self.latent_dim, self.n_frames = latent_dim, n_frames
        layers: list[nn.Module] = []
        c = latent_dim * n_frames
        for _ in range(depth):
            layers += [nn.Linear(c, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            c = hidden
        layers += [nn.Linear(c, n_continuous + n_binary)]
        self.net = nn.Sequential(*layers)
        self.n_continuous, self.n_binary = n_continuous, n_binary

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(z.flatten(1))
        return out[:, : self.n_continuous], out[:, self.n_continuous :]


class LinearProbe(nn.Module):
    """Baseline: how much of the state is *linearly* readable from the latent."""

    def __init__(self, latent_dim: int, n_frames: int = 1, n_continuous: int = 6, n_binary: int = 2):
        super().__init__()
        self.latent_dim, self.n_frames = latent_dim, n_frames
        self.fc = nn.Linear(latent_dim * n_frames, n_continuous + n_binary)
        self.n_continuous, self.n_binary = n_continuous, n_binary

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.fc(z.flatten(1))
        return out[:, : self.n_continuous], out[:, self.n_continuous :]


# each arch takes a different slice of the shared CLI namespace
_PROBE_KWARGS = {
    "transformer": {"n_groups", "d_model", "depth", "n_heads", "mlp_ratio", "dropout"},
    "mlp": {"hidden", "depth", "dropout"},
    "linear": set(),
}


def build_probe(arch: str, latent_dim: int, n_frames: int, **kw) -> nn.Module:
    if arch not in _PROBE_KWARGS:
        raise ValueError(f"unknown probe arch: {arch}")
    kw = {k: v for k, v in kw.items() if k in _PROBE_KWARGS[arch]}
    cls = {"transformer": LatentTransformerProbe, "mlp": MLPProbe, "linear": LinearProbe}[arch]
    return cls(latent_dim, n_frames, **kw)


def probe_loss(
    cont_pred: torch.Tensor,
    contact_logits: torch.Tensor,
    cont_target: torch.Tensor,
    contact_target: torch.Tensor,
    contact_weight: float = 1.0,
    pos_weight: torch.Tensor | None = None,
) -> dict:
    mse = F.mse_loss(cont_pred, cont_target)
    bce = F.binary_cross_entropy_with_logits(contact_logits, contact_target, pos_weight=pos_weight)
    return {"loss": mse + contact_weight * bce, "mse": mse.detach(), "bce": bce.detach()}
