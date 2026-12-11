"""The rotation-equivariant VAE.

Latent layout
-------------
The latent splits into two parts with different geometry:

    z = [ z_rot | z_inv ]
        z_rot: G blocks of 2 dims, each constrained to the unit circle
        z_inv: an ordinary diagonal-Gaussian latent

Rotating the lander by `dtheta` in pixel space is *defined* to act on `z_rot` as
a literal rotation -- block g by `freq[g] * dtheta` -- and to leave `z_inv`
alone.  Two consequences follow from the unit-norm constraint, and they are the
reason for it:

* The equivariance objective cannot be satisfied by a collapsed encoder.  A
  constant code `c` would need `c = R(m*dtheta) c` for every `dtheta`, which no
  unit vector satisfies.  Pinning the block to the circle is what turns "the
  latent should change under rotation" from a term that can be gamed by
  shrinking the code into a constraint the encoder has to actually meet.
* The change is quantified in advance: rotating by `dtheta` moves block g by
  exactly `2|sin(freq[g] * dtheta / 2)|`, independent of the input.

Multiple frequencies exist because a lander silhouette is not a first-harmonic
object: `freq=2` blocks separate poses that a single `(cos, sin)` pair maps to
nearby points, and the mix is set by `--rot-freqs`.

Two inputs, one code
--------------------
The lander covers ~0.5% of pixels at 192x128, and orientation -- unlike position
-- depends only on structure *inside* those pixels.  That difference is not
subtle, it is the whole problem.  Measured on this data with one architecture
held fixed:

    target        input                       val loss (chance 1.0)
    (x, y)        full 128x192 frame          0.002   after 800 steps
    (cos, sin)    full 128x192 frame          0.93    after 2000 steps  <- stuck
    (cos, sin)    48x48 crop of that frame    0.016   after 400 steps

Position is roughly the centroid of a coarse feature map, so it falls out
immediately.  Angle is not readable from any global pooling of that map, and no
readout fixes it -- flat, average-pooled and attention-pooled heads all sit at
chance, at /8 as well as /16.  The gradient for a 20 px object inside 24k pixels
is simply too dilute for the trunk to ever learn orientation-selective filters.

So the encoder is given two views of the same scene, and reads a different thing
off each:

    x_full (3, 128, 192) --trunk--> (64, 8, 12) --flatten--> z_inv (48)
    x_crop (3,  96,  96) --tower--> (256, 6, 6) --flatten--> z_rot (8)

The crop is cut from the renderer's **native 400x600** output, before the 3.1x
downsample the trunk sees.  That is the whole change from v1:

                      lander bbox      pixels on the lander
    native 400x600     35 x 59 px            1005
    trunk input        11 x 19 px             110

v1 cut its 48x48 window out of the trunk's own input, positioned by a learned
localiser regressed against the silhouette centroid -- the objective's only
supervised term, and, because the crop was taken at `centre.detach()`, the
localiser's only gradient.  Supplying the window deletes the localiser and the
supervised term together, and buys 9x the pixels on the way.

What this does *not* do is remove privileged information: the window is placed
using the silhouette, so the encoder has stopped being a pure function of one
image.  The honest description is a foveated sensor -- a scene camera and a wrist
camera -- not an unsupervised one.

The rest is ordinary care with a small object:

* a full-resolution stem -- two stride-1 convs before any downsampling, narrow
  (`base/2` then `base` channels) because 32-channel 3x3s over 24k pixels are
  the single most expensive thing in the model;
* residual blocks at <=1/4 resolution only: at full and half resolution they
  cost the most and buy the least;
* coordinate channels at the stem, since a small object's *position* is
  otherwise something convolutions have to spend depth encoding;
* a 1x1 channel cut before upsampling and nearest-neighbour upsampling in the
  decoder rather than transposed convs, whose checkerboarding is worst on
  exactly this kind of thin, high-contrast shape;
* a fourth decoder output channel predicting the lander silhouette, whose BCE
  is area-normalised and so does not get drowned by the 99.5% background the
  way pixel MSE does.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential


def _norm(c: int, groups: int = 8) -> nn.Module:
    return nn.GroupNorm(min(groups, c), c)


class ResBlock(nn.Module):
    """Stride-1 residual block; keeps fine structure across a downsampling stage."""

    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(
            _norm(c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1),
            _norm(c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1),
        )

    def forward(self, x):
        return x + self.body(x)


def coord_channels(x: torch.Tensor) -> torch.Tensor:
    """Append normalised (x, y) planes -- absolute position, for free."""
    b, _, h, w = x.shape
    ys = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    xs = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    return torch.cat([x, xs, ys], dim=1)


# --------------------------------------------------------------------------- #
# trunk
# --------------------------------------------------------------------------- #
class DownBlock(nn.Module):
    """One stride-2 stage, optionally with a residual block at the new resolution."""

    def __init__(self, c_in: int, c_out: int, res_block: bool):
        super().__init__()
        layers = [nn.Conv2d(c_in, c_out, 4, 2, 1), _norm(c_out), nn.SiLU()]
        if res_block:
            layers.append(ResBlock(c_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    """Mirror of `DownBlock`.

    The channel cut happens with a 1x1 *before* the upsample, so the only 3x3
    that runs at the larger resolution is the one that actually needs the
    spatial context.  Nearest-neighbour upsampling followed by a convolution
    replaces a transposed conv: checkerboard artefacts are worst on thin
    high-contrast shapes, which is exactly what a 20 px lander with legs is.
    """

    def __init__(self, c_in: int, c_out: int, res_block: bool):
        super().__init__()
        layers = [nn.Conv2d(c_in, c_out, 1),
                  nn.Upsample(scale_factor=2, mode="nearest"),
                  nn.Conv2d(c_out, c_out, 3, 1, 1), _norm(c_out), nn.SiLU()]
        if res_block:
            layers.append(ResBlock(c_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _widths(base: int, depth: int) -> list[int]:
    """Channel count after each stride-2 stage: 32, 64, 128, 256, 256, ..."""
    return [base * 2 ** min(i + 1, 3) for i in range(depth)]


# Residual blocks only where the feature map is at most a quarter of the input.
# At full and half resolution they are the single most expensive thing in the
# model and buy the least: the stem already sees the image at native scale, and
# what the deeper resolutions need is capacity, not more pixels.
RES_FROM = 2


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 32, depth: int = 4, head_ch: int = 64,
                 use_coords: bool = True, grad_checkpoint: bool = False):
        super().__init__()
        self.use_coords = use_coords
        self.grad_checkpoint = grad_checkpoint
        c_in = in_ch + (2 if use_coords else 0)
        stem_mid = max(base // 2, 8)
        # narrow at full resolution: enough to see the lander at native scale
        # without paying 32-channel 3x3s over every one of 24k pixels
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, stem_mid, 3, 1, 1), _norm(stem_mid), nn.SiLU(),
            nn.Conv2d(stem_mid, base, 3, 1, 1), _norm(base), nn.SiLU(),
        )
        widths = _widths(base, depth)
        stages, c = [], base
        for i, out_c in enumerate(widths):
            stages.append(DownBlock(c, out_c, res_block=(i + 1) >= RES_FROM))
            c = out_c
        self.stages = nn.Sequential(*stages)
        # 1x1 down to a narrow map so the flattened head stays small without
        # throwing away the spatial layout the position code needs
        self.head = nn.Sequential(nn.Conv2d(c, head_ch, 1), _norm(head_ch), nn.SiLU())
        self.out_ch, self.depth = head_ch, depth

    def forward(self, x):
        if self.use_coords:
            x = coord_channels(x)
        h = self.stem(x)
        if self.grad_checkpoint and self.training:
            h = checkpoint_sequential(self.stages, self.depth, h, use_reentrant=False)
        else:
            h = self.stages(h)
        return self.head(h)


class Decoder(nn.Module):
    """Mirror of `Encoder`; emits 3 RGB logits plus 1 lander-silhouette logit."""

    def __init__(self, out_ch: int = 3, base: int = 32, depth: int = 4, head_ch: int = 64,
                 use_coords: bool = True, mask_head: bool = True, grad_checkpoint: bool = False):
        super().__init__()
        self.use_coords = use_coords
        self.mask_head = mask_head
        self.grad_checkpoint = grad_checkpoint
        self.depth = depth
        widths = _widths(base, depth)
        top = widths[-1]
        self.head_ch = head_ch
        self.lift = nn.Sequential(nn.Conv2d(head_ch + (2 if use_coords else 0), top, 1),
                                  _norm(top), nn.SiLU(), ResBlock(top))
        tail = max(base // 2, 8)
        stages, c = [], top
        for i in range(depth):
            out_c = widths[depth - i - 2] if i < depth - 1 else tail
            stages.append(UpBlock(c, out_c, res_block=(depth - i - 1) >= RES_FROM))
            c = out_c
        self.stages = nn.Sequential(*stages)
        self.out = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), _norm(c), nn.SiLU(),
                                 nn.Conv2d(c, out_ch + (1 if mask_head else 0), 3, 1, 1))

    def forward(self, h):
        if self.use_coords:
            h = coord_channels(h)
        h = self.lift(h)
        if self.grad_checkpoint and self.training:
            h = checkpoint_sequential(self.stages, self.depth, h, use_reentrant=False)
        else:
            h = self.stages(h)
        return self.out(h)


class CropTower(nn.Module):
    """Reads orientation off the native-resolution window around the lander.

    96 -> 48 -> 24 -> 12 -> 6 at widths [64, 128, 256, 256], then a flattened
    9216 -> 256.  One more stride-2 stage than v1 and 4x the input pixels, which
    is small against the 24,576-pixel trunk beside it -- measured, a step costs
    ~15% more than v1's.
    """

    def __init__(self, in_ch: int, crop: int, base: int = 32, depth: int = 3, out_dim: int = 256):
        super().__init__()
        if crop % 2 ** depth:
            raise ValueError(f"crop {crop} must be divisible by 2**{depth}")
        layers = [nn.Conv2d(in_ch, base, 3, 1, 1), _norm(base), nn.SiLU()]
        c = base
        for i in range(depth):
            out_c = min(base * 2 ** (i + 1), 256)
            layers += [nn.Conv2d(c, out_c, 4, 2, 1), _norm(out_c), nn.SiLU(), ResBlock(out_c)]
            c = out_c
        self.net = nn.Sequential(*layers)
        f = crop >> depth
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * f * f, out_dim), nn.SiLU())
        self.out_dim = out_dim

    def forward(self, x):
        return self.head(self.net(x))


def crop_at(x: torch.Tensor, centre: torch.Tensor, crop: int) -> torch.Tensor:
    """Sample a `crop`x`crop` window of `x` around `centre`, given in [-1, 1] grid coords.

    Not used by v2, which is handed its window.  It survives for two callers:
    loading a v1 checkpoint (see `RotEquivVAE(localise=True)`), and
    `probe_readout.py`, which needs to cut a crop out of the trunk's own input to
    measure what the resolution was worth.
    """
    b, _, h, w = x.shape
    theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = crop / w
    theta[:, 1, 1] = crop / h
    theta[:, 0, 2] = centre[:, 0]
    theta[:, 1, 2] = centre[:, 1]
    grid = F.affine_grid(theta, (b, x.shape[1], crop, crop), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


# --------------------------------------------------------------------------- #
# the SO(2) action on the latent
# --------------------------------------------------------------------------- #
class RotAction(nn.Module):
    """Block-diagonal SO(2) action: block g turns by `freq[g] * dtheta`."""

    def __init__(self, freqs: tuple[int, ...]):
        super().__init__()
        if not freqs or any(f < 1 for f in freqs):
            raise ValueError(f"rot frequencies must be >= 1 integers, got {freqs}")
        self.freqs = tuple(int(f) for f in freqs)
        self.register_buffer("freq", torch.tensor(self.freqs, dtype=torch.float32))

    @property
    def n_blocks(self) -> int:
        return len(self.freqs)

    @property
    def dim(self) -> int:
        return 2 * len(self.freqs)

    def forward(self, z_rot: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
        """[B, 2G] x [B] -> [B, 2G]."""
        b = z_rot.shape[0]
        v = z_rot.view(b, self.n_blocks, 2)
        ang = dtheta.view(b, 1) * self.freq.view(1, -1)          # [B, G]
        c, s = torch.cos(ang), torch.sin(ang)
        out = torch.stack([c * v[..., 0] - s * v[..., 1],
                           s * v[..., 0] + c * v[..., 1]], dim=-1)
        return out.reshape(b, self.dim)

    def displacement(self, dtheta: torch.Tensor) -> torch.Tensor:
        """The exact L2 distance the action moves a unit code, per block: 2|sin(f*dt/2)|."""
        return 2.0 * torch.abs(torch.sin(0.5 * dtheta.view(-1, 1) * self.freq.view(1, -1)))

    def to_angle(self, z_rot: torch.Tensor) -> torch.Tensor:
        """Per-block phase, unwrapped by frequency: [B, 2G] -> [B, G] in radians."""
        v = z_rot.view(z_rot.shape[0], self.n_blocks, 2)
        return torch.atan2(v[..., 1], v[..., 0]) / self.freq.view(1, -1)


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
class RotEquivVAE(nn.Module):
    def __init__(
        self,
        inv_dim: int = 48,
        rot_freqs: tuple[int, ...] = (1, 1, 2, 2),
        base: int = 32,
        depth: int = 4,
        head_ch: int = 64,
        in_hw: tuple[int, int] = (128, 192),
        in_ch: int = 3,
        use_coords: bool = True,
        mask_head: bool = True,
        sigma_range: tuple[float, float] = (1e-2, 3.0),
        grad_checkpoint: bool = False,
        crop: int = 96,
        crop_base: int = 32,
        crop_depth: int = 4,
        localise: bool = False,
    ):
        super().__init__()
        h, w = in_hw
        if (h >> depth) << depth != h or (w >> depth) << depth != w:
            raise ValueError(f"input {in_hw} must be divisible by 2**{depth}")
        self.in_hw, self.feat_hw, self.depth = (h, w), (h >> depth, w >> depth), depth
        self.inv_dim, self.mask_head = inv_dim, mask_head
        self.base, self.use_coords = base, use_coords
        self.sigma_min, self.sigma_max = sigma_range

        self.action = RotAction(rot_freqs)
        self.rot_dim = self.action.dim
        self.latent_dim = self.rot_dim + inv_dim

        # A step runs two encodes and three decodes over a full-resolution stem, which
        # is what makes activations, not parameters, the memory bound here.
        self.encoder = Encoder(in_ch, base, depth, head_ch, use_coords, grad_checkpoint)
        self.decoder = Decoder(in_ch, base, depth, head_ch, use_coords, mask_head, grad_checkpoint)

        feat = head_ch * self.feat_hw[0] * self.feat_hw[1]
        # z_inv comes off the flattened coarse map: position is close to its centroid,
        # which a position-indexed linear reads immediately
        self.to_inv = nn.Linear(feat, 2 * inv_dim)
        # v1 placed its own crop with a supervised localiser.  `localise` rebuilds
        # that branch so an archived v1 checkpoint still loads and can still be
        # measured against v2; nothing constructs it by default.
        self.localise = localise
        if localise:
            self.to_centre = nn.Linear(feat, 2)
        # z_rot comes off the native-resolution crop instead; see the module docstring
        self.crop = crop
        self.crop_tower = CropTower(in_ch, crop, crop_base, crop_depth)
        self.to_rot = nn.Linear(self.crop_tower.out_dim, self.rot_dim + self.action.n_blocks)
        self.from_latent = nn.Linear(self.latent_dim, feat)
        self.head_ch = head_ch
        self.crop_base, self.crop_depth = crop_base, crop_depth

    # -- encode ------------------------------------------------------------- #
    def encode(self, x: torch.Tensor, x_crop: torch.Tensor | None = None) -> dict:
        """Two views in, one code out: the wide frame gives `z_inv`, the crop `z_rot`.

        `x_crop` is the 96x96 native-resolution window, supplied by the data
        pipeline.  A v1 checkpoint (`localise=True`) places its own instead, off
        the learned centre, and then `x_crop` is not passed.
        """
        g, r = self.action.n_blocks, self.rot_dim
        h = self.encoder(x).flatten(1)
        mu_inv, logvar_inv = self.to_latent_inv(h)

        out = {}
        if self.localise:
            # a v1 checkpoint places its own window, and any crop handed in is not
            # the one its tower was trained on -- 48x48 of the trunk's input, not
            # 96x96 of the native render -- so it is ignored rather than silently
            # reshaped.  This is what lets the same evaluation run on both.
            centre = torch.tanh(self.to_centre(h))
            x_crop = crop_at(x, centre.detach(), self.crop)
            out["centre"] = centre
        elif x_crop is None:
            raise ValueError("encode() needs the crop: this model has no localiser")
        v, log_sigma = self.to_rot(self.crop_tower(x_crop)).split([r, g], dim=-1)
        # unit-norm per block: the constraint that makes equivariance non-degenerate
        u = F.normalize(v.view(-1, g, 2).float(), dim=-1, eps=1e-6).reshape(-1, r)
        sigma = log_sigma.float().clamp(math.log(self.sigma_min), math.log(self.sigma_max)).exp()
        return {**out, "u_rot": u, "sigma_rot": sigma, "patch": x_crop,
                "mu_inv": mu_inv, "logvar_inv": logvar_inv.clamp(-8.0, 8.0)}

    def to_latent_inv(self, h: torch.Tensor):
        mu, logvar = self.to_inv(h).chunk(2, dim=-1)
        return mu.float(), logvar.float()

    def sample(self, post: dict) -> torch.Tensor:
        """Reparameterised draw: an angular jitter on the circle, Gaussian off it."""
        u, sigma = post["u_rot"], post["sigma_rot"]
        if self.training:
            eps = torch.randn_like(sigma) * sigma                      # [B, G] radians
            b, g = eps.shape
            v = u.view(b, g, 2)
            c, s = torch.cos(eps), torch.sin(eps)
            u = torch.stack([c * v[..., 0] - s * v[..., 1],
                             s * v[..., 0] + c * v[..., 1]], -1).reshape(b, 2 * g)
            z_inv = post["mu_inv"] + torch.randn_like(post["mu_inv"]) * (0.5 * post["logvar_inv"]).exp()
        else:
            z_inv = post["mu_inv"]
        return torch.cat([u, z_inv], dim=-1)

    def mean_code(self, post: dict) -> torch.Tensor:
        return torch.cat([post["u_rot"], post["mu_inv"]], dim=-1)

    # -- latent surgery ----------------------------------------------------- #
    def split(self, z: torch.Tensor):
        return z[:, : self.rot_dim], z[:, self.rot_dim :]

    def rotate_code(self, z: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
        """Apply the pixel-space rotation's latent counterpart: turn z_rot, keep z_inv."""
        z_rot, z_inv = self.split(z)
        return torch.cat([self.action(z_rot, dtheta), z_inv], dim=-1)

    # -- decode ------------------------------------------------------------- #
    def decode(self, z: torch.Tensor) -> dict:
        h = self.from_latent(z).view(-1, self.head_ch, *self.feat_hw)
        out = self.decoder(h)
        if self.mask_head:
            return {"rgb_logits": out[:, :3], "mask_logits": out[:, 3:4]}
        return {"rgb_logits": out, "mask_logits": None}

    def forward(self, x: torch.Tensor, x_crop: torch.Tensor | None = None) -> dict:
        post = self.encode(x, x_crop)
        z = self.sample(post)
        return {**post, "z": z, **self.decode(z)}

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, x_crop: torch.Tensor | None = None) -> torch.Tensor:
        was = self.training
        self.eval()
        out = self.decode(self.mean_code(self.encode(x, x_crop)))
        self.train(was)
        return torch.sigmoid(out["rgb_logits"])

    @torch.no_grad()
    def rotate_and_decode(self, x: torch.Tensor, dtheta: torch.Tensor,
                          x_crop: torch.Tensor | None = None) -> torch.Tensor:
        """Encode, turn the latent by `dtheta`, decode -- the counterfactual render."""
        was = self.training
        self.eval()
        z = self.rotate_code(self.mean_code(self.encode(x, x_crop)), dtheta)
        out = self.decode(z)
        self.train(was)
        return torch.sigmoid(out["rgb_logits"])

    def config(self) -> dict:
        return {"inv_dim": self.inv_dim, "rot_freqs": list(self.action.freqs),
                "in_hw": list(self.in_hw), "depth": self.depth, "head_ch": self.head_ch,
                "base": self.base, "use_coords": self.use_coords,
                "mask_head": self.mask_head, "crop": self.crop, "crop_base": self.crop_base,
                "crop_depth": self.crop_depth, "localise": self.localise,
                "sigma_range": [self.sigma_min, self.sigma_max]}
