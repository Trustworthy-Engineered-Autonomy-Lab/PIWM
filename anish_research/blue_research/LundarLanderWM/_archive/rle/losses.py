"""The objective: reconstruction, KL, and the two halves of the rotation contract.

The contract has a latent half and a pixel half, and both are needed:

* **latent** -- `enc(rotate(x, d))` must equal `R(d) . enc(x)`: the rotation
  block turns by `d`, the invariant block does not move at all.  Because the
  rotation block lives on the unit circle, "turns by `d`" already means "moves
  by `2|sin(f d / 2)|`", so this term *is* the requirement that the latent
  change, stated in a form a collapsed encoder cannot satisfy.
* **pixel** -- decoding `R(d) . enc(x)` must reproduce the frame in which only
  the lander turned.  Latent equivariance alone would be satisfied by a rotation
  block the decoder ignores; this is what forces the turned code to actually
  paint a turned lander at an unchanged position.

A third term, the localiser, is not part of the contract but gates it: the
rotation block reads whatever window the localiser points at, so until that
window is on the lander, equivariance is a constraint on noise.  Hence
`--equiv-warmup-epochs`.

Scale conventions follow beta-VAE: reconstruction and the mask term are summed
over pixels, KL is summed over latent dims, everything is averaged over the
batch.  So `--beta` keeps its usual meaning and `--w-cross 1` puts the
counterfactual decode on equal footing with the ordinary one.  The latent terms
are O(1) per dimension against a reconstruction of O(100) and carry
correspondingly larger weights; the localiser is measured in squared pixels for
the same reason, so that its weight stays a number a reader can reason about.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LOG_2PI = math.log(2.0 * math.pi)


# --------------------------------------------------------------------------- #
# pixel terms
# --------------------------------------------------------------------------- #
def foreground_weight(mask: torch.Tensor, strength: float, dilate: int = 2) -> torch.Tensor:
    """`1 + strength` on the lander, 1 elsewhere.

    The lander covers ~0.5% of pixels, so unweighted MSE gives it ~0.5% of the
    gradient and the model happily reconstructs a landerless scene.  `strength`
    s moves its share to `0.005(1+s) / (1 + 0.005 s)`: s=40 buys ~17%, s=100
    buys ~33%.  The mask is dilated first because bilinear downsampling smears
    the silhouette a pixel or two outward and that edge is most of the shape.
    """
    if strength <= 0:
        return torch.ones_like(mask)
    m = mask
    if dilate > 0:
        m = F.max_pool2d(m, kernel_size=2 * dilate + 1, stride=1, padding=dilate)
    return 1.0 + strength * m


def pixel_loss(out: dict, target: torch.Tensor, mask: torch.Tensor, fg_weight: float,
               mask_weight: float, dilate: int = 2) -> dict:
    """Foreground-weighted MSE plus silhouette BCE, both summed over pixels."""
    recon = torch.sigmoid(out["rgb_logits"])
    w = foreground_weight(mask, fg_weight, dilate)
    se = (recon - target) ** 2 * w
    rgb = se.flatten(1).sum(1).mean()

    if out.get("mask_logits") is not None and mask_weight > 0:
        # summed, not averaged: puts an area-normalised term on the same scale as
        # the MSE, so the lander's 0.5% of pixels get a gradient that survives
        bce = F.binary_cross_entropy_with_logits(out["mask_logits"], mask, reduction="none")
        mask_term = bce.flatten(1).sum(1).mean()
    else:
        mask_term = torch.zeros((), device=target.device)

    with torch.no_grad():
        fg = mask.flatten(1).sum(1).clamp(min=1.0)
        raw = ((recon - target) ** 2).mean(1, keepdim=True)
        lander_mse = (raw * mask).flatten(1).sum(1) / fg
    return {"rgb": rgb, "mask": mask_term, "total": rgb + mask_weight * mask_term,
            "px_mse": ((recon - target) ** 2).mean().detach(),
            "lander_mse": lander_mse.mean().detach()}


# --------------------------------------------------------------------------- #
# KL
# --------------------------------------------------------------------------- #
def kl_terms(post: dict, free_bits: float = 0.0) -> dict:
    """Gaussian KL on `z_inv`; wrapped-normal-vs-uniform KL on each circle block.

    The circular part has no Gaussian prior to answer to -- the prior on a unit
    circle is the uniform one -- so its rate is `log(2*pi) - H[q]`, with `H` the
    wrapped normal's entropy.  The entropy saturates at `log(2*pi)` as sigma
    grows, hence the clamp at zero: a block that has gone uniform costs nothing
    and carries nothing.
    """
    logvar = post["logvar_inv"]
    kl_inv_dims = 0.5 * (post["mu_inv"].pow(2) + logvar.exp() - 1.0 - logvar)   # [B, D]
    sigma = post["sigma_rot"]
    kl_rot_dims = (LOG_2PI - 0.5 * (LOG_2PI + 1.0) - sigma.log()).clamp(min=0.0)  # [B, G]

    report = kl_inv_dims.sum(1).mean() + kl_rot_dims.sum(1).mean()
    if free_bits > 0:
        # floor each dimension's rate so the informative-but-small dimensions --
        # the lander is 0.5% of the image -- are not the cheapest ones to drop
        term = (kl_inv_dims.mean(0).clamp(min=free_bits).sum()
                + kl_rot_dims.mean(0).clamp(min=free_bits).sum())
    else:
        term = report
    return {"kl": report, "kl_term": term,
            "kl_inv_per_dim": kl_inv_dims.mean(0).detach(),
            "kl_rot_per_dim": kl_rot_dims.mean(0).detach()}


# --------------------------------------------------------------------------- #
# the rotation contract
# --------------------------------------------------------------------------- #
def centre_loss(post: dict, target: torch.Tensor, visible: torch.Tensor,
                half: torch.Tensor) -> torch.Tensor:
    """Train the localiser against the silhouette centroid, ignoring hidden landers.

    Measured in **squared pixels**, not in grid coordinates.  Everything else in
    this objective is summed over ~74k pixels, so a term whose natural scale is
    1e-4 would need a weight in the tens of thousands to be heard at all; in
    pixel units `--w-centre` reads directly as the cost of one squared pixel of
    localiser error.

    Kept apart from everything else on purpose: the crop the rotation block reads
    is taken at `centre.detach()`, so this term is the only thing that decides
    where the model looks.
    """
    err = ((post["centre"] - target) * half).pow(2).mean(-1)
    return (err * visible).sum() / visible.sum().clamp(min=1.0)


def equivariance_terms(model, post_a: dict, post_b: dict, dtheta: torch.Tensor,
                       visible: torch.Tensor | None = None) -> dict:
    """How far `enc(x_b)` is from `R(dtheta) . enc(x_a)`, split by latent block.

    `rot` is the mean squared chordal error per circle block, so it lives in
    [0, 4]: 0 is exact, 2 is what two independent codes score, and the unit-norm
    constraint is what stops the encoder from reaching 0 by shrinking.

    `inv` needs its own defence against that trick, because position, terrain
    and flags being pixel-identical across the pair can be "achieved" by an
    invariant block that encodes nothing at all.  So it is measured *relative to
    the batch spread of each dimension*: a global collapse shrinks numerator and
    denominator together and buys nothing.  The denominator is detached, so the
    only way down is to actually stop moving.
    """
    pred = model.action(post_a["u_rot"], dtheta)                     # [B, 2G]
    err = (post_b["u_rot"] - pred).view(pred.shape[0], -1, 2)
    per_sample = err.pow(2).sum(-1).mean(-1)                          # [B]
    if visible is None:
        rot = per_sample.mean()
    else:
        # a pair with the lander off-screen carries no information about rotation;
        # asking the code to turn anyway is asking it to invent one
        rot = (per_sample * visible).sum() / visible.sum().clamp(min=1.0)

    diff2 = (post_b["mu_inv"] - post_a["mu_inv"]).pow(2)             # [B, D]
    both = torch.cat([post_a["mu_inv"], post_b["mu_inv"]])
    scale = both.var(0, unbiased=False).detach() + 1e-4              # [D]
    inv = (diff2 / scale).mean()
    inv_raw = diff2.mean()

    with torch.no_grad():
        cos = (post_b["u_rot"].view_as(err) * pred.view_as(err)).sum(-1).clamp(-1, 1)
        angle_err = cos.arccos() / model.action.freq.view(1, -1)     # radians of lander angle
    return {"equiv_rot": rot, "equiv_inv": inv, "equiv_inv_raw": inv_raw.detach(),
            "equiv_angle_err": angle_err.mean().detach(),
            "equiv_angle_err_per_block": angle_err.mean(0).detach()}


def pair_loss(model, batch: dict, beta: float, w: dict, free_bits: float = 0.0,
              dilate: int = 2, recon_both: bool = False) -> dict:
    """One full training step's objective over an ordered pair (a, b).

    `x_a` is reconstructed normally; on top of that, `x_a`'s code is turned by
    `dtheta` and decoded, and that counterfactual is scored against `x_b`.  The
    turned code is built from the *sampled* posterior of `x_a`, so the
    counterfactual path sees the same noise the ordinary path does.

    Decoding `x_b` as well is optional and off by default.  Every pair is drawn
    in both orders over an epoch, so `x_b`'s frames are reconstructed in the
    steps where they play the `a` role; running the third decoder pass here buys
    a slightly tighter estimate at ~35% more compute per step.  `enc(x_b)` is
    trained either way -- that is what the equivariance terms are.
    """
    x_a, x_b, m_a, m_b, dtheta = batch["x_a"], batch["x_b"], batch["m_a"], batch["m_b"], batch["dtheta"]

    post_a, post_b = model.encode(x_a), model.encode(x_b)
    z_a = model.sample(post_a)
    out_a = model.decode(z_a)
    px_a = pixel_loss(out_a, x_a, m_a, w["fg"], w["mask"], dilate)
    if recon_both:
        px_b = pixel_loss(model.decode(model.sample(post_b)), x_b, m_b, w["fg"], w["mask"], dilate)
        recon = 0.5 * (px_a["total"] + px_b["total"])
    else:
        px_b, recon = px_a, px_a["total"]

    kl = kl_terms({k: torch.cat([post_a[k], post_b[k]]) for k in
                   ("mu_inv", "logvar_inv", "sigma_rot")}, free_bits)

    vis = batch.get("vis")
    eq = equivariance_terms(model, post_a, post_b, dtheta, vis)

    out_cross = model.decode(model.rotate_code(z_a, dtheta))
    px_cross = pixel_loss(out_cross, x_b, m_b, w["fg"], w["mask"], dilate)

    h, wd = x_a.shape[-2:]
    half = torch.tensor([wd / 2.0, h / 2.0], device=x_a.device)
    if "c_a" in batch and w.get("centre", 0) > 0:
        loc = 0.5 * (centre_loss(post_a, batch["c_a"], batch["vis_a"], half)
                     + centre_loss(post_b, batch["c_b"], batch["vis_b"], half))
    else:
        loc = torch.zeros((), device=x_a.device)

    with torch.no_grad():
        if "c_a" in batch:
            per = ((post_a["centre"] - batch["c_a"]) * half).abs().mean(-1)
            vis_a = batch["vis_a"]
            centre_px = (per * vis_a).sum() / vis_a.sum().clamp(min=1.0)
        else:
            centre_px = torch.zeros((), device=x_a.device)

    loss = (recon
            + beta * kl["kl_term"]
            + w["cross"] * px_cross["total"]
            + w["equiv_rot"] * eq["equiv_rot"]
            + w["equiv_inv"] * eq["equiv_inv"]
            + w.get("centre", 0.0) * loc)

    return {
        "loss": loss,
        "recon": recon.detach(),
        "recon_rgb": (0.5 * (px_a["rgb"] + px_b["rgb"])).detach(),
        "recon_mask": (0.5 * (px_a["mask"] + px_b["mask"])).detach(),
        "cross": px_cross["total"].detach(),
        "cross_rgb": px_cross["rgb"].detach(),
        "kl": kl["kl"].detach(),
        "equiv_rot": eq["equiv_rot"].detach(),
        "equiv_inv": eq["equiv_inv"].detach(),
        "equiv_inv_raw": eq["equiv_inv_raw"],
        "equiv_angle_err": eq["equiv_angle_err"],
        "centre": loc.detach(),
        "centre_px": centre_px,
        "px_mse": (0.5 * (px_a["px_mse"] + px_b["px_mse"])),
        "lander_mse": (0.5 * (px_a["lander_mse"] + px_b["lander_mse"])),
        "cross_lander_mse": px_cross["lander_mse"],
        "kl_inv_per_dim": kl["kl_inv_per_dim"],
        "kl_rot_per_dim": kl["kl_rot_per_dim"],
        "equiv_angle_err_per_block": eq["equiv_angle_err_per_block"],
    }
