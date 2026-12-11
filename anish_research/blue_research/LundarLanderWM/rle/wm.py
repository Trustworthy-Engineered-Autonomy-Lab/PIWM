"""A world model on the frozen code: predict the group element, not the coordinates.

The encoder hands over a latent with known geometry -- `u_rot` is four points on
`S^1`, `z_inv` is an ordinary Gaussian code, and SO(2) acts on the first half by
an operator that is written down rather than learned.  A world model that
predicts `z_{t+1} = f(z_t, a_t)` in R^56 throws all of that away: nothing keeps
its eight rotational dimensions on the four circles they live on, so it drifts
off the manifold and hands the decoder codes it has never seen.

So the transition predicts the *action of the group*:

    dtheta_t     = one scalar
    u_rot_{t+1}  = RotAction(u_rot_t, dtheta_t)

`RotAction` is the encoder's own, imported not reimplemented.  It is a rotation,
so the code cannot leave the torus however wrong the scalar is; an eight-
dimensional prediction collapses to the one physical number that generates it;
and a rollout composes as `R(sum_k dtheta_k)`, so angle error accumulates by
addition instead of the code wandering off into space.

Three tiers of that idea, one flag:

    mlp      a free residual in R^8, renormalised per block.  The control: it has
             to *learn* the circle, and it is what the structure is measured
             against.
    equiv    the group action above.
    physics  the network emits accelerations and a semi-implicit Euler integrator
             carries an angular velocity and a *latent* velocity.  It can only
             express smooth second-order motion, which is what Box2D produces
             between contacts -- and leg contact is where it should visibly break.

             The caveat belongs in the open, not in a footnote: `z_inv` is a
             nonlinear embedding, and a nonlinear map of a second-order system is
             not second-order.  Constant latent velocity is not constant physical
             velocity.  The defence is locality -- `dt` is 0.08 s and consecutive
             frames differ by 0.18 of a dimension's spread -- and this tier exists
             to *test* that, so `rot` and `inv` are reported separately and never
             summed.  "It wins on rotation and loses on z_inv" is an answer.

`physics` is also the tier that fits what the pixels actually show.  Engine
plumes are scrubbed from every rendered frame, so firing a thruster has no
immediate visual signature at all: the action is invisible in the observation and
can only enter as a force on what happens next.  That is exactly the shape of the
`physics` transition and exactly not the shape of a texture cue.

Velocity is not observable from one frame, so a rollout observes before it
imagines: the GRU is fed true codes for `context` steps, then runs on its own
predictions with nothing but the action sequence.

What the model consumes is the latent and nothing else -- 56 numbers, `[u_rot |
z_inv]`.  v1 also carried the encoder's `centre`, a two-number localiser output
that bypassed the decoder entirely; the encoder no longer has one.  Position is
still in the code, entangled across `z_inv`'s 48 dimensions, and is now measured
where it is actually produced: the centroid of the *decoded* silhouette.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import RotAction

TRANSITIONS = ("mlp", "equiv", "physics")


def mlp(sizes: list[int], out_zero: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.SiLU())
    if out_zero:
        # every head predicts a *delta*, so a zero-initialised output makes the
        # transition the identity at step 0 -- the model starts by holding the
        # code still, which is a far better place to start than noise
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    def __init__(self, rot_freqs=(1, 1, 2, 2), inv_dim: int = 48, hidden: int = 256,
                 embed: int = 128, act_embed: int = 32, n_actions: int = 4,
                 transition: str = "equiv", head: int = 128, dt: float = 1.0,
                 predict_reward: bool = True, predict_done: bool = True):
        super().__init__()
        if transition not in TRANSITIONS:
            raise ValueError(f"transition must be one of {TRANSITIONS}, got {transition}")
        self.action = RotAction(tuple(rot_freqs))
        self.transition = transition
        self.inv_dim, self.hidden, self.dt = inv_dim, hidden, dt
        self.rot_dim = self.action.dim
        self.obs_dim = self.rot_dim + inv_dim

        self.obs_embed = mlp([self.obs_dim, embed, embed])
        self.act_embed = nn.Embedding(n_actions, act_embed)
        self.gru = nn.GRUCell(embed + act_embed, hidden)

        # -- pose head, one per tier ----------------------------------------- #
        if transition == "mlp":
            self.head_rot = mlp([hidden, head, self.rot_dim], out_zero=True)
        else:
            self.head_rot = mlp([hidden, head, 1], out_zero=True)   # dtheta, or alpha

        # z_inv is told what the pose did.  It is the entangled half -- position,
        # terrain and flags share 48 dimensions with no axis to call its own --
        # and the rotation is the part of its content there is a clean handle on.
        # v1 passed the centre delta here too; with no localiser `dtheta` is the
        # whole handle, and the idea it carried survives the narrowing.
        #
        # The same head in all three tiers, but not the same quantity: `mlp` and
        # `equiv` read a z_inv *residual* off it, `physics` a latent acceleration
        # the integrator below turns into one.  Holding the shape fixed is what
        # makes the ladder a comparison of the transition and nothing else.
        self.head_inv = mlp([hidden + 1, head, head, inv_dim], out_zero=True)
        if transition == "physics":
            # the state at the moment imagination starts: one angular velocity and
            # `inv_dim` latent velocities.  Read off the GRU rather than
            # finite-differenced from the context codes -- the phase of a freq-1
            # block can step by nearly pi between frames when the lander leaves the
            # screen, and a differenced velocity inherits that.
            self.head_vel0 = mlp([hidden, head, 1 + inv_dim], out_zero=True)
        self.head_done = mlp([hidden, head, 1]) if predict_done else None
        self.head_rew = mlp([hidden, head, 1]) if predict_reward else None

        freq = self.action.freq
        self.register_buffer("freq1", (freq == 1).float() / max((freq == 1).sum().item(), 1))

    # ----------------------------------------------------------------- utils #
    def phase_delta(self, u_old: torch.Tensor, u_new: torch.Tensor) -> torch.Tensor:
        """Signed lander-angle change between two codes, read off frequency-1 blocks.

        Frequency-2 blocks are excluded on purpose: they turn twice as fast, so
        they alias at |dtheta| > pi/2, and the worst single step measured in the
        cache is 0.73 rad -- inside the limit, but not by the margin the mean
        (0.026 rad) suggests.  Frequency-1 blocks alias only at pi.
        """
        v0 = u_old.view(*u_old.shape[:-1], self.action.n_blocks, 2)
        v1 = u_new.view(*u_new.shape[:-1], self.action.n_blocks, 2)
        cross = v0[..., 0] * v1[..., 1] - v0[..., 1] * v1[..., 0]
        dot = v0[..., 0] * v1[..., 0] + v0[..., 1] * v1[..., 1]
        return (torch.atan2(cross, dot) * self.freq1).sum(-1)

    def embed_obs(self, u: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.obs_embed(torch.cat([u, z], dim=-1))

    def _gru(self, h, u, z, a):
        return self.gru(torch.cat([self.embed_obs(u, z), self.act_embed(a)], -1), h)

    # ------------------------------------------------------------ transition #
    def step(self, h: torch.Tensor, u: torch.Tensor, z: torch.Tensor,
             vel: torch.Tensor | None):
        """One transition.  `h` is the state *at* the current frame; returns the next.

        The three tiers differ only in how `dtheta` and the `z_inv` residual are
        produced.  `physics` integrates both by semi-implicit Euler -- velocity
        updated first, position taken from the *new* velocity, which is the stable
        order -- and carries `(omega, v_z)` across the rollout:

            omega <- omega + alpha*dt      u_rot <- RotAction(u_rot, omega*dt)
            v_z   <- v_z   + a_z  *dt      z_inv <- z_inv + v_z*dt
        """
        if self.transition == "mlp":
            # the control: a free residual in R^8, put back on the circles by hand.
            # `dtheta` is then *read off* the move it made rather than emitted, so
            # the z_inv head below is given the same input it gets in every tier.
            v = (u + self.head_rot(h)).view(-1, self.action.n_blocks, 2)
            u_next = F.normalize(v, dim=-1, eps=1e-6).reshape(-1, self.rot_dim)
            dtheta = self.phase_delta(u, u_next)
            dz = self.head_inv(torch.cat([h, dtheta.unsqueeze(-1)], -1))
        elif self.transition == "equiv":
            dtheta = self.head_rot(h).squeeze(-1)
            u_next = self.action(u, dtheta)
            dz = self.head_inv(torch.cat([h, dtheta.unsqueeze(-1)], -1))
        else:                                            # physics
            alpha = self.head_rot(h).squeeze(-1)                        # [B]
            omega = vel[:, 0] + alpha * self.dt
            dtheta = omega * self.dt
            u_next = self.action(u, dtheta)
            # the latent half of the same claim, and the weak half of it: z_inv is
            # a nonlinear embedding, so a constant latent velocity is not a constant
            # physical one.  See the module docstring.
            acc_z = self.head_inv(torch.cat([h, dtheta.unsqueeze(-1)], -1))
            v_z = vel[:, 1:] + acc_z * self.dt
            dz = v_z * self.dt
            vel = torch.cat([omega.unsqueeze(-1), v_z], -1)

        return u_next, z + dz, dtheta, vel

    # --------------------------------------------------------------- rollout #
    def forward(self, batch: dict, context: int, horizon: int) -> dict:
        """Observe `context` true frames, then imagine `horizon` on actions alone."""
        u, z, a = batch["u_rot"], batch["z_inv"], batch["action"]
        b = u.shape[0]
        h = u.new_zeros(b, self.hidden)
        for t in range(context):
            h = self._gru(h, u[:, t], z[:, t], a[:, t])

        vel = self.head_vel0(h) if self.transition == "physics" else None
        cu, cz = u[:, context - 1], z[:, context - 1]

        out = {k: [] for k in ("u_rot", "z_inv", "dtheta", "done", "reward")}
        for k in range(horizon):
            if self.head_done is not None:
                out["done"].append(self.head_done(h).squeeze(-1))
            if self.head_rew is not None:
                out["reward"].append(self.head_rew(h).squeeze(-1))
            cu, cz, dth, vel = self.step(h, cu, cz, vel)
            out["u_rot"].append(cu); out["z_inv"].append(cz); out["dtheta"].append(dth)
            if k < horizon - 1:
                h = self._gru(h, cu, cz, a[:, context + k])
        return {k: torch.stack(v, 1) for k, v in out.items() if v}

    def config(self) -> dict:
        return {"rot_freqs": list(self.action.freqs), "inv_dim": self.inv_dim,
                "hidden": self.hidden, "transition": self.transition, "dt": self.dt,
                "obs_dim": self.obs_dim,
                "predict_done": self.head_done is not None,
                "predict_reward": self.head_rew is not None}


# --------------------------------------------------------------------------- #
# the objective
# --------------------------------------------------------------------------- #
def hold_scales(cache: dict, horizon: int = 15, n_pairs: int = 200_000,
                seed: int = 0, eps: float = 1e-8) -> dict:
    """What *freezing the code* scores over the same rollout -- the unit each loss is quoted in.

    Divide by this and 1.0 means "no better than not moving at all", which is the
    number worth watching during training and the only one that makes the two
    terms commensurable.  They are not otherwise: one step of rotation costs
    `1 - cos(0.026)` = 4e-3 against 0.08 for `z_inv`, and the gap widens with
    every step of horizon, so a single hand-set weight vector would have to span
    a moving target.

    Averaged over k = 1..horizon rather than taken at k = 1, because the two terms
    accumulate at different rates.  Measured over that range they land at 0.052
    and 0.796 -- comparable, which is why dropping v1's third term does not
    unbalance the two that remain.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    u, z = cache["u_rot"], cache["mu_inv"]
    vis = cache["visible"].astype(bool)
    start, length = cache["ep_start"], cache["ep_len"]
    inv_std = z.std(0)
    g = u.shape[1] // 2

    # position within its own flight, and that flight's length, for every frame --
    # which turns "is there a frame k steps ahead of this one" into a comparison
    f2e = np.repeat(np.arange(len(length)), length)
    pos = np.arange(len(u)) - start[f2e]
    room = length[f2e] - pos

    rot, inv = [], []
    for k in range(1, horizon + 1):
        a = np.flatnonzero(room > k)
        if len(a) > n_pairs:
            a = rng.choice(a, n_pairs, replace=False)
        b = a + k
        inv.append((((z[b] - z[a]) / inv_std) ** 2).mean())
        ok = vis[a] & vis[b]
        if ok.sum() < 16:
            continue
        av, bv = a[ok], b[ok]
        dot = (u[av].reshape(-1, g, 2) * u[bv].reshape(-1, g, 2)).sum(-1)
        rot.append((1.0 - dot).mean())

    return {"rot": float(max(np.mean(rot), eps)),
            "inv": float(max(np.mean(inv), eps)),
            "horizon": horizon,
            "inv_std": inv_std.astype("float32")}


def rollout_loss(pred: dict, batch: dict, context: int, scales: dict,
                 w_rot: float = 1.0, w_inv: float = 1.0,
                 w_done: float = 0.1, w_rew: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Each term in the geometry it lives in, each in units of what holding scores.

    `visible` masks the rotation term: on a frame where the lander is off screen
    the crop tower reads noise and the angle in the code is ~85 deg wrong against
    0.7 deg elsewhere, so those steps are dropped rather than fitted.  `z_inv` is
    not masked -- it comes from the global trunk, and a frame with no lander in it
    is still a real picture of a real scene.
    """
    h = pred["u_rot"].shape[1]
    sl = slice(context, context + h)
    tu, tz = batch["u_rot"][:, sl], batch["z_inv"][:, sl]
    vis = batch["visible"][:, sl]
    n_vis = vis.sum().clamp(min=1.0)

    g = tu.shape[-1] // 2
    dot = (pred["u_rot"].view(*tu.shape[:2], g, 2) * tu.view(*tu.shape[:2], g, 2)).sum(-1)
    l_rot = ((1.0 - dot).mean(-1) * vis).sum() / n_vis
    l_inv = (((pred["z_inv"] - tz) / scales["inv_std"]) ** 2).mean()

    r, i = l_rot / scales["rot"], l_inv / scales["inv"]
    loss = w_rot * r + w_inv * i
    logs = {"rot": r.detach(), "inv": i.detach(),
            "rot_deg": torch.rad2deg(torch.arccos((1.0 - l_rot).clamp(-1, 1))).detach()}

    if "done" in pred and w_done:
        term = batch["terminal"][:, sl]
        l_done = F.binary_cross_entropy_with_logits(pred["done"], term)
        loss = loss + w_done * l_done
        logs["done"] = l_done.detach()
    if "reward" in pred and w_rew:
        l_rew = F.mse_loss(pred["reward"], batch["reward"][:, sl])
        loss = loss + w_rew * l_rew
        logs["rew"] = l_rew.detach()
    logs["loss"] = loss.detach()
    return loss, logs
