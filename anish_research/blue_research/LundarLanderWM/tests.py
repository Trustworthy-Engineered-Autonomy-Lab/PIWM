#!/usr/bin/env python3
"""The properties the pipeline rests on, checked rather than asserted in prose.

    python tests.py              everything
    python tests.py --no-render  skip the two that need the simulator (~20 s)

These are the claims that would silently produce plausible-looking numbers if
they broke: a crop window that moves with the angle, a rotation block that has
wandered off the circles, an integrator that does not integrate.  Each one is
cheap, and each one corresponds to a step of the build that was supposed to be
testable when it landed.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    return ok


# --------------------------------------------------------------------------- #
def test_rot_action() -> bool:
    """The unit-norm constraint's guarantee: rotating by d moves block g by 2|sin(f d/2)|.

    This is what makes the equivariance term impossible to satisfy by collapsing.
    It is a closed-form prediction, so it is checkable against the operator.
    """
    from rle.models import RotAction

    a = RotAction((1, 1, 2, 2))
    u = torch.nn.functional.normalize(torch.randn(64, 4, 2), dim=-1).reshape(64, 8)
    d = torch.empty(64).uniform_(-np.pi, np.pi)
    moved = a(u, d)
    got = (moved - u).view(64, 4, 2).norm(dim=-1)
    want = a.displacement(d)
    ok = check("RotAction moves a code by exactly 2|sin(f·d/2)|",
               torch.allclose(got, want, atol=1e-5),
               f"max err {(got - want).abs().max():.2e}")
    # and it is a group action: R(a)R(b) = R(a+b)
    e = torch.empty(64).uniform_(-np.pi, np.pi)
    ok &= check("R(a)·R(b) == R(a+b)",
                torch.allclose(a(a(u, d), e), a(u, d + e), atol=1e-5))
    ok &= check("the code stays on the unit circles",
                torch.allclose(moved.view(64, 4, 2).norm(dim=-1), torch.ones(64, 4), atol=1e-5))
    return ok


def test_transitions() -> bool:
    """Every tier keeps `u_rot` on the torus, and `physics` actually integrates."""
    from rle.wm import WorldModel, rollout_loss

    B, L, C, H = 4, 24, 5, 15
    u = torch.nn.functional.normalize(torch.randn(B, L, 4, 2), dim=-1).reshape(B, L, 8)
    batch = {"u_rot": u, "z_inv": torch.randn(B, L, 48),
             "action": torch.randint(0, 4, (B, L)), "visible": torch.ones(B, L),
             "terminal": torch.zeros(B, L), "reward": torch.zeros(B, L)}
    scales = {"rot": 0.05, "inv": 0.8, "inv_std": torch.ones(48)}

    ok = True
    for t in ("mlp", "equiv", "physics"):
        m = WorldModel(transition=t)
        p = m(batch, C, H)
        norms = p["u_rot"].view(B, H, 4, 2).norm(dim=-1)
        loss, _ = rollout_loss(p, batch, C, scales)
        ok &= check(f"[{t}] u_rot stays on the circles through {H} imagined steps",
                    torch.allclose(norms, torch.ones_like(norms), atol=1e-4),
                    f"norms in [{norms.min():.5f}, {norms.max():.5f}]")
        ok &= check(f"[{t}] obs_dim is the latent and nothing else",
                    m.obs_dim == 56, f"obs_dim {m.obs_dim}")
        ok &= check(f"[{t}] the loss is finite", bool(torch.isfinite(loss)))

    # the physics tier's own claim, with every acceleration head still at its
    # zero init: the only thing that can move the code is the integrator
    m = WorldModel(transition="physics", dt=1.0).eval()
    with torch.no_grad():
        m.head_vel0[-1].bias[0] = 0.10          # omega
        m.head_vel0[-1].bias[1:] = 0.02         # v_z
    batch["z_inv"] = torch.zeros(B, L, 48)
    with torch.no_grad():
        p = m(batch, C, H)
    dth = p["dtheta"][0]
    dz = p["z_inv"][0, 1:, 0] - p["z_inv"][0, :-1, 0]
    ok &= check("[physics] zero angular acceleration -> constant dtheta",
                bool(torch.allclose(dth, torch.full_like(dth, 0.10), atol=1e-5)),
                f"dtheta {dth[0]:.4f}")
    ok &= check("[physics] zero latent acceleration -> constant latent velocity",
                bool(torch.allclose(dz, torch.full_like(dz, 0.02), atol=1e-5)),
                f"d(z_inv)/step {dz[0]:.4f}")
    total = m.phase_delta(batch["u_rot"][:, C - 1], p["u_rot"][:, -1])[0]
    ok &= check("[physics] a rollout composes as R(sum dtheta_k)",
                abs(float(total) - H * 0.10) < 1e-4,
                f"{float(total):+.4f} vs {H * 0.10:+.4f}")
    return ok


def test_encoder_api() -> bool:
    """v2 needs its crop; a v1 checkpoint places its own and ignores one handed in."""
    from rle.models import RotEquivVAE

    v2 = RotEquivVAE(crop=96, crop_depth=4)
    x, c = torch.rand(2, 3, 128, 192), torch.rand(2, 3, 96, 96)
    ok = check("v2 has no localiser", not hasattr(v2, "to_centre"))
    try:
        v2.encode(x)
        ok &= check("v2 refuses to encode without a crop", False)
    except ValueError:
        ok &= check("v2 refuses to encode without a crop", True)
    post = v2.encode(x, c)
    ok &= check("v2 emits no `centre`", "centre" not in post)
    ok &= check("z_rot is unit-norm per block",
                torch.allclose(post["u_rot"].view(2, 4, 2).norm(dim=-1),
                               torch.ones(2, 4), atol=1e-5))

    v1 = RotEquivVAE(crop=48, crop_depth=3, localise=True)
    a, b = v1.encode(x), v1.encode(x, c)
    ok &= check("a v1 model places its own crop and ignores one handed in",
                torch.allclose(a["u_rot"], b["u_rot"]) and "centre" in a)
    return ok


# --------------------------------------------------------------------------- #
def test_crop_anchor(n_scenes: int = 12) -> bool:
    """The anchor is identical across a scene's variants -- the confound v2 avoids.

    Recomputed independently *after* each rotation, so this is not checking that
    the code caches a value; it is checking that the `dtheta = 0` silhouette is
    the same silhouette however the lander is turned afterwards.
    """
    from rle.data import read_manifest, split_episodes
    from rle.render import (NATIVE_CROP, anchor_window, cut_window, lander_mask, make_env,
                            render_background, replay_to, rotate_lander, snapshot_pose)

    env = make_env()
    train, _ = split_episodes(read_manifest("lunar_discrete/train"), 0.2, 0)
    rng = np.random.default_rng(0)
    moved, inside, n = 0, [], 0
    for r in train[:n_scenes]:
        with np.load("lunar_discrete/train/" + r.path) as z:
            acts, rep = z["action"], int(z["action_repeat"])
        replay_to(env, r.seed, acts, rep, int(rng.integers(max(1, len(acts)))))
        env._clean_particles(True)  # noqa: SLF001
        pose = snapshot_pose(env)
        bg = render_background(env, pose)
        w0 = anchor_window(env, pose, bg, NATIVE_CROP)
        for d in rng.uniform(-np.pi, np.pi, 4):
            rotate_lander(env, pose, float(d))
            if anchor_window(env, pose, bg, NATIVE_CROP) != w0:
                moved += 1
            m = lander_mask(env.render(), bg)
            if m.sum() >= 50:
                inside.append(cut_window(m, w0, NATIVE_CROP).sum() / m.sum())
            n += 1
    env.close()
    ok = check("the crop anchor does not move under the rotation intervention",
               moved == 0, f"{moved}/{n} variants disagreed")
    inside = np.asarray(inside)
    return ok & check("the lander is inside the window",
                      float(np.mean(inside > 0.999)) > 0.95,
                      f"fully contained on {np.mean(inside > 0.999):.1%}, "
                      f"mean coverage {inside.mean():.4f}")


def test_split_is_shared() -> bool:
    """Both caches must cut the episodes the same way, or the encoder is evaluated
    on its own training frames and every number downstream is inflated."""
    from rle.data import read_manifest, split_episodes

    recs = read_manifest("lunar_discrete/train")
    a, _ = split_episodes(recs, 0.2, 0)
    b, _ = split_episodes(recs, 0.2, 0)
    tr, va = split_episodes(recs, 0.2, 0)
    ok = check("split_episodes(records, 0.2, 0) is deterministic",
               [r.idx for r in a] == [r.idx for r in b])
    return ok & check("train and val are disjoint at the episode level",
                      not ({r.idx for r in tr} & {r.idx for r in va}),
                      f"{len(tr)} train / {len(va)} val")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-render", action="store_true",
                   help="skip the checks that need the simulator")
    args = p.parse_args()
    torch.manual_seed(0)

    suites = [("the SO(2) action", test_rot_action),
              ("the transition ladder", test_transitions),
              ("the encoder's two-input API", test_encoder_api)]
    if not args.no_render:
        suites += [("the crop anchor", test_crop_anchor),
                   ("the shared episode split", test_split_is_shared)]

    ok = True
    for name, fn in suites:
        print(f"\n{name}")
        ok &= fn()
    print("\n" + ("all checks passed" if ok else "SOMETHING FAILED"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
