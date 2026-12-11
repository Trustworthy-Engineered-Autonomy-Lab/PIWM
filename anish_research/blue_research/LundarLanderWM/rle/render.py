"""Render LunarLander scenes with the lander's angle set by intervention.

Everything downstream rests on one property of the renderer: `render()` draws
`[lander] + legs` straight from each body's Box2D transform, so overwriting
those transforms between two `render()` calls produces two images of *the same
scene* that differ in exactly one factor.  `rotate_lander` overwrites them with
a rigid rotation about the lander's own origin -- the body's angle plus each
leg's position and angle -- so position, terrain, flags and helipad are
pixel-identical across a sample's variants.

Two details make that identity exact rather than approximate:

* Engine particles are destroyed before the first render.  They are the only
  other moving thing on screen, `render()` mutates their time-to-live as a side
  effect, and a plume that stayed put while the lander turned would be a second
  factor of variation.  Removing them costs the plume as a visual cue and buys
  a clean intervention.
* With no particles to age, `render()` has no history, so an episode can be
  replayed with no renders at all and rendered only at the sampled timestep.
  Replay stays bit-exact against the recording on ~90% of episodes and the
  labels are read back from the replay, so the chaotic remainder is still a
  valid (image, state) pair.

Hiding the lander for one extra render per scene yields an exact lander mask by
difference -- free segmentation the loss and the metrics both use.

The other thing this module produces is the **crop**: a 96x96 window cut from
the *native* 400x600 render, before the 3.1x downsample to 128x192.  That is
1005 pixels on the lander instead of 110, and orientation -- unlike position --
depends only on structure inside those pixels.

Where the window goes is not a free choice.  Under the rotation intervention
the body origin is exactly fixed while the silhouette centroid drifts as the
legs swing:

    dtheta    body origin        silhouette centroid
     +0.0     (297.0, -12.6)     (294.2,  2.0)
     +0.8     (297.0, -12.6)     (288.5,  8.4)   <- moves
     -1.5     (297.0, -12.6)     (293.7,  7.1)   <- moves

Anchor on each variant's own centroid and the *framing* encodes the angle -- a
confound, and the two members of a pair stop sharing a window.  So the anchor is
taken once per scene, from the `dtheta = 0` silhouette, and reused for every
variant: invariant by construction, and computed from pixels alone rather than
from the world->screen transform.  A trajectory frame is its own pose, so each
frame anchors on its own (unrotated) centroid.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

NATIVE_HW = (400, 600)  # gymnasium VIEWPORT_H, VIEWPORT_W
HIDE_OFFSET = 1000.0    # world units to shove the lander by when masking
MASK_THRESHOLD = 8      # 0-255; above antialiasing noise, below any real edge
NATIVE_CROP = 96        # side of the native-resolution window the angle is read from
MIN_MASK_PX = 20        # below this the silhouette is a sliver with no usable centre


def make_env(env_id: str = "LunarLander-v3"):
    import gymnasium as gym

    env = gym.make(env_id, render_mode="rgb_array").unwrapped
    env.reset(seed=0)
    probe = env.render()
    if probe.shape[:2] != NATIVE_HW:
        raise RuntimeError(f"native render is {probe.shape[:2]}, expected {NATIVE_HW}")
    return env


# --------------------------------------------------------------------------- #
# pose intervention
# --------------------------------------------------------------------------- #
def snapshot_pose(env) -> dict:
    """Freeze the lander assembly's transforms so rotations compose from one origin."""
    lander = env.lander
    return {
        "pos": (float(lander.position.x), float(lander.position.y)),
        "angle": float(lander.angle),
        "legs": [((float(l.position.x), float(l.position.y)), float(l.angle)) for l in env.legs],
    }


def rotate_lander(env, pose: dict, dtheta: float) -> None:
    """Rigidly rotate lander + legs by `dtheta` about the lander body origin.

    Always applied to `pose`, never to the live transforms, so a sweep of angles
    does not accumulate float error and `dtheta=0` restores the original frame
    bit-for-bit.  Box2D is never stepped afterwards, so the fact that a large
    rotation can drive a leg through the terrain does not matter.
    """
    cx, cy = pose["pos"]
    c, s = math.cos(dtheta), math.sin(dtheta)
    env.lander.position = (cx, cy)
    env.lander.angle = pose["angle"] + dtheta
    for leg, ((lx, ly), la) in zip(env.legs, pose["legs"]):
        dx, dy = lx - cx, ly - cy
        leg.position = (cx + c * dx - s * dy, cy + s * dx + c * dy)
        leg.angle = la + dtheta


def render_background(env, pose: dict) -> np.ndarray:
    """Render the scene with the lander assembly moved off-screen."""
    rotate_lander(env, pose, 0.0)
    bodies = [env.lander] + list(env.legs)
    saved = [(float(b.position.x), float(b.position.y)) for b in bodies]
    for b, (x, y) in zip(bodies, saved):
        b.position = (x, y + HIDE_OFFSET)
    bg = env.render()
    for b, (x, y) in zip(bodies, saved):
        b.position = (x, y)
    return bg


def lander_mask(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Exact silhouette: the pixels this variant's lander paints over the scene."""
    return np.abs(frame.astype(np.int16) - background.astype(np.int16)).max(-1) > MASK_THRESHOLD


def resize(frame: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    if frame.shape[:2] == (h, w):
        return frame
    return np.asarray(Image.fromarray(frame).resize((w, h), Image.BILINEAR))


def resize_mask(mask: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Area-average then threshold at half coverage: keeps thin legs from vanishing."""
    h, w = hw
    if mask.shape == (h, w):
        return mask
    small = Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    return np.asarray(small) > 96


# --------------------------------------------------------------------------- #
# the native-resolution crop
# --------------------------------------------------------------------------- #
def mask_centroid_px(mask: np.ndarray, min_px: int = MIN_MASK_PX):
    """(cx, cy) of a silhouette in pixels, or None when there is nothing to centre on."""
    ys, xs = np.nonzero(mask)
    if len(xs) < min_px:
        return None
    return float(xs.mean()), float(ys.mean())


def crop_window(centre_px, size: int = NATIVE_CROP, hw: tuple[int, int] = NATIVE_HW):
    """Top-left corner of a `size` square centred on `centre_px`, clamped inside the frame.

    Clamping matters near the screen edge: a window that hung off the side would
    have to be padded, and padding a 96x96 window that is mostly sky is a worse
    input than one shifted a few pixels to stay on the image.  The clamp is a
    function of the anchor alone, so it does not break the across-variant
    identity the anchor exists to guarantee.
    """
    h, w = hw
    x0 = int(round(centre_px[0] - size / 2))
    y0 = int(round(centre_px[1] - size / 2))
    return min(max(x0, 0), w - size), min(max(y0, 0), h - size)


def cut_window(native: np.ndarray, window, size: int = NATIVE_CROP) -> np.ndarray:
    x0, y0 = window
    return native[y0:y0 + size, x0:x0 + size]


def anchor_window(env, pose: dict, bg: np.ndarray, size: int = NATIVE_CROP):
    """The one window every variant of this scene is cut with.

    Rendered at `dtheta = 0` and reused unchanged, because the centroid moves
    with the legs: anchoring each variant on its own would let the framing encode
    the angle.  A lander that is off screen has no centroid, so the window falls
    back to the middle of the frame -- those frames carry no angle either way and
    are flagged invisible downstream.
    """
    rotate_lander(env, pose, 0.0)
    c = mask_centroid_px(lander_mask(env.render(), bg))
    if c is None:
        c = (NATIVE_HW[1] / 2.0, NATIVE_HW[0] / 2.0)
    return crop_window(c, size)


# --------------------------------------------------------------------------- #
# replay
# --------------------------------------------------------------------------- #
def replay_to(env, seed: int, actions: np.ndarray, action_repeat: int, t: int):
    """Step the recorded action sequence to frame `t` without rendering.

    Returns (observation, reached_t).  An episode that terminates early clamps
    to its last frame; the caller keeps the returned `reached_t` as the label's
    timestep rather than the one it asked for.
    """
    obs, _ = env.reset(seed=int(seed))
    reached = 0
    for i in range(min(t, len(actions))):
        done = False
        for _ in range(action_repeat):
            obs, _, term, trunc, _ = env.step(int(actions[i]))
            if term or trunc:
                done = True
                break
        reached = i + 1
        if done:
            break
    return np.asarray(obs, dtype=np.float32), reached


def render_variants(env, angles: np.ndarray, hw: tuple[int, int], want_masks: bool = True,
                    crop: int = 0):
    """Render one scene at each absolute lander angle in `angles`.

    `angles` are absolute, so variant j is the scene with the lander turned to
    exactly `angles[j]` -- the true angle included as whichever entry equals it.

    With `crop`, every variant is additionally cut at the *same* native-resolution
    window, fixed by the `dtheta = 0` silhouette before the sweep starts.  One
    window per scene is the whole point: see `anchor_window`.
    """
    env._clean_particles(True)  # noqa: SLF001 -- no public API; see module docstring
    pose = snapshot_pose(env)
    theta0 = pose["angle"]

    bg = render_background(env, pose) if (want_masks or crop) else None
    window = anchor_window(env, pose, bg, crop) if crop else None
    frames = np.empty((len(angles), *hw, 3), np.uint8)
    masks = np.empty((len(angles), *hw), bool) if want_masks else None
    crops = np.empty((len(angles), crop, crop, 3), np.uint8) if crop else None
    for j, theta in enumerate(angles):
        rotate_lander(env, pose, float(theta) - theta0)
        native = env.render()
        frames[j] = resize(native, hw)
        if want_masks:
            masks[j] = resize_mask(lander_mask(native, bg), hw)
        if crop:
            crops[j] = cut_window(native, window, crop)
    rotate_lander(env, pose, 0.0)
    return frames, masks, crops, theta0


# --------------------------------------------------------------------------- #
# whole-episode rollout
# --------------------------------------------------------------------------- #
def _grab(env, hw: tuple[int, int], want_masks: bool, bg: np.ndarray | None = None,
          crop: int = 0):
    """One frame of a flight: scrub the plume, render, and take the mask by difference.

    The plume has to go for the same reason it goes everywhere else here -- it is
    the only other moving thing on screen and `render()` ages it as a side effect,
    so a frame would depend on how many times the episode had been drawn.  The
    price is that firing an engine has *no immediate visual signature*: the action
    is invisible in the pixels and only shows up in the motion that follows.

    `bg` is passed in because the lander and its legs are the only things that
    move: with the plume gone, the background of a flight is the same image at
    every step (verified pixel-identical across whole episodes), so it is rendered
    once and the per-frame background render disappears.

    The crop anchors on this frame's own silhouette.  There is no intervention
    here -- every frame is its own `dtheta = 0` -- so the confound the pairs cache
    has to design around does not arise, and the centroid is simply the best
    estimate of where the lander is.
    """
    env._clean_particles(True)  # noqa: SLF001 -- no public API; see module docstring
    pose = snapshot_pose(env)
    if (want_masks or crop) and bg is None:
        bg = render_background(env, pose)
    native = env.render()
    frame = resize(native, hw)
    full_mask = lander_mask(native, bg) if (want_masks or crop) else None
    mask = resize_mask(full_mask, hw) if want_masks else None
    patch = None
    if crop:
        c = mask_centroid_px(full_mask) or (NATIVE_HW[1] / 2.0, NATIVE_HW[0] / 2.0)
        patch = cut_window(native, crop_window(c, crop), crop)
    lander = env.lander
    raw = np.array([lander.position.x, lander.position.y,
                    lander.linearVelocity.x, lander.linearVelocity.y,
                    lander.angle, lander.angularVelocity], np.float32)
    return frame, mask, patch, raw


def rollout_episode(env, seed: int, actions: np.ndarray, action_repeat: int,
                    hw: tuple[int, int], want_masks: bool = True,
                    max_frames: int | None = None, crop: int = 0) -> dict:
    """Replay one recorded episode and render every step at the model's resolution.

    `T+1` frames for `T` actions, aligned so `action[t]` carries frame `t` to
    frame `t+1` -- the same convention the recording uses.  The trajectory shards
    already hold frames, but at 96x128, a different aspect ratio to the 128x192
    the model consumes; a squashed lander is a different shape and shape is the
    thing being measured, so they are re-rendered rather than resized.

    Observations come back from the *replay*, not the recording.  Replay is
    bit-exact on most episodes and chaotic on the rest, and a label read off the
    replay describes the frame that was actually drawn either way.
    """
    n = len(actions) if max_frames is None else min(len(actions), max_frames)
    frames, masks, crops, raws, obss = [], [], [], [], []

    obs, _ = env.reset(seed=int(seed))
    env._clean_particles(True)  # noqa: SLF001
    bg = render_background(env, snapshot_pose(env)) if (want_masks or crop) else None
    f, m, c, r = _grab(env, hw, want_masks, bg, crop)
    frames.append(f); masks.append(m); crops.append(c); raws.append(r)
    obss.append(np.asarray(obs, np.float32))

    used = 0
    for i in range(n):
        done = False
        for _ in range(action_repeat):
            obs, _, term, trunc, _ = env.step(int(actions[i]))
            if term or trunc:
                done = True
                break
        used = i + 1
        f, m, c, r = _grab(env, hw, want_masks, bg, crop)
        frames.append(f); masks.append(m); crops.append(c); raws.append(r)
        obss.append(np.asarray(obs, np.float32))
        if done:
            break

    return {"frames": np.asarray(frames),
            "masks": np.asarray(masks) if want_masks else None,
            "crops": np.asarray(crops) if crop else None,
            "obs": np.asarray(obss, np.float32),
            "lander_raw": np.asarray(raws, np.float32),
            "n_actions": used}
