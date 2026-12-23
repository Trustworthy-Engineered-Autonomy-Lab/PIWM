# Framework plan — a world model on a rotation-equivariant latent

One pipeline, two halves, one contract between them.

```
        ┌─ encoder ──────────────────┐   ┌─ world model ─────────┐
pixels ─┤ wide view   →  z_inv (48)  ├─ z ┤ GRU, actions only     ├─ ẑ ─ decoder ─ pixels
        │ zoomed view →  z_rot (8)   │   │ predicts ONE number/step│
        └────────────────────────────┘   └───────────────────────┘
                         ▲                            │
                         └──── SO(2) acts here ───────┘
                              known, not learned
```

**The contract.** The encoder guarantees that rotating the lander acts on `z_rot`
by an operator that is *written down* — `RotAction`, zero parameters. The world
model exploits exactly that: to predict the next frame's pose it emits a single
scalar `Δθ` and applies the encoder's own operator. Eight dimensions collapse to
the one physical number that generates them, the code cannot leave the torus
however wrong that number is, and a rollout composes as `R(ΣΔθ_k)` so angle error
accumulates by addition rather than the code wandering off into space.

Everything below serves that one interface.

---

## Where v1 stands

**Encoder** (`runs/rotvae/`, frozen, trained): angle readout **2.84° MAE**,
equivariance residual **2.6°**, localiser **0.13 px**, counterfactual silhouette
IoU **0.921** against a decoder ceiling of 0.927 and a do-nothing floor of 0.521
— **98.4%** of the span.

**World model** (measured on held-out flights, 5 observed then 15 imagined):

| k = 15 | rollout | hold | const-vel |
|---|---|---|---|
| angle vs simulator | **~5°** | 10.4° | 19.3° |
| position | **5.6 px** | 32.9 px | 30.0 px |
| silhouette IoU (k=5) | **0.53** | 0.099 | 0.098 |

`rollout_credit` 0.73 at k=1 falling to 0.32 at k=15. It beats both baselines at
every horizon. **v1 works** — what follows is about what it assumes, not whether
it runs.

## What is wrong with v1, precisely

**1. It reads orientation off 110 pixels when 1005 exist.** The crop tower cuts a
48×48 window from the 128×192 input — which was itself resized 3.1× down from the
renderer's native 400×600.

| | lander bbox | pixels on the lander |
|---|---|---|
| native render 400×600 | 35 × 59 px | **1005** |
| encoder input 128×192 | 11 × 19 px | 110 |

**2. It contains a supervised regression.** `centre_loss` regresses the localiser
onto the true silhouette centroid — the objective's only supervised term. And
because `crop_at(x, centre.detach(), ...)` cuts the gradient, it is the localiser's
*only* gradient, so it cannot simply be switched off.

These are one problem. Verified: `decode(z)` never receives `centre`; the
localiser's sole consumer is crop placement. **Supply the crop and the entire
supervised branch has no remaining purpose.**

---

## The change

### Encoder v2 — two inputs, no localiser

```
x_full (3,128,192) ──trunk────▶ (64,8,12) ─flatten─▶ z_inv (48)   diagonal Gaussian
x_crop (3, 96, 96) ──tower────▶ (256,6,6) ─flatten─▶ z_rot (8)    4 blocks on S¹
                                                    ↑ cut from the NATIVE 400×600
```

96×96 holds the whole lander (worst-case bbox 62 px) at full detail.

**Deleted:** `to_centre`, `crop_at` in the forward pass, `centre_loss`,
`w_centre`, and `--equiv-warmup-epochs`. That last one existed *only* because the
rotation block could not learn until the localiser was accurate — "until that
window is on the lander, equivariance is a constraint on noise." With the window
supplied that dependency is gone.

**Unchanged:** the latent geometry, the unit-norm constraint, `RotAction`, the
decoder, the cross-decode. The group action is the part worth keeping.

**Crop tower:** 96 → 48 → 24 → 12 → 6 at widths [64,128,256,256], flatten 9216 →
Linear 256 → `to_rot` → 12 = 8 (`v`) + 4 (`log σ`). One more stride-2 stage than
v1, 4× the crop pixels — small against the 24,576-pixel trunk, but **measure the
step time** rather than assume.

**API:** `encode(x)` → `encode(x_full, x_crop)`.

### World model v2 — latent only

`centre` stops existing, so the world model consumes **56** numbers, not 58:

```
            v1                                v2
obs         [u_rot | z_inv | centre]  58      [u_rot | z_inv]  56
heads       Δθ̂, Δĉ(2), Δẑ_inv(48), done      Δθ̂, Δẑ_inv(48), done
loss        rot + inv + ctr + done            rot + inv + done
```

`head_inv` conditioned on `[h, Δθ̂, Δĉ]` — "tell the entangled block what the pose
did." It now conditions on `[h, Δθ̂]`. The idea survives: the rotational half is
still the part with a clean handle.

**The `physics` tier needs a decision.** It carried `(ω, vₓ, v_y)` and integrated
by semi-implicit Euler; without `centre` the translational half has nowhere to
go. **Recommended: carry a latent velocity** `v_z ∈ R⁴⁸`.

```
ω   ← ω   + α̂·dt          z_rot ← RotAction(z_rot, ω·dt)
v_z ← v_z + â_z·dt         z_inv ← z_inv + v_z·dt
```

This keeps the tier's actual claim — the network emits *forces*, an integrator
produces motion — and extends it to the whole latent. **Caveat stated, not
buried:** `z_inv` is a nonlinear embedding, and a nonlinear map of a second-order
system is not second-order. Constant latent velocity ≠ constant physical
velocity. The defence is locality — `dt` is 0.08 s and consecutive frames differ
by 0.18 of a dimension's spread. This is a hypothesis the ladder exists to test;
if `physics` wins on rotation and loses on `z_inv`, that is the informative
outcome, so **report terms separately, never as one number.**

### The ladder stays

`--transition {mlp, equiv, physics}` over identical trunk and heads:

| tier | `z_rot` update | asserts |
|---|---|---|
| `mlp` | free R⁸ residual, renormalised per block | nothing — the control, which must *learn* the circle |
| `equiv` | `RotAction(z_rot, Δθ̂)` | rotation is a group action |
| `physics` | `ω ← ω + α̂·dt`; `RotAction(z_rot, ω·dt)` | …and motion is second-order |

On a 512-flight pilot all three landed within noise (k=15 angle 4.8° / 5.2° /
5.8°), with `equiv` best on IoU credit at k≥5. **The ladder's value is that it
can return "the structure didn't matter" — that is a result, not a failure.**

---

## Data

**Source:** 29,984 recorded flights, 1.25M frames, mean length 40.7, nine
policies, 20% of them random — a world model trained only on a competent
controller learns the controller, not the physics.

**Split:** `split_episodes(records, 0.2, 0)` — the same call and seed everywhere.
Terrain is regenerated from the episode seed, so a single shared episode leaks a
whole scene. The world model's validation flights must be ones the *encoder*
never saw.

**Two caches:**

| | `build_pairs.py` → encoder | `build_traj.py` → world model |
|---|---|---|
| unit | one scene, M rotated variants | one flight, every step in order |
| stores | full frames + **96×96 native crops** + masks | **latents only** |
| new work | emit crops (~150–250 MB compressed) | emit crops, feed encoder, **discard** |

The trajectory cache stores no pixels — encoding is a deterministic function of
the frame, so re-encoding inside the training loop would recompute byte-identical
numbers at ~19 min/epoch. 1.25M crops would be 34 GB and are never needed.

### Crop anchoring — not optional

Measured under the rotation intervention:

```
dtheta    body origin           silhouette centroid
 +0.0     (297.0, -12.6)        (294.2,  2.0)
 +0.8     (297.0, -12.6)        (288.5,  8.4)    ← moves
 -1.5     (297.0, -12.6)        (293.7,  7.1)    ← moves
```

The body origin is **exactly** fixed; the centroid drifts as the legs swing.
Anchor on the centroid and the *framing itself* encodes the angle — a confound,
and both members of a pair stop sharing a window.

**Implementation avoids the world→screen transform entirely:** per scene, render
once at `dtheta = 0`, take that silhouette's centroid, reuse that one window for
every variant. Invariant by construction, pixels only. For the trajectory cache
each frame is its own pose, so each uses its own unrotated centroid.

### Two properties of the data the pipeline must respect

**Engine plumes are invisible.** `render()` ages particles as a side effect, so
every frame is drawn with them scrubbed — that is what makes a flight
reproducible from a pure replay, and what the encoder was trained on. The
consequence: **firing a thruster has no immediate visual signature.** The action
can only ever be observed through the motion that follows. That is exactly the
shape of the `physics` transition and exactly not the shape of a texture cue.

**5% of frames have no lander on screen.** There the crop tower reads noise and
the angle comes off the code at **85°** error against **0.7°** elsewhere. Nothing
cheaper finds them — `|x| < 1` keeps 99.9% of frames and still admits every bad
one, and `sigma_rot` sits pinned at its clamp on good and bad frames alike. So
silhouettes are computed for *every* frame and those steps are masked out of the
loss.

---

## Objectives

### Encoder

| term | what it asks |
|---|---|
| `recon` | foreground-weighted MSE + silhouette BCE on `x_a` |
| `β·KL` | Gaussian on `z_inv`; wrapped-normal-vs-**uniform** on each circle block |
| `w_cross` | `decode(R(Δθ)·enc(x_a))` ≈ `x_b` |
| `w_equiv_rot` | `enc(x_b)` ≈ `R(Δθ)·enc(x_a)` |
| `w_equiv_inv` | `μ_inv(x_b)` ≈ `μ_inv(x_a)`, **relative to batch spread** |
| ~~`w_centre`~~ | **deleted in v2** |

Three things carry it: the **cross-decode** is the point (latent equivariance
alone is satisfied by a rotation block the decoder ignores); the **invariance
term is normalised with a detached denominator**, so a global collapse shrinks
numerator and denominator together and buys nothing; and the **circular prior is
uniform**, so a block that has gone uniform costs nothing and carries nothing.

No absolute angle enters anywhere — only `Δθ`, the intervention parameter.

### World model

Each term in the geometry it lives in, each divided by **what freezing the code
scores over the same rollout**, so `1.0` means "achieved nothing over not moving":

| term | |
|---|---|
| `rot` | `1 − ⟨û, u⟩`, chordal distance on the circle, masked by `visible` |
| `inv` | squared error on `z_inv`, per dim, over that dim's spread |
| `done` | BCE, small weight |

Measured hold scales over k=1..15: `rot` 0.052, `inv` 0.796 — comparable, so
dropping `ctr` does not unbalance the remaining two.

Observe then imagine: the GRU is fed `--context 5` true codes, then runs on its
own predictions with nothing but actions. Horizon ramps 3 → 15, because fifteen
steps of imagination from a random init is fifteen steps of compounding nonsense.

**No ground-truth angle, position or velocity in either objective.** Every
physical number in the evaluation stays a readout.

---

## Evaluation

Everything as a curve against `k` — one number for a rollout hides the only
interesting thing about it, which is where it stops working.

| | |
|---|---|
| **latent** | rotation geodesic → degrees; `z_inv` over its own spread |
| **physical, as readout** | angle via phases fitted **on train**; MLP probe `z_inv → (x,y)` R² vs k |
| **pixel** | decode `ẑ`, silhouette IoU between `hold_iou` and `recon_iou`; `rollout_credit` = fraction of that span closed |
| **new** | **decoded-centroid error** — centroid of the *predicted* silhouette vs the true one |

The decoded-centroid metric *replaces* v1's `centre`-vs-silhouette error and is
better than what it replaces: it measures what the model actually produces rather
than a side channel that bypassed the decoder.

The same angle readout applied to the **true** code of the same frame is the
encoder's own error — the floor nothing above it can beat. Drawn on every plot.

`fit_phase` fits the offsets on the **train** split of the trajectory cache
(1.25M frames vs the pairs cache's 6000 scenes); fitting on the frames being
scored would make the readout self-confirming. Verified to reproduce the original
fit to **0.33°**.

Baselines on identical windows: `hold`, and `const-vel` — now extrapolating `Δθ`
and a `z_inv` finite difference, median over the context, because a frame
clipping the screen edge can throw a single difference badly.

---

## Build order

The whole framework gets built. The steps are ordered so that each one is
testable when it lands and so a regression is attributable to one change rather
than two — not as go/no-go checkpoints.

**0. Finish the v1 baseline.** The trajectory cache is building now; train the v1
world model on it. This is the comparison point every later number is read
against, and it costs minutes once the cache is done.

**1. Crop plumbing.** `rle/render.py`: native-resolution extraction and the
`dtheta = 0` anchor. Assert the anchor is bit-identical across a scene's
variants.

**2. `build_pairs.py` emits crops.** 200-scene smoke cache first, and **look at
the crops** — a pipeline that silently crops empty sky costs a full training run.
Then the full rebuild (~6 min: 37,500 renders).

**3. Encoder v2.** Two-input `encode`, drop `to_centre`, `centre_loss` and the
warmup ramp. Branch on whether `to_centre` is in the state dict so the archived
v1 checkpoint still loads. Train.

**4. World model latent-only.** `obs_dim` 56, drop the `centre` input/output and
`L_ctr`, latent-velocity `physics` tier. **Train it first on the v1 cache** —
ignoring the `centre` column costs nothing and needs no rebuild, and it means
step 5 changes only the encoder. Otherwise the encoder and the world model move
together and a regression cannot be attributed to either.

**5. Rebuild the trajectory cache** (~40 min) **and train all three tiers.**

**Run the `probe_readout.py` 96×96-native arm alongside step 1.** It takes
minutes and it is not a gate — it is the measurement that *explains* whatever
step 3 produces. If the encoder improves, the probe says the resolution was why;
if it does not, the probe separates "the crop tower cannot use the extra pixels"
from "the crop is misplaced." Either way the answer belongs in the write-up.

## Risks

**Position may get worse, twice over.** `centre` was axis-aligned and accurate to
0.13 px; `z_inv` holds the same information entangled across 48 dimensions with
ridge R² of −0.02 on x (an MLP gets 0.84). The information is there —
reconstruction could not place the lander otherwise — but the GRU must now find
it. And encoder v2 compounds it: `centre_loss` trained the localiser off the same
feature vector that produces `z_inv`, so removing it removes any pressure for
that trunk to keep position linearly readable.
> **Run the MLP position probe on the v1 and v2 encoders and compare.** If v2's
> `z_inv` probes worse, that is a real cost of v2 and belongs in its write-up.

**The warmup claim is falsifiable and should be checked.** The docstring says the
ramp exists because equivariance cannot train before the localiser. With no
localiser it should converge from step 0. If it still needs a ramp, that
explanation was wrong.

**Retraining the encoder invalidates the trajectory cache**, which holds v1
latents. That is the 40 minutes in step 6, and it is why step 2 comes first.

## What this does *not* fix

**v2 moves privileged information; it does not eliminate it.** There is no
supervised term in the objective and the model never sees a coordinate — but the
dataset is *built* using lander position, and the encoder stops being a pure
function of a single image. The honest description is a **foveated sensor**: a
scene camera and a wrist camera.

The exact silhouette is still used in two further places — 40× foreground
weighting, and the decoder's mask-BCE head. `fg_weight` is load-bearing:
unweighted MSE gives a 0.5%-of-pixels object 0.5% of the gradient and the model
cheerfully reconstructs a landerless scene.

Removing all of it is a different project — unsupervised object discovery on an
object covering 0.5% of pixels — and the honest expectation is that it fails. The
intermediate rung is a **spatial-softmax localiser** (soft-argmax over a learned
saliency map, un-detached so reconstruction drives it): genuinely unsupervised,
but a research bet, and it gives up the 9× resolution win.
