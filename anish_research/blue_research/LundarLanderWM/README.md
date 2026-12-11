# A world model on a rotation-equivariant latent

One pipeline, two halves, one contract between them.

```
        ┌─ encoder ──────────────────┐   ┌─ world model ──────────┐
pixels ─┤ wide view   →  z_inv (48)  ├─z─┤ GRU, actions only      ├─ ẑ ─ decoder ─ pixels
        │ zoomed view →  z_rot (8)   │   │ predicts ONE number/step│
        └────────────────────────────┘   └────────────────────────┘
                         ▲                            │
                         └──── SO(2) acts here ───────┘
                              known, not learned
```

**The contract.** The encoder guarantees that rotating the lander acts on `z_rot`
by an operator that is *written down* — `RotAction`, zero parameters. The world
model exploits exactly that: to predict the next frame's pose it emits a single
scalar `Δθ` and applies the encoder's own operator. Eight dimensions collapse to
the one physical number that generates them, the code cannot leave the torus
however wrong that number is, and a rollout composes as `R(ΣΔθ_k)` — so angle
error accumulates by *addition* rather than the code wandering off into space.

Everything below serves that one interface.

## The encoder: two views, no localiser

```
x_full (3, 128, 192) ──trunk────▶ (64, 8, 12) ─flatten─▶ z_inv (48)   diagonal Gaussian
x_crop (3,  96,  96) ──tower────▶ (256, 6, 6) ─flatten─▶ z_rot (8)    4 blocks on S¹
                                                        ↑ cut from the NATIVE 400×600
```

Orientation — unlike position — depends only on structure *inside* the lander's
pixels, and there are not many of them:

| | lander bbox | pixels on the lander |
|---|---|---|
| native render 400×600 | 35 × 59 px | **1005** |
| trunk input 128×192 | 11 × 19 px | 110 |

The crop is cut at native resolution and handed to the encoder, so `encode` takes
two arguments. This deletes two things v1 had:

* **the localiser** (`to_centre`) and its `centre_loss` — the objective's only
  supervised term, and, because the crop was taken at `centre.detach()`, the
  localiser's only gradient. Supplying the window removes both at once;
* **`--equiv-warmup-epochs`** — a ramp that existed *only* because "until that
  window is on the lander, equivariance is a constraint on noise." With the
  window supplied that dependency is gone, and the claim is falsifiable: if
  equivariance still needs a ramp, the stated reason was wrong.

**The crop anchor is not a free choice.** Under the rotation intervention the
body origin is exactly fixed while the silhouette centroid drifts as the legs
swing, so anchoring each variant on its own centroid would let the *framing*
encode the angle. The window is taken once per scene from the `dtheta = 0`
silhouette and reused for every variant — invariant by construction, computed
from pixels rather than from the world→screen transform. `rle/render.py` carries
the measurement.

**What this does not fix.** v2 *moves* privileged information; it does not
eliminate it. No supervised term remains and the model never sees a coordinate,
but the window is placed using the silhouette, so the encoder has stopped being a
pure function of one image. The honest description is a **foveated sensor** — a
scene camera and a wrist camera. The silhouette is still used in two more places
besides: 40× foreground weighting, and the decoder's mask-BCE head. `fg_weight`
is load-bearing — unweighted MSE gives a 0.5%-of-pixels object 0.5% of the
gradient and the model cheerfully reconstructs a landerless scene.

## The world model: latent only

`centre` no longer exists, so the model consumes **56** numbers:

```
            v1                                v2
obs         [u_rot | z_inv | centre]  58      [u_rot | z_inv]  56
heads       Δθ̂, Δĉ(2), Δẑ_inv(48), done      Δθ̂, Δẑ_inv(48), done
loss        rot + inv + ctr + done            rot + inv + done
```

Three tiers of the same idea, one flag — `--transition`:

| tier | `z_rot` update | what it asserts |
|---|---|---|
| `mlp` | free ℝ⁸ residual, renormalised per block | nothing — the control, which must *learn* the circle |
| `equiv` | `RotAction(z_rot, Δθ̂)` | rotation is a group action |
| `physics` | `ω ← ω + α̂·dt`;  `v_z ← v_z + â_z·dt` | …and motion is second-order |

The `physics` tier carries a **latent velocity** `v_z ∈ ℝ⁴⁸` now that the
translational half has nowhere else to go. The caveat is stated rather than
buried: `z_inv` is a nonlinear embedding, and a nonlinear map of a second-order
system is not second-order, so constant latent velocity ≠ constant physical
velocity. The defence is locality — `dt` is 0.08 s and consecutive frames differ
by 0.18 of a dimension's spread. This is a hypothesis the ladder exists to test,
so **`rot` and `inv` are reported separately and never summed**: "wins on
rotation, loses on `z_inv`" is the informative outcome.

**The ladder is allowed to return "the structure didn't matter."** That is a
result, not a failure, and the figures are drawn so it would be visible.

## Layout

| path | what |
|---|---|
| `build_pairs.py` | the rotation-intervention cache: one scene, M rotated variants, **+ native crops** |
| `train.py` / `evaluate.py` | the encoder and its diagnostics |
| `build_traj.py` | renders whole flights, feeds both views to the encoder, **discards the pixels** |
| `train_wm.py` / `eval_wm.py` | the world model and its horizon curves |
| `probe_readout.py` | why the encoder crops, and what the resolution bought |
| `probe_position.py` | `z_inv → (x, y)`: the cost v2 was expected to pay |
| `benchmark.py` | every report collected into the comparison figures |
| `benchmark_wm.py` | the rollout re-scored in degrees and pixels — `doc/report_wm.pdf` |
| `doc/` | the two write-ups in LaTeX: the world model's architecture, and its accuracy |
| `tests.py` | the properties the pipeline rests on — the group action, the ladder, the crop anchor |
| `demo_trajectory.py` | one flight, stepped by hand; `--wm` adds the imagined decode |
| `demo_wm.py` | the rollout played as an animation: imagined decode against the frame that happened |
| `rle/models.py` | `RotEquivVAE`, `CropTower`, and the `RotAction` above |
| `rle/losses.py` | the encoder objective — reconstruction, KL, and the two halves of the contract |
| `rle/wm.py` | `WorldModel`, the three tiers, the rollout objective |
| `rle/render.py` | replay, the exact lander mask, and the crop anchor |
| `rle/data.py` | manifest, episode split, mask codec, the pairs datasets |
| `rle/traj.py` | the trajectory cache, windows over it, the readout's fitted phase |
| `_archive/` | the v1 encoder project, and the v1 checkpoint the probes are read against |

## Quick start

```bash
python tests.py         # 21 checks, ~30 s
./run_all.sh            # the lot; skips any stage already on disk
```

or piece by piece:

```bash
python build_pairs.py --n-train 6000 --n-val 1500 --variants 4    # ~15 min
python probe_readout.py                                           # minutes
python train.py  --data-dir pairs_192x128_c96_v4 --epochs 80      # hours
python evaluate.py --ckpt runs/rotvae_v2/model_best.pt
python build_traj.py --out-dir traj_192x128_v2 \
       --ckpt runs/rotvae_v2/model_best.pt --workers 14           # ~45 min
python probe_position.py --data-dir traj_192x128_v2 --out runs/probe_pos_v2.pt
python train_wm.py --data-dir traj_192x128_v2 --transition equiv
python eval_wm.py  --ckpt runs/wm_equiv/model_best.pt --data-dir traj_192x128_v2 \
       --pixels --pos-probe runs/probe_pos_v2.pt
python benchmark.py
python benchmark_wm.py                                            # ~10 min
```

## Data

**Source:** 29,984 recorded flights, 1.25M frames, mean length 40.7, nine
policies, **20% of them random** — a world model trained only on a competent
controller learns the controller, not the physics.

**Split:** `split_episodes(records, 0.2, 0)` — the same call and seed everywhere.
Terrain is regenerated from the episode seed, so a single shared episode leaks a
whole scene; the world model's validation flights must be ones the *encoder*
never saw.

**Two caches:**

| | `build_pairs.py` → encoder | `build_traj.py` → world model |
|---|---|---|
| unit | one scene, M rotated variants | one flight, every step in order |
| stores | full frames + 96×96 native crops + masks | **latents only** |
| crops | one window per scene, from `dtheta = 0` | one per frame, its own centroid |

The trajectory cache stores no pixels — encoding is a deterministic function of
the frame, so re-encoding inside the training loop would recompute byte-identical
numbers at ~19 min/epoch, and 1.25M crops would be 34 GB.

## Two properties of the data the pipeline must respect

**Engine plumes are invisible.** `render()` ages particles as a side effect, so
every frame is drawn with them scrubbed — that is what makes a flight
reproducible from a pure replay, and what the encoder was trained on. The
consequence: **firing a thruster has no immediate visual signature.** The action
is only ever observable through the motion that follows — which is exactly the
shape of the `physics` transition and exactly not the shape of a texture cue.

**~3–5% of frames have no lander on screen.** There the crop tower reads noise
and the angle comes off the code at **85°** error against **0.7°** elsewhere.
Nothing cheaper finds them — `|x| < 1` keeps 99.9% of frames and still admits
every bad one, and `sigma_rot` sits pinned at its clamp on good and bad frames
alike. So silhouettes are computed for *every* frame and those steps are masked
out of the loss.

## Objectives

### Encoder

| term | what it asks |
|---|---|
| `recon` | foreground-weighted MSE + silhouette BCE on `x_a` |
| `β·KL` | Gaussian on `z_inv`; wrapped-normal-vs-**uniform** on each circle block |
| `w_cross` | `decode(R(Δθ)·enc(x_a))` ≈ `x_b` |
| `w_equiv_rot` | `enc(x_b)` ≈ `R(Δθ)·enc(x_a)` |
| `w_equiv_inv` | `μ_inv(x_b)` ≈ `μ_inv(x_a)`, **relative to batch spread** |

Three things carry it. The **cross-decode** is the point — latent equivariance
alone is satisfied by a rotation block the decoder ignores. The **invariance term
has a detached denominator**, so a global collapse shrinks numerator and
denominator together and buys nothing. And the **circular prior is uniform**, so
a block that has gone uniform costs nothing and carries nothing.

**No absolute angle enters anywhere** — only `Δθ`, the intervention's own
parameter.

### World model

Each term in the geometry it lives in, each divided by **what freezing the code
scores over the same rollout**, so `1.0` means "achieved nothing over not
moving". Measured hold scales over k=1..15: `rot` 0.052, `inv` 0.796 —
comparable, which is why dropping v1's third term does not unbalance the two
that remain.

A rollout observes before it imagines — velocity is not visible in one frame — so
the GRU is fed `--context 5` true codes and then runs on its own predictions with
nothing but the actions. The horizon ramps 3 → 15 during training, because
fifteen steps of imagination from a random init is fifteen steps of compounding
nonsense.

## Evaluation

Everything as a curve against `k` — one number for a rollout hides the only
interesting thing about it, which is where it stops working.

| | |
|---|---|
| **latent** | rotation geodesic → degrees; `z_inv` over its own spread |
| **physical, as readout** | angle via phases fitted **on train**; MLP probe `z_inv → (x,y)` R² vs k |
| **pixel** | decode `ẑ`, silhouette IoU between `hold_iou` and `recon_iou`; `rollout_credit` = fraction of that span closed |
| **position** | **decoded-centroid error** — centroid of the *predicted* silhouette vs the true one |

The decoded-centroid metric *replaces* v1's `centre`-vs-silhouette error and is
better than what it replaces: it measures what the model actually produces rather
than a side channel that bypassed the decoder.

**In units a person can picture** — `benchmark_wm.py`, written up in
[`doc/report_wm.tex`](doc/report_wm.tex). The same rollouts, re-expressed as degrees and
pixels with the motion they are small compared to alongside: after 1.2 s of
imagination the model holds the lander to **3.6° of tilt and 3.1 px of position**
while the lander turns 10.5° and travels 28.8 px, and it stays inside 5° in 81%
of held-out flights. That report exists because `inv = 0.14` is the right unit
for the objective and the wrong one for the question "is this any good".

The same angle readout applied to the **true** code of the same frame is the
encoder's own error — the floor nothing above it can beat. It is drawn on every
plot. `fit_phase` fits the offsets on the **train** split; fitting on the frames
being scored would make the readout self-confirming.

Baselines on identical windows: `hold`, and `const-vel` — extrapolating `Δθ` and
a `z_inv` finite difference, median over the context, because a frame clipping
the screen edge can throw a single difference badly.

## Results

Measured on a val split that is **bit-identical** between the v1 and v2 caches —
same scenes, timesteps, intervention angles and frames — so every comparison
below is exact rather than indicative.

### The encoder change: the supervised term went, the resolution bet failed

| | v1 (localiser, 48×48 of the trunk input) | v2 (no localiser, 96×96 native) |
|---|---|---|
| angle MAE, all variants | **2.84°** | 4.10° |
| angle MAE, lander visible (96.7%) | **0.80°** (median 0.29°) | 2.02° (median 0.61°) |
| angle MAE, lander off screen (3.3%) | 63.0° | 65.9° |
| counterfactual silhouette IoU | 0.919 | 0.919 |
| decoder ceiling | 0.927 | 0.924 |
| rotation credit | 98.0% | **98.8%** |
| equivariance residual | 2.6° | **2.47°** |
| `z_inv` invariance ratio | **0.011** | 0.014 |

Two things are true at once and they are separable. The **contract** is a wash or
slightly better: the latent turns correctly, and decoding the turned code
reproduces the rotated frame as well as decoding the true one. The **absolute
angle readout** is clearly worse — 2.5× on visible frames.

Note also what the visibility split does to the headline number: the 3.3% of
variants with no lander on screen carry a ~64° error in *both* encoders and
inflate each aggregate by about 2°. The tail dominates the absolute figure; the
gap between the encoders survives without it.

### Why: 9× the pixels made the angle *harder* to read

`probe_readout.py`, four supervised probes, identical trunk family, optimiser and
budget, every target scaled so predicting the mean costs exactly 1.0:

| probe | held-out loss |
|---|---|
| (x, y) from the full frame | 0.0035 |
| angle from the full frame | **1.0002** — chance |
| angle from a 48×48 crop of that frame (110 px on the lander) | **0.0026** |
| angle from a 96×96 crop of the native render (1005 px) | 0.0078 |

Both arms are flat over their last eight evaluations, so this is a plateau, not a
budget artefact. The plan wrote this probe to separate "the crop tower cannot use
the extra pixels" from "the crop is misplaced"; the crop is demonstrably not
misplaced (`tests.py` checks the anchor is invariant and the lander 100%
contained), so it is the former. The likely reason is that **orientation is a
global property of a silhouette, not a texture property**: the 3.1× downsample
acts as an anti-aliasing low-pass that makes the overall shape easier to read,
while native resolution adds high-frequency edge detail carrying no orientation
information — and 4× the pixels to optimise over.

**The premise of encoder v2 was wrong, and the probe says so directly.**

### The warmup ramp's stated reason held — and is now unnecessary

`figures/warmup.png`. v1 from scratch sat at chance (equivariance ≈ 67°,
`equiv_rot` ≈ 2.0, which is what two independent codes score) for **seven
epochs**, its localiser error falling from 8.5 px to 2.3 px alongside, then broke
through at epoch 8. v2, with the window supplied and the latent terms at full
weight from step 0, was at 15.4° after one epoch and 4.8° by epoch 5. The ramp's
explanation was correct; supplying the crop is what removes the need for it.

### Position: present, but no longer axis-aligned

The risk the plan flagged, answered precisely:

| encoder | MLP R² | ridge R² |
|---|---|---|
| v1 | 0.9940 | **0.5209** |
| v2 | 0.9920 | 0.3581 |

Position is still *fully there* in v2's `z_inv` — the MLP probe barely moves —
but it is markedly less **linearly** readable. `centre_loss` trained the
localiser off the same feature vector `z_inv` comes from, and removing it removed
the pressure to keep position laid out along latent axes. Real cost, smaller than
feared.

### The world model: the ladder returns "the structure didn't matter"

Held-out flights, 5 observed then 15 imagined. `figures/ladder.png`,
`figures/horizon.png`.

| encoder / tier | angle @15 | `z_inv` @15 | IoU @5 | credit @1 → @15 | centroid @15 |
|---|---|---|---|---|---|
| v1 / `mlp` | **2.99°** | **0.094** | **0.750** | 0.891 → **0.525** | **3.01 px** |
| v1 / `equiv` | 3.04° | 0.102 | 0.746 | 0.889 → 0.507 | 3.03 px |
| v1 / `physics` | 3.04° | 0.116 | 0.739 | 0.861 → 0.513 | 3.15 px |
| v2 / `equiv` | 3.61° | 0.141 | 0.735 | 0.884 → 0.518 | 3.07 px |
| v2 / `physics` | 3.68° | 0.161 | 0.729 | 0.869 → 0.513 | 3.20 px |
| v2 / `mlp` | 3.78° | 0.138 | 0.738 | 0.889 → 0.512 | 3.07 px |
| *hold* | *10.38°* | *1.023* | — | — | — |
| *const-vel* | *18.20°* | *14.68* | — | — | — |

**The three tiers land within noise of each other on both encoders.** The free
ℝ⁸ control has to *learn* the circle and it does; the group action buys nothing
measurable here. That is a result, not a failure — it is what the ladder exists
to be able to say.

**`physics` splits exactly as predicted**: level on rotation, worst on `z_inv`
(0.161 vs 0.138 on v2, 0.116 vs 0.094 on v1). Constant latent velocity is a bad
model of a nonlinear embedding, and there is independent evidence in the same
table — `const-vel`, which extrapolates a `z_inv` finite difference, **diverges**
to 14.68 against hold's 1.023. Linearly extrapolating that code is far worse than
freezing it. (Which also makes const-vel a straw man on that one column; it
remains the baseline that matters on rotation.)

The v2 rows are uniformly a little worse, and the cause is upstream: the encoder
floor — the same readout applied to the *true* code — doubles from **0.53° to
1.04°**. v2's weaker absolute-angle readout propagates straight into the rollout.

### Attribution: what each half of the change cost

The build order exists so a regression lands on one change rather than two.

| | rotation | `z_inv` |
|---|---|---|
| v1 world model, observation carried `centre` | 0.102 | 0.049 |
| latent-only, same cache, same schedule | 0.108 | 0.058 |

Dropping the localiser's two-number side channel from the observation costs a
little, and that is the whole cost of the world-model change. Everything else in
the v2 rows above is the encoder.

### What this adds up to

* Deleting the supervised term **worked**: no `centre_loss`, no `--w-centre`, no
  `--equiv-warmup-epochs`, and the contract is as good or better.
* The resolution bet **failed**, and the probe explains why rather than leaving
  it a mystery.
* The structural ladder **returned a null**, cleanly, with the baselines to prove
  the task was not trivial (`hold` 10.4°, `const-vel` 18.2° against a rollout's
  3.0°).
* The honest next move on the encoder is a 48×48 native-resolution crop — the
  scale that works, at the resolution that was supposed to help — which this
  pipeline can run by changing one flag.


## Notes

* `sigma_rot` and `logvar_inv` are cached but unused, so an uncertainty-weighted
  loss does not require a 45-minute rebuild.
* A step is `action_repeat = 4` simulator steps (0.08 s). Per-step |Δθ| averages
  0.026 rad against the frequency-2 blocks' π/2 aliasing limit — but the worst
  single step measured is 0.73 rad, so velocity is read off the GRU rather than
  finite-differenced, and `const-vel` uses a median.
* `z_inv` moves through ~0.69 of its total spread within one flight, so "terrain
  is static" does *not* justify the residual head. What does is the one-step
  number: consecutive frames differ by 0.18 of a dimension's spread against 0.83
  for the code itself.
* A v1 checkpoint still loads — `rle/demo.load_model` switches the localiser
  branch on from the state dict — which is what the v1-vs-v2 probes are read
  against.
