# Rotation-Equivariant LunarLander Encoder

A VAE over LunarLander frames whose latent has a piece that **SO(2) acts on**.
Turn the lander in the image and the code turns with it; turn the code and the
decoder paints the turned lander — at the same position, over the same terrain.

```
        pixels                             latent                        pixels
  x  ──encoder──▶  z = [ z_rot | z_inv ]  ──R(Δθ)──▶  [ R(Δθ)z_rot | z_inv ] ──decoder──▶  x'
  │                                                                                        │
  └──── rotate the lander by Δθ in the simulator ──────────────────────────────────────────┘
                              the two paths must agree
```

Training data is built from **interventions, not observations**: each scene is
rendered several times with the lander rigidly rotated about its own centre and
everything else — position, terrain, flags — held byte-identical. So `Δθ` is
something we *did*, not a label read off an image, and the objective never sees
an absolute angle.

## Layout

| path | what |
|---|---|
| `build_pairs.py` | renders the intervention cache from the trajectory shards |
| `train.py` | trains the model |
| `evaluate.py` | scores the rotation contract and draws the figures |
| `make_demos.py` | the demo figures — the same claims cropped to where the lander is |
| `demo_slider.py` | the interactive demo: a slider on `Δ`, decoded against the simulator |
| `report.tex` | a written account of the model and the architecture (`pdflatex report.tex`) |
| `rle/demo.py` | what both demos share — the crop, and the simulator on demand |
| `rle/render.py` | the angle intervention, the exact lander mask, replay |
| `rle/data.py` | cache I/O, the paired dataset |
| `rle/models.py` | `RotEquivVAE`, the conv trunk, the SO(2) latent action |
| `rle/losses.py` | reconstruction, KL, and the two halves of the contract |
| `rle/eval.py` | angle readout, invariance, counterfactual IoU, figures |
| `build_traj.py` | renders whole flights and freezes them into codes — the world model's cache |
| `train_wm.py` | trains the world model |
| `eval_wm.py` | scores a rollout against the horizon, in latents, physics and pixels |
| `rle/traj.py` | the trajectory cache, and windows over it |
| `rle/wm.py` | `WorldModel`, the three transition tiers, the rollout objective |
| `legacy/` | the previous two-stage VAE + state-probe project |

## Quick start

```bash
python build_pairs.py --size 192x128 --n-train 6000 --n-val 1500 --variants 4
python train.py       --data-dir pairs_192x128_v4 --epochs 150
python evaluate.py    --ckpt runs/rotvae/model_best.pt --truth-sweep
python make_demos.py  --ckpt runs/rotvae/model_best.pt
```

The world model on top of the frozen encoder is a second pipeline, `./run_wm.sh`:

```bash
python build_traj.py                                   # ~40 min on 14 cores
python train_wm.py --transition equiv --epochs 40
python eval_wm.py  --ckpt runs/wm_equiv/model_best.pt --pixels
python demo_trajectory.py --wm runs/wm_equiv/model_best.pt --figure --gif
```

`./run_all.sh` does the same and then repeats the training with the contract
switched off (`--w-cross 0 --w-equiv-rot 0 --w-equiv-inv 0`), which is the
ablation to compare against.

A run writes `state_last.pt` every epoch — weights, optimiser moments, schedule
position — so `--resume` continues one that was interrupted with its cosine decay
landing where it was going to. `--init-from CKPT` is the other thing you might
want and deliberately not the same: fresh optimiser, fresh schedule, old weights.

## Results

Trained at 192×128 on 6000 train / 1500 val scenes × 4 variants (disjoint
episodes), ~97 epochs total on one RTX 3060 laptop GPU. Every number below is on
the held-out episode split; `runs/rotvae/eval/report.json` has the rest.

**The latent carries the angle.** Nothing in the objective ever saw an absolute
angle — only `Δθ`, the intervention we performed. Fitting one phase offset per
block on train and reading the angle off `z_rot` on val:

| | circular MAE | within 5° |
|---|---|---|
| combined frequency-1 blocks | **2.84°** | **95.1%** |
| frequency-2 blocks (precision only, 2-fold ambiguous) | 1.81° | |

Latent equivariance residual — how far `enc(x_b)` is from `R(Δθ)·enc(x_a)`,
converted back to lander degrees — is **2.6°**.

**The decoded image reflects the rotated lander.**

| | silhouette IoU vs the target frame |
|---|---|
| do nothing (ground-truth silhouettes, model-free) | 0.521 |
| decode `z_a` unrotated (control) | 0.518 |
| **decode `R(Δθ)·z_a` (the counterfactual)** | **0.921** |
| decode `z_b` directly (decoder ceiling) | 0.927 |

That is **98.4% of the span** between doing nothing and the decoder's own
ceiling. The same counterfactual scored against the *source* frame drops to
0.525 — it really moved. RGB MSE tells the same story: 7.5e-5 for the
counterfactual against 7.3e-5 for a direct reconstruction, and 6.3e-4 for the
unrotated control.

**Position and terrain stay put.** `z_inv` drifts by 0.011 of its between-scene
spread across a scene's variants, and the localiser lands within **0.13 px** of
the silhouette centroid.

`runs/rotvae/eval/` has the figures: `counterfactual.png` (source / true /
rotated-latent decode / control / error), `sweep.png` (one encode, the action
swept across the full circle), and `sweep_vs_truth.png`, which puts the decoded
sweep directly against the simulator's own render of the same angles.

### Seeing it

Those figures are drawn at full frame, where the lander is 20 px of 24,576 and
the counterfactual and the control are the same purple smudge. `make_demos.py`
draws the same claims cropped to a fixed 56 px window on the lander and
upsampled nearest-neighbour — the model's own pixels at the model's own
resolution, only bigger — with the whole frame alongside and the window marked,
because "the lander turned" and "nothing else moved" are two claims and a crop
can only show the first.

| `figures/` | what it shows |
|---|---|
| `demo_rotation.png` | one encode per scene, the action swept over the circle, each decode above the simulator's render of the same angle and the residual between them |
| `demo_rotation.gif` | the same sweep as motion, decoded next to the simulator — a still grid samples the circle, the loop is what shows there are no jumps between the samples |
| `demo_counterfactual.png` | source / target / counterfactual / control per scene, with each decode's silhouette IoU against the target. The control is the point: both decode the same `z_a` and only one of them was turned, and the IoUs separate ~0.95 from ~0.5 |
| `demo_latent_dial.png` | `z_rot` block 0 for every held-out frame, coloured by true angle, next to the same circle used as an instrument: one encode, twelve phases, each decode hung at the phase its own code occupies |

`--no-truth` skips every simulator render (no gymnasium replay) and draws the
decoded halves alone.

### Turning it by hand

```bash
python demo_slider.py --ckpt runs/rotvae/model_best.pt
```

A window with a slider on `Δ`. The frame is encoded **once** when a scene is
picked; moving the slider never touches the encoder or the image, it applies
`R(Δ)` to `z_rot`, leaves `z_inv` alone, and decodes. So everything that moves
came out of latent surgery, and everything that stays put — position, terrain,
flags — stayed put because `z_inv` was untouched, not because anything asked it
to. The simulator is re-rendered at the same angle beside it, which is where a
model that had merely memorised the cache's four angles per scene would come
apart, and the silhouette IoU between the two is reported live.

Arrow keys nudge `Δ`, space sweeps it continuously, `n`/`p`/`r` change scene.
`--save PATH` writes the current view instead of opening a window, and
`--no-truth` drops the simulator panel and the gymnasium dependency with it.

Of the two live numbers, only the IoU is a function of `Δ`: `R(Δ)` is exact on
the circle, so the angle-readout error is the encoder's error on the input frame
carried along unchanged, and the panel says so rather than letting it read as a
per-angle check. The readout's phase offsets are the ones `evaluate.py` fitted
on **train** and left in `eval/report.json` — fitting them on the frames being
shown would make the number self-confirming. Without that file the app says so
and drops the readout.

### Where it is weak

* **`z_inv` encodes position, but not along its axes.** A ridge probe gets
  R² −0.02 / 0.39 on `(x, y)`; an MLP on the same 48 dims gets **0.84 / 0.97**.
  The information is there — reconstruction could not place the lander without
  it — but nothing in this objective asks for it to be axis-aligned, and the
  invariance term is normalised per dimension, which does not encourage it
  either. If a downstream linear probe is the point, that is the gap to close.
* **The decoder is the ceiling now.** `recon_iou` of 0.927 is what the decoder
  manages on a frame it actually saw, and the counterfactual is already within
  0.6 points of it. Further gains have to come from the decoder, which faces the
  mirror of the encoder's problem: painting a precisely-oriented 20 px shape out
  of a feature map where it occupies about one cell. The symmetric fix would be
  a crop decoder that paints a patch and composites it at the predicted centre.
* **Training is sequential and the schedule matters.** The rotation block cannot
  learn until the localiser is accurate, so `--equiv-warmup-epochs` is load-
  bearing rather than cosmetic; with the ramp too short, equivariance sits at
  chance (2.0) indefinitely.

## The intervention

`render()` in gymnasium's LunarLander draws `[lander] + legs` straight from each
body's Box2D transform. Overwriting those transforms between two `render()`
calls therefore produces two images of *the same scene* differing in exactly one
factor. `rle.render.rotate_lander` overwrites them with a rigid rotation about
the lander's own origin — the body angle, plus each leg's position and angle.

Two details make the identity exact rather than approximate:

* **Engine particles are destroyed first.** They are the only other moving thing
  on screen, `render()` ages them as a side effect, and a plume that stayed put
  while the lander turned would be a second factor of variation. This costs the
  plume as a visual cue and buys a clean intervention.
* **With no particles to age, `render()` has no history**, so an episode replays
  with no renders at all and is rendered only at the sampled timestep. Replay
  stays bit-exact against the recording on ~99% of episodes; labels are read
  back from the replay, so the chaotic remainder is still a valid pair.

Measured: across a scene's variants, **8 of 1.77M pixels** differ outside the
(1 px-dilated) lander silhouettes — antialiasing at the edges, nothing else.

One extra render per scene with the lander shoved off-screen yields an **exact
lander mask** by difference. That mask is free segmentation, and both the loss
and the metrics use it.

## Latent geometry

```
z = [ z_rot | z_inv ]
      z_rot :  G blocks of 2 dims, each on the unit circle
      z_inv :  an ordinary diagonal-Gaussian latent
```

Block `g` turns by `freq[g] · Δθ`; `z_inv` does not move. The unit-norm
constraint is doing real work:

* **The objective cannot be gamed by shrinking the code.** A constant `c` would
  have to satisfy `c = R(m·Δθ)c` for every `Δθ`, which no unit vector does. This
  turns "the latent should change under rotation" from a term that collapses
  into a constraint the encoder has to meet.
* **The change is known in advance.** Rotating by `Δθ` moves block `g` by
  exactly `2|sin(freq[g]·Δθ/2)|`, whatever the input.

Frequencies exist because a lander silhouette is not a first-harmonic object.
Frequency-1 blocks pin the angle unambiguously; higher ones add precision at the
cost of an `f`-fold branch ambiguity. Default `--rot-freqs 1 1 2 2`.

`z_rot` is a circular latent, so its prior is the uniform one on `S¹`, not a
Gaussian: its rate is `log 2π − H[q]` for a wrapped normal `q`, and a block that
has gone uniform costs nothing and carries nothing.

## The objective

| term | what it asks for |
|---|---|
| `recon` | foreground-weighted MSE + silhouette BCE on `x_a` |
| `beta · KL` | Gaussian on `z_inv`, wrapped-normal-vs-uniform on each circle block |
| `w_equiv_rot` | `enc(x_b)` ≈ `R(Δθ)·enc(x_a)` on the circle blocks |
| `w_equiv_inv` | `μ_inv(x_b)` ≈ `μ_inv(x_a)`, **relative to the batch spread** |
| `w_cross` | `decode(R(Δθ)·enc(x_a))` ≈ `x_b` |
| `w_centre` | the localiser's readout ≈ the silhouette centroid |

The last one is the point. Latent equivariance alone is satisfied by a rotation
block the decoder ignores; the cross-decode is what forces the turned code to
actually paint a turned lander at an unchanged position.

The invariance term is measured relative to each dimension's batch variance,
because "position and terrain didn't move" is otherwise achievable by an
invariant block that encodes nothing. Normalised, a global collapse shrinks
numerator and denominator together and buys nothing.

Setting `--w-cross 0 --w-equiv-rot 0 --w-equiv-inv 0` falls back to an ordinary
VAE on the same frames — the ablation to compare against.

## Keeping a 20-pixel lander

At 192×128 the lander spans ~20 px and covers **0.49% of pixels**. Position and
orientation are *not* equally affected by that, and the gap is the single most
important thing in this repo. One architecture, one dataset, three targets:

| target | input | val loss (chance = 1.0) |
|---|---|---|
| `(x, y)` | full 128×192 frame | **0.002** after 800 steps |
| `(cos θ, sin θ)` | full 128×192 frame | **0.93** after 2000 steps — stuck at chance |
| `(cos θ, sin θ)` | 48×48 lander-centred crop | **0.016** after 400 steps |

Position is roughly the centroid of a coarse feature map, so it falls out
immediately. Angle is not readable from any global pooling of that map, and no
readout fixes it — flat, average-pooled and attention-pooled heads all sit at
chance, at /8 downsampling as well as /16. The gradient from a 20 px object
inside 24k pixels is too dilute for the trunk to ever learn orientation-selective
filters, and no amount of foreground weighting on the *output* changes what the
*input* path throws away.

So the encoder localises first and reads the angle second:

```
x ──global trunk──▶ coarse map ──▶ z_inv           position, terrain, scene
                               ╰──▶ centre         a tanh readout, grid coords
  ──grid_sample(centre, 48)──▶ crop at FULL input resolution ──▶ crop tower ──▶ z_rot
```

Nothing has been downsampled away by the time orientation is read. The centre is
**detached** before cropping, so the crop tower cannot drag the localiser toward
whatever it would rather look at.

This is the one place the model is told something: the localiser is trained
against the lander mask's centroid, which comes from the same exact silhouette
the reconstruction loss already uses. **The angle is never supplied.** And the
crop window is a function of position — which the intervention holds fixed — so
both members of a pair get the same window with a differently-turned lander in
it.

Isolated, the two terms train in sequence, which is what `--equiv-warmup-epochs`
is for: the localiser reaches ~2 px by step 450, and only then does the rotation
block move — equivariance residual 68° → 7.7° by step 1500.

The rest is ordinary care with a small object:

* a **full-resolution stem** — two stride-1 convs before any downsampling. It is
  narrow (`base/2` then `base` channels) because 32-channel 3×3s over 24k pixels
  are the single most expensive thing in the model;
* **residual blocks at ≤¼ resolution only** — at full and half resolution they
  cost the most and buy the least;
* **coordinate channels** at the stem and the decoder bottleneck;
* **1×1 channel cut before upsampling, then a 3×3**, and nearest-neighbour
  upsampling rather than transposed convs, whose checkerboarding is worst on
  thin high-contrast shapes — which is what a lander with legs is;
* `--fg-weight` upweights lander pixels in the reconstruction. Its share goes
  from 0.5% to `0.005(1+s)/(1+0.005s)`: **s=40 buys ~17%**, s=100 buys ~33%;
* the decoder's **fourth output channel predicts the silhouette**. Its BCE is
  area-normalised, so unlike pixel MSE it does not get drowned by the 99.5%
  background.

## Metrics

`evaluate.py` reports, on the held-out episode split:

* **`angle` readout** — the angle read off `z_rot` after fitting *one phase per
  block on train*. The objective only ever saw `Δθ`, so absolute angle is a
  genuine readout, not a fit.
* **`equivariance`** — the residual after applying `R(Δθ)`, converted back into
  radians of lander angle.
* **`invariance`** — `z_inv` drift within a scene's variants against its spread
  between scenes. The ratio is the number that matters.
* **`position_readout`** — ridge from `z_inv` to `(x, y)` on a holdout. The
  other end of the same check: a collapsed invariant block fails here.
* **centre error** in pixels, logged every epoch. If the localiser drifts, the
  rotation block is reading the wrong window and everything downstream of it is
  measuring noise.
* **`cross_decode`** — silhouette IoU of the counterfactual decode. Raw IoU on a
  ~130-pixel silhouette is dominated by *position*, so it is reported between two
  anchors rather than on its own:
  * `truth_no_rotate_iou` — IoU of the two **ground-truth** silhouettes. This is
    what "do nothing" scores, model-free, and it is high precisely because both
    landers sit in the same place.
  * `recon_iou` — the decoder's own reconstruction of a frame it actually saw. A
    blurry decoder caps everything, so this is the ceiling.

  `rotation_credit` is the fraction of that span the counterfactual closes: 0
  means the rotation block is decoration, 1 means the counterfactual is as good
  as decoding the target directly. `cross_iou_vs_source` scores the same decode
  against the *source* frame — it should be lower, or the lander never moved.

Figures: `counterfactual.png` (source / true / rotated-latent decode / control /
error), `sweep.png` (one encode, the action swept across the full circle), and
with `--truth-sweep`, `sweep_vs_truth.png`, which puts the decoded sweep against
the simulator's own render of the same angles — the cached variants only cover
four angles per scene, and a model can look right on those while interpolating
badly between them.

## Notes

* ~2% of variants have the lander off-screen or clipped to a sliver. Those have
  no meaningful centre or angle, so they are flagged at load time and excluded
  from the localiser and equivariance terms rather than given a bogus target.
* `angle` is the only state dimension a rotated variant re-labels. The pose is
  overwritten without stepping the simulator, so `vx`, `vy`, `angular_vel` and
  the contact flags still describe the un-rotated scene. Probe the full state on
  variant 0 only.
* Counterfactual angles span the full circle by default. In flight `|angle|`
  rarely exceeds ~0.5 rad, so the observational distribution alone would only
  exercise an arc of the latent circle; the intervention is free, so it may as
  well span the group it represents.
* A step runs two encodes and two decodes at full resolution, so **activations,
  not parameters, are the memory bound**. `--grad-checkpoint` trades ~15% step
  time for ~1.6× the batch size.
* Autocast defaults to **bf16** where the GPU has it. The objective sums ~74k
  weighted pixels, so a loss of ~10⁴ is normal and fp16 gradient scaling
  overflows on it until the scaler backs off.
* Python 3.14 starts multiprocessing with `forkserver`, which would pickle the
  >1 GiB cache to every DataLoader worker; `train.py` forces `fork` so the pages
  are shared copy-on-write.
* `runs/stage1/` holds the checkpoint the reported run was warm-started from
  (epoch 37 of an interrupted 100-epoch schedule); `runs/rotvae/log.csv` covers
  the 60 epochs that followed. `--resume` exists so this is not necessary again.
