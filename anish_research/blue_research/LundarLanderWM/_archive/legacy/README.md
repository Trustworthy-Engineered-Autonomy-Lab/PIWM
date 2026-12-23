# Two-Stage LunarLander Encoder

Stage 1 is a plain convolutional VAE over single RGB frames — no physical
supervision anywhere in its objective. Stage 2 freezes that encoder and trains a
separate model to read the 8-dim LunarLander state off the latents. The stages
are trained independently; stage 2 never backpropagates into the VAE.

```
frame [3,96,128] --ConvVAE encoder--> mu [64]  ..frozen..  --probe--> state [8]
     (stage 1, unsupervised)                              (stage 2, supervised)
```

## Layout

| path | what |
|---|---|
| `build_frames.py` | samples random frames from the trajectory shards into a cache |
| `oracle_probe.py` | diagnostic: supervised pixels->state ceiling, to bound stage 2 |
| `train_vae.py` | stage 1 |
| `train_probe.py` | stage 2 |
| `lle/data.py` | manifest reading, episode splits, datasets, target normalisation |
| `lle/models.py` | `ConvVAE`, `LatentTransformerProbe`, `MLPProbe`, `LinearProbe` |
| `lle/eval.py` | per-dimension metrics in raw units, scatter plots |
| `lle/utils.py` | seeding, schedules, checkpoints, CSV logging |
| `run_all.sh` | the full sequence below |

## Quick start

```bash
python build_frames.py --n-train 3000 --n-val 3000        # -> data/
python train_vae.py    --epochs 300                       # -> runs/vae/
python train_probe.py  --vae runs/vae/vae_best.pt --arch mlp
```

## Data

The source dataset is 29,984 episodes under `lunar_discrete/train/`, one `.npz`
each holding `image [T,96,128,3] uint8` and `state [T,8] float32`
(`x, y, vx, vy, angle, angular_vel, leg1_contact, leg2_contact`).

`build_frames.py` splits **episodes** disjointly first, then samples frames
inside each split. This matters: terrain is regenerated from the episode seed,
and neighbouring frames are near-duplicates, so sharing an episode across the
split would leak both. By default it draws one frame from each of 3000 distinct
episodes per split, which maximises the diversity of lander pose and terrain.

Both stages read the same cache, so they see exactly the same frames.

### Frame stacks

`--stack K` also stores the `K-1` frames preceding each sampled frame. Stage 1
still trains on individual frames; stage 2 consumes the stack. This exists
because **a single static frame does not contain velocity** — see the results.

## Stage 1: ConvVAE

Four stride-2 conv stages take `96x128 -> 6x8` at 32/64/128/256 channels
(GroupNorm + SiLU), flatten to a `mu, logvar` pair, and a mirrored transposed-conv
decoder inverts it. 4.95M parameters at the default `--latent-dim 64`.

The objective is standard: per-image summed pixel MSE plus `beta * KL`.

- `--beta-warmup-epochs 10` ramps beta from 0, so the decoder becomes useful
  before the KL term starts pruning dimensions.
- `--free-bits 0.5` floors the per-dimension KL. Without it, the dimensions that
  code for the lander are the first to collapse — it occupies ~1% of the pixels,
  so dropping it costs almost nothing in reconstruction.
- `--fg-weight` is the one **optional** departure from a fully generic objective:
  it upweights reconstruction on coloured (non-grey) pixels, which is where the
  lander, flags, and engine plume are. Terrain is white and space is black, so
  channel `max - min` separates them without consulting the state. Off by
  default, and on this data it did **not** help — see the results.

Each `--sample-every` epochs it writes an input / reconstruction / error-map grid
to `runs/vae/samples/`, which is the fastest way to see what the latents kept.

## Stage 2: latents -> state

The frozen encoder is run once over the cache to produce `mu` for every frame;
training then happens on those cached vectors, so an epoch takes under a second.
Latents are standardised with train statistics, the six continuous targets are
standardised too, and the two contact flags are treated as binary
(BCE with `pos_weight`, since contacts are ~15% of frames).

Three heads, selected with `--arch`:

**`transformer`** — a single latent vector is not a sequence, so it is
tokenised: each frame's latent is split into `--n-groups` contiguous chunks, each
chunk becomes a token, and learned group + frame embeddings say which slice of
which frame it is. With `--stack 4` and 8 groups that is 32 tokens plus a CLS,
and the frame axis is what lets attention difference successive positions into a
velocity. The head reads CLS concatenated with the mean of the other tokens.

**`mlp`** — flattens the latent stack into a 3-layer MLP. On a 64-d input this
is a serious competitor, not a strawman.

**`linear`** — measures how much of the state is *linearly* decodable, which is
the interesting question about the representation itself.

Metrics are reported in raw physical units: per-dimension MAE, RMSE, and R²
against a predict-the-mean baseline, plus accuracy/F1 for the contacts. A
`pred_vs_true.png` scatter is written for the best epoch.

## Results

Measured on this dataset: 3000 train / 3000 val frames from disjoint episodes,
RTX 3060 Laptop. Stage 1 is 300 epochs (~14 min single-frame, ~57 min on 4-frame
stacks); each stage-2 probe is 300 epochs (1-5 min, since latents are cached).

### Stage 1 (unsupervised)

| run | training images | val recon | per-pixel MSE | val KL | active dims |
|---|---|---|---|---|---|
| `runs/vae` | 3000 | 15.18 | 4.1e-4 | 52.0 | 64 / 64 |
| `runs/vae_stack4` | 12000 | 11.19 | 3.1e-4 | 47.8 | 64 / 64 |
| `runs/vae_fg` (`--fg-weight 6`) | 3000 | 35.70 | 1.2e-3 | 54.0 | 64 / 64 |

No dimension collapsed — every one carries >0.4 nats, which is what free bits
buys — and train/val reconstruction track closely, so stage 1 is not overfitting.
The `vae_fg` reconstruction number is not comparable to the others: its loss
weights pixels differently on purpose.

Stacking helps stage 1 simply because flattening 3000 stacks of 4 gives it 12000
images to fit.

### Stage 2 (frozen latents -> state), val R²

Single frames (`data/`, `--stack 1`):

| dim | linear | transformer | **MLP** | *oracle* |
|---|---|---|---|---|
| `x` | 0.380 | 0.582 | **0.727** | *0.938* |
| `y` | 0.535 | 0.875 | **0.915** | *0.969* |
| `vx` | 0.249 | 0.247 | **0.377** | *0.574* |
| `vy` | 0.318 | 0.499 | **0.560** | *0.604* |
| `angle` | -0.005 | -0.094 | -0.008 | *0.090* |
| `angular_vel` | 0.024 | -0.100 | -0.017 | *-0.007* |
| `leg1`/`leg2` acc | .891/.893 | .914/.910 | **.918/.916** | *.924/.922* |

Four-frame stacks (`data_stack4/`, `--stack 4`):

| dim | linear | transformer | transformer (tuned) | **MLP** | *oracle* |
|---|---|---|---|---|---|
| `x` | 0.150 | 0.688 | 0.777 | **0.839** | *0.955* |
| `y` | 0.677 | 0.923 | 0.942 | **0.959** | *0.974* |
| `vx` | 0.258 | 0.461 | 0.509 | **0.689** | *0.734* |
| `vy` | 0.472 | 0.755 | 0.737 | **0.851** | *0.896* |
| `angle` | -0.037 | 0.021 | 0.015 | **0.165** | *0.153* |
| `angular_vel` | -0.000 | 0.001 | -0.016 | 0.004 | *0.045* |
| `leg1`/`leg2` acc | .879/.876 | .914/.912 | .909/.907 | **.919/.917** | *.928/.923* |

*oracle* is `oracle_probe.py`: the same conv trunk with the state loss attached
directly to pixels. It is the ceiling on what any stage 2 could read out, so the
gap between it and a probe is what the unsupervised objective discarded.

### What these say

**The two-stage pipeline recovers most of what is available.** With 4-frame
stacks, the MLP probe is within a few points of the supervised oracle on nearly
every dimension — `y` 0.959 vs 0.974, `vy` 0.851 vs 0.896, `vx` 0.689 vs 0.734,
contacts 0.919 vs 0.928. A VAE trained with no knowledge that a physical state
exists gives up surprisingly little. The one real gap is `x` (0.839 vs 0.955).

**`angle` and `angular_vel` are not extractable from this data — by anyone.**
The oracle, with direct pixel access and supervision, reaches only 0.153 and
0.045. So this is not a stage-1 failure and not something a better stage 2 fixes.
The reason is visible in the target distribution: median |angle| is 0.11 rad, and
81% of the squared-angle signal (what R² measures) sits in the 8% of frames with
|angle| > 0.5 rad. At ~10x10 px, a 0.11 rad rotation moves a corner about half a
pixel, and there are only ~250 large-tilt frames in a 3000-frame training set.
Recovering orientation needs more frames, angle-stratified sampling, or a larger
render — not a different architecture.

`--fg-weight 6` was tried specifically to fix this and **did not work** (`angle`
-0.008 with the MLP, identical to baseline). It stays off by default.

**Temporal context is what makes velocity real.** Single-frame `vx`/`vy` of
0.38/0.56 are not measurements — one static frame cannot contain velocity. The
probe is exploiting plume, altitude, and the scripted controllers' descent
profiles. With `--stack 4` those become 0.689/0.851, and the oracle moves the
same way (0.574 -> 0.734), confirming the added signal is genuine motion. If you
care about the velocity dims, build the cache with `--stack 4`.

**The MLP beats the transformer at this scale.** This was not the expected
result. Three transformer configs from 0.4M to 1.9M parameters (tuning `d_model`,
`depth`, `n_groups`, dropout, weight decay) all land below a 0.66M-parameter MLP,
on every dimension, with and without a temporal axis. A 64-d latent over 4 frames
flattens to 256 numbers and 3000 training samples; attention has no long-range
structure to exploit and the token axis is largely synthetic. The transformer is
kept because it is the right starting point for longer sequences — but for this
configuration, **use `--arch mlp`**.

### Recommended configuration

```bash
python build_frames.py --n-train 3000 --n-val 3000 --stack 4 --out-dir data_stack4
python train_vae.py   --data-dir data_stack4 --out-dir runs/vae_stack4 --epochs 300
python train_probe.py --data-dir data_stack4 --vae runs/vae_stack4/vae_best.pt --arch mlp
python oracle_probe.py --data-dir data_stack4    # ceiling, to see what stage 1 cost you
```

## Design notes

**Why the stages are separate.** Stage 2 loads `vae_best.pt`, sets
`requires_grad_(False)`, and runs the encoder in eval mode, so `mu` is
deterministic. Latents are therefore precomputed once for the whole cache and
stage-2 epochs cost well under a second. Nothing in stage 2 can change the
representation — which is the point: the numbers below measure what the
unsupervised objective happened to put in the latent, not what supervision could
extract if allowed to reshape it.

**Checkpoint selection.** Stage 1 selects on validation *reconstruction* rather
than total loss, since reconstruction is what stage 2 consumes. Stage 2 selects
on mean R² across the six continuous dims.

**`--use-sampled-z`** samples from `q(z|x)` during stage-2 training instead of
using `mu`. The encoder's own posterior width becomes augmentation noise, which
helps at 3000 samples. `--latent-noise` does the same thing with a fixed scale.

**`--hflip`** is available for stage 1 but off by default, and should stay off in
this pipeline: mirroring a frame flips the sign of `x`, `vx`, and `angle`, so a
flip-augmented encoder is trained to be partly invariant to exactly what stage 2
needs to recover.

## Extending

- **Sequence models over trajectories.** The cache stores `traj` and `t` per
  frame, so sampling contiguous windows instead of independent frames is a small
  change to `build_frames.py`.
- **End-to-end fine-tuning.** Unfreezing the VAE in stage 2 would beat these
  numbers, but it is a different experiment — the representation would no longer
  be unsupervised.
- **Other stage-1 objectives.** `ConvEncoder` / `ConvDecoder` are independent of
  the VAE head, so swapping in a VQ-VAE, a masked autoencoder, or a contrastive
  objective only touches `ConvVAE` and `vae_loss`.
