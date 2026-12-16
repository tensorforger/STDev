# Steppe–AyVAE base sizing on eight RTX 5090s

## 2026-12-16 · Choice for a 48-hour online pretrain

**Use 502,302,560 parameters with seven trainers and one encoder.** The
configuration is width 1152, depth 24, 18 heads of width 64, MLP width
4608, two source blocks at width 640, and condition width 512. This is
the [AR11 base candidate](ar11_recipe.md#what-to-take-into-production)
adapted to the 48-channel RGBA latent and HFF.

- At one GPU-hour, **83.15M** won on the mixed RGBA test and on Axis 1k.
  Raw velocity MSE with 10% HFF dropout was .55790 vs .56146 for 48.13M
  and 1.74978 for the linear reference. Raw four-call patch FID with
  null HFF was 3.5481 vs 7.6734 for decoded Ay plus bicubic and .2945
  for the Ay oracle.
- At 48 hours, the smooth joint model/data fit has its minimum near
  **537M**. Using the measured distributed rates, the main fit favors
  502M over 375M by just **0.024%** in projected loss. Both are plausible.
  The choice of 502M keeps the AR11 dimensions and is close to the
  predicted optimum with the planned learning-rate decay.
- The budget is **336 training GPU-hours and 48 encoding GPU-hours**.
  The 502M projection is **35.2 billion target tokens**, about 2.73 million
  presentations or 683,000 newly encoded pairs at 4× reuse. These are
  planning estimates. The largest one-hour training trial was 270.87M.
  The study ended before production pretraining, distillation or transfer.

## Projected training budget

Both rate probes use seven GPUs, global batches of 7 then 14 images, and
32 timed updates per batch size. Rates are aggregate target tokens/s.
The final columns use a 40% / 60% time split, 172,800 seconds and a
mean of 12,894 target tokens per image. Memory is the largest PyTorch
allocation peak across ranks during each probe.

| Model | Batch 7 | Batch 14 | Weighted rate | Peak GiB | Tokens, B | New pairs at 4× |
|---|---:|---:|---:|---:|---:|---:|
| 374.86M, 1024 × 22 | 270,010 | 292,490 | 283,498 | 22.20 | 48.99 | 949,810 |
| 502.30M, 1152 × 24 | 194,309 | 210,013 | 203,732 | 23.06 | 35.20 | 682,567 |

The first 375M probe lost its launcher's monitoring connection during
warmup. Its workers completed at 261,707 tokens/s. A clean rerun was
8.3% faster. Only the clean rerun enters the table and the fit.

One encoder measured 308,741 tokens/s (23.87 pairs/s) on an equal-image
mix of pre-staged files. At 4× reuse the 502M model needs 50,933
new tokens/s (3.95 pairs/s). This leaves about 6× encoder headroom.
The 48-hour forecast assumes a dedicated encoder and seven training
GPUs throughout. Each source must supply roughly one new pair per
second at that mix.

### Sensitivity of the estimate

The main fit uses 96 observations from minute 7.5 to 60 across the
eight sizes. Its fitted coefficients are `E=.40489`, `A=.10924`,
`B=.10747`, `a=.39421`, `b=.35664`, `g=.20102` in the
[equation below](#sizing-method). The smooth hardware multiplier is
0.8197. The main curve is within 0.5% of its minimum from about
244M to the 800M search ceiling. That is a model tolerance band.
The true optimum could be outside the searched range.

| Assumption | Smooth optimum |
|---|---:|
| Joint fit with learning-rate decay | 537M |
| Same form from minute 15 | 465M |
| All points from minute 7.5, omit the decay term | 347M |
| Only minutes 7.5–30, before decay | 270M |
| RGB term alone | 552M |
| Opacity term alone | 586M |
| Drop one model size at a time | 450–800M |
| Resample validation images, 200 paired draws, central 95% | 525–550M |

At the directly measured rates, 375M and 502M give projected raw
velocity MSE of .453003 and .452895 on the mixed validation objective.
Starting the fit at minute 15 reverses that ranking by .016%. Among
the configurations with estimated throughput, 550.92M gives the lowest
projection at .452716, just .040% below 502M. We have direct speed
and memory measurements for 502M. The tiny projected difference gives
little reason to change the AR11 width for an untested configuration.

Resampling captures uncertainty in the finite evaluation set alone.
The larger changes come from schedule and size selection. A fit to only
the decay half with the schedule term removed drives the loss floor to
zero and gives 83M. Those points confound decay with additional training.
The fit covering both phases is the basis for the recommendation.

The extrapolation is much less certain than the ranking at one hour.
The main fit has a log RMSE of .0136. Even at one hour, it predicts
48M and 83M as a near tie (.5521 and .5526) and reverses their observed
order. With one seed per size, a single target reuse level and one
shared schedule, the study cannot separate all effects of data diversity,
learning rate, updates and size. Curves from the same run share most
of their training history. Small differences between extrapolations
should carry little weight.

The [DDP measurement](../../scripts/analysis/ayvae_scaling/distributed_rate.py)
uses synthetic tensors at 32 area groups sampled from the calibration
manifest, one case per GPU per group. All seven ranks use similar areas
at a given microstep. The rates include checkpoint recomputation, clipping,
fused AdamW, EMA and BF16 gradient exchange. They assume the data queue
is ready. The [encoder measurement](../../scripts/analysis/ayvae_scaling/producer_rate.py)
includes staged file reads, decoding, preprocessing, VAE execution and
cache writes. Sustained live downloads, scheduling mismatches, restarts
and checkpoint pauses could lower the attainable count. Keep production
batches area-balanced across ranks and use a bounded rolling cache.
New crops of recurring source images will be needed at the projected
volume. A fourfold reuse of encoded pairs allows more than four visits
to an original image.

## One hour on each GPU

The **83.15M** model had the lowest validation and test losses overall.
It also led on each of the four test sources separately. The closest
competitor on the mixed test was 48.13M. Its loss was higher by .00356
(paired 95% image bootstrap .00345–.00369). That interval covers sampling
the test images with the trained weights fixed. Each size had one training
seed and a different pool, so it excludes training variation.

The table gives per-token velocity MSE ↓ on 1,024 validation pairs and
2,048 separate test pairs. All use HFF, 10% null masks and a fixed bank
of paired noise draws. There is no sampling step. Compare raw checkpoints
at the same elapsed time. EMA is shown only at the end.

| Parameters | Width × depth | Updates | Distinct pairs | Reuse | Target tokens, M | Raw val | Raw test | EMA test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian linear reference | — | — | — | — | — | — | 1.74978 | — |
| 0.91M | 64 × 4 | 21,976 | 53,956 | 4.10× | 2849.0 | 0.74858 | 0.75399 | 0.75398 |
| 2.78M | 128 × 6 | 16,547 | 40,887 | 4.06× | 2142.4 | 0.63505 | 0.63775 | 0.63774 |
| 8.51M | 192 × 8 | 12,820 | 31,549 | 4.08× | 1667.3 | 0.59533 | 0.59726 | 0.59729 |
| 17.63M | 256 × 10 | 10,240 | 25,361 | 4.05× | 1327.2 | 0.57570 | 0.57733 | 0.57740 |
| 48.13M | 384 × 12 | 7,646 | 18,998 | 4.03× | 984.7 | 0.56020 | 0.56146 | 0.56166 |
| 83.15M | 512 × 14 | 5,376 | 13,398 | 4.02× | 690.5 | 0.55679 | 0.55790 | 0.55835 |
| 152.04M | 704 × 16 | 3,048 | 7,602 | 4.01× | 397.6 | 0.56685 | 0.56816 | 0.56994 |
| 270.87M | 896 × 20 | 1,909 | 4,753 | 4.01× | 241.6 | 0.58192 | 0.58367 | 0.58868 |

The eight runs started within 17 ms of one another and ended after
3,600.08–3,600.81 seconds of training. Across all eight we measured
798,819 presentations and 10.30 billion target tokens. The smallest model
slowed substantially, but it was still improving at the end. Its validation
loss fell from .8113 at minute 15 to .7643 at minute 45 and .7486 at minute
60, a 2.1% drop in the last quarter. The discrete winner moved from 48M
at 10 and 15 minutes to 83M at 30 and 60 minutes. A local quadratic in
log size puts the minima near 35M, 35M, 64M and 74M respectively.

## Decoded check

Axis v1 1k, 512² → 1024², raw weights, seed 0, null HFF, unit Gaussian
noise, four corrected Euler calls at shift 1.25 and correction .55. The
RGB encoder and decoder are the independent AyVAE teacher. The two
references were rerun on this machine. The oracle decodes the high
posterior mean and bicubic enlarges the decoded low input. Both bypass
the upscaler. This benchmark measures clean, opaque RGB. The mixed
loss also includes transparency, corrupted inputs and other resolutions.

| Model | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | Chroma ΔE ↓ |
|---|---:|---:|---:|---:|
| High Ay oracle | .2945 | .1853 | 38.44 | .837 |
| Decoded Ay + bicubic | 7.6734 | .9734 | 32.04 | 1.541 |
| 0.91M | 19.9319 | 10.1546 | 27.42 | 2.894 |
| 2.78M | 7.9969 | 4.9449 | 28.64 | 2.423 |
| 8.51M | 5.2631 | 3.2975 | 29.22 | 2.211 |
| 17.63M | 4.1869 | 2.6709 | 29.49 | 2.123 |
| 48.13M | 3.6663 | 2.3940 | 29.58 | 2.070 |
| 83.15M | 3.5481 | 2.2925 | 29.63 | 2.062 |
| 152.04M | 3.6580 | 2.5205 | 29.55 | 2.103 |
| 270.87M | 4.3392 | 2.8559 | 29.48 | 2.149 |

The 83.15M model also leads the eight trials on all four Axis measures
shown. Its patch FID is .118 lower than 48.13M and .110 lower than
152.04M. The validation and Axis results agree on the best observed
size. Neither benchmark measures distilled students or translator quality.
The [AR11 0000 reference](ar11_recipe.md#measured-cost-and-quality)
scored 2.3476 patch FID with these sampler settings. It trained on clean
4KLSDB RGB at one resolution, which more closely matches this benchmark.

## How the comparison works

We ran eight independent residual-flow models on eight RTX 5090s. Each had
3,600 training seconds, excluding compilation, shape warmup, checkpoint
writes and evaluation. We synchronized the start once. One clock per device
then determined the schedule and stopping point. No model saw another
trial's examples. The pilot, calibration and evaluation partitions were
separate from every training pool.

The base is [AR11 0000](ar11_recipe.md) with 32 RGB and 16 opacity channels,
the production HFF condition, and a multi-resolution data path. The reference
384 × 12 network has **48.13M** parameters in this configuration, up from
47.57M in the RGB proxy. Head width is 64. Shifted 8 × 8 attention,
relative bias, QK norm, AdaLN-zero, depthwise spatial mixing, 4× MLP
expansion and a two-block source path are common to all sizes.

### What counts as data

We encoded 228,480 pairs, 57,120 per source, with the independent BF16
[AyVAE teacher](../vaes/production.md#2026-12-14--packaged-teacher-and-branch-checks)
from R2, raw RGB step 72,592 and EMA alpha step 105,016, SHA-256
`15ca87961ba7f9fefbf3b46fa65ac01ae065e3a4c70cde743291f0ebdac364d7`.
The RGB-only sources use the teacher’s opaque alpha posterior. It is cached
once per exact shape and resolution. The [direct check](../../scripts/analysis/ayvae_scaling/recheck.py)
tested 16 pairs, four per source. All low and high codes matched a full
RGBA encode exactly. Means are stored in BF16. A separate 4,096-pair
calibration fit the common 48 target centers, target scales and per-channel
residual scales over 53,013,312 target tokens. The base is bilinear
interpolation of the source codes.

| Source | Unique training pairs | Target tokens | Mean HFF |
|---|---:|---:|---:|
| 4KLSDB | 49,127 | 1,037,320,576 | .782 |
| ReLAION high resolution | 49,128 | 747,072,896 | .498 |
| aipracticecafe/curated-danbooru-2026 | 49,123 | 438,142,016 | .643 |
| artplus/PrismLayersPro | 49,126 | 311,226,112 | .417 |

Equal image counts are a design choice. They yield about 12.3% native
transparent tokens because the individual Prism layers are smaller. We
used the general-rated Danbooru filter, the production ReLAION filtering
and the 4KLSDB Axis exclusion list. We sampled individual nontrivial
transparent Prism layers, including crops with short sides of 300–511
pixels resized to a 512-pixel minimum. The identity checks use both source
file digests and exact target-code digests. Seven repeated ReLAION targets
were excluded. These checks do not rule out similar pictures, alternate
crops or different layers from the same composition.

The eight subsets together used 196,504 pairs (2,533,761,600 unique
target tokens) from 216,200 training candidates. The remaining encoded
pairs supplied the pilot, holdouts, calibration and reserve.

The multi-resolution sampler draws log-uniform area up to 4,194,304 pixels,
mixes source and random aspect ratios, fits to the available image, and
rounds sides to multiples of 64. Target pixels are encoded at their final
size. Training covered 1,291 shapes from 262,144 to 4,177,920
pixels. For 2× downsampling, we used the shared 80% bilinear, 6% JPEG,
4% nearest, 4% antialiased, 3% bicubic and 3% Lanczos RGB recipe. Opacity
uses bilinear downsampling. JPEG affects RGB alone. We measured 20.10%
non-bilinear or JPEG inputs. HFF is the normalized Immerkaer score of the
target RGB, dropped to a learned null embedding 10% of the time.

Each device received a disjoint pool with headroom above its measured
900-second demand. For the first 900 seconds the trainer drew groups of
four, one pair from each source in random order. It then fixed the
subset to all pairs seen so far and reshuffled it on each pass. Reuse
counts **encoded pairs**. A new noise draw and flow time on every visit
do not count as new pairs. The pretrain should similarly count a newly
drawn crop as a new pair, and track underlying image reuse separately.

### Optimization and measurement

The planned seven-way batch is simulated by accumulating seven images
per update on a single GPU, doubling at 40% of the clock. Loss is weighted
by target area within each update. We use logit-normal times, BF16 AMP,
AdamW (.9, .95), weight decay .05, gradient norm limit 1 and EMA .995
after 100 updates. The peak rate is .0008 for seven images, scaled by
√2 at the ramp. Warm up over 5% of time and decay linearly through the
second half. The rate and ramp are shared across sizes. These extend the
short fixed-batch AR11 setup using the production schedule conventions.
There is one initialization per size and no size-specific learning-rate sweep.

We saved 14 raw snapshots from minute 3 through 60. Each is evaluated on
the same 1,024 held-out pairs with two Gaussian draws per pair, opposite
logit-normal quantiles and matched HFF masks. Primary metric is velocity
MSE per target token and channel. RGB has weight 2/3 and opacity 1/3.
A second 2,048-pair test set compares the endpoint raw and EMA weights.
The reference predicts the best linear velocity under independent
unit-variance Gaussian signal and noise, using only the noisy residual
and time. There is no sampler in the loss measurement. We also decode
RGB on Axis 1k to check whether the loss ranking transfers to sampling.

### Sizing method

We adapt the joint model/data fit and equal-cost comparisons in
[Hoffmann et al.](https://arxiv.org/abs/2203.15556) to measured device
time. A token here is one 8 × 8 pixel position on the target grid.
We count all presentations. Spatial positions are correlated, and a
repeated image has different flow noise. The exponents and coefficients
are fitted to these image runs.

The [fit](../../scripts/analysis/ayvae_scaling/fit.py) uses total active
parameters `N` in millions, cumulative target tokens `D` in billions and
time fraction `f`. It minimizes robust log-loss residuals, with a common
term for the final learning-rate decay.

```text
L = E + A (N / 10)^(-a) + B D^(-b) exp(-g max(0, 2f - 1))
```

The main fit starts at 7.5 minutes to reduce sensitivity to warmup.
We also fit different time ranges, drop each size in turn, and check
separate channels. A local parabola through the three points around
an interior minimum in log size estimates the equal-time optimum at each
checkpoint. Early checkpoints share a long schedule and have yet to
receive the final decay. Treat that trajectory as a cross-check.

We interpolate the single-GPU rates in log size and log rate, then use
inverse size beyond 270.87M. For each DDP probe we divide the measured
group rate by seven times its projected single-device rate. We use the
geometric mean of those ratios to scale the smooth hardware curve. This
multiplier accounts for synchronization, activation checkpointing and
error in the assumed inverse-size rate. The
[candidate table](../../scripts/analysis/ayvae_scaling/project.py) substitutes
the actual DDP measurements for those two sizes. We search one to seven
training GPUs, with the remainder encoding. The total budget is 48 hours.
With per-GPU rates measured in target tokens/s, both compute and data
supply limit the effective group training rate.

```text
D_48h = 172800 × min(trainers × efficiency × train_rate,
                     encoders × 4 × encode_rate) / 1e9
```

## Reproduction

The [guide](../../docs/pipelines/ayvae.md) covers machine setup, the
[data path](../../scripts/analysis/ayvae_scaling/encode.py), the
[launcher](../../scripts/analysis/ayvae_scaling/launch.py), evaluation and
refitting without a GPU. The local run is `ayvae_scaling_v1` in
`outputs/training/`. Its trial checkpoints are experimental and local.
The [112 curve points](scaling/curves.csv), [full endpoint metrics](scaling/endpoints.csv)
and seven-GPU timings for [374.86M](scaling/ddp_7_13.json) and
[502.30M](scaling/ddp_7_15.json) are archived with this report.
