# AyVAE Steppe training cost and quality

Research measurements on clean 1024² photos. [AR11 protocol](../../research/ar11_ayvae/instruction.md)
and [round log](../../research/ar11_ayvae/log.md) contain the data checks, individual run IDs,
negative results and reproduction commands. All Steppe weights here are local
research checkpoints. No production checkpoint or registry change is implied.

**AR11 is complete.** The [final recipe](ar11_recipe.md) combines
0053 with two independent transfers from 0000. It uses 125.93
GPU minutes for two-call translators or 130.21 with short Qwen RF
and a direct FLUX.2 predictor plus a fitted linear correction.
The corresponding long reference takes 240.06 GPU minutes.
See the [final translator comparison](#2026-12-15--final-translator-comparison)
and [decision log](../../research/ar11_ayvae/log.md#final-recipe).
Earlier entries below record how the recommendation changed.

## 2026-12-15 · Working choice after round 13

For clean 1024² RGB at this scale, keep the full 47.57M pretrain.
For the best measured texture, use four corrected calls directly
on 0000. For a one-call family, spend five minutes on full RF
with that four-call teacher, then 25 minutes fitting independent
medium and tiny endpoints together using shared one-call labels
(0029). Tune both translators from 0000 in parallel with the
upscalers. Use fitted two-call outputs if training cost matters
most, or short RF if inference latency matters most.

Axis v1 1k, raw weights, T1, seed 0, no HFF. Columns give patch
FID, lower is better. GPU minutes include common ancestors once
and measured calibration time. Elapsed minutes assume ideal
placement on the four cards. Both omit the separate benchmarks
and job startup. The measured one-call FLUX.2 students below
use the native grid. A shared encoder can use packed FLUX.2.

| Recipe | GPU min | Elapsed min | Full | Medium | Tiny | Qwen | FLUX.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long reference, one call per output | 240.06 | 90.03 | 2.5051 | 3.0809 | 4.1622 | .8141 | .7252 |
| 0029 + 5-min RF translators | 130.02 | 65.01 | 2.4876 | 3.2083 | 4.6419 | .8371 | .7651 |
| 0029 + two-call translators | 120.91 | 60.45 | 2.4876 | 3.2083 | 4.6419 | .8381 | .7261 |

The main compromise is the 2.65M model. Distribution matching
improves patch FID, but can change color and costs extra
teacher evaluations. Freezing the transformer during translation
and sharing the full upscaler's weights across the compact
models have larger quality costs. Pruning remains sensitive to
size and supervision. Rounds 14 and 15 below cover short
pruning recovery and direct one-call prediction. These are
proxy costs and quality differences, with no evidence yet on
the production scale, HFF, corrupted inputs or alpha.

## 2026-12-15 · First four rounds

The fastest improvement so far requires no training. The same 47.57M
upscaler can take four calls instead of 30 at essentially unchanged
Axis patch FID. For interactive use the one-call student takes about
8 ms and the 9.89M student about 3 ms, excluding VAE decoding. Training
separate compact students still accounts for half of the 120 GPU minutes
to get the first three-size family.

### Controlled setting

Each trial used one RTX 5090 for 1,800 training seconds including
online teacher calls. Compilation, warmup, data preparation and scoring
were separate. The two 400 W cards differ in throughput, as do the
power classes. Compare the number of examples as well as time. Training
used an ordered 20,000-image subset of 4KLSDB with OpenCV bilinear
512² inputs. No corruption or HFF. Frozen AyVAE high RGB raw posterior
means at step 72,592. All photos are opaque. The independent alpha
branch has no target variation here.

Evaluation used Axis v1 1k, raw weights, seed 0, unit Gaussian initial
noise, no HFF, 1024² RGB and a fixed Ay high decoder. Main metric is FID
on 16,000 native 256² tiles. Whole-image FID, PSNR and downsampled ΔE
track different compromises. Latency is synchronized batch one, one
source encoding per sample. Axis serves as validation throughout the
search. Differences around a few hundredths of patch FID need replication.

### Reducing teacher calls

Use an Euler step from t = 1. In later steps, estimate velocity as
`v + c * (delta / previous_delta) * (v - previous_v)` and multiply it
by the current time increment. The previous network output costs one
extra velocity buffer. No additional forward pass is needed. The time
grid is a linear grid from 1 to 0 remapped by
`t ↦ shift * t / (1 + (shift - 1) * t)`.

| Model | Calls / shift / c | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---|---:|---:|---:|---:|---:|
| Decoded 512² Ay + bicubic | — | 7.6734 | .973 | 32.04 | 1.541 | — |
| 1024² Ay oracle | — | .2945 | .185 | 38.44 | .837 | — |
| 0000 | 30 / 2 / 0 | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| 0000 | 8 / 2 / 0 | 2.3855 | 1.623 | 30.55 | 1.821 | 54.89 |
| 0000 | 4 / 1.25 / 0 | 2.7106 | 1.606 | 30.73 | 1.770 | 32.56 |
| 0000 | 4 / 1.25 / .55 | 2.3476 | 1.681 | 30.22 | 1.895 | 27.80 |
| 0000 | 3 / 1 / .60 | 2.3658 | 1.623 | 30.34 | 1.862 | 24.40 |

The corrected four-call and original 30-call samples ran on the same
500 W card. The 7.36× lower wall time makes this sampler a candidate for
online distillation. [Calibration](../../scripts/analysis/ar11_ayvae/calibrate_sampler.py)
on 16 paired training crops gave a matched residual MSE of .00378 against
the 30-call reference, compared to .00932 for eight plain Euler steps.
The [full-image probe](../../scripts/analysis/ar11_ayvae/solver_probe.py)
keeps the original benchmark and model.

### First post-training route

Raw 0000 is the 384 × 12 AR03-style residual transformer. Train a copy
at sigma 1 with eight-call Euler targets, shift 2, yielding 0009.
Start 0013 and 0015 from scratch. Predict the clean residual from
noise and source using online one-call targets from 0009. Each row
costs 30 additional GPU minutes. These are one-step results at T1
with the same benchmark settings as above.

| Model | M parameters | Patch FID | FID | PSNR | ΔE | ms | Teacher image calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0009 | 47.57 | 2.5051 | 1.730 | 30.50 | 1.838 | 8.68 | 94,976 |
| 0013 | 9.89 | 3.0809 | 2.215 | 30.31 | 1.898 | 3.24 | 80,656 |
| 0015 | 2.65 | 4.1622 | 2.929 | 29.95 | 1.998 | 1.94 | 118,080 |

A two-step student from the same eight-call teacher, 0010, scored
2.4581 in 16.96 ms. With only five minutes of one-step RF, the early
0009 snapshot scored 2.5107 versus 2.5051 at 30 minutes. Its 15-minute
score of 2.6081 makes a single early snapshot an unreliable stopping
rule. Test a dedicated short schedule across seeds.

The cost to reproduce these three one-step models including 0000 was
120.02 GPU minutes with 293,712 teacher image calls. Concurrent compact
training shortens elapsed training to about 90 minutes. To compare a
different set of deliverables, the [cost calculator](../../scripts/analysis/ar11_ayvae/cost.py)
counts each ancestor once.

```bash
.venv/bin/python -I scripts/analysis/ar11_ayvae/cost.py 0009 0013 0015
.venv/bin/python -I scripts/analysis/ar11_ayvae/summary.py 0000 0009 0013 0015
```

Of the tested early exits, direct loss at depths 1, 4 and 20 preserved
full quality relative to a 20-block control, but the single-block path
scored 11.46 with 30 Euler calls at shift 2. Dedicated training and
pruning that architecture both recovered to about 7. The small gain
from pruning over scratch has yet to offset a separate parent stage.
The narrower six-block one-step model above is the stronger small
alternative. Architecture, supervision and inference steps changed
together. See [round 2](../../research/ar11_ayvae/log.md#round-2--depth-pruning-and-recovery--2026-12-15)
for the isolated pruning comparison.

These clean, small-model results leave production alpha, generated
inputs, mixed resolutions, source corruption, HFF and the roughly
500M scale open.

## 2026-12-15 · Matched-resolution translators and total cost

[Round 5](../../research/ar11_ayvae/log.md#round-5--translators-at-matched-image-size--2026-12-15)
starts each translator from the full 0000 upscaler. Source and target
images are both 1024². Use the original twofold **latent** upsampling
for Qwen Image 2.1 (64² → 128²). FLUX.2 small uses 128² on both sides.
Both use training-only 3×3 residual bases. Keep the 30-minute full
tune. Freezing the transformer and time embedding improved Qwen
throughput from 23.75 to 40.38 pairs/s but lost 1.67 patch FID.

[Round 6](../../research/ar11_ayvae/log.md#round-6--early-teacher-transfer-into-one-step--2026-12-15)
uses four-call teachers at shift 1.25, c=.55, for one-step RF.
Same Axis v1 1k settings as above. Raw, T1, no HFF. Native reference
rows reconstruct the identical source using the original decoder.

| Source | Model | Inference | Patch FID | FID | PSNR | ΔE |
|---|---|---|---:|---:|---:|---:|
| Ay high | Oracle | native | .2945 | .185 | 38.44 | .837 |
| Qwen Image 2.1 | Native | native | 2.4406 | .595 | 35.84 | 1.054 |
| Qwen Image 2.1 | 0016 | 4 corrected | .7774 | 1.097 | 33.40 | 1.434 |
| Qwen Image 2.1 | 0020 @ 5 min | 1 | .8371 | 1.224 | 33.23 | 1.473 |
| Qwen Image 2.1 | 0020 final | 1 | .8141 | 1.162 | 33.31 | 1.450 |
| FLUX.2 small | Native | native | .6808 | .780 | 36.53 | 1.123 |
| FLUX.2 small | 0019 | 4 corrected | .7009 | 1.937 | 34.42 | 1.823 |
| FLUX.2 small | 0022 @ 5 min | 1 | .7651 | 2.194 | 34.15 | 1.927 |
| FLUX.2 small | 0022 final | 1 | .7252 | 2.020 | 34.37 | 1.829 |

Qwen recovers substantial local detail statistics at the cost of
fidelity. FLUX.2 has no demonstrated texture advantage over its own
decoder. Its reason to use the translator would be to work in Ay
coordinates. Check color-sensitive and fine-detail tasks before
recommending either path. Avoid using tiny latent crops to rank Qwen
translation. Substituting full-frame source GroupNorm statistics at
the five-minute checkpoint reduced crop MSE from 1.516 to .360 in a
[four-image diagnostic](../../research/ar11_ayvae/log.md#source-encoder-dependence-on-context).

| Training deliverables | GPU minutes | Ideal elapsed minutes on four cards | Teacher image evaluations |
|---|---:|---:|---:|
| Shared 0000 pretrain | 30.00 | 30 | 0 |
| Plus one-step 0009, 0013, 0015 | 120.02 | 90 | 293,712 |
| Plus 0016 → 0020 and 0019 → 0022 | 240.06 | 90 | 457,424 |
| Same five outputs with 5-minute translator RF | 190.03 | 90 | 319,312–325,712 |

The last row saves 50 GPU minutes. Both compact students still train
for 30 minutes after 0009, so the four-card dependency chain does
not shrink. Cutting translator tuning to five minutes instead costs
.70 and .98 patch FID on the final one-step Qwen and FLUX.2 students.
The same adjustment to the RF stage costs .023 and .040 respectively.
These comparisons use early snapshots from a longer schedule.

### Fixed one-step inference

[Eliminating the fixed time embedding and modulation layers](../../research/ar11_ayvae/log.md#fixed-time-conversion-on-full-axis)
reduced parameters from 47.57M to 32.59M for 0009, 9.89M to 5.89M
for 0013 and 2.65M to 1.62M for 0015. Same Axis v1 1k settings, raw
bf16, T1, no HFF. Patch FID changed by less than .002 versus all
three original models. Measured speedup was modest, around 4–6%.
This reduction applies only at a fixed noise level and conditioning.
Training or providing runtime HFF controls requires the original
modulation layers or another design.

## 2026-12-15 · Distribution matching with a 2.65M one-step generator

[Round 7](../../research/ar11_ayvae/log.md#round-7--distribution-matching-on-a-small-student--2026-12-15)
starts with 0015. The distribution gradient uses the frozen 0000
data score and a trainable copy predicting velocities on the small
student's outputs. The paired loss continues matching one-step
0009. All models use raw weights, T1, no HFF and one call on
Axis v1 1k. The final four cost 120 GPU minutes each including
the pretrain, initial RF and compact distillation.

| Model | Training after 0015 | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---|---:|---:|---:|---:|
| Decoded bicubic | — | 7.6734 | .973 | 32.04 | 1.541 |
| 0009 | Full-size teacher | 2.5051 | 1.730 | 30.50 | 1.838 |
| 0015 | None | 4.1622 | 2.929 | 29.95 | 1.998 |
| 0024 | Paired regression | 4.0949 | 2.878 | 29.97 | 1.993 |
| 0025 | Paired DMD, one score update | 3.8313 | 2.881 | 29.84 | 2.034 |
| 0026 | Paired DMD, five score updates | 3.8253 | 2.892 | 29.84 | 2.034 |
| 0027 | Unpaired DMD, five score updates | 3.7353 | 3.017 | 29.62 | 2.102 |

Choose paired DMD with one synthetic score update if the goal is
better patch statistics with a moderate fidelity cost. It completed
7,128 generator steps in 30 minutes versus 33,872 with continued
paired regression and used 18.19 versus 2.92 GiB of peak training
memory. The two paired DMD settings are tied. Dropping paired loss
trades away more image fidelity. Agreement with the one-step teacher
under the same noise seed is best with continued paired regression.

[Matching the teacher's noise response at inference](../../research/ar11_ayvae/log.md#controls-for-the-change-in-noise-response)
did not reproduce this gain. Temperature 1.05 or a fitted 1,024-weight
noise projection on 0015 gave 4.1811 and 4.1933 patch FID respectively.
Both were calibrated on 4KLSDB crops, with the same full Axis settings
as above. Reproducing second moments in latent space is insufficient
for this student.

## 2026-12-15 · Alternatives with no extra GPU training stage

### Two velocity calls and a fitted projection

[Small training-only calibration](../../research/ar11_ayvae/log.md#replacing-a-long-trajectory-with-a-fitted-output-projection)
on 12 4KLSDB crops, two Gaussian draws each. Fit one 3×3 linear
map from the noise and two 0000 velocities at sigma 1 and .6 to
the final residual of the same model with 30 Euler calls, shift 2.
Select the second time on four more training crops. The fitted
projection has 27,680 parameters. Calibration costs about 461 s on
CPU including the teacher trajectories. Axis v1 1k, raw, T1,
seed 0, no HFF.

| Model | GPU training minutes | Patch FID ↓ | FID ↓ | PSNR ↑ | ΔE ↓ | ms ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Decoded bicubic | 0 | 7.6734 | .973 | 32.04 | 1.541 | — |
| 0000, 30 Euler | 30 | 2.3533 | 1.839 | 30.21 | 1.917 | 204.72 |
| 0000, two calls and fitted 3×3 | 30 | 2.4220 | 1.941 | 30.20 | 1.925 | 14.52 |
| 0010, two uniform RF steps | 60 | 2.4581 | 1.656 | 30.53 | 1.829 | 16.96 |
| 0011, two uniform RF steps | 60 | 2.4581 | 1.880 | 30.21 | 1.924 | 14.53 |

The two-call approximation is promising if eliminating an RF training
stage matters. One call with the same type of readout gives 3.3684
patch FID, far behind 0009 at 2.5051. The calibrated weights here are
specific to the 0000 upscaler and time grid. Retest on each target.

### Temperature in one-step translation

[With raw 0022 at T.65](../../research/ar11_ayvae/log.md#translator-noise-temperature),
FLUX.2 small translation on Axis v1 1k reaches .7180 patch FID,
1.682 FID, 34.87 dB and 1.686 ΔE. T1 gives .7252, 2.020, 34.37,
1.829 and the native decoder .6808, .780, 36.53, 1.123. Use .65
for improved fidelity among the tested settings. For Qwen Image 2.1
using 0020, the same change raises PSNR from 33.31 to 33.93 but also
raises patch FID from .8141 to 1.0440. Native Qwen gives 35.84 dB
and 2.4406. One step, shift 1, no HFF, same seed 0 throughout.

## 2026-12-15 · All three upscalers in 60 GPU minutes

[Round 8](../../research/ar11_ayvae/log.md#round-8--one-30-minute-post-training-stage-for-all-three-sizes--2026-12-15)
runs one pretrain and one combined post-training job. Charge 30
minutes for the original 0000, five for RF to a one-call teacher
with its own decay, then 25 minutes for two independent students
sharing that teacher's predictions. Both compact models train on
every batch. The table uses Axis v1 1k, raw bf16, no HFF, one
call at shift 1, T1, seed 0. Active sizes are 47.57M / 9.89M /
2.65M in each cell. Decoded Ay bicubic gives patch FID 7.6734
and 32.04 dB. The Ay high oracle gives .2945 and 38.44 dB.

| Recipe | Teacher steps in RF | GPU min | Patch FID ↓ | PSNR ↑ |
|---|---|---:|---|---|
| 0009 + 0013 + 0015 | 8 Euler | 120.02 | 2.5051 / 3.0809 / 4.1622 | 30.50 / 30.31 / 29.95 |
| 0028 | 8 Euler | 60.01 | 2.5551 / 3.2506 / 4.6610 | 30.48 / 30.25 / 29.83 |
| 0029 | 4 corrected | 60.01 | 2.4876 / 3.2083 / 4.6419 | 30.19 / 29.98 / 29.59 |
| 0030 | 8 Euler | 60.01 | 2.5472 / 3.2735 / 4.6808 | 30.49 / 30.25 / 29.82 |
| 0031 | 4 corrected | 60.01 | 2.5173 / 3.3881 / 5.0107 | 30.19 / 29.93 / 29.52 |

Eight Euler calls use shift 2. Four corrected calls use shift 1.25
and c=.55. In the 500 W matched pair 0028 and 0029 both compact
models received just over 13,600 updates apiece. 0030 and 0031
are another seed on the 400 W cards. The latter saw 23.5% fewer
compact batches than 0030.

**Keep the short RF stage for the large upscaler.** Both seeds
confirm the patch-quality result. Use eight Euler calls for higher
fidelity or four corrected calls for more texture variation. The short
chain has a substantial tiny-model penalty around .48–.50 patch FID
even in the matched pair.

The [five-output estimate](../../research/ar11_ayvae/log.md#cost-with-both-translators)
using 0029 and the five-minute snapshots of 0020 / 0022 is 130.02
GPU minutes, saving 45.8% from the initial 240.06. The critical
path drops from 90 to 65 training minutes with four cards. Include
the translator quality costs above. This is measured stage accounting,
excluding warmup, preparation, evaluation and production overhead.

The [local family converter](../../scripts/analysis/ar11_ayvae/family_bundle.py)
stores each three-model set in one 76.53 MiB file after folding.
The independent networks total 40.10M bf16 parameters and share
a single copy of the normalization statistics. The loader can switch
among all three or materialize a single effort. The conversion and
individual path reloads pass exact tensor and output checks on GPU
against the converted networks.

### 2026-12-15 follow-up on DMD length

On the same Axis v1 1k, raw, one-step, T1, no HFF comparison as
round 7, the [five-minute snapshots](../../research/ar11_ayvae/log.md#shorter-distribution-matching)
give better patch FID than the final DMD models. The 0025 paired run
reaches 3.6937 after five minutes vs 3.8313 after 30, with 29.83 vs
29.84 dB. The continued regression control scores 4.1217 and 4.0949
respectively. Whole FID on 0025 is 2.931 vs 2.881, and ΔE is 2.070
vs 2.034. These are snapshots of a longer schedule. The five-minute
result applies to the independently trained 0015 starting point.

### Comparing five-output recipes from measured checkpoints

The [recipe calculator](../../scripts/analysis/ar11_ayvae/recipes.py)
counts each shared training ancestor once and uses the latest
checkpoint needed from it. Its ideal elapsed time assumes enough
cards for parallel branches. Shared data preparation, warmup and
benchmarking are excluded. The optional JSON output also gives
each source, model setting, quality change from the baseline,
teacher call bounds and times. Use complete Axis v1 1k results.
The default table shows patch FID in full, medium, tiny, Qwen,
FLUX.2 order. The examples below use raw one-step weights, T1,
seed 0, no HFF, and the same 0009 / 0013 / 0015 / 0020 / 0022
reference as above.

```bash
python -I scripts/analysis/ar11_ayvae/recipes.py \
    --recipe early 0009 0013 0015 0020/early_05 0022/early_05 \
    --recipe separate_dmd 0009 0013 0025/early_05 0020/early_05 0022/early_05 \
    --recipe shared_targets 0029:100 0029:20 0029:5 0020/early_05 0022/early_05
```

## 2026-12-15 · Sharing parameters and sharing teacher calls

[Round 9](../../research/ar11_ayvae/log.md#round-9-results)
trains the three widths simultaneously on each four-call
teacher sample. Same 60 GPU minutes as 0029, including 0000.
Axis v1 1k, raw one-step, T1, seed 0, no HFF. Last column
shows actual converted model storage with bf16 parameters,
including the normalization statistics.

| Strategy | Full / medium / tiny patch FID ↓ | MiB |
|---|---|---:|
| 0029 short intermediate teacher | 2.4876 / 3.2083 / 4.6419 | 76.53 |
| 0032 all prefixes shared | 2.5134 / 4.1387 / 6.9076 | 62.28 |
| 0033 shared block weights | 2.5082 / 4.0509 / 6.7804 | 65.64 |
| 0034 independent pruned | 2.4857 / 4.1043 / 7.8355 | 76.53 |
| 0035 independent scratch | 2.4643 / 5.3111 / 7.7816 | 76.53 |

The largest storage saving is 18.6%. At fixed cost 0029 remains
better on both compact outputs. The independent controls also
struggle with the slower four-call targets. There are 13,616
compact updates in 0029 vs 4,912 in 0033. On 400 W cards,
initializing with a pruned width and depth prefix improves the
9.89M path by 1.21 patch FID despite 23% fewer updates. The
2.65M path shows no such advantage. Retest pruning with the
one-call teacher before relying on it in the pipeline.

## 2026-12-15 · Two-call translation without an RF training stage

The [calibrated output projections](../../research/ar11_ayvae/log.md#translator-distillation-by-fitting-the-output)
use the final full-frame translator weights. Fit on 12 4KLSDB
training images with two noise draws and select on four more.
Run the entire source encoder on full frames. Use a 3×3 linear
map of initial noise and two velocities for Qwen, and channelwise
coefficients for FLUX.2. The second velocity is at .5 and .6
respectively. Both start at sigma one.

Axis v1 1k, 1024² RGB, raw Steppe weights, T1, seed 0, no HFF.
The [RGB references](../../research/ar11_ayvae/log.md#translator-controls-without-steppe-training)
decode the source and encode it with AyVAE before the common
Ay high decoder. No diffusion sampler on those rows. Timing
covers the mapping to Ay codes only. Different 5090 cards.

| Method | Qwen patch FID / PSNR | FLUX.2 patch FID / PSNR | Qwen / FLUX.2 ms |
|---|---|---|---|
| Via RGB | 1.4462 / 35.82 | .8342 / 36.43 | 240.40 / 119.50 |
| Full RF 0020 / 0022, one call | .8141 / 33.31 | .7252 / 34.37 | 7.90 / 9.80 |
| Five-minute RF, one call | .8371 / 33.23 | .7651 / 34.15 | 7.82 / 9.73 |
| Projections on 0016 / 0019, two calls | .8381 / 33.28 | .7261 / 34.27 | 14.52 / 16.63 |

The two-call recipe with 0029 costs 120.91 GPU minutes, including
.89 of calibration. That saves 49.6% over the 240.06-minute
reference. Ideal elapsed time after parallelization is 60.45
minutes. Use the short one-step RF route when reducing latency
matters more than the extra nine GPU minutes. The RGB references
preserve more fidelity and show why patch FID alone is insufficient.

```bash
python -I scripts/analysis/ar11_ayvae/recipes.py \
    --recipe projection 0029:100 0029:20 0029:5 0016/readout2 0019/readout2
```

## 2026-12-15 · Distillation length by student size

[Round 10](../../research/ar11_ayvae/log.md#round-10-results)
refines both compact students at once with the frozen one-call
parent as a regression target. In the DMD runs, add the score
difference from the original 0000 flow and a separately trained
synthetic score per student. Each step uses one synthetic update
for each smaller network. No score model at inference. Axis v1
1k, raw one-step weights, T1, seed 0, no HFF. Pairs are medium /
tiny. The unmodified large model is 0028, patch FID 2.5551.

| Run | Three sizes, GPU min | Patch FID ↓ | FID ↓ | PSNR ↑ |
|---|---:|---|---|---|
| 0028 | 60 | 3.2506 / 4.6610 | 2.310 / 3.272 | 30.25 / 29.83 |
| 0036 regression 5 min | 65 | 3.2265 / 4.6220 | 2.322 / 3.266 | 30.26 / 29.81 |
| 0037 DMD 5 min | 65 | 2.8710 / 4.3889 | 2.399 / 3.617 | 29.99 / 29.27 |
| 0036 regression 30 min | 90 | 3.2006 / 4.5459 | 2.255 / 3.193 | 30.28 / 29.86 |
| 0037 DMD 30 min | 90 | 2.9463 / 4.2661 | 2.276 / 3.203 | 30.13 / 29.72 |

The 0029 pair shows the same pattern. Five minutes of 0039
reach 2.8900 / 4.3991 vs 3.1673 / 4.5880 for regression. The
30-minute comparison is 2.9860 / 4.3108 vs 3.1468 / 4.5618.
The tiny path loses 1.48 dB at two minutes against its parent.
The early regression and DMD checkpoints have had no decay.
Avoid relying on a two-minute tiny checkpoint for now.

## 2026-12-15 · Input fitting and short DMD color drift

[Input alignment](../../research/ar11_ayvae/log.md#round-11-results)
estimates a 1×1 projection to the upscaler's expected source,
then folds it into the input convolution with an exact padding
correction. Keep random projection initialization for now. On
full Axis v1 1k, raw, 30 Euler steps at shift 2, T1, no HFF,
matched Qwen runs give .8040 fitted vs .8065 random patch FID
and 33.28 dB for both. Packed FLUX.2 gives .7284 vs .7299
and 34.33 vs 34.36 dB. At five minutes and four corrected
calls the Qwen comparison is 1.4446 vs 1.4876 and packed
FLUX.2 1.8402 vs 1.8387. Starting Qwen transfer from the
distilled upscaler also gives a similar final result.

The [early DMD offset test](../../research/ar11_ayvae/log.md#round-10-follow-up--a-32-value-color-correction)
fits one constant per Ay channel on 96 training pairs. For
the two-minute tiny checkpoint 0039 it recovers 28.11 to
29.17 dB and improves ΔE from 2.574 to 2.231. Patch FID
moves from 4.6505 to 4.5463. The other two-minute run 0037
improves from 28.52 to 29.39 dB but loses .058 patch FID.
Same Axis v1 1k, raw one-step, T1, no HFF. The fit and 32
held-out checks took 127–139 CPU seconds per checkpoint.

## 2026-12-15 · Which weights to tune and how to represent FLUX.2

[Crossed comparison](../../research/ar11_ayvae/log.md#round-13-results)
on Axis v1 1k. Raw final weights, 30 Euler calls at shift 2,
T1, seed 0, no HFF. All methods transfer from 0000 for 30 minutes.
For Qwen, train the complete translator when quality is the
priority. Boundaries include the source encoder, input
convolution, output modulation and output projection.

| Qwen tuning | M updated | Updates | Patch FID ↓ | PSNR ↑ | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Full 0016 | 47.68 | 10,692 | .8065 | 33.28 | 15.36 |
| Boundaries 0017 | 11.62 | 18,172 | 2.4754 | 30.26 | 11.12 |
| Plus feed-forward 0048 | 25.98 | 12,052 | .8346 | 33.20 | 14.04 |
| Plus first four blocks 0049 | 23.51 | 14,740 | .9109 | 32.84 | 12.52 |

Feed-forward and boundary updates are a reasonable memory
compromise. Actual inference size stays at 47.68M in all four
cases. The throughput gain has yet to produce a better result
at a fixed training time.

For matching 1024² images Qwen maps 64² to 128². FLUX.2 already
has 128² latents. Packing non-overlapping 2×2 groups at the
input lets it reuse a 64² → 128² encoder. Keeping the original
grid and removing the shuffle is equally viable.

| FLUX.2 layout | GPU 1 patch FID | GPU 2 patch FID | Mean | Mean PSNR | Mean single-call ms |
|---|---:|---:|---:|---:|---:|
| Packed 0018 / 0050 | .7299 | .6935 | .7117 | 34.48 | 8.66 |
| Same grid 0051 / 0019 | .7441 | .6809 | .7125 | 34.43 | 9.70 |

This reverses the earlier apparent quality ranking after the
card swap. Prefer packing for short inference or joint models.
The native grid stores 43.58M vs 47.90M. Each mean is over the
two separately evaluated models, sharing a seed. Inference times
exclude VAE work and include one source encoding per trajectory.

## 2026-12-15 · Visual check against RGB bilinear

The [eight-class gallery](../../scripts/analysis/ar11_ayvae/axis_examples.py)
keeps the original noise draw and runs the same upscaler as
the 2.3476 patch FID result. Use the resulting local `index.html`
to compare at native resolution. One photo per class, selected
from the low-resolution sources. Each uses the 512² pixel input
or its corresponding Ay code. The optional [bilinear evaluation](../../scripts/analysis/ar11_ayvae/bilinear.py)
runs the same reference on the full Axis v1 1k dataset.

| Method | Patch FID ↓ | FID ↓ | PSNR ↑ |
|---|---:|---:|---:|
| Direct RGB bilinear 2× | 7.3821 | 1.658 | 32.52 |
| 0000, raw, corrected 4, shift 1.25, c=.55, T1, no HFF | 2.3476 | 1.681 | 30.22 |

Finer hair and sharper wheel spokes illustrate the texture
improvement. The shapes of sand ripples, repeated window edges
and chip markings also show where the output differs from the
original. The higher PSNR of direct RGB bilinear is consistent
with the tradeoff. This differs from the phase's standard
bicubic baseline, which decodes the low-resolution Ay code first.

## 2026-12-15 · The start of selective training

The [five-minute Qwen comparison](../../research/ar11_ayvae/log.md#can-selective-tuning-save-the-first-few-minutes)
gives an exception to the 30-minute ranking. On the same GPU
and Axis v1 1k, raw early weights, four corrected Euler calls
at shift 1.25, c=.55, T1, no HFF, 0048 gets 1.3321 patch FID
and 31.42 dB vs 1.4876 and 31.01 dB for 0016. Both are still
well behind the full training endpoint. A five-minute selective
start followed by full tuning is a candidate for testing.

## 2026-12-15 · A candidate size ladder for the next machine

The [geometry check](../../research/ar11_ayvae/log.md#production-size-geometry-check)
counts the same RGB architecture as 0029, using meta tensors
only. Depth counts complete transformer blocks. All sizes use
64-dimensional heads and 4× MLP widths. Source width is the
width used in the low-resolution encoder. All numbers are for
32-channel RGB with no HFF.

| Model | Width × depth | Source / time widths | Training M | Fixed one-step M | Forward work at 1024² |
|---|---|---|---:|---:|---:|
| Measured full architecture | 384 × 12 | 384 / 512 | 47.57 | 32.59 | 0.82 TFLOP |
| Large candidate | 1152 × 24 | 640 / 512 | 501.47 | 414.79 | 12.96 TFLOP |
| Medium candidate | 576 × 16 | 320 / 512 | 101.55 | 72.19 | 2.22 TFLOP |
| Small candidate | 256 × 14 | 192 / 256 | 19.91 | 14.12 | 0.41 TFLOP |

All smaller parameter shapes can be extracted from the large
candidate. Under these dimensions the student paths cost about
17% and 3% of the full forward arithmetic. The smaller research
models use about 21% and 6%. Shared one-call teacher targets
look promising at either scale. No large weights were trained
or allocated. The fixed export assumes a single condition and
sigma. Test HFF, guidance, alpha handling and true GPU latency
separately before production.

```bash
python -I scripts/analysis/ar11_ayvae/sizing.py
```

## 2026-12-15 · One shared translator saves compute at a quality cost

[Round 12](../../research/ar11_ayvae/log.md#round-12-results)
trained both translations in one model by alternating batches,
using separate input projections and task offsets. Adding the
upscaler as a third task also hurt its patch FID, from 2.3533
to 2.7237 with a warm start on 0000, or 3.6232 from scratch.
Those scores use Axis v1 1k, raw weights, 30 Euler calls,
shift 2, T1, seed 0, no HFF. Each task sees fewer examples
than with a dedicated model.

For the whole recipe, keep 0029 for the three one-step
upscalers. Use the same Axis protocol and
[fitted two-call outputs](../../research/ar11_ayvae/log.md#two-calls-with-a-shared-translator)
for each translator at T1. The last row uses a single T0 call
fit to real paired Ay codes. Cells give patch FID / PSNR.
FLUX.2 uses a packed source for the shared models and a native
grid for the separate models.

| Translator training | GPU min for all five | Qwen | FLUX.2 |
|---|---:|---:|---:|
| Separate, 0016 and 0019 | 120.91 | .8381 / 33.28 | .7261 / 34.27 |
| Shared, 0044 from 0000 | 90.71 | 1.0013 / 32.63 | 1.0136 / 33.01 |
| Shared, 0046 from scratch | 90.69 | .9880 / 32.80 | 1.1570 / 32.00 |
| Separate, one deterministic call | 120.71 | 1.7343 / 34.28 | .8328 / 35.04 |

Keep separate transfers for quality. Sharing releases one GPU
for other work. These paths all take about 60 minutes with
ideal parallel placement, including calibration and excluding
startup and evaluation. Deterministic outputs are more faithful
to pixels and color, especially for FLUX.2, but Qwen loses a
lot of fine detail by the patch metric.

## 2026-12-15 · What changes with 500M parameters?

The [operation estimate](../../research/ar11_ayvae/log.md#cost-projection-at-fixed-image-counts)
uses recorded AR11 image counts for both architectures and
includes teacher trajectories and student gradients. At the
candidate 501M / 102M / 20M dimensions the original five-output
chain needs an estimated 13.36 EFLOP of transformer and source
encoder arithmetic, versus 6.27 EFLOP with 0029 and the two
separately fitted two-call translators, a 53% reduction.
This is a fixed-exposure comparison on clean 1024² RGB without
HFF. It omits VAE, optimizer and evaluation costs. The production
training lengths, quality and elapsed time remain unknown.

At one call, the expected arithmetic saved by packing FLUX.2
falls from 13.7% on the research model to 2.7% on the largest
candidate. The source encoder becomes a smaller share of the
forward pass. Keep the native grid as a production control.

## 2026-12-15 · Pruning after a short RF pass

[Round 14](../../research/ar11_ayvae/log.md#round-14-results)
changes the compact recipe. Use the one-step 0028 checkpoint
at five minutes as the full output. Use its structured prefixes
to initialize the velocity students and share its targets for
25 minutes at .0017. For better texture spend another five
minutes on paired distribution matching. The two score
estimators start from 0000. All numbers below use Axis v1 1k,
raw weights, one call, seed 0, T1, no HFF. Each pair is
9.89M / 2.65M. GPU minutes cover all three upscalers including
the pretrain, excluding translators.

| Model | GPU min | Patch FID | Whole-image FID | PSNR |
|---|---:|---|---|---|
| 0009 → 0013 / 0015 | 120 | 3.0809 / 4.1622 | 2.215 / 2.929 | 30.31 / 29.95 |
| 0052 scratch, paired only | 60 | 3.2173 / 4.5923 | 2.351 / 3.317 | 30.26 / 29.84 |
| 0053 pruned, paired only | 60 | 3.0886 / 4.5393 | 2.249 / 3.240 | 30.29 / 29.82 |
| 0052 scratch with five minutes of paired DMD | 65 | 2.8858 / 4.1442 | 2.349 / 3.341 | 30.16 / 29.72 |
| 0053 pruned with five minutes of paired DMD | 65 | 2.7983 / 4.1085 | 2.242 / 3.244 | 30.16 / 29.71 |

Pruning helps the medium model at equal training exposure.
The tiny gain is uncertain. Adding paired DMD accounts for
most of the patch improvement and costs about .1 dB. The
full one-call model scores 2.5551 vs 2.5051 for 0009. Keep
the [final recipe](ar11_recipe.md) for all five models.
The measured totals for 0053 are 125.93 GPU minutes with
fitted two-call translators and 135.04 with five minutes
of RF per translator. Single-call model times at batch
one on one 5090 are 7.84, 3.34 and 1.96 ms, excluding VAE.

## 2026-12-15 · Comparing all three sizes visually

The [six-way viewer](../../scripts/analysis/ar11_ayvae/axis_variants.py)
adds the one-call 0053 family to the four-call 0000, bilinear and
original images. Select either side on the same eight Axis photos.
The [full class breakdown](../../research/ar11_ayvae/log.md#which-axis-categories-are-affected-by-downsizing)
finds that both patch FID and PSNR consistently favor the larger
one-call paths within each class. Relative to the full 0053 model,
the tiny path loses most PSNR on robotics and vehicles, 1.17
and .98 dB respectively. The medium path retains much closer
whole-image fidelity. Comparing 0053 medium with the four-call
base, PSNR increases on 508 out of 1,000 images with a mean
difference of −.062 dB. All use T1, seed 0, raw weights, no HFF.

The [luma spectrum check](../../scripts/analysis/ar11_ayvae/axis_spectra.py)
uses the same lossless gallery images. In the finest band,
3/8 to 1/2 cycles per output pixel, 0000 gives .997 times
the original power and .150 correlation to the actual high
frequencies. The three 0053 paths give .927 / .910 / .994
power and .158 / .142 / .110 correlation. Bilinear gives .012
power and .089 correlation. With only eight images these
numbers illustrate how a realistic level of fine texture can
coexist with poor alignment to the original.

## 2026-12-15 · Final translator comparison

[Round 15](../../research/ar11_ayvae/log.md#round-15-results)
compares prediction of paired Ay codes against generative RF.
All sources and targets depict the same 1024² image. The
teacher and direct networks start from 0000. Each fine-tune
takes 30 GPU minutes. The full RF students then use 30 more
minutes each. Fitting linear outputs takes seconds and uses
only 4KLSDB. See the [zero-noise controls](../../research/ar11_ayvae/log.md#zero-noise-controls)
and [covariance correction](../../research/ar11_ayvae/log.md#covariance-correction-depends-on-the-source).

Axis v1 1k, raw, seed 0, no HFF. T1 uses unit noise. T0
starts from zero. The two-call teacher fit targets a 30-step
Euler trajectory at shift 2. The two-call T0 fit targets the
original Ay posterior mean. Direct and RF take one Euler call.
Native decode and decode → Ay encode have no sampler. Each
pair is Qwen Image 2.1 / FLUX.2 small on its native grid.

| Method | Calls | Patch FID ↓ | Whole FID ↓ | PSNR ↑ | ΔE ↓ |
|---|---:|---|---|---|---|
| Native source decoder | — | 2.4406 / .6808 | .595 / .780 | 35.84 / 36.53 | 1.054 / 1.123 |
| Native RGB → Ay encode | — | 1.4462 / .8342 | .707 / .911 | 35.82 / 36.43 | 1.103 / 1.131 |
| 0016 / 0019 fit to teacher, T1 | 2 | .8381 / .7261 | 1.197 / 2.006 | 33.28 / 34.27 | 1.456 / 1.880 |
| 0016 / 0019 fit to Ay codes, T0 | 2 | 1.6078 / .7572 | .920 / 1.404 | 34.54 / 35.23 | 1.231 / 1.490 |
| 0020 / 0022 RF, T1 at 5 min | 1 | .8371 / .7651 | 1.224 / 2.194 | 33.23 / 34.15 | 1.473 / 1.927 |
| 0020 / 0022 RF, T1 final | 1 | .8141 / .7252 | 1.162 / 2.020 | 33.31 / 34.37 | 1.450 / 1.829 |
| 0020 / 0022 RF, T0 final | 1 | 1.6165 / .7553 | .952 / 1.471 | 34.44 / 35.19 | 1.249 / 1.586 |
| 0056 / 0058 direct MSE, T0 | 1 | 1.8108 / .8186 | 1.068 / 1.128 | 34.29 / 35.93 | 1.266 / 1.189 |
| 0056 / 0058 + covariance fit, T0 | 1 | 2.2175 / .7740 | 1.132 / 1.209 | 34.13 / 35.79 | 1.322 / 1.233 |
| 0057 / 0059 MSE + amplitude, T0 | 1 | 2.0187 / .8376 | 1.026 / 1.229 | 34.31 / 35.77 | 1.266 / 1.222 |

**Qwen benefits from noise for texture.** Direct MSE loses
.997 patch FID to T1 RF and gains .97 dB. Local Fourier
amplitude supervision reduces residual covariance error but
worsens patch FID. For a fidelity option on the same tuned
model, calibrate a second two-call projection at T0.

**FLUX.2 can skip RF.** A direct one-call predictor gains
.75 dB even over T0 RF. The optional linear correction on
0058 fits a 32 × 32 matrix and bias to match residual channel
covariance. It reaches .7740 patch FID at 35.79 dB vs short
RF .7651 at 34.15 dB. The correction takes 10 seconds to
fit. FLUX.2 amplitude training saw 22% fewer examples, so
the effect of that loss is unresolved. The direct result
uses the native 128² grid. No prediction of its performance
with packing follows from the flow-model grid comparison.

## 2026-12-15 · Fine detail on all 1,000 photos

The [full-set check](../../research/ar11_ayvae/log.md#fine-detail-on-the-full-axis-set)
extends the eight examples. On Axis v1 1k, raw weights, T1,
seed 0, no HFF, the finest band (3/8 to 1/2 cycles per output
pixel) has 1.134× the original luma power with four corrected
calls on 0000 at shift 1.25 and correction .55. The 0053
one-call models have 1.105× / 1.107× / 1.158× power from
largest to smallest. Bilinear has .009×. Correlations with
the actual high frequencies are .084 on 0000, .088 / .079 /
.062 on 0053 and .096 on bilinear. Texture can look sharper
even where the model has little information about the exact
detail. The tiny path loses the most alignment. All five
methods reproduced each saved gallery image pixel for pixel.

[Class and paired comparisons](../../research/ar11_ayvae/log.md#paired-image-checks-at-close)
confirm lower patch FID and lower average PSNR than bilinear
for all four models in every category. Comparing 0053 with
0029 at one call and T1, 0053 tiny improves patch FID within
each category and PSNR on 852 images. The 0053 full path
improves PSNR on every image and patch FID in seven categories,
while its pooled patch FID is .067 higher. In the 2.65M DMD
control, keeping the paired teacher term (0026 vs 0027) gives
higher PSNR on 992 images and .090 higher pooled patch FID.
These comparisons help interpret the choice of a paired loss.

## 2026-12-15 · Final export and cost checks

The [reloaded exports](../../research/ar11_ayvae/log.md#export-verification-on-the-full-benchmark)
were scored on all 1,000 Axis v1 images. Raw bf16, no HFF,
one call at shift 1, seed 0. T1 0053 changes from 2.5551 /
2.7983 / 4.1085 patch FID to 2.5567 / 2.7961 / 4.1103 in a
76.53 MiB three-effort file. T0 direct 0058 changes from .8186
to .8188 at 54.63 MiB. This check covers the original direct
output. Its optional covariance adjustment is fitted separately.
The largest PSNR change is below .003 dB. Fixed-time conversion
needs revision for variable conditions or multiple times.

The [audit](../../scripts/analysis/ar11_ayvae/verify.py)
covers the 60 completed trials, 102 canonical model scores and
four references. The 0053 recipe with two fitted calls for
each translator takes 125.93 GPU minutes including calibration,
with 85,296 training teacher image calls and 2,328 fitting calls.
The long one-call reference takes 240.06 minutes and 457,424
teacher calls. The ideal parallel times are 65.03 vs 90.03
minutes. In the fixed-image arithmetic comparison the two
recipes require 436.1 vs 862.7 PFLOP at the measured sizes
and 6.61 vs 13.36 EFLOP at the proposed larger sizes. See the
[scope of this estimate](../../research/ar11_ayvae/log.md#cost-projection-at-fixed-image-counts)
and [memory caveat](../../research/ar11_ayvae/log.md#production-memory-at-the-five-minute-dmd-stage).
