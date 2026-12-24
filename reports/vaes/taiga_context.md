# Taiga · from a direct decoder to a few prediction steps

2026-12-23 · AR12 rounds 10–12 · RTX 5090

**The same training choices worked on both encoders. Their value
depended on the effort level.** A penalty on periodic error removed
most of the color grid in a direct decoder. A small discriminator on
DINOv2 tokens improved the four-call models. Training a separate
one-call decoder was more effective than simply running a High model
for one call. At Medium, H3 benefited much more than FLUX.2 from
replacing the direct network with a one-call predictor.

[Earlier objectives](taiga_objectives.md) ·
[Experiment log](../../research/ar12_taiga/log.md) ·
[All measurements](../../research/ar12_taiga/results.json) ·
[Paired comparisons](../../research/ar12_taiga/paired.json)

## What to compare

Axis v1 1k, all 1,000 images at 1024². Use the frozen native posterior
mean, seed 917, no HFF. Patch FID uses the 16,000 non-overlapping
256² patches. Whole FID uses full images. PSNR averages per-image
dB. All three operate on byte-rounded RGB. Use raw BF16 decoder
weights from the linked runs. Direct networks are deterministic.
One-call and multistep models use unit noise.

Times are batch-one synchronized medians of 31 frames after six warmups,
starting with FP32 GPU means and ending with floating RGB. They include
noise and all decoder work. Captured paths copy the inputs and return
independent outputs. The tables distinguish eager inference from
optimized CUDA graphs. These are validation results after repeated
selection. Local standard errors keep the 16 patches from each image
together. They do not include training seed or model selection uncertainty.

| Encoder | Eager reference | Patch FID | Whole FID | PSNR | ms |
|---|---|---:|---:|---:|---:|
| H3 | Native image VAE | 2.4689 | 4.367 | 29.78 | 46.27 |
| FLUX.2 | Native Klein 4B | 0.7140 | 0.715 | 36.57 | 172.96 |
| H3 | Steppe base → Ay High | 1.5839 | 3.099 | 29.95 | 218.70 |
| FLUX.2 | Steppe 502M quality EMA → Ay High | 0.5120 | 0.971 | 36.09 | 668.47 |

The two Steppe references use four calls. The
[inventory](../../research/ar12_taiga/references.md) gives exact
weights and revisions.

## Direct models can hide periodic color errors

Start at 0044/45 from the
[earlier paired comparisons](taiga_objectives.md).
Train 50 more minutes per model on a mixture of 4KLSDB, ReLAION,
Danbooru and Prism with multiscale frames, 512² crops on the
base photos, and at most 1,048,576 supervised pixels per update.
Use a common LR of 4e−5 and warm up over 256 updates.

In [0070/71](../../research/ar12_taiga/runs/run_0070.py) group
signed RGB residuals by their position within the encoder cell, 16×16
for H3 and 8×8 for FLUX.2. Average over the batch and all cells,
subtract the per-channel DC component and minimize the mean absolute
remaining error. Apply this [penalty](../../research/ar12_taiga/jitter_v1.py)
at the same 0.25 weight as the perceptual loss before jitter.
The diagnostic reports RMS luma error across a 16×16 grid on the
full validation set, in 0–255 levels. Optimized graphs throughout.

| Encoder | Run | Change | Patch FID | Phase RMS | PSNR | ms |
|---|---|---|---:|---:|---:|---:|
| H3 | 0068 | Continuation | 2.0461 | 1.188 | 30.116 | 4.82 |
| H3 | 0070 | Phase penalty | 2.0470 | 0.216 | 30.110 | 4.82 |
| H3 | 0072 | Penalty, DINO weight 0.4 | 2.0206 | 0.212 | 30.054 | 4.82 |
| FLUX.2 | 0069 | Continuation | 0.5455 | 0.828 | 35.883 | 4.78 |
| FLUX.2 | 0071 | Phase penalty | 0.5435 | 0.234 | 35.861 | 4.77 |
| FLUX.2 | 0073 | Penalty, DINO weight 0.4 | 0.5440 | 0.207 | 35.831 | 4.77 |

The penalty reduces the systematic phase error by 82% and 72%.
Patch FID changes by +0.0010 ± 0.0065 and −0.0020 ± 0.0026,
respectively, with uncertainty given as one paired SE. Doubling the
moment weight from 0.2 to 0.4 helps patch FID on H3 alone and costs
PSNR on both. Keep the phase penalty and check it independently of
perceptual quality.

## Choosing a Medium architecture

[0084–91](../../research/ar12_taiga/log.md#round-12-results)
each add one hour of mixed training. Direct variants start at
0070/71. Add a 320-channel spatial conditioning path from the
source translator, with zero initial output, then test twice
the trunk width and depth against the same start. The one-call
variants start at the jointly trained 0032/33. The extended
variant adds 64 transformer features and the native means to
the WiT readout via initially zero input weights. Use optimized
graphs for the table.

| Encoder | Run | Decoder | Patch FID | Whole FID | PSNR | ms |
|---|---|---|---:|---:|---:|---:|
| H3 | 0088 | Direct, spatial | 1.9204 | 3.678 | 30.250 | 5.50 |
| H3 | 0090 | Direct, wider | 1.9136 | 3.614 | 30.318 | 17.43 |
| H3 | 0084 | One call | 1.3242 | 2.590 | 31.085 | 22.85 |
| H3 | 0086 | One call, extended | 1.3179 | 2.590 | 31.093 | 21.96 |
| FLUX.2 | 0089 | Direct, spatial | 0.5241 | 1.086 | 36.014 | 5.47 |
| FLUX.2 | 0091 | Direct, wider | 0.5303 | 1.097 | 36.038 | 18.22 |
| FLUX.2 | 0085 | One call | 0.5182 | 0.997 | 36.010 | 22.49 |
| FLUX.2 | 0087 | One call, extended | 0.5145 | 0.993 | 36.077 | 21.90 |

The wider direct model takes more than three times as long as
the 19M version. It improves PSNR on both sources, but patch FID
changes by −0.0068 ± 0.0085 on H3 and +0.0062 ± 0.0024 on FLUX.2.
The extended readout on the one-call variant gains 0.008/0.067 dB
over its paired control. It beats native H3 on PSNR on 99.5% of
frames, native FLUX.2 on 19.3%. Its patch FID is lower than both
stock decoders. On FLUX.2 the small direct model is particularly
attractive when latency matters. Its patch FID is within 0.010
of the one-call model at roughly a quarter of the cost.

## An adversarial term on the same DINOv2 features

[0076–83](../../research/ar12_taiga/log.md#round-11-results)
use the four-call predictor, shift 1.25 and correction 0.55.
Train the RGB readout and differentiate through the last call.
In the first three pairs, continue 0056/57 for one hour with
LR 4e−6. The [additional critic](../../research/ar12_taiga/token_v1.py)
consumes the 16×16 grid from the four frozen DINOv2-S depths used
for moment matching. Its generator weight is 0.0035, relative to
0.01 for the VGG critics. The native skip is a separate arm.
The last pair starts the first RGB stage from the larger velocity
models 0058/59. These four comparisons use eager inference.

| Encoder | Run | Predictor and loss | Patch FID | Whole FID | PSNR | ms |
|---|---|---|---:|---:|---:|---:|
| H3 | 0076 | 103M control | 1.2223 | 2.536 | 31.093 | 206.20 |
| H3 | 0078 | 103M token critic | 1.1600 | 2.555 | 31.022 | 195.43 |
| H3 | 0080 | 103M native skip | 1.2189 | 2.531 | 31.097 | 197.66 |
| H3 | 0082 | 502M first RGB stage | 1.3387 | 2.951 | 30.656 | 555.82 |
| FLUX.2 | 0077 | 103M control | 0.4231 | 0.939 | 36.564 | 203.92 |
| FLUX.2 | 0079 | 103M token critic | 0.4047 | 0.937 | 36.503 | 196.09 |
| FLUX.2 | 0081 | 103M native skip | 0.4205 | 0.937 | 36.576 | 195.83 |
| FLUX.2 | 0083 | 502M first RGB stage | 0.3935 | 0.712 | 36.865 | 599.34 |

The token critic reduces patch FID by 5.1% and 4.3%, with a PSNR
cost of 0.072 and 0.061 dB. The larger predictor already beats
0079 on both quality metrics for FLUX.2. The H3 large model also
uses a FLUX.2 donor, so the H3 comparison mixes capacity, pretraining
and calibration changes.

## Calibrating two calls

The [fit](../../scripts/analysis/ar12_taiga/fit_schedule.py) uses
64 training crops and validates the trajectory on another 32.
Pair the initial noise and approximate the four-call result in
standardized latent coordinates. With shift `s` and correction
`c`, the two-call result is the first Euler estimate plus the
velocity difference scaled by `s(1+cs)/(1+s)`. This gives one
least-squares fit per shift. All five tested checkpoints favored
the second evaluation at time 0.4, corresponding to shift 2/3.
The fitted corrections for 0078/79 round to 0.77.

| Encoder | Run | Optimized graph | Patch FID | PSNR | ms |
|---|---|---|---:|---:|---:|
| H3 | 0078 | Four calls | 1.1607 | 31.024 | 123.73 |
| H3 | 0078 | Two, original | 1.3148 | 30.562 | 91.52 |
| H3 | 0078 | Two, fitted | 1.2931 | 30.712 | 92.40 |
| H3 | 0078 | One | 1.9924 | 29.721 | 75.69 |
| FLUX.2 | 0079 | Four calls | 0.4044 | 36.502 | 123.15 |
| FLUX.2 | 0079 | Two, original | 0.4398 | 36.188 | 91.54 |
| FLUX.2 | 0079 | Two, fitted | 0.4197 | 36.340 | 98.27 |
| FLUX.2 | 0079 | One | 0.5243 | 35.127 | 75.07 |

The fit increases PSNR on 98.6%/98.5% of Axis images over simply
changing the call count to two. Both approaches still use the
large RGB readout. For a tight budget, prioritize training for
the intended number of calls and choosing the readout for that
budget. A single call on the four-call High checkpoint loses
1.30/1.38 dB and costs more than three times as much as the
dedicated one-call network in 0086/87.

## 2026-12-23 update · what tiling must preserve

The [conditioning test](../../scripts/analysis/ar12_taiga/ablate_context.py)
uses 128 separate 4KLSDB photos, with the same local 256² latent
region and the same sampling noise under each condition. Evaluate
the middle 192² of the reconstruction against true floating RGB.
Use raw BF16 weights on CPU, no HFF, seed 81814 and unit noise when
applicable. Replace full-frame conditioning with the central 512²
or 256² region. Negative values are losses in dB relative to the
full context comparator in that row.

| Encoder | Run | Decoder | Full PSNR | Δ 512² | Δ 256² | 256² paired SE |
|---|---|---|---:|---:|---:|---:|
| H3 | 0060 | Direct progressive Low | 28.22 | +0.026 | +0.031 | 0.017 |
| H3 | 0088 | Direct spatial Medium | 29.81 | +0.004 | −0.017 | 0.007 |
| H3 | 0086 | One-call Medium | 30.57 | +0.008 | −0.131 | 0.010 |
| H3 | 0078 | Four-call High | 30.45 | −0.009 | −0.321 | 0.025 |
| FLUX.2 | 0067 | Direct 8× Low | 29.67 | −3.374 | −5.499 | 0.323 |
| FLUX.2 | 0089 | Direct spatial Medium | 35.21 | −6.631 | −9.798 | 0.394 |
| FLUX.2 | 0087 | One-call Medium | 35.22 | −6.421 | −9.452 | 0.399 |
| FLUX.2 | 0079 | Four-call High | 35.68 | −6.776 | −9.901 | 0.403 |

Every tested FLUX.2 decoder lost PSNR on all 128 photos when its
conditioning frame shrank to 256². In 0089, the mean channel error
increased from 0.35 to 10.84 levels. Restricting only the pooled
descriptor cost 9.15 dB, and restricting only the spatial path cost
0.82 dB. The effects interact. Replacing the spatial features by
their global mean also cost 0.44 dB on 0088 and 0.55 dB on 0089.

Compute the full-frame pooled features and normalized stride-16 map
once, then share them across all tiles. This preserves the spatial
information in both encoders and avoids the large color errors on
FLUX.2. See the [tiled inference guide](../../docs/pipelines/taiga.md)
and the [complete comparison](../../research/ar12_taiga/log.md#shrinking-the-conditioning-frame).

## 2026-12-24 update · Training with a shorter sampler or a wider crop

**Starting from four trained calls, fine-tune for two.** Simply
shortening inference on 0078/79 gave patch FID 1.2931 and 0.4197.
After an hour of training for that schedule, the two-call pair
reaches 1.1151 and 0.4020. The two schedules give nearly identical
patch FID at equal training time.

All three pairs start from raw 0078/79 and share seed 63517,
a one-hour clock, peak LR 3e−6 and four 256² base photo crops
per update. Other training sizes fit within 262,144 supervised
pixels per step. Use L1 at 0.65, VGG at 0.25 with internal Gram
weight 0.6, DINOv2 moments at 0.2 and two adversarial terms at
0.01 on VGG and 0.0035 on DINOv2. Only the final call retains
gradients. The [border experiment](../../research/ar12_taiga/supported_v1.py)
uses the same target pixels with up to 64 extra pixels of real
context on each side. This reduces throughput by roughly 39%.

Axis v1 1k at 1024², all 1,000 images, raw BF16 optimized graphs,
seed 917, unit noise, no HFF. Four calls use shift 1.25 and
correction 0.55, two calls use 2/3 and 0.77. Reference rows use
the original eager stock decoder. Time in ms on one RTX 5090.

| Encoder | Run and variant | Patch FID | Whole FID | PSNR | ms |
|---|---|---:|---:|---:|---:|
| H3 | Stock | 2.4689 | 4.367 | 29.785 | 46.27 |
| H3 | 0102 · four calls | 1.1199 | 2.576 | 31.044 | 124.28 |
| H3 | 0104 · four with border | 1.1365 | 2.525 | 31.073 | 125.63 |
| H3 | 0106 · two calls | 1.1151 | 2.599 | 31.019 | 91.69 |
| FLUX.2 | Stock | 0.7140 | 0.716 | 36.566 | 172.96 |
| FLUX.2 | 0103 · four calls | 0.4020 | 0.933 | 36.480 | 124.37 |
| FLUX.2 | 0105 · four with border | 0.3936 | 0.862 | 36.660 | 124.11 |
| FLUX.2 | 0107 · two calls | 0.4020 | 0.949 | 36.443 | 96.48 |

Two calls save 26% and 22% against four calls without a border.
The patch FID difference is within 1.2 local standard errors on each
encoder. PSNR falls by 0.025 and 0.036 dB. The border has a much
larger, source-dependent effect. On H3 it costs 0.0166 ± 0.0052
patch FID. On FLUX.2 it improves patch FID by 0.0084 ± 0.0021 and
raises PSNR by 0.180 dB. Even then, the most textured fifth of
FLUX.2 images trails stock by 0.041 dB. Whole-image FID also
favors stock. Report both when assessing the patch FID win.

See the [paired analysis](../../research/ar12_taiga/log.md#shortening-the-trajectory-and-correcting-the-crop-edges)
and the [per-image breakdown](../../scripts/analysis/ar12_taiga/stratify.py).

## 2026-12-24 update · Wider predictors and smaller renderers

A larger pretrained predictor helped FLUX.2. Expanding a smaller
predictor partway through training hurt patch FID on both encoders.
Preserve the pretrained network when the training budget is short.

Use the Axis v1 1k protocol above, raw BF16, optimized graphs, unit
noise, seed 917 and no HFF. Four calls use shift 1.25 and correction
0.55. Two calls use shift 2/3 and correction 0.77. Each row adds an
hour of mixed RGB tuning at peak LR 3e−6 with 256 warmup updates
and the 0.35 token critic ratio. Dynamic batch sizes respect the
262,144-pixel cap. Times are batch-one ms on an RTX 5090. Stocks
are the original eager decoders.

| Encoder | Run and decoder | Calls | Patch FID | Whole FID | PSNR | ms |
|---|---|---:|---:|---:|---:|---:|
| H3 | Native image VAE | — | 2.4689 | 4.367 | 29.78 | 46.27 |
| H3 | 0102 · 16 × 576 | 4 | 1.1199 | 2.576 | 31.044 | 124.28 |
| H3 | 0108 · 16 × 1152 | 4 | 1.1506 | 2.567 | 31.063 | 288.57 |
| H3 | 0114 · 24 × 1152 | 4 | 1.2376 | 2.938 | 30.634 | 382.70 |
| H3 | 0106 · Ay High | 2 | 1.1151 | 2.599 | 31.019 | 91.69 |
| H3 | 0112 · Ay WiT | 2 | 1.1866 | 2.751 | 30.819 | 39.35 |
| FLUX.2 | Native Klein 4B | — | 0.7140 | 0.715 | 36.57 | 172.96 |
| FLUX.2 | 0103 · 16 × 576 | 4 | 0.4020 | 0.933 | 36.480 | 124.37 |
| FLUX.2 | 0109 · 16 × 1152 | 4 | 0.4063 | 0.933 | 36.519 | 285.76 |
| FLUX.2 | 0115 · 24 × 1152 | 4 | 0.3658 | 0.692 | 36.870 | 414.22 |
| FLUX.2 | 0107 · Ay High | 2 | 0.4020 | 0.949 | 36.443 | 96.48 |
| FLUX.2 | 0113 · Ay WiT | 2 | 0.5078 | 1.127 | 35.550 | 38.90 |

Only the first two four-call trials per encoder isolate a change
in predictor width. The [widening operation](../../research/ar12_taiga/transport_v6.py)
duplicates hidden channels and splits their outgoing projections,
preserving the initial prediction. It costs about 0.0307 ± 0.0046
and 0.0042 ± 0.0016 patch FID respectively at the same elapsed time.
The 24-layer runs start at 0082/83 with a separately pretrained
502M FLUX.2 predictor and a wider context path. On H3 this required
cross-encoder transfer. On FLUX.2 it lifts average PSNR even for
the 200 images with highest variation (+0.105 dB over stock).

With a two-step trajectory, replacing Ay High by WiT cuts latency
by 57–60%. The patch FID penalty is 6.4% on H3 and 26.3% on
FLUX.2. FLUX.2 still beats stock patch FID but trails it by 1.13 dB
in the most textured fifth. For a common recipe, recheck the RGB
renderer whenever the native code captures more spatial detail.

Increasing the token critic ratio to 0.7 in 0110/11 lowers H3
patch FID by 0.55% while reducing PSNR by 0.050 dB. On FLUX.2
it costs 0.038 dB for a patch FID change smaller than its paired
error. Keep 0.35 as the default. For both ratios on both encoders, the midpoint patch FID at peak LR was worse than the
starting value. After decay, all four recovered and both H3 runs
gained more than 0.04 patch FID. Allow time for decay before
rejecting a continuation. See the [comparisons](../../research/ar12_taiga/log.md#interpreting-the-three-controlled-changes)
and [midpoint measurements](../../research/ar12_taiga/log.md#does-a-midpoint-score-predict-the-end-of-the-run).

## 2026-12-24 update · Sampling noise at inference

Keeping the random draws paired, multiply the decoder noise by
0.75 instead of 1.0. Use optimized BF16 graphs, raw weights,
seed 917, no HFF, Axis v1 1k at 1024² on RTX 5090. The one-call
models predict at a fixed time. H3 High 0106 uses two calls with
shift 2/3 and correction 0.77. FLUX.2 0105 uses four with shift
1.25 and correction 0.55. The ± terms report local paired image
SEs with fixed weights. Native values use the original encoders
and stock decoders.

| Encoder | Model | Unit patch FID | 0.75 patch FID | Δ patch FID | Δ PSNR in dB | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| H3 | Native | 2.4689 | — | — | — | — |
| H3 | 0086 | 1.3179 | 1.3754 | +0.0575 ± 0.0060 | +0.068 | 99.5% |
| H3 | 0106 | 1.1151 | 1.1332 | +0.0182 ± 0.0037 | +0.076 | 99.8% |
| FLUX.2 | Native | 0.7140 | — | — | — | — |
| FLUX.2 | 0087 | 0.5145 | 0.5124 | −0.0020 ± 0.0009 | +0.017 | 83.5% |
| FLUX.2 | 0105 | 0.3936 | 0.3934 | −0.0003 ± 0.0006 | +0.027 | 98.4% |

For H3, the noise useful for local detail costs little in PSNR.
Keep the default. On FLUX.2, lowering noise looks promising for
fidelity, with a near tie in patch FID on 0105. In particular,
the [crop screen](../../scripts/analysis/ar12_taiga/temperature.py)
on 256 training images predicted a patch quality improvement for
0106 at 0.75. The full-image benchmark reversed that result.
Treat a small screen as a source of candidates for validation.

## 2026-12-24 update · Cut one flow call without retraining

The final prediction at positive noise level receives the RGB
gradient. When changing the number of calls, try keeping its
time fixed. For a shifted uniform grid, the final time before
zero is `s / (N − 1 + s)` for shift s and N calls. Going
from four calls to three, change the shift from 5/4 to 5/6
to stay at 5/17. Keep the second-order correction at 0.55.
The [solver](../../src/stdev/pipelines/taiga/transport.py) also
weights the correction by the ratio of neighboring step sizes.

This is an inference change on the same raw 103M weights
0078/79. Use native frozen means on Axis v1 1k at 1024²,
unit noise at seed 917, no HFF, BF16 optimized CUDA graphs,
RTX 5090 batch one. Both stock controls are captured graphs.

| Source | Weights | Calls | Shift | Patch FID | Whole FID | PSNR, dB | Median ms |
|---|---|---:|---:|---:|---:|---:|---:|
| H3 | Native | — | — | 2.4689 | 4.3671 | 29.785 | 45.0 |
| H3 | 0078 | 4 | 5/4 | 1.1607 | 2.5678 | 31.024 | 123.7 |
| H3 | 0078 | 3 | 5/4 | 1.2068 | 2.7406 | 30.870 | 108.9 |
| H3 | 0078 | 3 | 5/6 | 1.1555 | 2.5827 | 31.026 | 108.5 |
| FLUX.2 | Native | — | — | 0.7128 | 0.7159 | 36.566 | 172.4 |
| FLUX.2 | 0079 | 4 | 5/4 | 0.4044 | 0.9319 | 36.502 | 123.2 |
| FLUX.2 | 0079 | 3 | 5/4 | 0.4098 | 0.9728 | 36.388 | 107.9 |
| FLUX.2 | 0079 | 3 | 5/6 | 0.4034 | 0.9310 | 36.508 | 114.2 |

With three calls, retiming recovers 0.156 and 0.119 dB.
Relative to four calls, patch FID changes by −0.0051 ± 0.0026
and −0.0011 ± 0.0006. The uncertainty is the paired local
standard error over images at seed 917. Expect a speed gain
with similar quality. The tiny measured quality gains are less
certain. The two-call schedules in the [full comparison](../../research/ar12_taiga/log.md#preserve-the-final-prediction-time-at-three-calls)
use another final time and benefit from dedicated training.

## 2026-12-24 update · Schedule transfer and image fidelity

The matched three-call schedule transfers to later four-call
flows. Keep the last time at 5/17. Leave the trained correction
of 0.55 alone. Below, each row compares the same weights at
shift 5/4 for four calls and 5/6 for three. The SE comes from
the 1,000 paired validation images at fixed weights and seed.

Axis v1 1k at 1024², frozen native means, raw BF16 optimized
CUDA graphs, no HFF, unit noise at seed 917. Times in ms for a
single example on an RTX 5090. Native controls use the same
captured paths as the preceding table.

| Source | Weights | Four calls | Three calls | Δ patch FID | Δ PSNR | Four → three ms |
|---|---|---:|---:|---:|---:|---:|
| H3 | Stock | 2.4689 | — | — | — | 45.0 |
| H3 | 0102 | 1.1199 | 1.1174 | −0.0025 ± 0.0028 | −0.006 | 124.3 → 108.2 |
| H3 | 0104 | 1.1365 | 1.1321 | −0.0044 ± 0.0028 | −0.005 | 125.6 → 109.3 |
| H3 | 0110 | 1.1137 | 1.1101 | −0.0036 ± 0.0028 | −0.007 | 124.9 → 109.4 |
| H3 | 0114 | 1.2376 | 1.2520 | +0.0143 ± 0.0030 | −0.024 | 382.7 → 317.1 |
| FLUX.2 | Stock | 0.7128 | — | — | — | 172.4 |
| FLUX.2 | 0103 | 0.4020 | 0.4016 | −0.0005 ± 0.0007 | −0.004 | 124.4 → 108.4 |
| FLUX.2 | 0105 | 0.3936 | 0.3937 | +0.0001 ± 0.0006 | +0.002 | 124.1 → 108.3 |
| FLUX.2 | 0111 | 0.4027 | 0.4021 | −0.0006 ± 0.0006 | −0.002 | 125.0 → 116.4 |
| FLUX.2 | 0115 | 0.3658 | 0.3672 | +0.0013 ± 0.0009 | −0.014 | 414.2 → 313.5 |

The large 0114/15 pair behaves differently. H3 0114, transferred
from the other encoder, degrades when shortened. FLUX.2 0115
saves about 101 ms with little change. Lowering correction to
0.55 on the **two-call** versions, trained at 0.77 with shift
2/3, improves mean LPIPS and whole FID for both sources and both
RGB readouts. It increases H3 patch FID by 0.0056 on 0106 and
0.0368 on 0112. FLUX.2 gains 0.0023 and 0.0032 on 0107 and 0113.
See the [schedule and paired measurements](../../research/ar12_taiga/log.md#changing-only-the-sampler-correction).

### What the patch metric misses

The native FLUX.2 decoder is especially good at reconstructing
texture in its original position. Compare the one-call 0129 to
the original native reference. Its patch FID falls from 0.7140 to
0.4899 and its mean PSNR falls from 36.566 to 36.067 dB.
AlexNet LPIPS falls by 0.00103 on the smoothest fifth of
the original images and rises by 0.00605 on the most textured
fifth. On average, LPIPS increases from 0.01247 to 0.01476.
A larger readout on 0105 at four calls keeps the mean increase
to 0.00047 while raising PSNR by 0.094 dB.

The same one-call family on H3 is much more consistent. 0128
reduces LPIPS on 998 images and improves PSNR on 993 of them,
compared with H3 stock. Color error drops on 971 images. Use
the [paired image comparisons](../../research/ar12_taiga/log.md#paired-original-image-measurements-on-axis)
to distinguish texture distribution from fidelity to the input.

## 2026-12-24 update · Keep complete layers when shortening a flow

For a 22–24 ms Medium decoder, favor one full prediction over two
predictions with half the layers. The two approaches differed by
over 1 dB on both encoders. This result concerns a specific way of
removing blocks from an already trained model. A shallow model
trained from scratch could behave differently.

Use all 1,000 Axis v1 1k images at 1024² with clean native means,
raw BF16 optimized graphs, seed 917 and no HFF. Stock uses its
usual direct path. The two-call decoder has shift 2/3, correction
0.77, unit noise and a WiT readout. The single call has a
fixed-time predictor, unit noise, 64 extra features and native
inputs to both WiT projections. Latency is the median over 31
batch-one RTX 5090 decodes, with noise generation and RGB output.

| Source | Run | Calls × depth | Native input to WiT | Patch FID | Whole FID | PSNR | LPIPS | ms |
|---|---|---|---|---:|---:|---:|---:|---:|
| H3 | stock | direct | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 46.27 |
| H3 | 0112 | 2 × 16 | no | 1.1866 | 2.7513 | 30.819 | 0.04442 | 39.35 |
| H3 | 0148 | 2 × 16 | no | 1.2391 | 2.7982 | 30.946 | 0.04458 | 40.75 |
| H3 | 0150 | 2 × 16 | yes | 1.2367 | 2.7915 | 30.951 | 0.04451 | 38.77 |
| H3 | 0152 | 2 × 12 | yes | 1.4513 | 3.3742 | 30.560 | 0.04908 | 30.83 |
| H3 | 0154 | 2 × 8 | yes | 1.7787 | 4.2308 | 29.979 | 0.05589 | 22.61 |
| H3 | 0128 | 1 × 16 | yes | 1.2361 | 2.5898 | 31.053 | 0.04389 | 22.39 |
| FLUX.2 | stock | direct | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 172.96 |
| FLUX.2 | 0113 | 2 × 16 | no | 0.5078 | 1.1270 | 35.550 | 0.01612 | 38.90 |
| FLUX.2 | 0149 | 2 × 16 | no | 0.5289 | 1.1318 | 35.681 | 0.01593 | 40.27 |
| FLUX.2 | 0151 | 2 × 16 | yes | 0.5336 | 1.1249 | 35.716 | 0.01577 | 38.73 |
| FLUX.2 | 0153 | 2 × 12 | yes | 0.6318 | 1.6084 | 35.177 | 0.01821 | 30.48 |
| FLUX.2 | 0155 | 2 × 8 | yes | 0.6545 | 1.5691 | 34.970 | 0.01923 | 23.74 |
| FLUX.2 | 0129 | 1 × 16 | yes | 0.4899 | 0.9714 | 36.067 | 0.01476 | 22.16 |

**What the comparison controls.** Runs 0148–0155 all start from
0112 or 0113. The [procedure](../../docs/pipelines/taiga.md#shorten-a-tuned-predictor)
removes adjacent pairs to preserve shifted window alternation,
fits 48 steps of gate corrections on training pairs and refits
the combined native and predicted inputs. Allow 24 minutes of
multiscale RGB training under the same losses and optimizer. The
8-layer models receive about 32,000 updates against 23,000 for
the 16-layer models. The separate one-call candidates have a
different initialization and training history.

Adding the native features at fixed depth improves mean LPIPS on
both encoders. The improvement concentrates on textured images.
On FLUX.2, PSNR increases 0.035 ± 0.001 dB, with a patch FID
increase of 0.0047 ± 0.0014. On H3, the patch change is
−0.0024 ± 0.0024. At equal time, removing four blocks raises
patch FID by 17.35 ± 1.13% on H3 and 18.41 ± 1.00% on FLUX.2.
These are paired local standard errors from sampling images at
fixed weights and seed. See [Round 16e](../../research/ar12_taiga/log.md#round-16e-results).

## 2026-12-24 update · What the larger flow buys on FLUX.2

For the 502M FLUX.2 model, replacing four calls with three
retains its advantage in mean perceptual error. Changing the
predictor has much more effect on that error than removing a call.
Use the frozen Klein 4B means of all 1,000 Axis v1 1k images
at 1024², unit noise, seed 917, no HFF, correction 0.55.
Compare raw BF16 graphs with the original eager reference.
The smaller predictor uses weights from 0105, the larger from
0115. Both use the High RGB readout.

| Model | Calls | Shift | Patch FID | Whole FID | dB | LPIPS | ΔE00 | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | — | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 172.96 |
| 103M | 4 | 1.25 | 0.3936 | 0.8618 | 36.660 | 0.01294 | 0.4495 | 124.11 |
| 103M | 3 | 5/6 | 0.3937 | 0.8643 | 36.662 | 0.01293 | 0.4508 | 108.28 |
| 502M | 4 | 1.25 | 0.3658 | 0.6924 | 36.870 | 0.01216 | 0.4276 | 414.22 |
| 502M | 3 | 5/6 | 0.3672 | 0.6947 | 36.856 | 0.01217 | 0.4298 | 313.46 |

The larger three-call model reduces AlexNet LPIPS on 962 of
1,000 images versus the smaller one. It wins on 589 images
versus stock, reducing mean LPIPS by 0.00030 ± 0.00006.
On the most textured fifth it trails stock by 0.00174.
Its mean color error on 32² block means is 0.0156 ± 0.0041
higher than stock. At 108 ms, the smaller three-call model
improves both patch FID and PSNR over stock, with higher
whole FID, LPIPS and color error. These models also differ
in pretraining and use of training borders, so this comparison
does not isolate capacity. See the [paired measurements](../../research/ar12_taiga/log.md#per-image-quality-of-the-retimed-flux2-models).

## 2026-12-24 update · Training at three aligned calls

Change the forward sampler during RGB training and evaluation
from four calls at shift 5/4 to three calls at shift 5/6. Keep
correction 0.55, unit noise and gradients through the final
prediction. Use the same starting weights and 30-minute clock.
For the control, use the midpoint of the original 60-minute
schedule. Both sets of measurements precede decay.

Axis v1 1k at 1024², frozen native means, raw BF16 graphs, seed
917 and no HFF. Uncertainties are paired across images. The
control and the new run each have a single training seed.

| Encoder | 4 calls | 3 calls | Δ patch FID | Δ PSNR dB | k updates |
|---|---:|---:|---:|---:|---:|
| H3 stock | 2.4689 | — | — | — | — |
| H3 0102 → 0166 | 1.1682 | 1.1772 | +0.0090 ± 0.0060 | −0.029 ± 0.003 | 12.4 → 13.2 |
| FLUX.2 stock | 0.7140 | — | — | — | — |
| FLUX.2 0103 → 0167 | 0.4164 | 0.4164 | 0.0000 ± 0.0022 | +0.070 ± 0.007 | 12.6 → 13.4 |

FLUX.2 completes about 6% more updates with similar patch
FID and a clear gain in PSNR. On H3 the PSNR difference
has the opposite sign. The starting models themselves
score 1.1555 and 0.4034 in three calls. This comparison
measures a training and sampling change at a fixed clock.
It leaves open whether continuing past decay improves
the best available model.


## 2026-12-24 update · Post-training choices on Axis

Use all 1,000 Axis v1 1k images at 1024² and seed 917.
All Taiga rows below use optimized BF16 graphs. Direct Low
uses both context fusion and a single final RGB projection.
Use no HFF. Each stock row in this first table uses the
original native decoder in eager mode. Test the training
samplers for each run and replay the starting point at
those same settings. Use the current weights unless marked
EMA. The step count is local to the training stage.
For patch FID, the change from the parent includes a paired
local SE over images. Color is CIEDE2000 on 32 × 32 pooled
RGB and phase is stride-16 grid RMS in RGB levels.

| Source | Run | k updates | Patch FID | Change from start | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | — | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.272 |
| h3 | 0106 | 27.7 | 1.1151 | — | 2.5987 | 31.019 | 0.04321 | 0.4646 | 0.165 | 91.691 |
| h3 | 0188 60m | 25.6 | 1.1097 | -0.0053 ± 0.0059 | 2.6534 | 30.981 | 0.04325 | 0.4898 | 0.161 | 93.189 |
| h3 | 0188 EMA 60m | 25.6 | 1.1010 | -0.0141 ± 0.0046 | 2.6220 | 30.995 | 0.04314 | 0.4678 | 0.162 | 93.155 |
| h3 | 0188 120m | 51.1 | 1.0923 | -0.0228 ± 0.0065 | 2.6306 | 30.953 | 0.04321 | 0.4711 | 0.138 | 93.010 |
| h3 | 0188 EMA 120m | 51.1 | 1.0820 | -0.0331 ± 0.0065 | 2.6230 | 30.959 | 0.04313 | 0.4640 | 0.140 | 93.111 |
| h3 | 0188 | 74.5 | 1.0735 | -0.0416 ± 0.0073 | 2.6279 | 30.943 | 0.04309 | 0.4637 | 0.119 | 96.556 |
| h3 | 0188 EMA | 74.5 | 1.0719 | -0.0432 ± 0.0072 | 2.6253 | 30.944 | 0.04309 | 0.4624 | 0.119 | 96.469 |
| h3 | 0112 | 57.5 | 1.1866 | — | 2.7513 | 30.819 | 0.04442 | 0.4830 | 0.418 | 39.351 |
| h3 | 0190 60m | 53.5 | 1.1721 | -0.0145 ± 0.0062 | 2.7611 | 30.769 | 0.04427 | 0.5057 | 0.109 | 39.251 |
| h3 | 0190 EMA 60m | 53.5 | 1.1544 | -0.0322 ± 0.0063 | 2.7448 | 30.814 | 0.04422 | 0.4832 | 0.109 | 39.417 |
| h3 | 0190 120m | 107.0 | 1.1232 | -0.0634 ± 0.0081 | 2.7095 | 30.794 | 0.04420 | 0.4824 | 0.105 | 39.322 |
| h3 | 0190 EMA 120m | 107.0 | 1.1146 | -0.0720 ± 0.0083 | 2.7113 | 30.795 | 0.04425 | 0.4825 | 0.103 | 39.426 |
| h3 | 0190 | 156.2 | 1.1072 | -0.0794 ± 0.0086 | 2.6995 | 30.788 | 0.04412 | 0.4766 | 0.096 | 38.935 |
| h3 | 0190 EMA | 156.2 | 1.1056 | -0.0810 ± 0.0086 | 2.7012 | 30.788 | 0.04412 | 0.4759 | 0.094 | 38.821 |
| h3 | 0174 fused RGB | 19.4 | 5.1890 | — | 7.0747 | 28.480 | 0.09826 | 0.8607 | 1.085 | 0.231 |
| h3 | 0192 fused RGB 60m | 59.6 | 4.9001 | -0.2889 ± 0.0448 | 6.9616 | 28.463 | 0.09862 | 0.9492 | 0.497 | 0.234 |
| h3 | 0192 fused RGB EMA 60m | 59.6 | 4.8351 | -0.3539 ± 0.0412 | 6.8445 | 28.533 | 0.09666 | 0.8506 | 0.532 | 0.235 |
| h3 | 0192 fused RGB 120m | 119.6 | 4.7369 | -0.4522 ± 0.0485 | 6.8571 | 28.492 | 0.09531 | 0.9175 | 0.501 | 0.235 |
| h3 | 0192 fused RGB EMA 120m | 119.6 | 4.6325 | -0.5565 ± 0.0484 | 6.7128 | 28.561 | 0.09528 | 0.8402 | 0.461 | 0.236 |
| h3 | 0192 fused RGB | 174.6 | 4.5342 | -0.6548 ± 0.0491 | 6.6711 | 28.568 | 0.09480 | 0.8310 | 0.449 | 0.234 |
| h3 | 0192 fused RGB EMA | 174.6 | 4.5290 | -0.6601 ± 0.0492 | 6.6692 | 28.569 | 0.09476 | 0.8278 | 0.443 | 0.235 |
| h3 | 0160 | 18.5 | 1.1938 | — | 2.5753 | 31.017 | 0.04384 | 0.4375 | 0.079 | 22.242 |
| h3 | 0194 30m | 18.3 | 1.1990 | +0.0052 ± 0.0053 | 2.5709 | 31.020 | 0.04388 | 0.4660 | 0.084 | 22.473 |
| h3 | 0194 EMA 30m | 18.3 | 1.1958 | +0.0020 ± 0.0043 | 2.5476 | 31.025 | 0.04367 | 0.4342 | 0.079 | 22.617 |
| h3 | 0194 | 36.7 | 1.1572 | -0.0367 ± 0.0048 | 2.5319 | 31.002 | 0.04363 | 0.4284 | 0.080 | 22.672 |
| h3 | 0194 EMA | 36.7 | 1.1587 | -0.0351 ± 0.0048 | 2.5384 | 31.003 | 0.04365 | 0.4264 | 0.079 | 22.660 |
| flux | flux_stock | — | 0.7140 | — | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.958 |
| flux | 0115 3× aligned | 12.0 | 0.3672 | — | 0.6947 | 36.856 | 0.01217 | 0.4298 | 0.028 | 313.460 |
| flux | 0189 60m | 10.4 | 0.3630 | -0.0042 ± 0.0019 | 0.6768 | 36.885 | 0.01206 | 0.4407 | 0.035 | 326.012 |
| flux | 0189 EMA 60m | 10.4 | 0.3615 | -0.0057 ± 0.0016 | 0.6683 | 36.938 | 0.01193 | 0.4173 | 0.032 | 327.873 |
| flux | 0189 120m | 20.7 | 0.3508 | -0.0164 ± 0.0025 | 0.6579 | 36.932 | 0.01192 | 0.4147 | 0.035 | 325.861 |
| flux | 0189 EMA 120m | 20.7 | 0.3466 | -0.0205 ± 0.0025 | 0.6501 | 36.950 | 0.01186 | 0.4075 | 0.032 | 325.474 |
| flux | 0189 | 30.1 | 0.3458 | -0.0213 ± 0.0039 | 0.6490 | 36.943 | 0.01187 | 0.4028 | 0.034 | 314.678 |
| flux | 0189 EMA | 30.1 | 0.3452 | -0.0220 ± 0.0039 | 0.6503 | 36.944 | 0.01187 | 0.4026 | 0.034 | 314.271 |
| flux | 0105 3× aligned | 15.3 | 0.3937 | — | 0.8643 | 36.662 | 0.01293 | 0.4508 | 0.032 | 108.280 |
| flux | 0191 60m | 16.5 | 0.3944 | +0.0007 ± 0.0020 | 0.8442 | 36.694 | 0.01283 | 0.4575 | 0.027 | 115.465 |
| flux | 0191 EMA 60m | 16.5 | 0.3866 | -0.0071 ± 0.0019 | 0.8374 | 36.744 | 0.01273 | 0.4411 | 0.028 | 116.190 |
| flux | 0191 120m | 32.8 | 0.3764 | -0.0173 ± 0.0032 | 0.8266 | 36.734 | 0.01267 | 0.4373 | 0.034 | 115.445 |
| flux | 0191 EMA 120m | 32.8 | 0.3704 | -0.0233 ± 0.0030 | 0.8219 | 36.724 | 0.01265 | 0.4361 | 0.031 | 116.323 |
| flux | 0191 | 47.9 | 0.3689 | -0.0248 ± 0.0031 | 0.8118 | 36.721 | 0.01265 | 0.4299 | 0.039 | 108.480 |
| flux | 0191 EMA | 47.9 | 0.3688 | -0.0249 ± 0.0032 | 0.8123 | 36.723 | 0.01265 | 0.4293 | 0.039 | 108.197 |
| flux | 0175 fused RGB | 19.7 | 5.2328 | — | 8.4819 | 30.071 | 0.08092 | 1.0091 | 1.546 | 0.174 |
| flux | 0193 fused RGB 60m | 59.9 | 4.3952 | -0.8376 ± 0.0523 | 7.8287 | 30.031 | 0.07339 | 1.0827 | 1.225 | 0.149 |
| flux | 0193 fused RGB EMA 60m | 59.9 | 4.3236 | -0.9092 ± 0.0493 | 7.6569 | 30.099 | 0.07302 | 0.9816 | 1.212 | 0.147 |
| flux | 0193 fused RGB 120m | 120.3 | 4.1757 | -1.0571 ± 0.0565 | 7.5330 | 30.092 | 0.07012 | 1.0066 | 1.100 | 0.148 |
| flux | 0193 fused RGB EMA 120m | 120.3 | 4.0933 | -1.1395 ± 0.0574 | 7.3767 | 30.156 | 0.06965 | 0.9602 | 1.056 | 0.152 |
| flux | 0193 fused RGB | 175.5 | 4.0099 | -1.2229 ± 0.0598 | 7.2354 | 30.195 | 0.06854 | 0.9480 | 1.048 | 0.148 |
| flux | 0193 fused RGB EMA | 175.5 | 4.0112 | -1.2216 ± 0.0596 | 7.2339 | 30.194 | 0.06854 | 0.9470 | 1.041 | 0.152 |
| flux | 0161 | 18.6 | 0.4767 | — | 0.9702 | 36.036 | 0.01478 | 0.4375 | 0.082 | 22.110 |
| flux | 0195 30m | 17.9 | 0.4806 | +0.0040 ± 0.0021 | 0.9625 | 36.041 | 0.01463 | 0.4456 | 0.083 | 23.803 |
| flux | 0195 EMA 30m | 17.9 | 0.4781 | +0.0014 ± 0.0017 | 0.9478 | 36.069 | 0.01461 | 0.4356 | 0.082 | 23.840 |
| flux | 0195 | 35.9 | 0.4608 | -0.0159 ± 0.0022 | 0.9364 | 36.058 | 0.01455 | 0.4291 | 0.075 | 23.934 |
| flux | 0195 EMA | 35.9 | 0.4598 | -0.0168 ± 0.0022 | 0.9376 | 36.059 | 0.01455 | 0.4300 | 0.079 | 23.852 |

### Alter the sampling schedule on the raw weights

Use the training sampler for each default. Changes to the
number of calls include an adjustment of the time grid as
shown below. The correction also changes for some two-call
transitions. Use the raw weights after their complete decay.
A dash in the change column is the reference for that run.

| Run | Settings changed | Patch FID | Change vs default | Whole FID | dB | LPIPS | Color | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0188 | Default | 1.0735 | — | 2.6279 | 30.943 | 0.04309 | 0.4637 | 96.56 |
| 0188 | correction 0.9 | 1.0853 | +0.0118 ± 0.0021 | 2.6998 | 30.896 | 0.04353 | 0.4758 | 96.02 |
| 0188 | calls 3 · shift 1.333 · correction 0.55 | 1.1359 | +0.0624 ± 0.0101 | 2.6686 | 30.873 | 0.04308 | 0.5193 | 113.66 |
| 0188 | calls 4 · shift 2 · correction 0.55 | 1.1466 | +0.0731 ± 0.0115 | 2.6343 | 30.925 | 0.04314 | 0.4973 | 131.02 |
| 0188 | noise 1.1 | 1.0768 | +0.0033 ± 0.0015 | 2.6509 | 30.909 | 0.04324 | 0.4677 | 96.39 |
| 0188 | correction 0.55 | 1.0773 | +0.0038 ± 0.0029 | 2.5689 | 30.980 | 0.04272 | 0.4609 | 91.20 |
| 0189 | Default | 0.3458 | — | 0.6490 | 36.943 | 0.01187 | 0.4028 | 314.68 |
| 0189 | calls 4 · shift 1.25 | 0.3456 | -0.0002 ± 0.0009 | 0.6505 | 36.936 | 0.01188 | 0.4085 | 373.91 |
| 0189 | noise 0.75 | 0.3450 | -0.0008 ± 0.0005 | 0.6473 | 36.967 | 0.01182 | 0.4009 | 301.90 |
| 0189 | calls 5 · shift 1.667 | 0.3463 | +0.0005 ± 0.0011 | 0.6521 | 36.928 | 0.01189 | 0.4103 | 449.68 |
| 0189 | correction 0.4 | 0.3447 | -0.0011 ± 0.0005 | 0.6495 | 36.954 | 0.01185 | 0.4013 | 298.32 |
| 0189 | calls 2 · shift 0.6667 · correction 0.77 | 0.3616 | +0.0158 ± 0.0016 | 0.7274 | 36.687 | 0.01225 | 0.4471 | 217.32 |
| 0189 | correction 0.7 | 0.3465 | +0.0007 ± 0.0005 | 0.6567 | 36.923 | 0.01191 | 0.4078 | 303.16 |
| 0190 | Default | 1.1072 | — | 2.6995 | 30.788 | 0.04412 | 0.4766 | 38.93 |
| 0190 | correction 0.55 | 1.1453 | +0.0381 ± 0.0044 | 2.6235 | 30.835 | 0.04366 | 0.4766 | 38.73 |
| 0190 | correction 0.9 | 1.1166 | +0.0094 ± 0.0027 | 2.7965 | 30.726 | 0.04475 | 0.4942 | 38.82 |
| 0191 | Default | 0.3689 | — | 0.8118 | 36.721 | 0.01265 | 0.4299 | 108.48 |
| 0191 | noise 0.75 | 0.3675 | -0.0014 ± 0.0005 | 0.8061 | 36.741 | 0.01260 | 0.4266 | 108.25 |
| 0191 | calls 2 · shift 0.6667 · correction 0.77 | 0.3902 | +0.0212 ± 0.0020 | 0.9322 | 36.481 | 0.01316 | 0.4848 | 91.71 |
| 0191 | calls 4 · shift 1.25 | 0.3705 | +0.0016 ± 0.0007 | 0.8148 | 36.712 | 0.01268 | 0.4320 | 124.53 |
| 0191 | correction 0.4 | 0.3681 | -0.0009 ± 0.0006 | 0.8103 | 36.728 | 0.01261 | 0.4312 | 108.27 |
| 0191 | correction 0.7 | 0.3712 | +0.0023 ± 0.0007 | 0.8235 | 36.692 | 0.01273 | 0.4338 | 108.44 |
| 0191 | noise 0.5 | 0.3679 | -0.0010 ± 0.0007 | 0.8010 | 36.756 | 0.01257 | 0.4245 | 108.48 |
| 0194 | Default | 1.1572 | — | 2.5319 | 31.002 | 0.04363 | 0.4284 | 22.67 |
| 0194 | noise 1.1 | 1.1549 | -0.0022 ± 0.0019 | 2.5414 | 30.973 | 0.04372 | 0.4275 | 22.29 |
| 0195 | Default | 0.4608 | — | 0.9364 | 36.058 | 0.01455 | 0.4291 | 23.93 |
| 0195 | noise 0.75 | 0.4581 | -0.0027 ± 0.0009 | 0.9342 | 36.070 | 0.01453 | 0.4303 | 22.25 |

### Additional local comparisons

Each change below uses the same update and checkpoint on
both sides, with training settings as the baseline. The
two-call shift and correction comparisons use the EMA of
0188. The noise comparisons use raw 0189 and 0191.

| Run | Weights | Change | Patch FID | Δ ± SE | Whole | dB | LPIPS | Color | ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0188 | ema | correction 0.66 | 1.0694 | -0.0025 ± 0.0016 | 2.5842 | 30.969 | 0.04284 | 0.4580 | 91.04 |
| 0188 | ema | shift 0.6 | 1.0834 | +0.0115 ± 0.0039 | 2.6395 | 30.915 | 0.04333 | 0.4727 | 91.81 |
| 0188 | ema | shift 0.74 | 1.1025 | +0.0307 ± 0.0044 | 2.6612 | 30.895 | 0.04363 | 0.4771 | 91.83 |
| 0188 | ema | correction 0.55 | 1.0748 | +0.0030 ± 0.0030 | 2.5654 | 30.982 | 0.04272 | 0.4593 | 91.82 |
| 0191 | model | noise 0.625 | 0.3682 | -0.0007 ± 0.0006 | 0.8021 | 36.749 | 0.01259 | 0.4254 | 108.29 |
| 0191 | model | noise 0.3 | 0.3675 | -0.0015 ± 0.0009 | 0.7993 | 36.763 | 0.01256 | 0.4235 | 108.21 |
| 0189 | model | noise 0.5 | 0.3448 | -0.0010 ± 0.0007 | 0.6469 | 36.985 | 0.01179 | 0.3998 | 301.83 |

### Reduce texture noise on H3

After the first 0188 EMA correction results, use another
released slot to check whether a smaller draw helps both
H3 candidates. Compare raw 0194 and 0188 EMA with correction
0.66. Keep the other settings fixed, including seed 917.
The reference is the unit-scale draw for each model.

| Run | Noise | Patch FID | Whole FID | PSNR | LPIPS | Color | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0194 | 1.0 | 1.1572 | 2.5319 | 31.002 | 0.04363 | 0.4284 | 22.67 |
| 0194 | 0.5 | 1.2385 | 2.5356 | 31.094 | 0.04431 | 0.4513 | 23.09 |
| 0194 | 0.75 | 1.1904 | 2.5345 | 31.058 | 0.04382 | 0.4374 | 23.14 |
| 0188 | 1.0 | 1.0694 | 2.5842 | 30.969 | 0.04284 | 0.4580 | 91.04 |
| 0188 | 0.75 | 1.0807 | 2.5549 | 31.027 | 0.04287 | 0.4539 | 95.19 |
| 0188 | 0.9 | 1.0732 | 2.5710 | 30.994 | 0.04282 | 0.4561 | 94.98 |

### Reduce correction and noise together on FLUX.2

In three more replays after the single changes, cross the
lower correction of 0.4 with the 0.75 noise level on High
and with 0.75 and 0.5 on Medium. Compare with the earlier
unit-noise and 0.55 correction measurements. Use the same
raw BF16 weights, three calls and shift 5/6 throughout.

| Run | Noise | Correction | Patch FID | Whole FID | PSNR | LPIPS | Color | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0189 | 1.0 | 0.55 | 0.3458 | 0.6490 | 36.943 | 0.01187 | 0.4028 | 314.68 |
| 0189 | 1.0 | 0.4 | 0.3447 | 0.6495 | 36.954 | 0.01185 | 0.4013 | 298.32 |
| 0189 | 0.75 | 0.55 | 0.3450 | 0.6473 | 36.967 | 0.01182 | 0.4009 | 301.90 |
| 0189 | 0.75 | 0.4 | 0.3444 | 0.6475 | 36.974 | 0.01182 | 0.4005 | 307.54 |
| 0191 | 1.0 | 0.55 | 0.3689 | 0.8118 | 36.721 | 0.01265 | 0.4299 | 108.48 |
| 0191 | 1.0 | 0.4 | 0.3681 | 0.8103 | 36.728 | 0.01261 | 0.4312 | 108.27 |
| 0191 | 0.75 | 0.55 | 0.3675 | 0.8061 | 36.741 | 0.01260 | 0.4266 | 108.25 |
| 0191 | 0.75 | 0.4 | 0.3683 | 0.8079 | 36.744 | 0.01258 | 0.4291 | 107.81 |
| 0191 | 0.5 | 0.55 | 0.3679 | 0.8010 | 36.756 | 0.01257 | 0.4245 | 108.48 |
| 0191 | 0.5 | 0.4 | 0.3679 | 0.8026 | 36.755 | 0.01256 | 0.4279 | 106.47 |

### Compare Medium and Low on one card per encoder

Compare raw weights at their training samplers. Use an RTX
5090 per encoder, capture stock and each trial, then measure
five shuffled blocks of 31 batch-one decodes per method.
The median and p95 pool the 155 readings. Last two columns
give extremes of the five block medians. The final selection
has a separate timing test after export.

| Encoder | Run | Median ms | P95 ms | Minimum block | Maximum block |
|---|---|---:|---:|---:|---:|
| h3 | Stock graph | 46.7448 | 46.9055 | 46.5569 | 46.8611 |
| h3 | 0172 | 0.2748 | 0.2844 | 0.2727 | 0.2764 |
| h3 | 0174 | 0.2314 | 0.2400 | 0.2305 | 0.2323 |
| h3 | 0178 | 0.2046 | 0.2127 | 0.2032 | 0.2052 |
| h3 | 0190 | 41.2113 | 41.3808 | 40.9763 | 41.3687 |
| h3 | 0192 | 0.2310 | 0.2395 | 0.2304 | 0.2331 |
| h3 | 0194 | 23.6650 | 23.8382 | 23.5353 | 23.7598 |
| flux | Stock graph | 172.5502 | 172.6998 | 172.5179 | 172.5798 |
| flux | 0173 | 0.1893 | 0.1943 | 0.1884 | 0.1904 |
| flux | 0175 | 0.1447 | 0.1503 | 0.1446 | 0.1451 |
| flux | 0179 | 0.1781 | 0.1826 | 0.1776 | 0.1786 |
| flux | 0191 | 109.4339 | 109.6953 | 109.3325 | 109.6315 |
| flux | 0193 | 0.1448 | 0.1489 | 0.1445 | 0.1452 |
| flux | 0195 | 22.5532 | 22.7374 | 22.3456 | 22.6279 |

H3 High uses the final EMA and two calls. The fitted 2/3
shift with correction 0.66 improves patch FID, PSNR, LPIPS
and block color over the default EMA on this draw. Three and
four calls cost more and hurt patch FID. H3 Medium prioritizes
a substantial speed gain and paired fidelity among the models
that clear both stock thresholds. The single prediction in 0194
loses 0.052 patch FID to the two-call 0190 EMA but gains
0.214 dB, wins PSNR on 993 of 1,000 images and takes about
23.7 ms versus 41.2 ms in the repeated architecture test.
Keep unit noise on both. Lower scales trade patch FID for a
small gain in PSNR on H3.

On FLUX.2 use three calls with the larger High predictor
and three with the smaller Medium predictor. Compared with
the one-call Medium, 0191 has lower LPIPS on 988 images
and higher PSNR on 989 at the training samplers. With the selected sampler its
whole-image FID still trails full stock and its LPIPS is
slightly higher. For High take the smallest measured patch FID at noise
0.75 and correction 0.4. Noise 0.5 with correction 0.55
is within 0.0005 and gives 0.011 dB more PSNR. Treat their
patch scores as tied. For Medium keep correction at 0.55
and scale noise to 0.3. Noise 0.75 ties it on patch FID,
with slightly lower PSNR and higher whole-image FID. The raw 0190/91 and 0194/95 experiments
remain available separately for the other speed tradeoffs.

Low uses the fastest architectures below 5. In five
shuffled blocks the new 32-channel projection beats the
previous qualifying H3 0172 and FLUX.2 0179 every time.
Use EMA on H3 and raw on FLUX.2 at the end of the decay.
Treat the small raw versus EMA differences as ties where
they fall within the paired uncertainty. No attempt to select
an individual image seed.

## 2026-12-24 update · Image-level outcomes after locking the weights

High and Medium beat stock on mean PSNR in all eight Axis
categories on both encoders. On H3 High, AlexNet LPIPS
improves on all 2,000 examples across both sets. On FLUX.2
Medium, PSNR improves on 614 of 1,000 Axis examples,
LPIPS improves on 508, and 387 improve on both. The
corresponding counts on the reserved set are 808, 620 and
593. On Axis, FLUX.2 Medium loses more than 1 dB on seven
images across all three decoder seeds. FLUX.2 High shares
two of these. Neither loses that much on a reserved image
at seed 917. The [per-image script](../../scripts/analysis/ar12_taiga/image_outcomes.py)
checks each difference against the fixed package record
and the category sums against the full population.

Compare with the original eager native decoder on 1,000 Axis v1 1k images and 1,000 reserved 4KLSDB photos. Each uses 1024² native posterior means, BF16 and no HFF. Use the selected graphs. H3 High is 0188 EMA at two calls, shift 2/3, correction 0.66, noise 1. Medium is 0194 raw at one call and noise 1, Low is direct 0192 EMA. FLUX.2 High 0189 and Medium 0191 use raw weights, three calls at shift 5/6 with correction 0.4 and 0.55 and noise 0.75 and 0.3 respectively. Low is direct 0193 raw.

Changes subtract stock. Use seed 917 except for the repeated losses in the last column. Count wins strictly. Both means higher PSNR and lower AlexNet LPIPS on the same image. A repeated loss means PSNR more than 1 dB below stock on each of the three draws 917, 6129 and 9337. Low is deterministic. The tail columns are empirical percentiles. A reduction in average patch FID need not improve every particular image.

| Model | Set | Mean Δ dB | Median | 5th percentile | Higher PSNR | Lower LPIPS | Both | Lose >1 dB | Repeated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3 High | Axis | +1.185 | +1.159 | +0.272 | 983 | 1000 | 983 | 0 | 0 |
| H3 High | Reserved | +1.018 | +0.996 | +0.402 | 997 | 1000 | 997 | 0 | 0 |
| H3 Medium | Axis | +1.217 | +1.177 | +0.382 | 992 | 999 | 991 | 0 | 0 |
| H3 Medium | Reserved | +1.089 | +1.073 | +0.515 | 1000 | 1000 | 1000 | 0 | 0 |
| H3 Low | Axis | -1.215 | -1.069 | -3.317 | 99 | 5 | 1 | 526 | — |
| H3 Low | Reserved | -0.788 | -0.768 | -1.824 | 118 | 5 | 4 | 350 | — |
| FLUX.2 High | Axis | +0.408 | +0.292 | -0.151 | 875 | 676 | 619 | 2 | 2 |
| FLUX.2 High | Reserved | +0.368 | +0.366 | -0.018 | 936 | 771 | 759 | 0 | 0 |
| FLUX.2 Medium | Axis | +0.198 | +0.104 | -0.397 | 614 | 508 | 387 | 7 | 7 |
| FLUX.2 Medium | Reserved | +0.229 | +0.238 | -0.188 | 808 | 620 | 593 | 0 | 0 |
| FLUX.2 Low | Axis | -6.371 | -6.291 | -9.571 | 0 | 0 | 0 | 1000 | — |
| FLUX.2 Low | Reserved | -5.236 | -5.129 | -7.508 | 0 | 0 | 0 | 1000 | — |

### Axis categories

Each entry gives the mean PSNR change in dB and mean LPIPS change ×1,000. Positive dB and negative LPIPS favor Taiga. Categories come from the original image folders. No subgroup FID was used for model selection.

#### H3

| Category | Images | High | Medium | Low |
|---|---:|---:|---:|---:|
| Animals | 100 | +0.931 / -20.54 | +1.001 / -19.99 | -0.739 / +27.01 |
| Architecture and interiors | 100 | +1.125 / -20.57 | +1.160 / -19.41 | -0.997 / +43.04 |
| Cinematic | 100 | +1.097 / -23.34 | +1.151 / -22.42 | -0.677 / +31.77 |
| Human | 100 | +1.279 / -16.40 | +1.314 / -15.81 | -1.248 / +25.76 |
| Nature and macro | 175 | +0.753 / -21.50 | +0.835 / -20.87 | -0.893 / +37.32 |
| Night and neon | 175 | +1.441 / -18.72 | +1.406 / -17.45 | -1.635 / +42.01 |
| Robotics | 100 | +1.449 / -12.26 | +1.488 / -11.86 | -1.627 / +22.31 |
| Vehicles | 150 | +1.419 / -15.33 | +1.424 / -14.68 | -1.629 / +29.36 |

#### FLUX.2

| Category | Images | High | Medium | Low |
|---|---:|---:|---:|---:|
| Animals | 100 | +0.286 / +0.00 | +0.117 / +0.86 | -5.617 / +52.26 |
| Architecture and interiors | 100 | +0.346 / -0.34 | +0.163 / +0.42 | -6.178 / +67.53 |
| Cinematic | 100 | +0.226 / -0.11 | +0.035 / +0.68 | -5.730 / +62.36 |
| Human | 100 | +0.455 / -1.25 | +0.259 / -0.65 | -6.506 / +44.03 |
| Nature and macro | 175 | +0.311 / +0.11 | +0.152 / +1.06 | -5.462 / +69.38 |
| Night and neon | 175 | +0.432 / -0.91 | +0.137 / -0.13 | -7.165 / +62.66 |
| Robotics | 100 | +0.534 / -1.48 | +0.336 / -1.00 | -6.841 / +34.47 |
| Vehicles | 150 | +0.623 / -1.28 | +0.374 / -0.70 | -7.161 / +46.01 |

## 2026-12-24 update · What changed in the difficult cases

I reviewed all seven persistent FLUX.2 Medium losses alongside
the original, native and High crops at the worst 32² region for
the increase in Medium error. The shapes of the door panels,
masonry, window frame and drone remain recognizable. The purple
body panel of the car and the blurred color transition behind
the flower show changes in tone. Six of seven Medium outputs
still exceed 40 dB. The single vehicle image at 35.37 dB
accounts for almost half of the excess MSE across the seven.

The mean squared error calculation below attributes 98.5% of
this excess to the changes in block-mean errors. Just under
40% is accounted for by image-wide means. Matching global color
alone cannot account for the full difference. Two FLUX.2 High
losses are on the same spray and flower images. Neither H3
model had a repeated drop over 1 dB. The other difficult cases
include H3 leaves and cracked soil where fine features move,
even when the coarse pattern looks similar. The FLUX.2 circuit
board also shows local changes to individual tracks.

The [case selection and crop code](../../scripts/analysis/ar12_taiga/reconstruction_cases.py)
checks each newly decoded native PSNR and stored Taiga result
against its earlier seed-917 score. The [breakdown](../../scripts/analysis/ar12_taiga/reliability.py)
uses those saved measurements and the independent two-size
study below. In the latter, High and Medium both improve all
twelve H3 reconstructions. FLUX.2 Medium improves two of six
at 1 MP and five at 4 MP. On the backlit human_046 at 816 ×
1232 it rises from 40.33 to 43.00 dB against 42.47 for stock.
At 1632 × 2448 the corresponding values are 42.01, 44.14
and 42.88. Thin red light trails are still visibly softer
in Low on night&neon_051. These intentionally difficult
examples are separate from the standard 1024² evaluation.


Use BF16 and no HFF for the selected models at decoder seed 917. H3 uses
0188 EMA High at two calls, shift 2/3, correction 0.66, and 0194 raw Medium
at one call, both with unit noise. FLUX.2 uses raw High 0189 and Medium
0191 at three calls, shift 5/6, correction 0.4 and 0.55, noise 0.75 and
0.3. Low is direct 0192 EMA and 0193 raw respectively.

### Axis v1 1k · Persistent PSNR losses

Select every image more than 1 dB below the native eager decoder on
each of seeds 917, 6129 and 9337. All rows use
the same 1024² RGB target, clean native mean and rounded RGB outputs.
Compute the displayed errors on seed 917 only. Each change is Taiga
minus stock. For each decoder subtract the target, average each channel
in nonoverlapping 32² blocks, then average over the frame. The mean
squared error in 8-bit levels squared splits exactly into the squared
frame mean, variance of the block means and mean within-block variance.
The last three columns are the changes to those terms. A component may
improve even as the total increases. These cases were chosen for large
PSNR losses and cannot estimate the typical change.

#### FLUX.2 Medium · 7 repeated losses

| Axis image | Stock dB | Taiga dB | Δ dB | Δ MSE | Image mean | Local means | Within blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0472 · nature&macro_073 | 45.19 | 43.45 | -1.74 | +0.968 | -0.030 | +0.703 | +0.295 |
| 0552 · nature&macro_153 | 44.57 | 43.26 | -1.31 | +0.798 | +0.158 | +0.737 | -0.098 |
| 0628 · night&neon_054 | 45.92 | 44.46 | -1.46 | +0.663 | +0.287 | +0.315 | +0.061 |
| 0677 · night&neon_103 | 44.49 | 43.35 | -1.14 | +0.693 | +0.084 | +0.574 | +0.035 |
| 0698 · night&neon_124 | 44.25 | 43.19 | -1.06 | +0.678 | +0.293 | +0.358 | +0.026 |
| 0943 · vehicles_094 | 36.73 | 35.37 | -1.36 | +5.068 | +2.366 | +2.676 | +0.025 |
| 0978 · vehicles_129 | 41.68 | 40.39 | -1.29 | +1.527 | +0.957 | +0.759 | -0.189 |
| Mean | | | | +1.485 | +0.588 | +0.875 | +0.022 |

The change in squared error of block averages accounts for 98.5% of the total excess MSE. The image-wide mean alone accounts for 39.6%.

#### FLUX.2 High · 2 repeated losses

| Axis image | Stock dB | Taiga dB | Δ dB | Δ MSE | Image mean | Local means | Within blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0472 · nature&macro_073 | 45.19 | 43.89 | -1.31 | +0.690 | -0.050 | +0.457 | +0.284 |
| 0552 · nature&macro_153 | 44.57 | 43.00 | -1.57 | +0.992 | +0.616 | +0.591 | -0.216 |
| Mean | | | | +0.841 | +0.283 | +0.524 | +0.034 |

The change in squared error of block averages accounts for 96.0% of the total excess MSE. The image-wide mean alone accounts for 33.7%.

### Six Axis originals with native aspect ratios

Revisit the same six difficult images from the earlier translator check.
Resize the originals near 1 and 4 MP and re-encode the whole frame. Use
accelerated full-frame Taiga with the original replicated boundaries and
then the current handling of partial windows. Measure against the original
resized RGB before rounding. Stock, Low and the one-step Steppe H3 to
FLUX.2 translator into BFL Small are unchanged. The translator uses HFF
0.9, guidance 1, unit noise and seed 4. Peak flat color gives the largest
channel range of a 16² mean RGB error after subtracting a local 80²
mean. Include only cells with original RGB RMS variation below six
levels. Each group has only six photographs.

| Encoder | MP | Decoder | Old dB | Current dB | Δ vs stock | Beat stock | Worst Δ | Photo | Peak flat color |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| H3 | 1 | Stock | 28.454 | 28.454 | — | — | — | — | 10.32 |
| H3 | 1 | Translator | 28.001 | 28.001 | -0.453 | 4/6 | -2.742 | human_014 | 11.02 |
| H3 | 1 | High | 29.418 | 29.712 | +1.257 | 6/6 | +0.835 | night&neon_051 | 8.02 |
| H3 | 1 | Medium | 29.048 | 29.674 | +1.220 | 6/6 | +0.891 | night&neon_051 | 6.73 |
| H3 | 1 | Low | 27.067 | 27.067 | -1.387 | 0/6 | -2.781 | human_046 | 15.35 |
| H3 | 4 | Stock | 30.690 | 30.690 | — | — | — | — | 10.72 |
| H3 | 4 | Translator | 29.902 | 29.902 | -0.787 | 2/6 | -2.949 | human_014 | 14.19 |
| H3 | 4 | High | 31.618 | 31.871 | +1.181 | 6/6 | +0.697 | vehicles_084 | 7.80 |
| H3 | 4 | Medium | 31.400 | 31.861 | +1.171 | 6/6 | +0.742 | vehicles_084 | 7.86 |
| H3 | 4 | Low | 29.123 | 29.123 | -1.567 | 0/6 | -3.185 | robotics_047 | 27.90 |
| FLUX.2 | 1 | Stock | 35.385 | 35.385 | — | — | — | — | 4.14 |
| FLUX.2 | 1 | High | 34.900 | 35.476 | +0.091 | 4/6 | -0.122 | night&neon_051 | 6.83 |
| FLUX.2 | 1 | Medium | 34.542 | 35.438 | +0.053 | 2/6 | -0.355 | night&neon_051 | 7.47 |
| FLUX.2 | 1 | Low | 28.525 | 28.525 | -6.860 | 0/6 | -8.643 | robotics_047 | 13.36 |
| FLUX.2 | 4 | Stock | 37.354 | 37.354 | — | — | — | — | 12.96 |
| FLUX.2 | 4 | High | 37.286 | 37.678 | +0.324 | 5/6 | -0.172 | human_014 | 6.70 |
| FLUX.2 | 4 | Medium | 36.975 | 37.672 | +0.318 | 5/6 | -0.077 | vehicles_084 | 7.88 |
| FLUX.2 | 4 | Low | 30.545 | 30.545 | -6.809 | 0/6 | -8.694 | night&neon_051 | 14.74 |

## 2026-12-24 update · Color and detail on all images

Compare the selected High and Medium CUDA graphs with the native eager decoder on exactly the same clean native means. Use 1,000 Axis v1 1k images and 1,000 reserved 4KLSDB photos, 1024², BF16, no HFF and seed 917. H3 High is 0188 EMA at two calls with shift 2/3, correction 0.66 and noise 1. Medium is 0194 raw, one fixed call, noise 1. FLUX.2 uses raw High 0189 and Medium 0191 at three calls with shift 5/6, correction 0.4 and 0.55, noise 0.75 and 0.3 respectively.

Subtract the target from the rounded reconstruction. For each channel, take averages on nested 4² and 32² pixel grids, then the whole frame. At each level the mean squared error equals the mean squared error of the averages plus the average within-group variance. The four terms below add exactly to the total before rounding. All errors are in squared 8-bit levels. PSNR averages separately per image and can change in the opposite direction to pooled MSE.

The signed changes compare Taiga minus stock. Regions is the variance of the 32² means. Local is the variance of the 4² means around their 32² means. Detail is the remaining variance within 4². The win count compares the squared error of 32² block averages including the frame mean. The paired standard errors use whole images at fixed model and seed. Smooth and textured select the lowest and highest fifths by the gradient of the original RGB luminance.

### H3 · Axis

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 137.2455 | 0.8114 | 1.6742 | 19.6222 | 115.1377 | — | — | — |
| All | High | 109.6100 | 0.1682 | 0.8097 | 14.4009 | 94.2311 | -27.6355 ± 1.2824 | -1.5076 ± 0.0325 | 979/1000 |
| All | Medium | 107.9447 | 0.1749 | 0.6383 | 14.2834 | 92.8482 | -29.3008 ± 1.3947 | -1.6724 ± 0.0314 | 982/1000 |
| Smooth | Stock | 15.6554 | 0.8759 | 1.1328 | 3.2160 | 10.4307 | — | — | — |
| Smooth | High | 10.8173 | 0.0775 | 0.4899 | 2.1786 | 8.0713 | -4.8381 ± 0.2066 | -1.4412 ± 0.0528 | 199/200 |
| Smooth | Medium | 10.7343 | 0.0615 | 0.3562 | 2.1450 | 8.1716 | -4.9211 ± 0.1995 | -1.5911 ± 0.0499 | 200/200 |
| Textured | Stock | 408.7429 | 1.0654 | 2.1952 | 48.9686 | 356.5137 | — | — | — |
| Textured | High | 332.7945 | 0.4597 | 1.2028 | 37.1729 | 293.9590 | -75.9484 ± 4.6301 | -1.5980 ± 0.1203 | 188/200 |
| Textured | Medium | 325.8096 | 0.5196 | 1.0220 | 36.7117 | 287.5562 | -82.9334 ± 5.0612 | -1.7190 ± 0.1154 | 186/200 |

### H3 · Reserved

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 120.6461 | 0.4378 | 1.7278 | 16.5731 | 101.9074 | — | — | — |
| All | High | 95.1438 | 0.0894 | 0.7451 | 11.9182 | 82.3911 | -25.5023 ± 1.1369 | -1.3311 ± 0.0196 | 997/1000 |
| All | Medium | 93.2480 | 0.0880 | 0.5388 | 11.7015 | 80.9197 | -27.3981 ± 1.2358 | -1.5389 ± 0.0198 | 997/1000 |
| Smooth | Stock | 26.5896 | 0.3488 | 1.3572 | 4.5685 | 20.3150 | — | — | — |
| Smooth | High | 20.3949 | 0.0358 | 0.4756 | 3.0257 | 16.8579 | -6.1946 ± 0.2931 | -1.1947 ± 0.0309 | 200/200 |
| Smooth | Medium | 20.0827 | 0.0237 | 0.3016 | 2.9146 | 16.8429 | -6.5068 ± 0.2785 | -1.3808 ± 0.0311 | 200/200 |
| Textured | Stock | 354.3979 | 0.7787 | 2.2805 | 44.4553 | 306.8833 | — | — | — |
| Textured | High | 280.0759 | 0.2631 | 1.1991 | 33.0006 | 245.6132 | -74.3219 ± 3.8250 | -1.5970 ± 0.0719 | 198/200 |
| Textured | Medium | 273.4328 | 0.3089 | 1.0070 | 32.5191 | 239.5978 | -80.9651 ± 4.1635 | -1.7433 ± 0.0757 | 197/200 |

### FLUX.2 · Axis

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 26.7160 | 0.2704 | 0.4173 | 1.5193 | 24.5091 | — | — | — |
| All | High | 25.4223 | 0.1789 | 0.4922 | 1.6638 | 23.0875 | -1.2936 ± 0.0842 | -0.0166 ± 0.0168 | 434/1000 |
| All | Medium | 26.3626 | 0.1695 | 0.5861 | 1.8610 | 23.7459 | -0.3534 ± 0.1001 | +0.0680 ± 0.0175 | 356/1000 |
| Smooth | Stock | 4.1907 | 0.3988 | 0.4471 | 0.4874 | 2.8573 | — | — | — |
| Smooth | High | 3.5369 | 0.2239 | 0.4652 | 0.4334 | 2.4144 | -0.6538 ± 0.0619 | -0.1568 ± 0.0486 | 98/200 |
| Smooth | Medium | 3.7355 | 0.2008 | 0.5205 | 0.5069 | 2.5073 | -0.4552 ± 0.0615 | -0.1247 ± 0.0500 | 96/200 |
| Textured | Stock | 79.3934 | 0.2796 | 0.3678 | 3.3708 | 75.3752 | — | — | — |
| Textured | High | 77.1471 | 0.2508 | 0.5222 | 3.9003 | 72.4738 | -2.2463 ± 0.3738 | +0.1255 ± 0.0345 | 69/200 |
| Textured | Medium | 79.5063 | 0.2279 | 0.6669 | 4.2666 | 74.3449 | +0.1129 ± 0.4676 | +0.2474 ± 0.0368 | 44/200 |

### FLUX.2 · Reserved

| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Stock | 25.5974 | 0.1154 | 0.3562 | 1.2785 | 23.8472 | — | — | — |
| All | High | 24.1842 | 0.0760 | 0.3841 | 1.3933 | 22.3308 | -1.4131 ± 0.0594 | -0.0116 ± 0.0087 | 518/1000 |
| All | Medium | 24.9231 | 0.0812 | 0.4516 | 1.5543 | 22.8359 | -0.6743 ± 0.0571 | +0.0611 ± 0.0091 | 387/1000 |
| Smooth | Stock | 8.0080 | 0.1187 | 0.3391 | 0.5410 | 7.0092 | — | — | — |
| Smooth | High | 7.0220 | 0.0537 | 0.2957 | 0.5016 | 6.1710 | -0.9860 ± 0.0514 | -0.1084 ± 0.0146 | 147/200 |
| Smooth | Medium | 7.2463 | 0.0515 | 0.3284 | 0.5752 | 6.2912 | -0.7618 ± 0.0523 | -0.0779 ± 0.0152 | 133/200 |
| Textured | Stock | 66.5176 | 0.1606 | 0.3871 | 2.9477 | 63.0222 | — | — | — |
| Textured | High | 64.5566 | 0.1201 | 0.5244 | 3.4064 | 60.5057 | -1.9609 ± 0.2671 | +0.0969 ± 0.0232 | 72/200 |
| Textured | Medium | 66.5191 | 0.1368 | 0.6287 | 3.7451 | 62.0085 | +0.0015 ± 0.2510 | +0.2178 ± 0.0254 | 43/200 |

The seven repeated FLUX.2 losses pointed to a broader
tradeoff. Medium reduces squared error in the frame average
on both sets, but regional differences more than offset
that gain. Squared error of the 32 × 32 pixel block averages
increases by 0.0680 ± 0.0175 levels squared on Axis and
0.0611 ± 0.0091 on the reserved photos. On textured images
just 44 and 43 of 200 improve. FLUX.2 High has a smaller
regional penalty. Its mean changes in block error are
close to zero.

The gains within 4 × 4 pixels still reduce total MSE on both
sets for both FLUX.2 models. For H3 both models improve
every component in the full-set average. H3 Medium reduces
block error on 982 Axis images and 997 reserved photos.
For future FLUX.2 experiments measure localized color error
along with patch FID. Matching only the frame average can
miss errors of opposite signs in different regions.

The initial native replay on FLUX.2 had one Axis discrepancy
of 0.0000158 dB when computing PSNR directly in byte units.
Reproducing the benchmark's FP32 division by 255 before
subtraction matched the recorded PSNR. The decomposition
uses integer RGB differences and double-precision energies.
No benchmark score was changed.
