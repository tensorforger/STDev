# Taiga · Training losses across two latent spaces

2026-12-23 · AR12 rounds 6–9 · RTX 5090

**Matching running DINOv2 feature statistics improved both Medium decoders.**
At the same training time the gain in patch FID was about 12%, with
roughly 0.12 dB less PSNR. High improved further when RGB supervision
reached the last velocity call. On Low, adding a Medium teacher to
the pixel and edge losses traded away patch FID for PSNR. The same
one-layer RGB projection that cleared the Low cutoff on FLUX.2
missed it by more than three points on H3.

[Prior transfer study](taiga_transfer.md) ·
[Experimental record](../../research/ar12_taiga/log.md) ·
[Reproduction](../../research/ar12_taiga/instruction.md) ·
[Full measurements](../../research/ar12_taiga/results.json) ·
[Paired checks](../../research/ar12_taiga/paired.json)

## What the numbers measure

Axis v1 1k, all 1,000 decoded at 1024² from the same frozen native
posterior means within a source. Use 16,000 disjoint 256² patches,
byte-rounded RGB, no HFF. Report mean image PSNR in dB. Raw BF16
Taiga weights, seed 917. The stock rows use released native weights.
All latency values below are eager batch-one medians from six warmups
and 31 synchronized calls per RTX 5090. The timer starts with
normalized GPU means and includes any sampling and translation
through floating RGB. No encoding or host transfers. These are
comparisons on a repeatedly used selection set.

| Encoder | Reference | Patch FID ↓ | Whole FID ↓ | PSNR ↑ | ms ↓ |
|---|---|---:|---:|---:|---:|
| H3 | Stock image decoder | 2.4689 | 4.367 | 29.78 | 46.27 |
| FLUX.2 | Stock Klein 4B | 0.7140 | 0.715 | 36.57 | 172.96 |
| H3 | Steppe base → Ay High | 1.5839 | 3.099 | 29.95 | 218.70 |
| FLUX.2 | Steppe 502M quality EMA → Ay High | 0.5120 | 0.971 | 36.09 | 668.47 |

The last two references use four corrected calls with unit noise.
See the [weights and revision list](../../research/ar12_taiga/references.md).

## Which texture loss transfers?

[Round 6](../../research/ar12_taiga/log.md#round-6-results) continued
the same direct WiT weights, 0028 and 0029. Train for 25 more minutes
on 4KLSDB at 256², batch 16, retaining the global descriptor from each
full image. Restart AdamW at peak LR 6e−5. Keep signed RGB L1,
VGG perceptual distance at 0.25 with Gram weight 0.6, and three
normalized VGG feature critics at 0.01. Use a shared random shift
of −8 to +7 pixels before computing feature losses. No sampler.

| Change | H3 run | Patch FID | Whole FID | PSNR | FLUX.2 run | Patch FID | Whole FID | PSNR |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Continue | 0038 | 2.2755 | 4.150 | 30.06 | 0039 | 0.6039 | 1.258 | 35.77 |
| Adversarial 0.03 | 0040 | 2.1934 | 4.163 | 29.87 | 0041 | 0.5847 | 1.293 | 35.66 |
| VGG moments 0.2 | 0042 | 2.2624 | 4.252 | 29.92 | 0043 | 0.6160 | 1.322 | 35.66 |
| DINOv2-S moments 0.2 | 0044 | 1.9997 | 4.054 | 29.94 | 0045 | 0.5344 | 1.217 | 35.66 |

The DINOv2 changes in patch FID were −0.2757 ± 0.0198 and
−0.0695 ± 0.0067. The uncertainty is one local standard error
from [paired image influences](../../scripts/analysis/ar12_taiga/paired.py).
It keeps the 16 patches of each image together. It excludes
training variation and selection bias. Even with 12–14% fewer
updates, both gains were much larger than the estimated sensitivity
to evaluation images. At 6.86 and 7.02 ms the extra loss has no
inference cost. FLUX.2 still trails stock in PSNR and whole FID.

The [feature extractor](../../research/ar12_taiga/teaching_v1.py)
resizes 256² regions to 224². Read DINOv2-S patch tokens from
blocks 3, 6, 9 and 12, normalize each token and multiply by √384.
Group contiguous channels in sets of 64. Compute running means and
second moments for predicted and true features, forgetting factor
0.97, ridge 0.05 on both covariances. Compute the Gaussian transport
map on detached FP32 estimates. Minimize RMS displacement towards
its detached target, with 1e−5 inside the square root. See
[the objective](../../research/ar12_taiga/distribution_v1.py)
and [the moment estimator](../../research/ar12_taiga/moments_v1.py).
Only training RGB and its reconstructions enter these estimates.
Inception is reserved for evaluation.

## Where should the RGB gradient enter the flow?

[Round 8](../../research/ar12_taiga/log.md#round-8-results) used
the same released base predictor, a fixed native alignment and a
local Ay High readout. The three comparisons share a 60-minute
training budget and the same mixed-resolution training sources.
All use four corrected velocity calls with shift 1.25, correction
0.55 and unit noise at evaluation. Training budgets exclude the
initial Steppe and AyVAEs.

| Training route | H3 run | Patch FID | Whole FID | PSNR | FLUX.2 run | Patch FID | Whole FID | PSNR |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Velocity only | 0052 | 1.5469 | 3.054 | 29.99 | 0053 | 0.5212 | 1.051 | 35.93 |
| Joint velocity and RGB | 0054 | 1.5617 | 3.293 | 29.81 | 0055 | 0.4643 | 1.227 | 35.61 |
| RGB through final call | 0056 | 1.2400 | 2.578 | 31.03 | 0057 | 0.4378 | 0.963 | 36.51 |

For 0056/57 generate the first three states without gradients.
Train the shared predictor through the last evaluation and train
the RGB readout end to end. Use the DINOv2 setup above with pixel
weight 0.65, peak model LR 6e−6, 256 warmup updates, and at most
524,288 supervised pixels per step. This comparison tests the entire
training route. The auxiliary losses and update counts differ.

At 197.70 and 195.49 ms, patch FID improves by 21.7% and 14.5%
over the strongest reference configurations. The H3 gain also
appears in PSNR and whole FID. On FLUX.2 the extra texture comes
with a 0.055 dB average PSNR loss to stock. The largest losses
occur on detailed images. The FLUX.2 zero-noise control improves
PSNR to 36.61 dB with a small patch FID change to 0.4416. For H3
zero noise increases patch FID to 1.4913. Keep unit noise as the
default for later paired tests.

## How far can the preview shrink?

[Round 9](../../research/ar12_taiga/log.md#round-9-results) used
40 minutes of mixed training, the feature loss above, and direct
outputs. The two progressive pairs start from an Ay Preview
transfer using 512 fitted training pairs. The shorter projections
start from earlier 0046/47 weights. Those are comparisons between
complete recipes and have different training histories.

| RGB path | H3 run | Patch FID | PSNR | ms | FLUX.2 run | Patch FID | PSNR | ms |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Three 2× stages | 0060 | 4.9363 | 28.53 | 0.907 | 0061 | 1.9605 | 31.78 | 0.823 |
| Same plus teacher | 0062 | 5.0960 | 28.65 | 0.894 | 0063 | 2.0638 | 31.96 | 0.820 |
| 2× then 4× | 0064 | 5.8395 | 28.12 | 0.743 | 0065 | 2.3037 | 31.35 | 0.673 |
| Single 8× | 0066 | 8.3446 | 27.51 | 0.685 | 0067 | 3.9942 | 30.17 | 0.614 |

With raw 0044/45 as teachers, assign 65% of L1 to the Medium
output and add teacher gradient distance at 0.25. Keep the real
image as the feature target. This gains 0.126 and 0.180 dB yet
moves H3 above the patch FID cutoff. It also requires training
the teacher. Retain real targets. The H3 margin below 5 warrants
another check after longer training. With earlier graph fusion,
0060 and 0067 score 4.9370 at 0.586 ms and 3.9937 at 0.354 ms
respectively. See the [full replay and training-only speed screens](../../research/ar12_taiga/log.md#round-9-follow-up--cuda-graphs-and-kernel-selection).

## 2026-12-24 update · How many steps should carry gradients?

Use the same training time to compare the final call against
backpropagating through the last two calls. In a separate ablation,
lengthen the memory of the DINOv2 feature statistics. This average
tracks supervision during training. It is separate from the moving
average of model weights.

Start from 0078/79, the pretrained 103M flow with Ay High after
two rounds of joint RGB training. Hold the peak LR schedule,
augmentation, data mixture and loss weights fixed. Use a raw
checkpoint at 30 minutes in each case, including the intermediate
snapshots of 0102/03. Axis v1 1k at 1024², clean native means,
BF16 optimized CUDA graphs, no HFF. The Taiga sampler makes
four calls with shift 1.25, correction 0.55 and unit noise at
seed 917. The original stock rows use their standard inference
paths. Lower patch and whole FID are better.

| Source | Run | Gradient calls | Moment decay | Updates | Patch FID | Whole FID | PSNR, dB |
|---|---|---:|---:|---:|---:|---:|---:|
| H3 | Native | — | — | — | 2.4689 | 4.3671 | 29.78 |
| H3 | 0102 at 30 min | 1 | 0.97 | 12,432 | 1.1682 | 2.5943 | 31.069 |
| H3 | 0124 | 2 | 0.97 | 10,792 | 1.2136 | 2.5120 | 31.062 |
| H3 | 0126 | 1 | 0.995 | 12,408 | 1.1683 | 2.6105 | 31.026 |
| FLUX.2 | Native | — | — | — | 0.7140 | 0.7155 | 36.57 |
| FLUX.2 | 0103 at 30 min | 1 | 0.97 | 12,608 | 0.4164 | 0.9753 | 36.431 |
| FLUX.2 | 0125 | 2 | 0.97 | 10,856 | 0.4193 | 0.9402 | 36.514 |
| FLUX.2 | 0127 | 1 | 0.995 | 12,592 | 0.4202 | 0.9818 | 36.432 |

Allowing gradients through the second to last call improved
whole FID on both and gained 0.083 dB on FLUX.2. It cost 13–14%
of updates. Patch FID increased 3.88 ± 0.88% on H3 and
0.69 ± 0.55% on FLUX.2. A longer memory tied on H3 and raised
FLUX.2 patch FID by 0.91 ± 0.29%. These are local paired image
standard errors at fixed weights and seed. The experiment says
little about the trade at fixed update count. With a time budget
and patch FID as the objective, keep gradients through the final
call and use decay 0.97. See the [paired ablations](../../research/ar12_taiga/log.md#match-time-and-schedule-to-the-010203-snapshots).

## 2026-12-24 update · Which DINOv2 loss to add first

For direct WiT transfer, add a token discriminator first. Both
encoders give their lowest mean AlexNet LPIPS and whole FID in
this comparison with that loss alone in addition to the common
VGG losses. H3 benefits from also matching DINOv2 statistics
when optimizing patch FID. The same change hurts FLUX.2.

Fit two projections from 512 training pairs, then tune the full
WiT decoder for 40 minutes at peak LR 1.6e−4. All five streams
use the same 256² supervised area, batch 16. Keep signed RGB L1,
VGG LPIPS + Gram, three VGG feature discriminators and the same
joint feature shift. Compare the 0.2 DINOv2 moment loss and
a token discriminator with generator weight 0.0035. The latter
classifies real and reconstructed DINOv2-S features, concatenating
all four depths in a spatial map. Both use the same frozen features
at training time. Neither adds inference parameters.

Axis v1 1k at 1024². The Taiga rows are optimized raw BF16 CUDA
graphs. All rows are direct, seed 917, no HFF. Changes include
the number of updates possible at the same time. The two native
rows give the original stock control.

| Source | Run | DINOv2 loss | Patch FID | Whole FID | PSNR, dB | LPIPS |
|---|---|---|---:|---:|---:|---:|
| H3 | Native | — | 2.4689 | 4.3671 | 29.78 | 0.06149 |
| H3 | 0140 | None | 2.5731 | 4.5910 | 29.893 | 0.06324 |
| H3 | 0120 | Moments | 2.3601 | 4.6024 | 29.746 | 0.06300 |
| H3 | 0142 | Token critic | 2.3694 | 4.5757 | 29.787 | **0.06283** |
| H3 | 0144 | Both | **2.3023** | 4.6064 | 29.689 | 0.06332 |
| FLUX.2 | Native | — | 0.7140 | 0.7155 | 36.57 | 0.01247 |
| FLUX.2 | 0141 | None | 0.6555 | 1.4311 | 35.605 | 0.01796 |
| FLUX.2 | 0121 | Moments | 0.6065 | 1.4313 | 35.435 | 0.01769 |
| FLUX.2 | 0143 | Token critic | **0.5920** | 1.3995 | 35.454 | **0.01758** |
| FLUX.2 | 0145 | Both | 0.6015 | 1.4331 | 35.357 | 0.01790 |

The effects overlap. With the token loss in place, adding moments
changes patch FID by −0.0671 ± 0.0126 on H3 and +0.0095 ± 0.0030 on
FLUX.2. Both lose about 0.10 dB in PSNR. The H3 token critic alone
improves mean LPIPS on the most textured fifth by 0.00158 against
VGG alone and worsens the smoothest fifth by 0.00028.
The [paired image results](../../research/ar12_taiga/log.md#the-token-and-moment-losses-overlap)
also include an unsuccessful attempt to rank matched real and
predicted tokens. The uncertainty here covers variation across
images at fixed weights. Repeat the comparison for a new decoder
family, particularly when transferring a mature predictor.

## 2026-12-24 update · Source and crop probabilities

**Weight the base photos more heavily in Low and fixed-time Medium
training.** At equal wall time both gain on patch FID. On Low the
difference is also visible in paired LPIPS and color error. High
shows an interaction with the training settings.

Hold the initialization, training seed, objective and 30-minute
clock fixed within each pair. Use the first half of a 60-minute
schedule on High. On Medium and Low include decay. The base source
draws a batch of 256² crops from 1024² 4KLSDB photos. Other sources
use several resolutions and aspect ratios. Keep their relative
probabilities fixed when changing the base share.

| Source drawn per optimizer update | Control | Higher photo share |
|---|---:|---:|
| Base photos | 35% | 74% |
| Additional 4KLSDB sizes | 12% | 4.8% |
| ReLAION | 30% | 12% |
| Danbooru | 16% | 6.4% |
| Prism | 7% | 2.8% |

Axis v1 1k, 1,000 frozen native means, 1024², seed 917, no HFF.
Use raw BF16 weights on optimized graphs, eager native references.
High uses four calls, shift 1.25 and correction 0.55. Both flows
use unit noise, Low is direct. ± is one local paired image standard
error for the change in patch FID. The PSNR change is in dB.

| Encoder | Effort and runs | Control | More photos | Change | Δ PSNR |
|---|---|---:|---:|---:|---:|
| H3 | Native | 2.4689 | — | — | — |
| H3 | High, two gradient calls, 0124 → 0156 | 1.2136 | 1.1452 | −0.0683 ± 0.0092 | +0.005 |
| H3 | High, retention 0.995, 0126 → 0158 | 1.1683 | 1.1681 | −0.0003 ± 0.0090 | −0.007 |
| H3 | One-call Medium, 0128 → 0160 | 1.2361 | 1.1938 | −0.0423 ± 0.0061 | −0.036 |
| H3 | Low, 0130 → 0162 | 4.6076 | 4.3989 | −0.2087 ± 0.0234 | −0.023 |
| FLUX.2 | Native | 0.7140 | — | — | — |
| FLUX.2 | High, two gradient calls, 0125 → 0157 | 0.4193 | 0.4087 | −0.0106 ± 0.0030 | −0.063 |
| FLUX.2 | High, retention 0.995, 0127 → 0159 | 0.4202 | 0.4196 | −0.0006 ± 0.0032 | −0.037 |
| FLUX.2 | One-call Medium, 0129 → 0161 | 0.4899 | 0.4767 | −0.0132 ± 0.0018 | −0.031 |
| FLUX.2 | Low, 0131 → 0163 | 3.4109 | 3.2131 | −0.1978 ± 0.0181 | −0.057 |

Changing the mixture lowers the number of updates by 6–10%.
Total supervised area changes by less than 3%. Base photos supply
40% of pixels in the control and 78% with the higher probability.
In the latter case, they account for 91–97% of individual examples
because a single large region can occupy a whole batch. These
figures matter when reproducing the mixture in another loader.

On Low the mean LPIPS gain is 0.00106 for H3 and 0.00290 for
FLUX.2. The most textured fifth gains 0.00217 and 0.00638
respectively. LPIPS improves on 76.1% and 90.2% of images.
The corresponding color distances fall by 0.0117 and 0.0190.
The one-call models gain in patch FID with absolute LPIPS changes
under 0.00005. With long moment averaging, both High differences
are smaller than one standard error. There is no single-factor
comparison for the common High configuration of one gradient
call and 0.97 retention. Content and crop size change together.
See [actual source counts](../../research/ar12_taiga/log.md#photo-sampling-at-constant-time)
and [paired contrasts](../../research/ar12_taiga/effects.json).

## 2026-12-24 update · DINOv2 covariance group width

**Keep 64 channels on the iterative High predictor.** Larger groups
worsen its patch FID on both encoders, even as they improve PSNR.
The Low trials show a small benefit from 128 channels. The photo
sampling change above has a larger effect on both Low models.

The DINOv2-S patch tokens have 384 channels. In each of four
feature layers, replace six groups of 64 consecutive channels with
three groups of 128. Each covariance now includes relationships
between channels from two former groups. Leave retention at 0.97,
ridge at 0.05 and loss weight at 0.2. Keep the losses, training
data, initial weights, training seed and clock fixed within each pair.

Axis v1 1k, 1,000 frozen native means at 1024², no HFF, seed 917.
Compare raw BF16 optimized graphs at 30 minutes. High uses four
calls, shift 1.25 and correction 0.55 at the midpoint of a 60-minute
schedule. Medium uses a fixed time. Both use unit noise. Low is
deterministic. Medium and Low finish their decay in 30 minutes.
Changes in patch FID show one paired image standard error. Each
direction has one training seed.

| Encoder | Effort and runs | 64 | 128 | Change | Δ dB |
|---|---|---:|---:|---:|---:|
| H3 | Native | 2.4689 | — | — | — |
| H3 | High 0102 → 0164 | 1.1682 | 1.1804 | +0.0122 ± 0.0052 | +0.014 |
| H3 | Medium 0128 → 0168 | 1.2361 | 1.2304 | −0.0057 ± 0.0014 | −0.006 |
| H3 | Low 0130 → 0170 | 4.6076 | 4.5902 | −0.0175 ± 0.0057 | −0.008 |
| FLUX.2 | Native | 0.7140 | — | — | — |
| FLUX.2 | High 0103 → 0165 | 0.4164 | 0.4242 | +0.0078 ± 0.0022 | +0.036 |
| FLUX.2 | Medium 0129 → 0169 | 0.4899 | 0.4903 | +0.0004 ± 0.0008 | +0.002 |
| FLUX.2 | Low 0131 → 0171 | 3.4109 | 3.4017 | −0.0092 ± 0.0036 | +0.004 |

On FLUX.2 Low, AlexNet LPIPS falls from 0.07324 to 0.07273.
It improves for 87% of the images. The reduction on the most
textured fifth is 0.00103. Check the [full paired results](../../research/ar12_taiga/log.md#larger-covariances-help-low-most-consistently)
before relying on the weaker effects, particularly on Medium.

## 2026-12-24 update · Periodic errors in Low

**Use the batch average when penalizing a repeating pixel grid.**
A larger penalty can reduce this error on both encoders. Check
the effect on patch FID as well as paired image quality.

On each signed RGB training crop, group the reconstruction error
by channel and spatial position within a native cell, 16×16 on
H3 and 8×8 on FLUX.2. Average each group and subtract its mean over
the cell. Penalize the absolute value. The batch version includes
all images in the first average. The per-image version computes
the absolute value first, then averages across images. Both act
before feature jitter. The listed weight multiplies the 0.25
perceptual coefficient, so weights 1 and 4 correspond to
coefficients of 0.25 and 1 on the raw error.

Use the same 12-minute schedule, seed 76601, multiscale sampler,
optimizer and starting weights, 0132 on H3 and 0137 on FLUX.2.
All models are direct with 64 channels before the 4× output.
Test raw BF16 optimized graphs and native references on Axis v1
1k at 1024² with seed 917, no noise and no HFF. Evaluate the
common grid as the RMS over a 16×16 mean luminance error map
with the mean removed. Report it in pixel levels on the whole
set and on the most textured fifth of the original images.

| Encoder | Run | Average | Weight | Patch FID | dB | LPIPS | Grid | Textured grid |
|---|---|---|---:|---:|---:|---:|---:|---:|
| H3 | Stock | — | — | 2.4689 | 29.785 | — | 0.616 | 1.531 |
| H3 | 0180 | Batch | 1 | 5.0438 | 28.542 | 0.09563 | 1.073 | 2.850 |
| H3 | 0182 | Batch | 4 | 5.1237 | 28.555 | 0.09605 | 0.261 | 0.787 |
| H3 | 0184 | Image | 1 | 5.0534 | 28.548 | 0.09569 | 1.145 | 2.950 |
| H3 | 0186 | Image | 4 | 5.1881 | 28.573 | 0.09575 | 0.367 | 0.870 |
| FLUX.2 | Stock | — | — | 0.7140 | 36.566 | — | 0.189 | 0.418 |
| FLUX.2 | 0181 | Batch | 1 | 4.3000 | 30.425 | 0.06962 | 1.477 | 3.506 |
| FLUX.2 | 0183 | Batch | 4 | 4.4280 | 30.479 | 0.06688 | 0.620 | 1.435 |
| FLUX.2 | 0185 | Image | 1 | 4.2981 | 30.434 | 0.06960 | 1.491 | 3.538 |
| FLUX.2 | 0187 | Image | 4 | 4.4333 | 30.497 | 0.06658 | 0.728 | 1.563 |

Quadrupling the penalty raises patch FID by 2.12 ± 0.35% on
H3 and 3.06 ± 0.37% on FLUX.2 in the factorial analysis.
These are local image standard errors at fixed weights. On
FLUX.2 the stronger batch penalty improves average LPIPS by
0.00829 on the most detailed fifth, with little effect on
the smoothest fifth. On H3 overall LPIPS increases slightly.
The per-image version gains 0.012–0.013 dB on average but
leaves a larger grid error in every comparison. See the
[paired results](../../research/ar12_taiga/log.md#phase-loss-by-weight-and-reduction)
and [measurement code](../../scripts/analysis/ar12_taiga/phase_groups.py).
