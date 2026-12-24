# Taiga · Which component benefits from fine-tuning?

2026-12-24 · Q013 · Follow-up to AR12 on eight RTX 5090s

[Question](../../research/questions/q013_taiga_components.md) ·
[Protocol and commands](../../research/questions/q013_taiga_components/instruction.md) ·
[Training](../../research/questions/q013_taiga_components/train.py) ·
[Evaluation](../../scripts/analysis/q013_taiga_components/evaluate.py) ·
[Paired analysis](../../scripts/analysis/q013_taiga_components/analyze.py) ·
[Measurements and checks](../../research/questions/q013_taiga_components/results.json)

**Tuning the translator accounts for most of the additional patch FID gain.**
With the same 6e−6 peak learning rate, translator-only training recovered
95.7% of the joint improvement on H3 and 76.7% on FLUX.2. Increasing
the translator rate to 2e−5 while keeping the decoder frozen gave
1.2806 and 0.4712. At 6e−6, training both reached 1.3311 and 0.4689.
On 1,000 reserved 4KLSDB photos the higher-rate frozen-decoder
pair led both encoders on patch FID. We used one training seed and
tested the higher learning rate only for the translator-only arm.

For a new latent space with a good starting translator, try RGB supervision
through the frozen Ay decoder early. Keep joint training as a separate
candidate, especially for fidelity. Once both parts have adapted, retain
the pair. Combining weights from two independent fine-tunes loses the gain
on both Axis comparisons.

## What was frozen

The native H3 and FLUX.2 encoders always stay frozen. The **translator**
maps each encoder’s clean posterior mean to an internal 32-channel Ay
representation. The **Ay decoder** renders that representation as RGB.
The readout is the original local Ay High network, with 50.8M parameters.
Both sources use their own Steppe base translator, with about 102M
trainable parameters. This lets us test the same design on both. The
selected FLUX.2 High in AR12 uses a larger predictor.

Start with the unmodified pair. In the translator-only arm, backpropagate
the RGB losses through the frozen Ay network into the translator. In the
decoder-only arm, keep the translator fixed and update the RGB layers.
In the joint arm, update both. Keep the input alignment and normalization
fixed. When training the translator, differentiate through the last of
four calls. Every arm trains its own identical set of feature critics.

All three use the same 5,600 updates, peak model LR 6e−6 and training
seed 18617. The loss combines pixel L1, VGG LPIPS and Gram matrices,
DINOv2 feature moments and a VGG feature adversary. A fourth arm tests
peak LR 2e−5 with the Ay decoder frozen. This checks sensitivity to the
learning rate chosen for joint training.

### Matching and verification

Each arm consumed 20,717 crops across ten geometries, covering
2,540,175,360 supervised pixels. There were 15,928 draws from the
screened photo pool, 2,071 from ReLAION, 1,330 from Danbooru, 768
from additional 4KLSDB and 620 from Prism. Within each source, the
ordered hashes of the actual RGB bytes, latent values and crop offsets
match at every geometry. The geometry sequence and initial and final
CUDA random states agree. All arms started from the same model and
critic weights within a source. Only the intended model components
and the critic changed.

| Training arm | H3 active M | FLUX.2 active M | H3 minutes | FLUX.2 minutes |
|---|---:|---:|---:|---:|
| Translator only | 101.52 | 101.82 | 20.32 | 20.17 |
| Ay decoder only | 50.80 | 50.80 | 20.89 | 20.80 |
| Joint | 152.32 | 152.62 | 24.91 | 24.80 |
| Translator only, 2e−5 | 101.52 | 101.82 | 20.55 | 21.21 |

Active counts exclude the training-only critic. Time excludes graph
warmup and checkpoint writing. All evaluation pairs have the same
architecture within a source. Freezing weights saves training time
and can simplify storage across encoders. It does not remove a
decoder stage at inference.

### Measurement convention

The paired results use raw final weights, eager BF16, four corrected
calls with shift 1.25, correction 0.55 and unit noise, seed 917 and
no HFF. Score byte-rounded 1024² RGB against 1,000 original images
per set. Patch FID uses 16 non-overlapping 256² patches per image.
LPIPS uses AlexNet. Color error is CIEDE2000 after taking means over
32 × 32 blocks. Report mean per-image PSNR in dB. Latency is the
median of 31 synchronized batch-one calls after six warmups on a
single RTX 5090. This is a timing check across identical architectures.

Use the unmodified pair replayed through the same Taiga path for
every gain. AR12’s original release wrapper uses a different alignment
precision and runs its translator in groups of four images. This study
uses the Taiga implementation for every row, with BF16 alignment and
groups of two. That is why the new control scores can differ slightly
from the original release rows below.

## Matched comparison on Axis v1 1k

The first four rows for each encoder isolate which model weights were
allowed to change. The fifth is the learning-rate check. The final
three rows recombine components without further training. A joint
translator or decoder is one half of the joint run. “Trained separately”
connects the weights from the two primary single-component runs.

| Encoder | Weight pair | Patch FID ↓ | Whole FID ↓ | PSNR ↑ | LPIPS ↓ | ΔE00 ↓ | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| H3 | Original pair | 1.5864 | 3.1147 | 29.913 | 0.05174 | 0.525 | 195.94 |
| H3 | Translator only | 1.3420 | 2.7401 | 30.730 | 0.04594 | 0.503 | 198.91 |
| H3 | Ay decoder only | 1.5558 | 3.9591 | 30.000 | 0.05241 | 0.622 | 197.82 |
| H3 | Joint | 1.3311 | 2.7067 | 30.917 | 0.04496 | 0.497 | 205.80 |
| H3 | Translator only, 2e−5 | 1.2806 | 2.5823 | 30.920 | 0.04464 | 0.489 | 199.27 |
| H3 | Trained separately | 1.6191 | 3.9585 | 30.577 | 0.04954 | 0.655 | 196.30 |
| H3 | Joint translator + original decoder | 3.3006 | 3.0165 | 30.871 | 0.05812 | 0.592 | 196.13 |
| H3 | Original translator + joint decoder | 2.0866 | 3.5684 | 29.546 | 0.06329 | 0.612 | 199.34 |
| FLUX.2 | Original pair | 0.5412 | 1.1258 | 35.808 | 0.01576 | 0.550 | 196.28 |
| FLUX.2 | Translator only | 0.4858 | 1.0465 | 36.316 | 0.01411 | 0.518 | 196.19 |
| FLUX.2 | Ay decoder only | 0.5370 | 1.5931 | 35.560 | 0.01613 | 0.608 | 210.85 |
| FLUX.2 | Joint | 0.4689 | 1.0525 | 36.417 | 0.01379 | 0.514 | 203.48 |
| FLUX.2 | Translator only, 2e−5 | 0.4712 | 0.9708 | 36.396 | 0.01379 | 0.499 | 196.66 |
| FLUX.2 | Trained separately | 0.5600 | 1.7965 | 35.810 | 0.01543 | 0.611 | 197.44 |
| FLUX.2 | Joint translator + original decoder | 0.6191 | 1.0747 | 35.904 | 0.01480 | 0.599 | 212.20 |
| FLUX.2 | Original translator + joint decoder | 0.5308 | 1.2304 | 35.669 | 0.01675 | 0.596 | 197.50 |

## What each module changes

At the common learning rate, the incremental H3 gain from unfreezing
the decoder is 0.0109 patch FID, with local standard error 0.0122.
FLUX.2 improves by 0.0168 ± 0.0028. There is a clearer fidelity benefit
at that rate. Joint training lifts PSNR by 0.187 dB on H3 and 0.101 dB
on FLUX.2 over translator-only training, winning on 988 and 870 Axis
images. Tuning the decoder alone makes whole-image FID, AlexNet
LPIPS and color error worse for both encoders.

Increasing the translator-only learning rate closes this gap in the
primary metric. Compared with joint training at 6e−6, the higher-rate
translator reduces H3 patch FID by 0.0505 ± 0.0095. The FLUX.2
difference of 0.0023 ± 0.0029 in favor of joint training is too small
to distinguish at this sample size. Higher-rate translator-only training
also improves whole-image FID and block color accuracy over joint
training on both Axis tests. The corresponding changes in PSNR are
+0.003 and −0.021 dB.

Independently tuning the two components and then connecting them gives
1.6191 and 0.5600 on Axis. This pair uses two training runs per source
and performs worse than leaving the original pair untouched. One possible
explanation is that each part learned to correct the same errors. The
measurements establish that these particular solutions combine poorly.

Restoring the original decoder *after* joint training raises patch FID
from 1.3311 to 3.3006 on H3 and from 0.4689 to 0.6191 on FLUX.2.
That differs sharply from the 1.3420 and 0.4858 obtained by training
the translator with the original decoder frozen from the start.
In particular, the H3 swap still gives 30.87 dB. PSNR alone would
miss most of the change in texture distribution.

## Confirmation on reserved 4KLSDB photos

Use the same weights and evaluation code on 1,000 different 1024²
photos from 4KLSDB shards 201 and 203. AR12 screened out matches
against Axis, training and the separate 4K test. The entire second
set stays outside weight and sampler selection.

At 6e−6 the H3 translator alone beats joint training by 0.0558 patch
FID. Joint training retains a small FLUX.2 edge of 0.0052. Tuning
only the decoder worsens patch FID on both sources. The higher-rate
translator-only run leads both sources, by 0.1139 on H3 and 0.0129
on FLUX.2 compared with joint training. Its mean PSNR is 0.019 and
0.063 dB lower. Combining the two independently tuned components
again performs worse than leaving both frozen.

| Encoder | Weight pair | Patch FID ↓ | Whole FID ↓ | PSNR ↑ | LPIPS ↓ | ΔE00 ↓ | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| H3 | Original pair | 1.4277 | 3.1511 | 29.652 | 0.05007 | 0.517 | 198.47 |
| H3 | Translator only | 1.2218 | 2.6211 | 30.370 | 0.04446 | 0.489 | 198.55 |
| H3 | Ay decoder only | 1.4852 | 3.9161 | 29.767 | 0.05042 | 0.615 | 206.76 |
| H3 | Joint | 1.2776 | 2.6146 | 30.548 | 0.04325 | 0.481 | 196.51 |
| H3 | Translator only, 2e−5 | 1.1636 | 2.4876 | 30.529 | 0.04317 | 0.467 | 198.72 |
| H3 | Trained separately | 1.5364 | 3.7232 | 30.271 | 0.04763 | 0.645 | 199.55 |
| H3 | Joint translator + original decoder | 3.0132 | 2.8961 | 30.543 | 0.06190 | 0.599 | 207.40 |
| H3 | Original translator + joint decoder | 2.0211 | 3.5366 | 29.311 | 0.06321 | 0.612 | 196.32 |
| FLUX.2 | Original pair | 0.5481 | 1.0337 | 34.934 | 0.01726 | 0.540 | 196.96 |
| FLUX.2 | Translator only | 0.5020 | 0.9467 | 35.434 | 0.01557 | 0.492 | 205.04 |
| FLUX.2 | Ay decoder only | 0.5701 | 1.4558 | 34.800 | 0.01769 | 0.606 | 212.35 |
| FLUX.2 | Joint | 0.4968 | 0.9473 | 35.561 | 0.01510 | 0.488 | 197.26 |
| FLUX.2 | Translator only, 2e−5 | 0.4839 | 0.8680 | 35.499 | 0.01515 | 0.466 | 205.25 |
| FLUX.2 | Trained separately | 0.6198 | 1.6304 | 35.064 | 0.01708 | 0.594 | 196.96 |
| FLUX.2 | Joint translator + original decoder | 0.6587 | 0.9395 | 35.238 | 0.01622 | 0.563 | 212.45 |
| FLUX.2 | Original translator + joint decoder | 0.5400 | 1.1281 | 34.840 | 0.01813 | 0.580 | 197.49 |

## How much can we attribute to each component?

Positive numbers represent reductions in patch FID. The first table
compares each 6e−6 arm with the unmodified pair. Excess over sum is
the joint improvement minus the two individual improvements. This
quantity depends on the metric and its scale. The second table shows
the additional gain from joint training over the indicated alternative.

| Photos | Source | Translator gain | Decoder gain | Joint gain | Excess over sum |
|---|---|---:|---:|---:|---:|
| Axis | H3 | +0.2445 ± 0.0188 | +0.0306 ± 0.0176 | +0.2554 ± 0.0232 | −0.0198 ± 0.0147 |
| Axis | FLUX.2 | +0.0555 ± 0.0048 | +0.0042 ± 0.0048 | +0.0723 ± 0.0055 | +0.0126 ± 0.0048 |
| Reserved | H3 | +0.2059 ± 0.0114 | −0.0575 ± 0.0126 | +0.1501 ± 0.0145 | +0.0017 ± 0.0105 |
| Reserved | FLUX.2 | +0.0461 ± 0.0031 | −0.0220 ± 0.0037 | +0.0513 ± 0.0041 | +0.0272 ± 0.0034 |

| Photos | Source | Joint over translator | Joint over decoder | Joint over separate pair | Joint over translator at 2e−5 |
|---|---|---:|---:|---:|---:|
| Axis | H3 | +0.0109 ± 0.0122 | +0.2247 ± 0.0156 | +0.2880 ± 0.0154 | −0.0505 ± 0.0095 |
| Axis | FLUX.2 | +0.0168 ± 0.0028 | +0.0681 ± 0.0036 | +0.0911 ± 0.0047 | +0.0023 ± 0.0029 |
| Reserved | H3 | −0.0558 ± 0.0074 | +0.2076 ± 0.0098 | +0.2589 ± 0.0109 | −0.1139 ± 0.0068 |
| Reserved | FLUX.2 | +0.0052 ± 0.0025 | +0.0733 ± 0.0028 | +0.1230 ± 0.0037 | −0.0129 ± 0.0023 |

The ± values give one local standard error from perturbing the weight
of each image in the real and reconstructed feature distributions
together. All sixteen patches from one image move together. The
[estimator](../../scripts/analysis/ar11_ayvae/paired_fid.py) checks the
feature-based patch FID against every reported score. These errors
describe sensitivity to the sampled images. The study has one training
seed and one decoding seed. It cannot resolve variability across
training runs, a separately tuned joint optimum, longer schedules,
or different architectures.

The FLUX.2 excess over the sum is positive on both sets. The H3
measure is small compared with its uncertainty or changes sign.
There is no stable additive split into “percent from each layer.”
The headline percentages are the single-arm improvement divided
by the joint improvement on Axis. They describe how much gain
a frozen decoder can retain at the same learning rate.

## What the original AR12 experiments established

On Axis v1 1k at 1024² with native means, no HFF, BF16 and seed 917,
the pretrained pair already outperformed the native decoder on patch
FID. Here the released pair and both training routes use four corrected
calls, shift 1.25, correction 0.55 and unit noise. The stock references
are native H3 tiled and FLUX.2 Klein direct. The training rows use raw
weights. These are the archived AR12 numbers.

| Training route | H3 patch FID ↓ | H3 PSNR ↑ | FLUX.2 patch FID ↓ | FLUX.2 PSNR ↑ |
|---|---:|---:|---:|---:|
| Native stock | 2.4689 | 29.785 | 0.7140 | 36.566 |
| Steppe base → Ay High | 1.5839 | 29.954 | 0.5425 | 35.844 |
| Translator only, velocity target, 0052/53 | 1.5469 | 29.992 | 0.5212 | 35.932 |
| Joint RGB, 0056/57 | 1.2400 | 31.035 | 0.4378 | 36.511 |

The [round 8](taiga_objectives.md#where-should-the-rgb-gradient-enter-the-flow)
velocity and RGB runs started from identical FP32 states within each
source. The complete saved RGB decoder state in 0052/53 is identical
to the original. That test also changed the objective, learning rate,
crop sizes and update count. In [round 5](../../research/ar12_taiga/log.md#round-5-results)
the one-call Medium readout alone gained 2–3% and the full model gained
15–16% at equal wall time. Neither comparison isolated the weights under
the same RGB objective and update count.

## Can the selected High weights be mixed with their ancestors?

Take 128 additional unused 4KLSDB images. Keep full-frame context
and evaluate the central 256² RGB crop with 64 pixels of surrounding
context. Use BF16 on CPU, common noise seed 2981, no HFF, and
byte-rounded RGB. The [probe](../../scripts/analysis/q013_taiga_components/legacy.py)
keeps the same sampler across swaps within each column and stage.

In the early rows, use the original base translator or 0052/53 raw
velocity weights or 0056/57 raw RGB weights. Use four calls at
1.25/0.55 with unit noise. For the selected H3 High, compare 0188
EMA to the original H3 base with two calls at shift 2/3, correction
0.66 and unit noise. For FLUX.2 High, compare 0189 raw to the original
502M quality translator from the start of 0059 with three calls at
shift 5/6, correction 0.40 and noise 0.75.

| Weights | H3 PSNR ↑ | H3 LPIPS ↓ | FLUX.2 PSNR ↑ | FLUX.2 LPIPS ↓ |
|---|---:|---:|---:|---:|
| Early original pair | 29.059 | 0.05265 | 34.575 | 0.01621 |
| Velocity-only translator + original decoder | 29.230 | 0.05147 | 34.847 | 0.01537 |
| Original translator + early joint decoder | 28.405 | 0.07437 | 34.065 | 0.01758 |
| Early joint translator + original decoder | 29.651 | 0.06872 | 34.165 | 0.01474 |
| Early joint pair | 30.157 | 0.04432 | 35.469 | 0.01317 |
| Selected models’ original pair | 29.749 | 0.05478 | 35.210 | 0.01400 |
| Original translator + selected decoder | 26.638 | 0.11286 | 34.969 | 0.01599 |
| Selected translator + original decoder | 26.250 | 0.11644 | 35.063 | 0.01360 |
| Selected pair | 30.093 | 0.04289 | 35.810 | 0.01172 |

The selected H3 pair improves AlexNet LPIPS over either single swap
on all 128 crops. On FLUX.2 the intact pair wins on 127 crops after
restoring the original decoder and 128 after restoring the original
translator. Replacing the decoder costs 3.84 dB on H3 and 0.75 dB on
FLUX.2. These losses measure compatibility after training. A model
trained with one part frozen gets a chance to adapt to that constraint.

There is also a difference between sharing a training recipe and
sharing the resulting weights. Holding the selected translator’s
output fixed and rendering it with the other source’s selected RGB
decoder gives 26.709 dB and 0.11591 LPIPS for H3, and 29.045 dB and
0.12525 LPIPS for FLUX.2. The matching RGB decoder wins on LPIPS
on all 128 crops in each direction. This swap keeps the same decoder
architecture and the same input shape. It changes only the learned
RGB weights.

We also repeated the cross-source swap with the two new joint models,
both trained at 6e−6, 5,600 updates and the same four-call sampler.
This controls for the selected models’ different capacities and training
histories. Use the same 128 crops, seed 2981 and no HFF. Every row
holds the translator’s predicted tensor fixed for each photo.

| Decoder behind the new joint translator | H3 PSNR ↑ | H3 LPIPS ↓ | FLUX.2 PSNR ↑ | FLUX.2 LPIPS ↓ |
|---|---:|---:|---:|---:|
| Original | 29.891 | 0.06078 | 34.850 | 0.01444 |
| Joint, same source | 30.059 | 0.04533 | 35.361 | 0.01352 |
| Joint, other source | 30.186 | 0.05688 | 34.441 | 0.02488 |

The source-matched decoder improves LPIPS over the other decoder
on 125 H3 and 128 FLUX.2 crops. H3 PSNR favors the FLUX.2 decoder by
0.127 dB despite its higher perceptual error. This does not establish
that a deliberately shared decoder could never work. It shows that
separately adapted readouts can be poor substitutes for each other.
