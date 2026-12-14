# AR09 · What a fast decoder needs to preserve

**2026-12-13 · [Round 37](../../research/ar09_vae/log.md#round-37--axis-v1-1k-60-minutes).**
The **0144 decoder** gave the lowest patch FID of the fast decoders
with every tested encoder, both on reconstruction and on Steppe 2×.
It decodes existing 0133 codes in 6.52 ms per 1024² image. With a
fresh encode, choose **0146 → 0144** for reconstruction (0.6335)
or **0147 → 0144** for 2× (2.4145). If decoder speed is secondary,
**0147 → 0133** gives the best 2× result here (1.9275).

For training, start with the simpler clean unfreezing schedule
of 0145. Combined with decoder 0144 it reached 0.6475 and 2.4207
without corrupting teaching codes. One seed gives limited evidence
for paying the extra cost of four-step denoising. Use **posterior
means only** with the original 0145–0147 checkpoints. For sampling
use the [separate restored copies](#sampling-needs-a-separate-safeguard).

Preserving the encoder fixes what a generative model has to learn.
It leaves open how the decoder handles a code that no training
photograph produced. Holding all 3,925 DiT predictions fixed, replacing
the original decoder with WiT costs about 12–14 FID. The same change
on 3,925 real encodings costs about 3 FID. Substituting spatially
matched detail from the original render recovers most of the gap.
Increasing high-frequency power alone fails.

## Axis v1 1k reconstruction

Each row uses raw bf16 weights, posterior means, no HFF, 1,000 RGB images
at 1024², PNG quantization and 16,000 native 256² Inception patches.
Latency is eager batch one on RTX 5090. The first three rows are
[existing references](ar09_frozen_decoders.md#axis-v1-1k-reconstruction).
Each new row adds an hour to 0141. Count this as a separate continuation
budget in comparisons with joint training.

| Model | patch_fid ↓ | FID ↓ | PSNR dB ↑ | MSE ↓ | ΔE00 ↓ | Encode / decode ms |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 0.7152 | 36.57 | 0.0004109 | 1.577 | 65.91 / 123.97 |
| 0133 local KVAE | **0.3076** | **0.2311** | **38.27** | **0.0003188** | **1.345** | 32.32 / 87.29 |
| 0141 starting WiT | 0.9312 | 0.9731 | 35.33 | 0.0005544 | 1.798 | 32.30 / 6.58 |
| 0144 frozen | 0.7135 | 0.7609 | 35.783 | 0.0005146 | 1.747 | 31.71 / 6.52 |
| 0145 gradual | 0.6596 | 0.6891 | 35.923 | 0.0004998 | 1.731 | 32.12 / 6.86 |
| 0146 Gaussian | 0.6553 | 0.6768 | 35.916 | 0.0005014 | 1.723 | 31.46 / 6.62 |
| 0147 four-step | 0.6701 | 0.6935 | 35.891 | 0.0005036 | 1.737 | 32.47 / 6.78 |

0144 gains 0.450 dB over 0141 on average and improves every photograph.
0145 gains another 0.140 dB on average and improves 999 of 1,000.
The tuned pairs beat FLUX.2 full on patch FID while still trailing
by about 0.65 dB. The 0.0043 difference between 0145 and 0146 is small
for one training seed. On these fixed weights the paired jackknife
standard error of that difference is 0.0013. It cannot measure
seed variation. 0145 improves over 0144 by 0.0539 ± 0.0020.
For scale, [an earlier two-seed comparison](ar09_vae.md) on another
architecture differed by 0.0136 patch FID.
An independent feature replay reproduced all four patch FIDs to
within 3e−8. Median decode times over three more measurements were
6.56, 6.67, 6.69 and 6.71 ms for 0144 through 0147. All four use
the same graph.

### Crossed reconstruction results

Each row holds the raw encoded images fixed. Each column holds the
decoder fixed. The original 0133 encoder is also the 0144 encoder.
All entries are Axis v1 1k patch FID with the same settings as above.

| Encoder ↓ / decoder → | 0133 | 0144 | 0145 | 0146 | 0147 |
|---|---:|---:|---:|---:|---:|
| 0133 = 0144 | 0.3076 | 0.7135 | 0.7503 | 0.7725 | 0.7664 |
| 0145 | **0.3007** | 0.6475 | 0.6596 | 0.6807 | 0.6751 |
| 0146 | 0.3031 | **0.6335** | 0.6418 | 0.6553 | 0.6579 |
| 0147 | 0.3008 | 0.6455 | 0.6568 | 0.6759 | 0.6701 |

All three tuned encoders help every decoder. The WiT trained with
the frozen encoder wins among the fast choices on every row.
With 0146 encoding, replacing its decoder with 0144 improves patch
FID from 0.6553 to 0.6335. PSNR slips from 35.916 to 35.896 dB
and full-image FID rises from 0.6768 to 0.7197. The same 0146 → 0144
combination scores 136.88 generation FID with the 0146 DiT, behind
134.65 for the original encoder with that decoder.

The original decoder also handles the changed codes well. Its
best patch FID here is 0.3007 with 0145, at 38.226 dB against
38.268 dB for the original pair. The best two-hour joint run
[0132](ar09_vae.md) remains ahead at 0.2487. All choices in this
matrix were selected on the same 1,000 images with one training
seed. See `reconstruction-matrix.png` for every PSNR.

### When the encoder starts helping

On the 24 full-size 4KLSDB monitors in CPU FP32, compare the two clean
runs. At 20 minutes both encoders and decoders match exactly. At 40
minutes only the last encoder blocks have moved within the encoder.
0145 leads 0144 by
0.185 dB, including 0.111 dB with the old codes. By 60 minutes its
lead is 0.127 dB on paired codes and it trails by 0.010 dB with the
old ones. All three tuned encoders drift by 7.49–7.75% of 0133's
channel SD. A full linear channel map fitted to half of the images
leaves 6.9–7.1% RMS error on the other half. Channel scaling alone
cannot undo these changes. See `training.png`.

## How much of generation quality follows the decoder?

The [five-minute DiT protocol](../../research/ar09_vae/learnability/README.md)
uses 21.925M parameters, class-conditional Imagenette 128², batch 192,
15,136 updates, seed 910, EMA 0.999 and 3,925 samples with seed 810.
The sampler uses 24 uniform Euler steps without guidance or HFF.
VAEs use raw weights and posterior means for the training cache.
The released FLUX.2 full and KVAE reference FIDs are 116.52 and 108.88.

The original 0133 DiT is shared by the three byte-identical encoders.
Each changed encoder gets a new DiT with the same views, initial seed,
training draws and sample noise. Each row uses its own training-set
normalization, undone before swapping decoders. Within a row all
six decoders receive the same raw codes. Lower generation FID is better.

| DiT trained on | 0133 | 0141 | 0144 | 0145 | 0146 | 0147 |
|---|---:|---:|---:|---:|---:|---:|
| 0133 = 0141 = 0144 | **122.35** | 134.89 | **134.65** | 135.35 | 135.73 | 136.03 |
| 0145 | 126.31 | 137.61 | 137.16 | **138.03** | 138.29 | 138.72 |
| 0146 | 126.12 | 137.19 | 136.88 | 137.84 | **137.99** | 138.49 |
| 0147 | 126.12 | 137.55 | 137.02 | 137.89 | 138.19 | **138.52** |

For 0146 the decoder change alone costs 13.38 FID on the first row.
Switching to its own DiT costs a further 2.27. Reversing the order
gives 3.77 and 11.87. The sizes depend on the comparison, but the
decoder accounts for most of the gap either way. The rows also
capture compatibility with each renderer. A decoder swap alone
cannot measure the intrinsic difficulty of a representation.

The extra hour lowers frozen 0144's reconstruction patch FID by
0.218, but its fixed DiT FID only moves from 134.89 to 134.65.
The paired KID change ×1000 is −0.044 ± 0.268 and the change in
Inception class accuracy is +0.18 ± 0.38 percentage points. Neither
shows a clear improvement. With the original decoder fixed, moving
from the 0133 DiT to the three fresh DiTs costs 3.10–3.36 in
KID ×1000 and 3.16–3.64 points of accuracy.

### Evidence independent of the RGB decoder

The [latent velocity test](../../research/ar09_vae/learnability/train.py)
uses each DiT's EMA weights, 100 held-out examples per class and
the same normal noise draw (seed 411). Each point is a single
velocity prediction after interpolation toward noise, without
RGB decoding. The [ridge probe](../../research/ar09_vae/learnability/latent_probe.py)
predicts class from the spatial mean and SD of the 32 standardized
channels. It fits on 9,469 examples and scores all 3,925 validation
images. Adjacent correlation and the entropy-based effective rank
use those training features before spatial pooling.

| Encoder | Velocity MSE 20% | 50% | 80% | Adjacent | Effective rank | Ridge accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 0133 = 0141 = 0144 | 1.171 | 0.951 | 0.835 | 0.588 | 23.45 | 82.65% |
| 0145 | 1.192 | 1.018 | 0.872 | 0.562 | 24.28 | 81.78% |
| 0146 | 1.194 | 1.022 | 0.874 | 0.561 | 24.32 | 81.71% |
| 0147 | 1.192 | 1.018 | 0.872 | 0.563 | 24.27 | 81.73% |

There is a real cost in the learned representation for this short
training budget. Despite channel standardization, every tuned
encoder has lower neighbor correlation and higher denoising error
at every tested level. These are associated changes. The test
cannot show that neighbor correlation causes the difference, or
predict convergence of a much larger diffusion model.

The [direction comparison](../../scripts/analysis/ar09_vae/response_overlap.py)
subtracts the original 0133 code from each tuned code on exactly the
same validation image. The three changes each measure 0.128–0.129
in 0133 training SDs and have pairwise cosines of 0.995–0.997.
After standardizing each encoder with its own training moments, the
changes still measure 0.110–0.112 with cosines of 0.993–0.997.
Most of the change in this test is common to the three runs despite
the different teaching codes.

### How generated and real codes differ

[Re-encoding](../../scripts/analysis/ar09_vae/response_generation.py)
the original decoder's rendering changes the generated codes by
0.432 channel SD RMS, against 0.158 for real images. Re-encoding
partly narrows the decoder gap. The following FIDs use the same
reference set and the first row of the previous experiment. The
first column uses real validation inputs in the same resolution.
The last column starts at the re-encoded sample and adds white
noise with the same per-image, per-channel RMS as the change from
re-encoding.

| Decoder | Real codes | DiT codes | Re-encoded DiT | Matched white noise |
|---|---:|---:|---:|---:|
| 0133 | 2.42 | 122.35 | 121.76 | 127.64 |
| 0141 | 6.11 | 134.89 | 132.70 | 139.14 |
| 0144 | 5.23 | 134.65 | 131.88 | 137.94 |
| 0145 | 5.33 | 135.35 | 132.69 | 138.39 |
| 0146 | 5.30 | 135.73 | 132.64 | 136.94 |
| 0147 | 5.45 | 136.03 | 133.10 | 138.14 |

Gaussian training helps under synthetic white noise. Its advantage
over 0145 reverses on actual DiT samples. The gaps on real and
generated codes are comparisons of distributional scores on different
populations. Their difference alone cannot identify the cause.

## Which part of the rendered image matters?

For an [RGB intervention](../../scripts/analysis/ar09_vae/response_swap.py)
use the two independently rendered versions of each fixed DiT sample.
Apply a separable blur with taps (1, 4, 6, 4, 1) / 16 and reflected
padding. Call this the coarse image and the remaining signed RGB
residual the detail. Swap these two parts between decoders, then
round and clip back to bytes. Inception uses the same features and
reference as the DiT evaluation. The original renders replay the
archived GPU scores. The CPU check uses a separate output directory.

| Render on identical 0133 DiT samples | FID ↓ | Inception class ↑ | Finest luma power vs 0133 |
|---|---:|---:|---:|
| 0133 | 122.35 | 58.14% | 100% |
| 0141 | 134.89 | 52.00% | 57.7% |
| 0141 with detail boosted to match power | 137.02 | 51.11% | 99.2% |
| 0141 with local contrast matched | 135.38 | 51.85% | 69.9% |
| 0141 with 0133 detail magnitude in Fourier space | 138.04 | 53.53% | 92.8% |
| 0141 with 0133 detail phase in Fourier space | 134.52 | 54.62% | 56.3% |
| 0133 coarse + 0141 detail | 132.34 | 53.25% | 57.4% |
| 0141 coarse + 0133 detail | **124.33** | **57.86%** | 99.0% |

The last row recovers 84.2% of the FID difference and 5.86 ± 0.52
percentage points of nearest-class accuracy. Its KID improves by
4.20 ± 0.52 in units of 0.001. The uncertainties here are paired
standard errors with the same generated samples and class labels.
The original decoder supplies information to this test. It would
remove the speed benefit if used during inference.

The [spectrum](../../scripts/analysis/ar09_vae/response_spectrum.py)
uses Hann-windowed luminance at 0.375–0.5 cycles per pixel. With
real codes, 0144 retains 86.5% of the original power there with a
correlation of 0.655 to 0133. With DiT codes these fall to 69.3%
and 0.573. For 0147 the latter values are 73.9% and 0.565.
Adding energy is easy. Predicting where to put it is harder.

### Does the detail result survive another hour?

On all four continuations, substitute the same reference detail
everywhere, only near the image center, only near its border or
with a one-pixel displacement to the right. The center weight ramps
linearly from zero 12 pixels inside the edge to one at 20 pixels.
The complementary border weight covers about 44% of the image.
The shifted intervention reflects the source at the left edge.
All scores are FID for the same 3,925 generations. The intact 0133
reference remains 122.35.

| WiT | Unchanged | Boost | Border | Center | Shift 1 px | All detail | Gap recovered |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0141 | 134.89 | 137.02 | 132.42 | 126.02 | 129.23 | 124.33 | 84.2% |
| 0144 | 134.65 | 136.06 | 131.91 | 125.60 | 128.93 | 123.81 | 88.2% |
| 0145 | 135.35 | 136.70 | 132.53 | 126.21 | 129.59 | 124.45 | 83.8% |
| 0146 | 135.73 | 137.08 | 132.69 | 126.30 | 129.47 | 124.42 | 84.6% |
| 0147 | 136.03 | 137.37 | 132.92 | 126.49 | 129.55 | 124.43 | 84.8% |

For 0144, moving the supplied detail by one pixel drops recovery
from 88.2% to 46.5%. The center alone gives most of the benefit.
This weakens the idea that the 128² gap is primarily a border
artifact. A shift also breaks alignment to the low-frequency
component, so it cannot identify the precise missing operation.
See `detail-transfer.png` and `dit-swaps-0144-cuda.png`.

### How much is semantic?

Inception nearest-class predictions change for 1.43% of real codes
and 21.02% of generated codes when swapping 0133 for 0144. That is
a property of this classifier on this population. For a second view,
[CLIP ViT-L/14](../../scripts/analysis/ar09_vae/response_semantics.py)
uses the same generated PNG bytes, ten fixed prompts, existing CPU
real-image embeddings and FP32 GPU vision inference with TF32 disabled.
The minimum cosine over 40 replayed real embeddings was 0.9999998.

| Fixed 0133 DiT rendering | CLIP class ↑ | Class changes vs 0133 | CLIP feature distance ↓ |
|---|---:|---:|---:|
| 0133 | 39.29% | 0% | 205.35 |
| 0141 | 39.03% | 17.81% | 219.77 |
| 0141 with 0133 detail | 39.52% | 9.45% | 217.01 |
| 0141 with 0133 coarse | 38.75% | 16.05% | 214.19 |
| 0144 | 39.26% | 17.96% | 215.61 |
| 0145 | 39.18% | 18.01% | 217.33 |
| 0146 | 38.96% | 17.58% | 216.85 |
| 0147 | 39.13% | 17.58% | 217.56 |

The last column is squared Fréchet distance on raw image embeddings.
The class accuracies for the four continuations fall within one paired
standard error of 0133, about 0.52 percentage points. The features
and individual decisions change even when average accuracy barely moves.
This limits any claim that the FID gap measures semantic learnability.

## Reusing the 120-minute Steppe upscaler

The [2× benchmark](ar09_steppe.md#2026-12-13--steppe-2-on-axis-v1-1k)
uses Axis v1 1k 512² → 1024², raw weights, posterior means, 30 Euler
steps, shift 2, temperature 1, seed zero, no HFF. FLUX.2 full uses its
own previous 120-minute Steppe. Every other row decodes **identical**
raw predictions from the 0133 encoder and Steppe. Their standardized
latent MSE is 0.466253. Only the RGB rendering changes.

| Decoder | patch_fid ↓ | FID ↓ | PSNR dB ↑ | LR MSE ×10⁴ ↓ | Chroma ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full, own model | 2.2439 | 2.6161 | 29.900 | 8.369 | 2.014 |
| 0133 | **1.9906** | **1.7077** | **30.386** | **7.536** | **1.866** |
| 0141 | 2.7678 | 2.3174 | 30.305 | 7.822 | 1.957 |
| 0144 | 2.5254 | 2.1350 | 30.327 | 7.756 | 1.935 |
| 0145 | 2.5816 | 2.1691 | 30.314 | 7.760 | 1.936 |
| 0146 | 2.6194 | 2.1653 | 30.320 | 7.748 | 1.932 |
| 0147 | 2.5732 | 2.1677 | 30.305 | 7.785 | 1.941 |

The frozen continuation closes 31% of the 0141 gap. Four-step
training beats matched Gaussian by 0.0463 ± 0.0059 patch FID and
clean unfreezing by 0.0084 ± 0.0032. The latter difference is small
for one seed. It still trails frozen 0144 by 0.0478. Paired errors
use a 20-group jackknife, removing the same 50 images at a time
and retaining all sixteen patches of each image together. This
quantifies sensitivity to the benchmark photos only.

### Change the low-resolution encoder too

Use each new encoder for the 512² input and pass its posterior mean
through the **same 0133 Steppe**, with the original 0133 training
statistics, shift and noise. The first eight frozen examples reproduced
the stored codes exactly. This is a transfer test. We did not retrain
Steppe for these encoders. Changes below are RMS in 0133 channel SDs
against the original 0133 input or output. The target for latent MSE
stays the original HR code.

| Pair | patch_fid ↓ | FID ↓ | PSNR dB ↑ | Input change | Output change | Standardized latent MSE |
|---|---:|---:|---:|---:|---:|---:|
| 0133 | **1.9906** | **1.7077** | 30.386 | 0 | 0 | 0.46625 |
| 0141 | 2.7678 | 2.3174 | 30.305 | 0 | 0 | 0.46625 |
| 0144 | 2.5254 | 2.1350 | 30.327 | 0 | 0 | 0.46625 |
| 0145 | 2.4531 | 2.0531 | 30.447 | 0.0943 | 0.0578 | 0.46212 |
| 0146 | 2.4829 | 2.0349 | **30.473** | 0.0967 | 0.0740 | 0.46210 |
| 0147 | 2.4312 | 2.0495 | 30.447 | 0.0941 | 0.0574 | **0.46203** |

The best complete WiT pair changes from 0144 on stored predictions
to 0147 on fresh encodes. Using 0147 on both sides gains
0.1419 ± 0.0079 patch FID over its decoder alone and 0.0942 ± 0.0071
over frozen 0144. Its lead over clean 0145 is 0.0219 ± 0.0028.
0146 leads the fast pairs on full-image FID and PSNR. The original
0133 and released FLUX.2 full still lead all the fast pairs on
Steppe patch FID. See `steppe-fixed.png` and `steppe-paired.png`.

The primary effect of changing the condition is also shared. Subtract
the prediction with the 0133 encoder from each new prediction.
In standardized coordinates the three differences have pairwise
cosines of 0.957–0.985 across all 1,000 images. Their cosines to the
direction from the original prediction to the original HR code are
just 0.095–0.096. Even this small component toward HR is enough to
reduce latent MSE on 924, 847 and 927 images respectively. All
three reduce overall standardized MSE by about 0.9%.

### Which encoder and decoder to combine for Steppe

To isolate the gains, [replay](../../scripts/analysis/ar09_vae/response_condition.py)
the full 1,000-image 2× test once for each changed encoder. Each of
the 158 stored predictions per encoder matched exactly. Raw and
standardized latent errors also matched the original GPU scores for
every image. Decode each row of predictions with all five decoders.
The 0133 Steppe, sampler and benchmark stay fixed. Only the VAE
halves vary. This table reports patch FID.

| LR encoder ↓ / HR decoder → | 0133 | 0144 | 0145 | 0146 | 0147 |
|---|---:|---:|---:|---:|---:|
| 0133 = 0144 | 1.9906 | 2.5254 | 2.5816 | 2.6194 | 2.5732 |
| 0145 | 1.9321 | 2.4207 | 2.4531 | 2.4835 | 2.4380 |
| 0146 | 1.9451 | 2.4287 | 2.4580 | 2.4829 | 2.4440 |
| 0147 | **1.9275** | **2.4145** | 2.4474 | 2.4736 | 2.4312 |

**The same pattern holds in every row and column.** The 0144 decoder
wins among the fast choices regardless of encoder. Each tuned
encoder helps every decoder. With 0144 decoding, clean unfreezing
alone takes the score from 2.5254 to 2.4207. This captures about
94% of the improvement to 2.4145. The extra 0.0062 ± 0.0021 from
the four-step encoder requires a second training seed before paying
for a teacher cache in a long run. At the 0147 encoder, swapping
the decoder back to 0144 gains 0.0168 ± 0.0035 patch FID and
0.005 dB while full-image FID worsens from 2.0495 to 2.0707.

For the slower 0133 decoder, the 0147 encoder improves on the original
two-hour result by **0.0631 ± 0.0069** patch FID and **0.137 dB**.
The resulting 1.9275 is a transfer result using the same two-hour
Steppe. The 0145 encoder is close at 1.9321, a 0.0047 ± 0.0021 gap.
For 0146 the corresponding score is 1.9451 with the best PSNR at
30.535 dB. The fast 0147 → 0144 option still trails the slower
0147 → 0133 option by 0.4870 ± 0.0235 patch FID and the full
FLUX.2 reference by 0.1706. See `steppe-matrix.png`.

## Sampling needs a separate safeguard

I used the posterior mean in the live part of training so its inputs
would match the cached codes and downstream inference. In 0133 a
posterior sample entered the reconstruction loss during training.
Here KL was still enabled at 1e−4, but the log variance outputs
received no reconstruction gradient. Their KL term alone prefers
unit variance. The paired means improved while ordinary posterior
samples deteriorated badly.

On 24 matched 256² 4KLSDB crops in CPU FP32 the RMS predicted
standard deviation divided by the empirical channel SD was 2.02%
with 0144 and about 113% after unfreezing. The variance contribution
to KL fell from 4.038 to about 0.039. In 0146, using the original
variance with the new mean raised sample PSNR from 18.31 to 33.73 dB.
[Restoring just the output projection](../../scripts/analysis/ar09_vae/response_variance.py)
gave the same rescue, with 2.26% relative RMS. The rest of the
tuned encoder stayed in place. See `posterior.png`.

The [full check](../../scripts/analysis/ar09_vae/response_sampling.py)
uses raw bf16 weights, Axis v1 1k 1024², no HFF, one identical
standard normal draw per image across models, CUDA seed 3733 and
batch four. The restored variant uses 0133's last 32 output filters and
biases for log variance. 0144 already has those exact weights. Mean
latents were bit-identical before and after the change on every
image. All 4,000 mean PSNRs replayed within 1e−6 dB of the benchmark.

| Run | Mean PSNR | Native sample PSNR | Restored sample PSNR | Restored sample patch_fid |
|---|---:|---:|---:|---:|
| 0144 | 35.783 | 35.779 | 35.779 | 0.7136 |
| 0145 | 35.923 | 19.096 | 35.918 | 0.6611 |
| 0146 | 35.916 | 19.235 | 35.910 | 0.6564 |
| 0147 | 35.891 | 19.133 | 35.885 | 0.6706 |

A fifth replay crossed 0146 encoding with 0144 decoding. The native
sample scored 19.115 dB. Restoring the variance projection gave
**35.891 dB and 0.6352 patch FID**, close to the mean's 35.896 dB
and 0.6335 patch FID. All 1,000 mean checks passed again.

These results support keeping the original variance projection fixed
during mean-based tuning, with explicit monitoring of sampled
reconstruction since the features underneath still change. For a
general VAE, prefer a sampled reconstruction path and keep the
mean-based downstream checks as well. This intervention does not
establish posterior calibration or learnability with sampled latents.

[Separate research copies](../../scripts/analysis/ar09_vae/response_checkpoint.py)
called `model_restored_variance.pt` are available locally for
0145–0147 alongside their original checkpoints. All other parameters
match exactly. The standard loader still uses `model.pt`. None of
the mean-based results required these copies.

## What the four runs isolate

All four continue the same [0141 checkpoint](ar09_frozen_decoders.md).
It contains the 34.77M encoder from the two-hour local KVAE conversion
0133 and a 10.14M WiT decoder that had already trained for 30 minutes.
Everything in this report uses RGB, stride eight and 32 latent channels.
The attention windows and normalizations are local. The decoder uses
four alternating window blocks followed by pixel shuffles, with no DCT.
The architecture stays fixed. All four arms completed 31,976 updates
(511,616 crops) in 3,600.79 s. Checkpoints at 1,200.77 and 2,400.04 s
correspond to 12,008 and 23,528 updates. The continuation has its
own budget.

| Run | Encoder schedule | One quarter of decoder inputs | Direct comparison |
|---|---|---|---|
| [0144](../../research/ar09_vae/runs/run_0144.py) | Frozen | Clean 0133 codes | More decoder training from 0141 |
| [0145](../../research/ar09_vae/runs/run_0145.py) | Gradual | Clean 0133 codes | 0144 measures the effect of release |
| [0146](../../research/ar09_vae/runs/run_0146.py) | Gradual | Matched Gaussian perturbations | 0145 measures the effect of white noise |
| [0147](../../research/ar09_vae/runs/run_0147.py) | Gradual | Four-step conditional denoising | 0146 measures the effect of error structure at matched energy |

Each batch contains 16 aligned 256² crops of 1024² 4KLSDB photographs.
Eight inputs use the current posterior mean computed on the crop.
Four use cached full-image means from 0133. Those 12 targets are real
RGB. The remaining four targets are the **original 0133 decoder's
rendering of the supplied codes**, computed before cropping. Forcing
a changed code to reproduce the unaltered photograph would also
penalize plausible changes to texture. This design instead asks how
well WiT can mimic the original decoder away from clean codes. It
does not directly penalize the difference between two responses.
The teaching set uses 4KLSDB and excludes the known Axis overlaps.

The photo pool uses the first 20,000 cached rows excluding 24
monitoring indices. The 4,096 paired teaching images are sampled
from that pool. The monitoring set is disjoint from this continuation
and the 0141 decoder fit. The earlier parent training could have seen
some of these photographs. The primary benchmark remains Axis v1 1k.

All arms share the training draws, checkpoint, optimizer initialization
and wall clock. Gloo exchanges elapsed time after eight updates. Each
GPU has an independent model and optimizer. A faster arm waits for
the slowest to match the number of examples. CUDA graph warmup and
the 451-second teacher cache build are outside the one-hour clock.
The weights after warmup match the original hashes. The optimizer
state starts from zero.

The loss is RGB L1 on [−1, 1] + 0.25 × (VGG LPIPS + 1.2 × Gram) +
1e−4 × KL + 0.02 × standardized mean-squared code drift. The last two
terms act on the live posterior. Drift is measured on its central
16×16 sites to reduce cropping effects. KL and drift have no gradient
into the decoder with the encoder frozen. The 0141 fit had Gram 0.6,
a smaller photo pool and no teaching set. A comparison with 0141
therefore combines additional time and a recipe change.

AdamW uses β = (0.9, 0.99), weight decay 0.01 and separate unit norm
clips for encoder and decoder. Decoder LR ramps to 1e−4 over 400 updates.
After 20 minutes the bottleneck, last affine and output convolution
start updating at up to 5e−6. After 40 minutes the earlier encoder
blocks join at up to 1e−6. Each newly active group warms up for one
minute, subject to the common linear decay over the last 45% of the
run. The LR floor is 1% of peak. The frozen control keeps its encoder
unchanged throughout.

## What kind of noise the decoder sees

Start from an encoded HR photo. Subtract the bilinearly enlarged LR
code and standardize in the original Steppe residual coordinates.
Interpolate toward Gaussian noise by one of four fractions. Denoise
with four uniform Euler steps to zero, conditional on the original
LR code, using the 120-minute 0133 Steppe weights. Convert back to raw
coordinates. For 0146, draw independent Gaussian noise and match the
resulting RMS change **for each image and each channel**. All 640
array checksums passed. The largest mismatch across 131,072 channel
norms was 8.9e−6 in raw latent units.

The table uses channel-standardized HR coordinates. Alignment means
the cosine between the applied change and the original HR residual.
Residual size is RMS after the change divided by the RMS before it.
The last column assigns each image's top 10% of spatial locations by
clean residual energy, then measures their share of the edit energy.
Values are image averages. The last row is a separate Axis
check with 128 photos and the standard 30-step Steppe predictions.

| Starting fraction | Change in channel SD | Alignment, white / Steppe | Residual size, white / Steppe | Energy share, white / Steppe |
|---|---:|---:|---:|---:|
| 0.15 | 0.131 | 0.000 / −0.100 | 1.013 / 0.997 | 10.0% / 10.3% |
| 0.35 | 0.303 | 0.000 / −0.237 | 1.067 / 0.981 | 10.0% / 10.8% |
| 0.60 | 0.466 | 0.000 / −0.372 | 1.151 / 0.948 | 10.0% / 11.9% |
| 0.90 | 0.578 | 0.000 / −0.476 | 1.223 / 0.908 | 10.0% / 13.3% |
| Full prediction | 0.674 | 0.000 / −0.455 | 1.305 / 0.968 | 10.0% / 14.3% |

Steppe errors tend to replace detail in the original residual. White
noise mostly adds energy. Four-step denoising captures the negative
alignment and part of the spatial concentration. Even the strongest
treatment has smaller average edits than the full prediction, and
its residual shrinks more. This limits how closely the training
distribution matches downstream use. See `latent-edits.png`.

## Noise robustness and the response to an edit

The [standard white-noise check](ar09_noise.md) uses 256 evenly
spaced 1024² 4KLSDB images to calibrate each model's per-channel
latent SD and 24 for decoding. Raw weights, posterior means, no HFF,
matched white draws with seed 9. PSNR here measures change from
that decoder's own clean output. A high score can also result from
suppressing detail. Smooth noise is normalized after filtering.
The last column compares the RMS change in the error across an
eight-pixel boundary with the RMS across interior pixel pairs at 10%.
Ratios close to one indicate little periodic excess.

| Model | 2% dB | 5% dB | 10% dB | 20% dB | Smooth 10% dB | Boundary ratio |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 52.85 | 45.67 | 39.91 | 34.13 | 34.64 | 0.995 |
| Qwen-Image 2.1 | 42.84 | 35.83 | 30.64 | 24.99 | 35.49 | — |
| 0133 | 52.78 | 45.35 | 39.48 | 33.54 | 33.14 | 1.004 |
| 0141 | 53.37 | 46.05 | 40.12 | 34.05 | 32.91 | 1.042 |
| 0144 | 53.22 | 45.96 | 40.04 | 33.97 | 32.95 | 1.038 |
| 0145 | 53.26 | 45.99 | 40.08 | 34.01 | 32.92 | 1.039 |
| 0146 | 53.32 | 46.03 | 40.11 | 34.04 | 32.94 | 1.040 |
| 0147 | 53.12 | 45.96 | 40.07 | 34.01 | 32.92 | 1.042 |

**Does WiT react to the same change like 0133?** On 128 fixed Axis
photos, encode once with 0133. For each decoder compute the RGB
difference between the edited and the unedited code. Subtract the
same difference for the reference decoder, then take RMS over all
pixels, photos and channels on the 0–255 scale. This removes any
constant error on the clean rendering and tests the *change*.
For example a decoder returning exactly the same image on every
edit would have error equal to the reference's response size.

| Decoder | 10% white | 10% Steppe direction | Four-step | Matched white for full | Full 30-step |
|---|---:|---:|---:|---:|---:|
| 0133 response size | 2.950 | 1.804 | 7.298 | 10.568 | 11.280 |
| 0133 mismatch | 0 | 0 | 0 | 0 | 0 |
| 0141 mismatch | 1.374 | 1.397 | 4.246 | 5.779 | 6.143 |
| 0144 mismatch | 1.335 | 1.368 | 4.054 | 5.531 | 5.822 |
| 0145 mismatch | 1.335 | 1.367 | 4.049 | 5.531 | 5.818 |
| 0146 mismatch | 1.328 | 1.363 | 4.040 | 5.314 | 5.813 |
| 0147 mismatch | 1.343 | 1.371 | 4.072 | 5.481 | 5.857 |

For 0146 versus clean 0145 the reduction under strong white noise
is 0.216 levels, paired 95% image bootstrap interval 0.203–0.231.
For the actual Steppe changes of identical per-channel energy it
is 0.005 with interval −0.003 to 0.012. Four-step training slightly
increases the mismatch on both four-step and full edits. Its better
end-to-end Steppe patch FID therefore cannot be attributed to
closer reproduction of the teacher response on these codes.

At equal 10% RMS the 0144 response projects onto the reference
with gain 0.830 for white noise and just 0.556 in the Steppe direction.
The corresponding cosines are 0.893 and 0.671. The share of energy
in the highest-gradient tenth of the photograph is already close
for white noise, 37.08% versus 37.79% for 0133. Similar edge
concentration can hide large differences in the direction and
magnitude of detail changes. For an illustration see
`edits-0066.png` and `edits-0808.png`.

## Locality and the size of the generation probe

For both encoder and decoder, a 192-pixel aligned margin around
a 256² output core sufficed in the [dependency tests](../../scripts/analysis/ar09_vae/response_locality.py).
For the decoder this is 24 latent positions. With unchanged tensor
shape, zeroing everything outside that margin changed the central
values by exactly zero on Axis 0350 and 0841 for all four pairs.
Changing the tensor shape by cropping still gives bf16 rounding
differences of up to 0.00586 RGB in unit coordinates. Align to the
64-pixel window grid when tiling.

Decode the same four interior 128² patches per photo on the 128
Axis controls, once with full context and once alone. For 0144
versus 0133, clean rendering disagreement rises from 5.10 to 8.26
RMS byte levels. On fixed Steppe outputs it rises from 5.62 to 8.61.
On clean codes 0133 changes by 8.06 levels due to the crop alone
and 0144 by 4.07. Very small images magnify this difference.
The DiT experiment is an informative stress test at 128².
The full-resolution Steppe test measures a separate use case.

## What to try next

Start from 0144 and hold the encoder fixed to isolate the decoder.
Compare clean teaching, the four-step teaching used here and teaching
on final samples from a DiT or the full 30-step Steppe. Use training
images and fresh generated samples distinct from the evaluation sets.
For each generator, compare matching the original decoder's RGB output
alone against adding a loss on how the **signed detail changes** between
a clean code and its perturbed or generated counterpart. Use the same
low-pass filter as in the detail intervention. A convincing result
would improve held-out predictions from both generators while keeping
clean reconstruction and latency competitive. The detail substitution uses the slower decoder at inference.
Whether a fast decoder can learn to predict that detail is open.

Separately, repeat clean gradual unfreezing with posterior samples
in the live reconstruction loss. Compare with keeping the variance
projection frozen. Monitor both samples and means, and run the short
DiT again before taking a better roundtrip as a general improvement.

## Files and replay

Follow the [replay instructions](../../research/ar09_vae/instruction.md#continuing-the-0133-encoder-and-0141-wit-decoder).
The [crossed evaluation](../../scripts/analysis/ar09_vae/response_axis.py)
builds a mixed model by loading the decoder run and substituting the
other run's encoder. Keep both halves in raw coordinates and retain
the original 0133 Steppe statistics. For sampling, take the encoder
from the restored copy in
`outputs/research/ar09_vae/run_0146/checkpoints/` or the corresponding
0145 or 0147 directory. The decoder needs no change.

The four paired scores are in `outputs/analysis/ar09_vae/results_60min.csv`.
The two full grids are `reconstruction_matrix.csv` and `steppe_matrix.csv`
in `outputs/analysis/ar09_vae/responses/`. Intermediate training caches
and replay arrays can be regenerated from the recorded settings.

The PNGs in `dev/ar09_vae/images/responses/` include `overview.png`,
`reconstruction-matrix.png`, `steppe-matrix.png`, `generation-matrix.png`,
`detail-transfer.png`, `dit-swaps-0144-cuda.png`, `training.png`,
`posterior.png`, `axis.png`, `steppe-fixed.png`, `steppe-paired.png`,
`latent-edits.png`, `edits-0066.png`, `edits-0808.png` and `dit-fixed.png`.
The CPU noise illustrations are in the parent directory under
`round37-detail.png`, `round37-errors-8x.png`, `round37strong-detail.png`
and `round37strong-errors-8x.png`.
