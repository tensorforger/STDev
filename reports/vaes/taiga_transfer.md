# Taiga · Transferring a pretrained decoder to frozen H3 and FLUX.2

2026-12-23 · AR12, first five rounds · Eight RTX 5090 GPUs

A pretrained AyVAE RGB renderer can decode two different native latent
spaces after a short adaptation. **Initialization mattered more than
adding modulation.** With the same 30-minute budget, transferring the
renderer instead of fitting it from scratch lowered patch FID by 32%
on H3 and 37% on FLUX.2. A second route keeps a learned internal
translator. Tuning that entire path helps the Medium renderer. The
same schedule degrades the High renderer on the primary metric.

[Protocol and commands](../../research/ar12_taiga/instruction.md) ·
[Run log](../../research/ar12_taiga/log.md) ·
[Reference revisions and adapters](../../research/ar12_taiga/references.md) ·
[Measurements](../../research/ar12_taiga/results.json) ·
[Training histories](../../research/ar12_taiga/training.json)

## Evidence on clean means

Axis v1 1k. Decode all 1,000 images at 1024² from the same native
posterior means per source. No HFF. Evaluate the byte-rounded output
on 16,000 non-overlapping 256² patches and the same 1,000 whole
images. PSNR is the mean of the individual image scores. The
[benchmark](../../research/ar12_taiga/benchmark.py) measures median
latency on one RTX 5090 using batch one, six warmups, 31 synchronized
wall-clock calls from normalized FP32 means to floating RGB.
No CUDA graphs in these comparisons. Latency includes random draws,
packing, translation and stitching where applicable. Encoding and
transfers are outside the timer.

| Source | Weights and decoder | Patch FID ↓ | Whole FID ↓ | PSNR dB ↑ | ms ↓ |
|---|---|---:|---:|---:|---:|
| H3 | MiniMax native | 2.4689 | 4.367 | 29.78 | 46.27 |
| H3 | madebyollin TAEH3 | 14.8214 | 11.519 | 28.01 | 5.66 |
| H3 | 0024 scratch | 3.8716 | 5.820 | 29.28 | 6.81 |
| H3 | 0026 transfer | 2.6189 | 4.554 | 29.86 | 6.82 |
| H3 | 0028 transfer + shifts | 2.4146 | 4.429 | 29.92 | 6.89 |
| H3 | 0032 learned one-pass Medium | 1.6741 | 2.786 | 31.03 | 34.14 |
| H3 | Steppe → Ay High, four calls | 1.5839 | 3.099 | 29.95 | 218.70 |
| FLUX.2 | BFL full native | 0.7140 | 0.715 | 36.57 | 172.96 |
| FLUX.2 | BFL Small | 0.6804 | 0.782 | 36.53 | 120.24 |
| FLUX.2 | madebyollin TAEF2 | 2.2518 | 3.621 | 32.87 | 7.34 |
| FLUX.2 | 0025 scratch | 1.0985 | 2.270 | 33.92 | 6.82 |
| FLUX.2 | 0027 transfer | 0.6887 | 1.426 | 35.51 | 6.88 |
| FLUX.2 | 0029 transfer + shifts | 0.6499 | 1.416 | 35.56 | 7.12 |
| FLUX.2 | 0033 learned one-pass Medium | 0.6241 | 1.097 | 35.80 | 33.90 |
| FLUX.2 | 502M Steppe → Ay High, four calls | 0.5120 | 0.971 | 36.09 | 668.47 |

Taiga rows are the raw final weights of those trials in BF16.
0024–0029 are deterministic. 0032/33 use one fixed-time rectified
flow prediction, unit Gaussian input, guidance 1, seed 917. The four-call
controls use the released H3 base or the 90-minute FLUX.2 quality EMA
with Ay High, time shift 1.25, correction 0.55 and unit noise, seed 917.
Use the inventory for native and tiny weight IDs.

**The winning method depends on the metric.** 0032 beats H3 stock on
both FIDs, PSNR and latency. At about one fifth of stock FLUX.2
latency, 0033 wins on patch FID but loses 0.76 dB and 0.38 whole-image
FID. The faster direct models also retain less one-pixel gradient
energy than stock. Repeated comparisons on Axis inform model
selection. These scores alone do not establish generalization.

## What transferred

1. **Encode full frames.** The 4KLSDB training set contains 19,957
   screened photos at 1024². Training batches use aligned 256² crops
   from full-frame means. A pooled descriptor of the complete source
   modulates all local tiles. Limiting that descriptor to the central
   crop costs 7.68 dB on the separate 128-photo FLUX.2 probe for
   0005 and under 0.01 dB on H3 for 0004.
2. **Start with a compatible first projection.** For 0026–0029, fold
   the Steppe source-to-Ay affine, inverse standardization and constant
   opaque-alpha code into the first layer and the modulation map.
   H3 predicts four stride-eight positions from each stride-16 token.
   FLUX.2 operates at stride eight. Copy the width-384 trunk and
   192/96 upsampling layers, keeping the 12 RGB output phases. The
   [direct model](../../research/ar12_taiga/conditioned_v1.py) has no
   translator at inference. An independent [ridge fit](../../scripts/analysis/ar12_taiga/fit_alignment.py)
   provides a way to initialize this projection for a new source.
3. **Keep perceptual supervision and compare texture losses.**
   [Round 2](../../research/ar12_taiga/log.md#round-2-results) favored
   hinge critics on three resolutions of frozen, normalized VGG
   features. At 20 minutes they improved patch FID by 15% and 13%
   over the continuation controls, with a cost of 0.28 and 0.35 dB.
   A plain RGB patch critic and the combined log-wavelet and quantile
   term both missed this result.
4. **Shift the feature losses together.** 0028/29 use L1 in registered
   RGB plus VGG distance at 0.25, Gram 0.6 and the three critics at
   0.01. Shift both inputs to the feature network by the same random
   integer offsets in [−8, 7] per axis, reflecting edges. AdamW
   peak LR 0.0002, 400 warmup updates, batch 16. The shifts gave a
   further 7.8% and 5.6% patch FID improvement. They also increased
   the RMS of the repeating luma error on 12 fixed images. Removing
   a mean phase pattern after training harmed patch FID on six trials.
5. **For a larger latency budget, keep the nonlinear translator.**
   [Round 5](../../research/ar12_taiga/log.md#round-5-results) folded
   the released one-call conditioning and gates into 16 shifted
   transformer blocks and attached an RGB readout. Fine-tune all
   decoder weights at peak LR 0.00002 for 25 minutes, batch 8.
   Training the entire path won over readout-only tuning on both
   sources with both readouts. Versus the starting weights, Medium
   improved patch FID by 15–16%. High lost 11.4% on H3 and 3.2% on
   FLUX.2 despite increasing PSNR. Keep the original four-call High
   as a control for any further tuning.

These times exclude learning the imported weights. Comparisons with
scratch models measure the value of reusing the available weights.
They do not compare equal lifetime training compute.

## 2026-12-24 update · High without a matching translator

A predictor from the other encoder already gives a useful starting
point. Fit a new baseline map into Ay coordinates and a new first
convolution for the predictor's context path on 512 screened training
pairs. Preserve the remaining 16-layer velocity predictor. Keep the
native encoder frozen throughout.

1. In [0098](../../research/ar12_taiga/runs/run_0098.py) and
   [0099](../../research/ar12_taiga/runs/run_0099.py), train the
   predictor for one hour against frozen Ay RGB codes. Use peak LR
   8e−5 and start at pure noise 15% of the time. Leave the Ay High
   readout frozen.
2. In [0100](../../research/ar12_taiga/runs/run_0100.py) and
   [0101](../../research/ar12_taiga/runs/run_0101.py), train the
   predictor and readout together on original RGB for one hour at
   6e−6. Backpropagate through the last velocity prediction. Both
   stages use multiple image sources and sizes.

Axis v1 1k at 1024², all 1,000 clean native means, eager raw BF16.
Four calls with shift 1.25, correction 0.55 and unit noise, seed 917,
no HFF. Each cell gives patch FID and PSNR in dB.

| Initialization and training | H3 | FLUX.2 |
|---|---:|---:|
| Stock | 2.4689 / 29.78 | 0.7140 / 36.57 |
| Other source, velocity only, 0098/99 | 2.0931 / 29.20 | 0.6384 / 35.10 |
| Other source, velocity then RGB, 0100/01 | 1.4476 / 30.45 | 0.4892 / 36.15 |
| Matching source, RGB, 0056/57 | 1.2400 / 31.03 | 0.4378 / 36.51 |

Both sources beat stock on patch FID before the RGB stage. The
extra hour also brings H3 above stock PSNR, while FLUX.2 trails
by 0.42 dB. Use a matching pretrained translator when available.
The 0056/57 comparison starts with different pretraining and
uses one hour less Taiga training. It measures the practical cost
of changing initialization. See the [portable instructions](../../docs/pipelines/taiga.md#initialize-high-from-a-different-encoder)
and [full log](../../research/ar12_taiga/log.md#velocity-stage-on-a-different-encoder).

## 2026-12-24 update · How much data does a new encoder need?

Use 512 paired native and Ay training codes to initialize the input
of an Ay Medium window transformer. Fold the affine map into the
first convolution. Copy the four-block trunk and upsampling weights,
keep the RGB channels, and zero the last full-frame conditioning
layer. [Construction](../../research/ar12_taiga/field_v1.py).
This direct path requires Ay latents only for the initial fit.
The RGB adaptation stage needs clean native means and original
images. Inference needs only the native means.

For this 40-minute adaptation, a good first trial is 256² supervision
from screened 1024² photos. Compute context before selecting a crop.
Use 16 images per update, LR 0.00016 with a 512-step warmup and
linear decay from halfway to 1% of peak, VGG weight 0.25, Gram
coefficient 0.6, 16-pixel feature shifts, VGG adversarial weight
0.01 and DINOv2-S feature moments at 0.2. Omit the extra token
critic here. [H3 recipe](../../research/ar12_taiga/runs/run_0116.py)
and [FLUX.2 recipe](../../research/ar12_taiga/runs/run_0117.py).

All eight trials use seed 78751, the same 1,048,576 supervised
pixels per update and the same starting point for each encoder.
Use the 19,957 screened photos or the five-source mix with 35%
of the updates on those photos. Freeze all encoders. Use the raw
decoder weights with optimized BF16 graphs, no noise or HFF,
on all 1,000 Axis v1 images at 1024². Native references below
are the original eager measurements. Time in ms per image on
RTX 5090. The early tables above are unchanged.

| Encoder | Run and data | Crop | Patch FID ↓ | Whole FID ↓ | dB ↑ | ms ↓ |
|---|---|---:|---:|---:|---:|---:|
| H3 | Native | — | 2.4689 | 4.367 | 29.78 | 46.27 |
| H3 | 0116 photos | 256 | 2.0558 | 4.2855 | 29.783 | 4.85 |
| H3 | 0118 photos | 512 | 2.1603 | 4.4734 | 29.717 | 4.81 |
| H3 | 0120 mixture | 256 | 2.3601 | 4.6024 | 29.746 | 4.84 |
| H3 | 0122 mixture | 512 | 2.5180 | 4.8568 | 29.668 | 4.85 |
| FLUX.2 | Native | — | 0.7140 | 0.715 | 36.57 | 172.96 |
| FLUX.2 | 0117 photos | 256 | 0.5588 | 1.3125 | 35.462 | 4.81 |
| FLUX.2 | 0119 photos | 512 | 0.5715 | 1.4735 | 35.255 | 4.76 |
| FLUX.2 | 0121 mixture | 256 | 0.6065 | 1.4313 | 35.435 | 4.79 |
| FLUX.2 | 0123 mixture | 512 | 0.6591 | 1.6997 | 35.156 | 4.91 |

Averaging over both mixtures, going to 512² increases patch
FID by 0.1312 ± 0.0111 on H3 and 0.0327 ± 0.0030 on FLUX.2.
Averaging over both crop sizes, the mixture adds 0.3310 ± 0.0217
and 0.0677 ± 0.0053. The FLUX.2 interaction is particularly large.
The crop penalty grows by 0.0398 ± 0.0050 on the mixed set.
[Paired analysis](../../scripts/analysis/ar12_taiga/factorial.py)
keeps all 16 patches together per image. The local SE holds training
and evaluation seeds fixed. Since 256² uses four times as many
images per update as 512², the comparison changes batch diversity
and the scale fed to the feature losses. The mixture changes source
resolution and content at once.

Both direct transfers improve patch FID relative to stock. On
FLUX.2, 0117 gives up 1.10 dB and has higher whole-image FID.
Use a flow predictor when whole-image reconstruction also matters.
These 40-minute results apply to the initial adaptation. Long
training has its own mixture tests.

## 2026-12-24 update · Transfer a preview with its global context

The two code systems disagree in both channel count and spatial
stride. A 3×3 or 5×5 stem projects either system to stride 8.
A separate linear projection on the stride-16 grid, followed by
SiLU and global average pooling, feeds a small network that sets
per-channel gain and bias. This gives a way to reuse an existing
Low preview without Ay targets. Fit on 512 pairs of frozen
posterior means. The donor weights start from a BF16 package.
Do the fit and the calibration checks in FP32, no HFF or sampling.

1. Regress the donor stem on the new native grid, predicting
   four phases for H3. Regress the pre-SiLU descriptor features
   on packed inputs at stride 16. Use a ridge of 1e−5 after
   normalizing by observation count, with an unpenalized
   intercept. Reset the first descriptor bias to compensate
   for drift in the average pooled response.
2. On each training image let z be a channel of the new stem
   and y the corresponding donor feature after the frame-wide
   affine. Estimate the desired gain as cov(z, y) divided by
   var(z) + 1e−6, then the offset as mean(y) − gain × mean(z).
3. Predict the difference between these coefficients and the
   current ones from the last hidden descriptor. Use a centered
   ridge fit with penalty 0.02 times the mean diagonal of the
   feature Gram matrix. Fold the weights into the last linear
   projection. The operation count at deployment stays fixed.

**Calibration evidence.** On the next 64 training examples the
stem explains 59.5% of the donor feature variance going into H3
and 58.1% going into FLUX.2. The stride-16 projection explains
49.8% and 57.7%. A screen of coefficients 0.001, 0.02 and
0.5 on the central 384² regions favored 0.02 for PSNR in both
directions. Then compare on 37 separate, complete 1024²
4KLSDB training images from the same shard, rows 576–612.
The table shows per-image PSNR before byte rounding and the
absolute spatial-mean RGB error averaged over images and
channels in byte levels. These images only diagnose the
initialization. They may appear in subsequent training.

| New space | Donor | Inputs and calibration | PSNR | Mean color bias |
|---|---|---|---:|---:|
| H3 | FLUX.2 0065 | Original donor on FLUX.2 | 33.087 | 0.356 |
| H3 | FLUX.2 0065 | New stem, no affine | 22.289 | 6.149 |
| H3 | FLUX.2 0065 | New stem, donor affine from FLUX.2 | 25.334 | 4.272 |
| H3 | FLUX.2 0065 | New stem and descriptor projections | 23.838 | 6.852 |
| H3 | FLUX.2 0065 | Also fit final affine | **27.049** | **1.407** |
| FLUX.2 | H3 0094 | Original donor on H3 | 30.374 | 0.270 |
| FLUX.2 | H3 0094 | New stem, no affine | 20.949 | 5.714 |
| FLUX.2 | H3 0094 | New stem, donor affine from H3 | 22.433 | 7.828 |
| FLUX.2 | H3 0094 | New stem and descriptor projections | 22.466 | 7.766 |
| FLUX.2 | H3 0094 | Also fit final affine | **24.038** | **2.038** |

The existing donor's affine acts on a different feature
distribution. Accounting for the change in the stem improves
PSNR by 3.21 and 1.57 dB relative to fitting just the input
projections. Neither route uses RGB supervision for its fitted
coefficients. The [reproduction instructions](../../research/ar12_taiga/instruction.md#transferring-the-preview-without-ay-labels)
include the donor packages and the disjoint checking slices.

## 2026-12-24 update · Transferring a WiT decoder with a native input

Transfer the full 16-block fixed-time predictor and its WiT readout.
Keep the residual scale, gates, and the 64 extra features learned
during training. Fit the stride-8 baseline and stride-16 context maps
as above. The readout also receives raw native channels in two
places. Fit a single pointwise affine from new codes to donor codes,
duplicating stride-16 values to match the stride-8 grid. For each
input projection replace its native weight W and bias b by WA and
b + Wc, where A and c are the fitted map. This preserves both paths
without adding a separate operator or retaining the donor encoder.

Fit on 512 screened 4KLSDB training frames, then compare predictions
to the donor's features on the next 64. Start from BF16 packaged
weights, do the fits in FP32 and accumulate the normal equations in
FP64. Neither encoder is trainable. No sampling or HFF is involved.

| Target | Donor | Baseline R² | Context R² | Raw native R² |
|---|---|---:|---:|---:|
| H3 | FLUX.2 0129 | 0.409 | 0.598 | 0.210 |
| FLUX.2 | H3 0128 | 0.704 | 0.687 | 0.343 |

The raw input is the least predictable of the three targets in
both directions. It retains only the linear part shared between
the two encoders in a single location. The other two projections
can use local neighborhoods. These numbers describe the starting
point. Image quality needs a separate test after RGB training.
See the [reproduction steps](../../research/ar12_taiga/instruction.md#transfer-with-a-native-input-to-the-wit-readout).

## 2026-12-24 update · Which errors matter for RGB?

**The initial 32-channel base is the main source of error in
these transfers.** Retain the fitted decoder but temporarily
restore one or more input fields from the donor on the same
training pair. The native skip has low R² yet accounts for
very little of the PSNR gap.

Use the first 512 screened 4KLSDB training images for fitting
and the following 64 for comparison. Retain the full 1024²
conditioning frame, render the center 512² and score the middle
384². Start from BF16 packages loaded into FP32. Use the same
unit noise within each pair, seed 2917, no HFF. The Medium
donors are 0129 on H3 and 0128 on FLUX.2. High uses 0079 on
H3 and 0078 on FLUX.2, four calls, shift 1.25, correction 0.55.
Changes in PSNR are relative to the transferred decoder. The
last four columns require access to both native encoders.

| Target | Predictor | Transferred dB | Δ native | Δ context | Δ base | Δ base + context |
|---|---|---:|---:|---:|---:|---:|
| H3 | One-call | 21.108 | +0.07 | +1.03 | +8.68 | +13.96 |
| FLUX.2 | One-call | 21.209 | +0.10 | +0.50 | +6.96 | +9.27 |
| H3 | Four-call | 21.153 | — | +0.78 | +9.26 | +14.43 |
| FLUX.2 | Four-call | 21.104 | — | +0.56 | +6.71 | +9.38 |

Context contributes an additional 2.31–5.28 dB when the base
is already restored. These effects depend on the order of
substitution. The [input tests](../../scripts/analysis/ar12_taiga/transfer_paths.py)
compare latent paths within a model, so they do not measure
the quality of a fully trained decoder on a new encoder.

### A conditional adjustment to the base

Retain the same local alignment. Fit the per-channel gain and
bias minimizing the error to the donor base on each of the 512
fitting images. Learn a single linear map from full-frame channel
means, standard deviations and high-pass RMS values to those
64 coefficients. Center and scale the inputs on the fitting set
and use a ridge of 0.1 times the mean Gram diagonal. No RGB
targets are used for fitting. At decode time this requires only
the new native means. The additional map has 4,672 parameters for
H3 and 6,208 for FLUX.2.

Repeat the one-call comparison on the 64 images above and on
37 more images with seed 2981. The last column reports the
absolute difference of mean colors in byte levels, averaged over
images and channels. The uncertainty is one paired image SE.

| Target | Images | Local dB | Gain + bias dB | Δ dB | Wins | Color before → after |
|---|---:|---:|---:|---:|---:|---:|
| H3 | 64 | 21.108 | 23.446 | +2.338 ± 0.158 | 63/64 | 12.68 → 7.14 |
| FLUX.2 | 64 | 21.209 | 23.405 | +2.196 ± 0.210 | 57/64 | 9.85 → 3.61 |
| H3 | 37 | 22.803 | 24.953 | +2.151 ± 0.185 | 36/37 | 8.51 → 4.59 |
| FLUX.2 | 37 | 22.627 | 24.187 | +1.560 ± 0.162 | 36/37 | 7.03 → 2.51 |

For comparison, adding spatially averaged regression targets
to the original local convolution gave conflicting results.
Using a weight of four on both the full frame and each 64²
region gained about 0.25 dB on the first set, then lost
0.02 dB on H3 and 0.48 dB on FLUX.2 on the second set.
See [the full control table](../../research/ar12_taiga/log.md#reweighting-large-scale-errors-in-the-alignment)
and the [frame fit](../../research/ar12_taiga/instruction.md#predicting-a-frame-specific-correction).

## 2026-12-24 update · Four-call transfer with frame statistics

The same fitting procedure also improves the starting output
of the four-call High predictor, without modifying the donor.
These are the two screened training checks described above,
using 0079 on H3, 0078 on FLUX.2, unit noise, shift 1.25,
correction 0.55 and no HFF. Keep the BF16 donor weights in FP32
on the CPU for the probe. The two rows per source are disjoint.
Report one paired standard error over images.

| Target | Images | Local dB | Gain + bias dB | Δ dB | Wins | Color before → after |
|---|---:|---:|---:|---:|---:|---:|
| H3 | 64 | 21.153 | 23.576 | +2.424 ± 0.164 | 64/64 | 12.40 → 6.75 |
| FLUX.2 | 64 | 21.104 | 23.243 | +2.140 ± 0.206 | 57/64 | 9.60 → 3.64 |
| H3 | 37 | 22.833 | 25.017 | +2.184 ± 0.190 | 36/37 | 8.29 → 4.30 |
| FLUX.2 | 37 | 22.481 | 24.021 | +1.540 ± 0.164 | 36/37 | 6.96 → 2.57 |

On the second set a bias from channel means alone accounts for
1.20 dB on H3 and 1.01 dB on FLUX.2. The larger improvement
from the gain-and-bias fit supports testing it during RGB
adaptation. This [initialization probe](../../research/ar12_taiga/log.md#four-call-input-calibration-on-a-new-encoder)
leaves the High deployment architecture unchanged.

## 2026-12-24 update · Transfer to other image sources and sizes

Compare the one-call Medium initializations for 0200/01 and
0202/03. Fit the linear correction on 512 square training
images. Apply it unchanged on the four other training sources
at four shapes. Draw 16 frames per combination, seed 11573.
Both encoders use the same 256 frames. The SHA-256 of the ordered
RGB targets matches. This check measures the initial decoder
before RGB tuning. These are training data diagnostics.

Use the 0129 donor for H3 and 0128 for FLUX.2, all shared
parameters identical within a pair, FP32 on CPU, null HFF
and a matched unit noise field. Render 512² in the middle
at native scale and score the inner 384² with full conditioning.
Report paired PSNR gains ± one standard error over images.
Each row gives a separate grouping of the same 256 frames.
Shapes are height × width.

| Training group | Images | H3 Δ dB | H3 wins | H3 color before → after | FLUX.2 Δ dB | FLUX.2 wins | FLUX.2 color before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4KLSDB | 64 | +1.398 ± 0.108 | 64 | 10.39 → 5.17 | +0.807 ± 0.141 | 52 | 7.95 → 2.64 |
| ReLAION | 64 | +1.662 ± 0.159 | 60 | 10.43 → 5.42 | +2.103 ± 0.253 | 58 | 13.75 → 4.03 |
| Danbooru | 64 | +2.132 ± 0.170 | 64 | 13.59 → 4.97 | +1.783 ± 0.153 | 62 | 15.92 → 5.25 |
| Prism | 64 | +2.239 ± 0.321 | 59 | 12.85 → 7.47 | +4.334 ± 0.326 | 63 | 19.03 → 6.22 |
| 512×512 | 64 | +2.112 ± 0.222 | 63 | 12.20 → 5.84 | +2.214 ± 0.301 | 59 | 13.46 → 4.03 |
| 512×768 | 64 | +1.661 ± 0.213 | 62 | 11.58 → 5.92 | +2.336 ± 0.298 | 59 | 14.24 → 4.33 |
| 768×512 | 64 | +1.888 ± 0.232 | 60 | 11.83 → 5.44 | +2.518 ± 0.287 | 61 | 16.06 → 5.40 |
| 768×768 | 64 | +1.769 ± 0.163 | 62 | 11.65 → 5.82 | +1.960 ± 0.235 | 56 | 12.89 → 4.38 |
| All | 256 | +1.858 ± 0.104 | 247 | 11.82 → 5.76 | +2.257 ± 0.140 | 235 | 14.16 → 4.54 |

The overall starting PSNR goes from 20.813 to 22.671 dB for H3
and 19.515 to 21.772 dB for FLUX.2. The correction helps on
average at every size and source. FLUX.2 has the largest spread
across sources, from 0.81 dB on 4KLSDB to 4.33 dB on Prism.
The color column is the mean of the absolute channel-mean shifts
in byte levels. Whether this improves the trained result requires
a timed comparison.

[Reproduction steps](../../research/ar12_taiga/instruction.md#comparing-transferred-initializations-across-sizes)


## 2026-12-24 update · How a transferred decoder uses its intermediate code

### Swapping the intermediate code and the RGB decoder

The two routes learn different intermediate representations.
Even a decoder that works better as a whole can reduce quality
when used to render another model's predictions.

Use 37 screened 4KLSDB **training** images, rows 576–612 on
shard 0. None were in the 512 fitting pairs or 64 calibration
examples. These are diagnostic crops from the training pool.
All predictors use the full 1024² frame as context, a centered
384² window of the 32-channel state, four calls, shift 1.25,
correction 0.55 and no HFF. Use the same FP32 unit noise on
each image across models, seed 2981, BF16 weights on CPU.
Score the inner 256² of byte-rounded RGB against the original.

* **Ay** is the clean intermediate target from the frozen Ay
  encoder, or its original High RGB decoder.
* **Staged** starts with the opposite encoder's base translator
  and a fit against clean Ay means. Train velocity for an hour
  in 0098/99 and then train on RGB for an hour in 0100/01.
* **Direct** uses the opposite encoder's RGB-tuned Taiga donor
  (0079 for H3 and 0078 for FLUX.2). Match its native inputs
  without Ay targets and train on RGB for an hour in 0196/97.
  Both routes use the raw weights, peak 6e−6 in the RGB stage
  and a frozen 3×3 projection. They differ in donor, calibration,
  supervision and total training time.

The error table uses the actual Ay coordinate system before
the RGB decoder. Average the RMS per crop. The first estimate
extrapolates the initial predicted velocity to zero noise.
The first and fourth predictions need not have the same
expected error as a conditional mean.

| Encoder | Predictor | Fitted base | First estimate | Four calls |
|---|---|---:|---:|---:|
| H3 | Velocity alone | 0.6540 | 0.4095 | 0.5456 |
| H3 | Staged | 0.6540 | 0.5028 | 0.5473 |
| H3 | Direct before training | 0.6746 | 0.6816 | 0.6914 |
| H3 | Direct after training | 0.6746 | 0.6614 | 0.6882 |
| FLUX.2 | Velocity alone | 0.4035 | 0.1947 | 0.2529 |
| FLUX.2 | Staged | 0.4035 | 0.2547 | 0.2450 |
| FLUX.2 | Direct before training | 0.6648 | 0.7018 | 0.8012 |
| FLUX.2 | Direct after training | 0.6648 | 0.5875 | 0.5636 |

The next table holds the four-call output fixed while swapping
the RGB decoder. The Ay reference renders the actual target.
Report mean per-image PSNR, AlexNet LPIPS and CIEDE2000 on
32-pixel block means. Lower is better on the latter two.

| Encoder | Code | RGB decoder | PSNR dB | LPIPS | Color |
|---|---|---|---:|---:|---:|
| H3 | Ay | Ay | 38.164 | 0.00723 | 0.124 |
| H3 | Ay | Staged | 34.698 | 0.04013 | 0.578 |
| H3 | Ay | Direct | 28.913 | 0.08190 | 1.950 |
| H3 | Staged | Ay | 29.964 | 0.06519 | 0.935 |
| H3 | Staged | Staged | 30.648 | 0.04344 | 0.675 |
| H3 | Staged | Direct | 27.639 | 0.09010 | 1.586 |
| H3 | Direct | Ay | 25.773 | 0.15657 | 2.497 |
| H3 | Direct | Staged | 26.313 | 0.15091 | 2.056 |
| H3 | Direct | Direct | 28.153 | 0.07404 | 1.117 |
| FLUX.2 | Ay | Ay | 38.164 | 0.00723 | 0.124 |
| FLUX.2 | Ay | Staged | 37.145 | 0.00957 | 0.412 |
| FLUX.2 | Ay | Direct | 31.144 | 0.06731 | 1.932 |
| FLUX.2 | Staged | Ay | 35.411 | 0.01399 | 0.735 |
| FLUX.2 | Staged | Staged | 36.292 | 0.01225 | 0.561 |
| FLUX.2 | Staged | Direct | 30.110 | 0.07309 | 2.292 |
| FLUX.2 | Direct | Ay | 27.583 | 0.11454 | 2.038 |
| FLUX.2 | Direct | Staged | 27.491 | 0.11196 | 2.170 |
| FLUX.2 | Direct | Direct | 28.954 | 0.06330 | 1.146 |

Change **only** the RGB renderer from each model's own to the
other trained renderer. Report one paired standard error over
images. Losses count how often the swap increases LPIPS.

| Encoder | Swap | Δ dB | Δ LPIPS | Losses |
|---|---|---:|---:|---:|
| H3 | Direct → staged | -1.840 ± 0.182 | +0.07687 ± 0.00533 | 37/37 |
| H3 | Staged → direct | -3.009 ± 0.219 | +0.04666 ± 0.00220 | 37/37 |
| FLUX.2 | Direct → staged | -1.463 ± 0.327 | +0.04866 ± 0.00494 | 37/37 |
| FLUX.2 | Staged → direct | -6.182 ± 0.407 | +0.06084 ± 0.00799 | 37/37 |

The direct predictor is farther from the clean Ay field on
both sources. On FLUX.2 the initial fit is already much less
accurate. On H3 the base errors are close, then the gap opens
during prediction. The direct RGB renderer compensates for its
own input. Each swap hurts LPIPS on all 37 crops. Training a
new native input projection while keeping a final donor head
interchangeable is a poor assumption. For a controlled test of
velocity supervision, freeze the initial fit, donor weights
at initialization and the RGB schedule across the comparison.

[Probe](../../scripts/analysis/ar12_taiga/transfer_readouts.py) · [Procedure](../../research/ar12_taiga/instruction.md#intermediate-prediction-and-rgb-transfer)


### Where the gains occur during transfer

Use the same 37 training crops and noise fields as the decoder
swap check. Use raw weights before the first update, at elapsed
minute 30 and at the end of each stage. Both stages include LR
decay during the second half. At each step, score the predicted
intermediate field against the clean Ay targets and compare
the RGB image with the original. The Ay head column
uses the Ay readout throughout. The full model column uses
the current RGB layers. The matching base reference is the
original input for 0052/53. The other rows use the transferred
predictor from the opposite latent space in 0098/99 and its
RGB continuation 0100/01. Use four calls with shift 1.25,
correction 0.55, unit noise at seed 2981 and no HFF.

| Target | Stage | Ay code RMS | With Ay head dB | Full model dB | LPIPS | Color |
|---|---|---:|---:|---:|---:|---:|
| H3 | Matching base | 0.5330 | 30.257 | 30.257 | 0.04551 | 0.606 |
| H3 | Opposite base after fit | 0.8509 | 19.092 | 19.092 | 0.42414 | 9.225 |
| H3 | 30 min velocity | 0.5571 | 29.051 | 29.051 | 0.05884 | 1.034 |
| H3 | 60 min velocity | 0.5456 | 29.485 | 29.485 | 0.05348 | 0.880 |
| H3 | 60 + 30 min RGB | 0.5248 | 30.194 | 30.530 | 0.04365 | 0.707 |
| H3 | 60 + 60 min RGB | 0.5473 | 29.964 | 30.648 | 0.04344 | 0.675 |
| FLUX.2 | Matching base | 0.2441 | 35.778 | 35.778 | 0.01358 | 0.612 |
| FLUX.2 | Opposite base after fit | 0.5734 | 23.474 | 23.474 | 0.15094 | 5.159 |
| FLUX.2 | 30 min velocity | 0.2662 | 34.547 | 34.547 | 0.01693 | 1.053 |
| FLUX.2 | 60 min velocity | 0.2529 | 35.302 | 35.302 | 0.01536 | 0.742 |
| FLUX.2 | 60 + 30 min RGB | 0.2335 | 35.621 | 36.149 | 0.01265 | 0.636 |
| FLUX.2 | 60 + 60 min RGB | 0.2450 | 35.411 | 36.292 | 0.01225 | 0.561 |

Change in dB between consecutive snapshots of the full model,
with one paired standard error. Wins count improved crops.

| Target | Stage | Minutes within stage | Δ dB | Wins |
|---|---|---|---:|---:|
| H3 | Velocity | 0–30 | +9.959 ± 0.534 | 37/37 |
| H3 | Velocity | 30–60 | +0.433 ± 0.038 | 36/37 |
| H3 | RGB | 0–30 | +1.045 ± 0.045 | 37/37 |
| H3 | RGB | 30–60 | +0.118 ± 0.010 | 36/37 |
| FLUX.2 | Velocity | 0–30 | +11.073 ± 0.392 | 37/37 |
| FLUX.2 | Velocity | 30–60 | +0.755 ± 0.093 | 37/37 |
| FLUX.2 | RGB | 0–30 | +0.847 ± 0.053 | 37/37 |
| FLUX.2 | RGB | 30–60 | +0.143 ± 0.035 | 33/37 |

Most of the PSNR improvement occurs in the first half of
velocity training on both targets. The second half still adds
0.43 dB on H3 and 0.76 dB on FLUX.2. During the second half
of RGB training, the original Ay head loses about 0.22 dB on
the new field while the trained head continues to improve.
A frozen readout would give the wrong sign for that change.
These midpoints do not include a shorter run's LR decay.
Check the effect of starting RGB earlier on full-frame Axis.


## 2026-12-24 update · Adapting a trained Taiga decoder with RGB alone

Start with weights trained for the opposite encoder. Fit input
projections from 512 paired native training means. No Ay targets
or velocity training in the new space. Count new RGB training
separately from the cost of the donor. Use five data streams
at mixed resolutions. See [the run descriptions](../../research/ar12_taiga/log.md)
for the exact training paths.

Axis v1 1k, all 1,000 images at 1024², no HFF. Use current
BF16 weights with optimized CUDA graphs, validation seed 917
and one RTX 5090. Timings include input and output copies.
The stock rows use the native decoders in eager mode.
LPIPS uses AlexNet. ΔE00 uses 32-pixel block colors.
Phase is the RMS of the phase-averaged error at stride
16 in RGB byte levels. SEs for patch FID use the paired
local approximation over images. PSNR wins count images
whose absolute PSNR increases, ignoring ties.

### Transferring High in 60 minutes

0196 uses FLUX.2 donor 0079 and 0197 uses H3 donor 0078.
Use a fixed 3×3 alignment, RGB training at 6e−6, four
calls, unit noise, shift 1.25 and correction 0.55.
0056/57 and 0078/79 are native-space comparisons with
matching translators. 0100/01 have an extra 60 minutes
of velocity training from the opposite translator
and use paired Ay targets during the initial adaptation.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0056 | 13.8 | 1.2415 | 2.5868 | 31.036 | — | — | 0.213 | 129.9133 |
| h3 | 0196 | 13.7 | 3.5057 | 8.8236 | 27.805 | 0.08707 | 1.0763 | 0.331 | 125.5819 |
| h3 | 0100 | 13.5 | 1.4442 | 3.3504 | 30.448 | — | — | 0.192 | 130.8771 |
| h3 | 0078 | 13.9 | 1.1607 | 2.5678 | 31.024 | — | — | 0.142 | 123.7288 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0057 | 13.9 | 0.4378 | 0.9575 | 36.512 | — | — | 0.034 | 129.2204 |
| flux | 0197 | 13.3 | 2.3220 | 6.4153 | 28.182 | 0.07508 | 1.2475 | 0.252 | 132.5340 |
| flux | 0101 | 13.6 | 0.4907 | 1.1993 | 36.152 | — | — | 0.035 | 129.2782 |
| flux | 0079 | 14.0 | 0.4044 | 0.9319 | 36.502 | — | — | 0.031 | 123.1543 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0056 | 0196 | +2.2643 | 0.0966 | -3.231 | 0.041 | 0.1% |
| 0100 | 0196 | +2.0616 | 0.0934 | -2.643 | 0.032 | 0.0% |
| 0078 | 0196 | +2.3451 | 0.0971 | -3.219 | 0.042 | 0.1% |
| h3_stock | 0196 | +1.0368 | 0.0935 | -1.980 | 0.032 | 1.1% |
| 0057 | 0197 | +1.8842 | 0.0772 | -8.330 | 0.057 | 0.0% |
| 0101 | 0197 | +1.8313 | 0.0749 | -7.971 | 0.056 | 0.0% |
| 0079 | 0197 | +1.9176 | 0.0778 | -8.321 | 0.057 | 0.0% |
| flux_stock | 0197 | +1.6080 | 0.0784 | -8.384 | 0.063 | 0.0% |

The RGB-only path loses to native stock and to the staged
transfer on both encoders. It loses 2.643 and 7.971 dB to
0100/01 and scores below them on PSNR for every image.
A close fit to the donor at initialization is insufficient
for this recipe. The donor, objective and training time
all differ from the staged route. Isolate the velocity
stage with the same original translator before attributing
the whole gap to it.

### Transferring Low in 30 minutes

Use the trained 4× head and its pooled conditioning as
described in the preview study. Train all parameters with
peak LR 1.6e−4. No sampling. The transferred previews
and their 0130/31 controls use fused context and direct
writes to RGB. The 0065 reference uses its earlier
optimized graph.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0094 fused RGB | 63.8 | 4.8607 | 6.7754 | 28.584 | — | — | 1.113 | 0.3321 |
| h3 | 0198 fused RGB | 31.7 | 5.5740 | 7.8706 | 28.173 | 0.10375 | 0.9125 | 1.130 | 0.3321 |
| h3 | 0130 fused RGB | 31.7 | 4.6076 | 6.6868 | 28.639 | — | — | 1.044 | 0.3288 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0065 | 43.1 | 2.3041 | 3.8560 | 31.351 | — | — | 1.705 | 0.3561 |
| flux | 0199 fused RGB | 31.5 | 2.5576 | 4.4759 | 30.901 | 0.05916 | 0.9629 | 1.388 | 0.3278 |
| flux | 0131 fused RGB | 31.7 | 3.4108 | 4.8864 | 30.446 | — | — | 1.980 | 0.2702 |

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0094 fused RGB | 0198 fused RGB | +0.7133 | 0.0587 | -0.411 | 0.005 | 0.2% |
| 0130 fused RGB | 0198 fused RGB | +0.9664 | 0.0596 | -0.466 | 0.005 | 0.1% |
| h3_stock | 0198 fused RGB | +3.1051 | 0.1673 | -1.612 | 0.035 | 4.7% |
| 0065 | 0199 fused RGB | +0.2535 | 0.0297 | -0.450 | 0.011 | 2.5% |
| 0131 fused RGB | 0199 fused RGB | -0.8532 | 0.0513 | +0.455 | 0.014 | 92.0% |
| flux_stock | 0199 fused RGB | +1.8436 | 0.0669 | -5.665 | 0.057 | 0.0% |

0199 reaches 2.558 on FLUX.2 in 0.328 ms with just the
30-minute RGB stage after transferring H3 0094. This is a
useful shortcut if there is no matching decoder. The 4× head
changes the comparison with 0131, which uses 8×. The
matching architecture in 0065 scores 2.304 after more training.
On H3 the reverse transfer from 0065 scores 5.574, above
the cutoff of 5 and behind 0130 with the same architecture
and new training schedule. In that direction continuing the
matched 0094 has the higher mean PSNR. Only one
image improves with the transferred weights.

## 2026-12-24 update · Transferring a one-call Medium decoder

Use the opposite encoder's WiT checkpoint, 0129 for H3 and
0128 for FLUX.2. Fit a 3×3 base, the full-frame conditioning
inputs and the native channels of the RGB head on the same
512 pairs of native training means. For 0202/03, fit an extra
gain and bias for the base from frame statistics. Train all
decoder parameters for 30 minutes of RGB supervision with
a peak rate of 2e−5, 256 warmup steps, seed 36551, the
five-stream mixture and unit noise. Each decoder takes one
fixed-time prediction. The earlier 0032/33 and 0128/29 already
have source-specific initialization and different training
histories. Compare 0200/01 with 0202/03 to measure the effect
of the correction.

Axis v1 1k, all 1,000 native means at 1024². Use raw BF16
optimized CUDA graphs for the learned decoders, original native
stock controls, no HFF, seed 917 and batch-one synchronized
latency on one RTX 5090. Phase measures the RMS of the
stride-16 periodic residual in RGB levels. ΔE00 compares
colors after reducing each image to 32 × 32.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0032 | 15.7 | 1.6799 | 2.7991 | 31.034 | — | — | 0.368 | 22.1529 |
| h3 | 0200 | 20.2 | 2.6187 | 6.1591 | 28.872 | 0.07199 | 0.7601 | 0.155 | 22.8149 |
| h3 | 0202 | 20.6 | 2.6205 | 6.2690 | 28.785 | 0.07280 | 0.8337 | 0.155 | 22.0094 |
| h3 | 0128 | 20.5 | 1.2361 | 2.5898 | 31.053 | 0.04389 | 0.4354 | 0.080 | 22.3927 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0033 | 15.9 | 0.6240 | 1.0968 | 35.802 | — | — | 0.564 | 22.1674 |
| flux | 0201 | 20.2 | 0.8801 | 2.2291 | 34.259 | 0.02351 | 0.7481 | 0.095 | 22.5146 |
| flux | 0203 | 20.8 | 0.8189 | 2.1369 | 34.237 | 0.02290 | 0.8428 | 0.097 | 21.8520 |
| flux | 0129 | 20.5 | 0.4899 | 0.9714 | 36.067 | 0.01476 | 0.4401 | 0.097 | 22.1606 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0032 | 0200 | +0.9388 | 0.0641 | -2.161 | 0.028 | 0.0% |
| 0032 | 0202 | +0.9406 | 0.0626 | -2.249 | 0.030 | 0.0% |
| 0128 | 0200 | +1.3825 | 0.0632 | -2.181 | 0.029 | 0.0% |
| 0128 | 0202 | +1.3844 | 0.0615 | -2.268 | 0.031 | 0.0% |
| 0200 | 0202 | +0.0019 | 0.0136 | -0.087 | 0.005 | 19.7% |
| h3_stock | 0200 | +0.1498 | 0.0680 | -0.912 | 0.024 | 9.8% |
| h3_stock | 0202 | +0.1516 | 0.0671 | -0.999 | 0.025 | 8.8% |
| 0033 | 0201 | +0.2561 | 0.0161 | -1.544 | 0.020 | 0.0% |
| 0033 | 0203 | +0.1949 | 0.0133 | -1.566 | 0.023 | 0.0% |
| 0129 | 0201 | +0.3902 | 0.0162 | -1.808 | 0.022 | 0.0% |
| 0129 | 0203 | +0.3290 | 0.0130 | -1.830 | 0.025 | 0.0% |
| 0201 | 0203 | -0.0612 | 0.0081 | -0.022 | 0.014 | 56.5% |
| flux_stock | 0201 | +0.1661 | 0.0213 | -2.307 | 0.031 | 0.5% |
| flux_stock | 0203 | +0.1048 | 0.0185 | -2.329 | 0.032 | 0.3% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frame correction for one-call Medium transfer | +0.0019 ± 0.0136 | -0.0612 ± 0.0081 | +0.07 ± 0.52 | -6.96 ± 0.84 | -7.02 ± 0.92 | -0.087 ± 0.005 | -0.022 ± 0.014 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0128 | 0200 | +28.11 ± 0.41 | 0.0% | +0.3247 ± 0.0044 | 0.4% | +13.37 | +41.52 |
| 0128 | 0202 | +28.92 ± 0.42 | 0.0% | +0.3983 ± 0.0058 | 0.2% | +13.94 | +42.87 |
| 0200 | 0202 | +0.81 ± 0.05 | 23.0% | +0.0736 ± 0.0037 | 11.6% | +0.57 | +1.35 |
| h3_stock | 0200 | +10.50 ± 0.32 | 7.5% | +0.0878 ± 0.0060 | 32.6% | +3.96 | +16.10 |
| h3_stock | 0202 | +11.31 ± 0.33 | 6.6% | +0.1613 ± 0.0073 | 21.0% | +4.53 | +17.45 |
| 0129 | 0201 | +8.75 ± 0.13 | 0.0% | +0.3080 ± 0.0048 | 0.7% | +4.90 | +13.26 |
| 0129 | 0203 | +8.14 ± 0.12 | 0.0% | +0.4027 ± 0.0064 | 0.1% | +4.60 | +12.30 |
| 0201 | 0203 | -0.61 ± 0.04 | 74.7% | +0.0947 ± 0.0056 | 25.9% | -0.30 | -0.96 |
| flux_stock | 0201 | +11.04 ± 0.22 | 0.6% | +0.3340 ± 0.0067 | 2.8% | +3.88 | +19.32 |
| flux_stock | 0203 | +10.43 ± 0.21 | 0.7% | +0.4287 ± 0.0079 | 1.0% | +3.58 | +18.36 |

The correction helps FLUX.2 patch FID by 0.0612 ± 0.0081
and improves LPIPS on 747 images. It increases the mean
color error ΔE00 by 0.095 and gives no clear mean PSNR gain.
On H3 the patch FID difference is a tie, while PSNR drops by
0.087 dB and LPIPS increases on 770 images. The earlier gains
on the initial fit do not predict a common improvement after
training. This comparison uses one training seed.

At about 22 ms both transfers give a fast first decoder. Neither
reaches stock in patch FID. All four have lower PSNR on all
1,000 images than their respective 0128/29 counterpart. Use
source-specific translator weights when available. With only a
donor decoder, treat this short RGB stage as an initialization.

## 2026-12-24 update · Learning the fitted base of a transferred High decoder

Transfer the same trained Taiga donor as 0196/97 from the
opposite encoder. Start from a fitted 3×3 projection of native
features into the old base, with no extra velocity stage.
Compare freezing this projection to learning it through the
last prediction and the RGB head. Fit on 512 native training
pairs, then adapt for 30 minutes with a peak rate of 2e−5,
seed 18617, 256 warmup steps and the five-stream mixture.
Use four calls, shift 1.25, correction 0.55 and unit noise.
The 0196/97 rows trained for 60 minutes with a peak rate of
6e−6. Runs 0100/01 additionally change donor, calibration
and training schedule.

Axis v1 1k, all 1,000 native means at 1024². Use raw BF16
optimized CUDA graphs for the learned decoders, original native
stock controls, no HFF, seed 917 and batch-one synchronized
latency on one RTX 5090. Phase measures the RMS of the
stride-16 periodic residual in RGB levels. ΔE00 compares
colors after reducing each image to 32 × 32.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0204 | 6.9 | 3.1209 | 8.0537 | 28.135 | 0.08242 | 1.0250 | 0.307 | 125.6454 |
| h3 | 0206 | 6.8 | 3.0427 | 7.6933 | 28.265 | 0.08039 | 0.9544 | 0.356 | 125.0628 |
| h3 | 0196 | 13.7 | 3.5057 | 8.8236 | 27.805 | 0.08707 | 1.0763 | 0.331 | 125.5819 |
| h3 | 0100 | 13.5 | 1.4442 | 3.3504 | 30.448 | — | — | 0.192 | 130.8771 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0205 | 6.9 | 2.0488 | 5.6835 | 28.616 | 0.06908 | 1.1487 | 0.249 | 124.2094 |
| flux | 0207 | 6.6 | 1.8843 | 5.2332 | 28.819 | 0.06507 | 1.1096 | 0.253 | 134.6442 |
| flux | 0197 | 13.3 | 2.3220 | 6.4153 | 28.182 | 0.07508 | 1.2475 | 0.252 | 132.5340 |
| flux | 0101 | 13.6 | 0.4907 | 1.1993 | 36.152 | — | — | 0.035 | 129.2782 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0204 | 0206 | -0.0782 | 0.0112 | +0.131 | 0.003 | 98.7% |
| 0196 | 0204 | -0.3848 | 0.0267 | +0.330 | 0.005 | 99.9% |
| 0196 | 0206 | -0.4631 | 0.0287 | +0.460 | 0.007 | 99.8% |
| 0100 | 0204 | +1.6767 | 0.0806 | -2.313 | 0.028 | 0.0% |
| 0100 | 0206 | +1.5985 | 0.0771 | -2.183 | 0.027 | 0.0% |
| h3_stock | 0204 | +0.6520 | 0.0830 | -1.650 | 0.029 | 1.6% |
| h3_stock | 0206 | +0.5738 | 0.0799 | -1.519 | 0.028 | 2.1% |
| 0205 | 0207 | -0.1645 | 0.0137 | +0.203 | 0.004 | 97.5% |
| 0197 | 0205 | -0.2732 | 0.0220 | +0.434 | 0.009 | 99.4% |
| 0197 | 0207 | -0.4377 | 0.0281 | +0.637 | 0.011 | 99.8% |
| 0101 | 0205 | +1.5581 | 0.0656 | -7.536 | 0.055 | 0.0% |
| 0101 | 0207 | +1.3936 | 0.0574 | -7.333 | 0.054 | 0.0% |
| flux_stock | 0205 | +1.3348 | 0.0688 | -7.950 | 0.062 | 0.0% |
| flux_stock | 0207 | +1.1703 | 0.0607 | -7.747 | 0.061 | 0.0% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learn the transferred High base during RGB adaptation | -0.0782 ± 0.0112 | -0.1645 ± 0.0137 | -2.51 ± 0.35 | -8.03 ± 0.53 | -5.67 ± 0.59 | +0.131 ± 0.003 | +0.203 ± 0.004 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0204 | 0206 | -2.04 ± 0.04 | 98.0% | -0.0706 ± 0.0012 | 97.4% | -1.15 | -2.95 |
| 0196 | 0204 | -4.65 ± 0.09 | 99.1% | -0.0513 ± 0.0020 | 91.1% | -2.46 | -6.93 |
| 0196 | 0206 | -6.68 ± 0.11 | 99.7% | -0.1219 ± 0.0022 | 98.2% | -3.60 | -9.88 |
| h3_stock | 0204 | +20.93 ± 0.41 | 0.8% | +0.3527 ± 0.0079 | 5.7% | +9.04 | +32.54 |
| h3_stock | 0206 | +18.90 ± 0.40 | 1.6% | +0.2821 ± 0.0076 | 10.0% | +7.90 | +29.58 |
| 0205 | 0207 | -4.01 ± 0.08 | 99.6% | -0.0391 ± 0.0023 | 73.2% | -1.84 | -6.23 |
| 0197 | 0205 | -6.00 ± 0.10 | 99.7% | -0.0988 ± 0.0037 | 86.1% | -3.04 | -8.61 |
| 0197 | 0207 | -10.01 ± 0.16 | 100.0% | -0.1379 ± 0.0043 | 90.2% | -4.88 | -14.84 |
| flux_stock | 0205 | +56.62 ± 1.14 | 0.1% | +0.7345 ± 0.0106 | 0.0% | +19.63 | +103.59 |
| flux_stock | 0207 | +52.60 ± 1.08 | 0.1% | +0.6955 ± 0.0101 | 0.1% | +17.79 | +97.36 |

Learn the fitted base when transferring a trained High
decoder directly. The change improves patch FID by 2.5% on
H3 and 8.0% on FLUX.2. PSNR improves on 987 and 975 Axis
images, and LPIPS on 980 and 996. The periodic residual of
the H3 reconstruction rises from 0.307 to 0.356 levels.
These are single training runs per setting.

The 30-minute schedule at the higher rate also beats the
previous 60-minute run at the lower rate with the base held
frozen. Both factors changed. Even with a learned base the
result still trails stock and the transfer route through
0098/99. To isolate the extra velocity stage, the next test
compares the same calibrated translator before and after its
minute-30 snapshot at each of two fixed RGB rates.

## 2026-12-24 update · Adapting the same predictor with and without velocity training

Use the same calibrated Steppe translator from the opposite
source. For H3 use the FLUX.2 donor. For FLUX.2 use the H3
donor. Fit the same base on 512 paired training examples and
keep it fixed. Start from that predictor or from the raw
minute-30 checkpoint of its velocity training at peak 8e−5.
Train the last prediction and the Ay High RGB decoder for
30 minutes at either 6e−6 or 2e−5 peak. Use four corrected
calls at shift 1.25, correction 0.55, noise 1. The matched
arms are 0208–0215. The other rows give earlier transfer
controls. 0100/01 used an hour each of velocity and RGB
training. The update count covers just the current stage.

Axis v1 1k, all 1,000 native means at 1024². Use raw BF16
optimized CUDA graphs for the learned decoders, original native
stock controls, no HFF, seed 917 and batch-one synchronized
latency on one RTX 5090. Phase measures the RMS of the
stride-16 periodic residual in RGB levels. ΔE00 compares
colors after reducing each image to 32 × 32.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0208 | 6.7 | 4.6836 | 11.1873 | 27.259 | 0.10107 | 1.2905 | 0.369 | 130.6708 |
| h3 | 0212 | 6.9 | 1.5689 | 3.7245 | 30.178 | 0.05345 | 0.6909 | 0.191 | 125.8091 |
| h3 | 0210 | 6.9 | 3.2562 | 7.9321 | 28.189 | 0.08288 | 0.9808 | 0.308 | 124.3790 |
| h3 | 0214 | 6.8 | 1.5397 | 3.6784 | 30.296 | 0.05231 | 0.6765 | 0.222 | 125.9635 |
| h3 | 0100 | 13.5 | 1.4442 | 3.3504 | 30.448 | — | — | 0.192 | 130.8771 |
| h3 | 0196 | 13.7 | 3.5057 | 8.8236 | 27.805 | 0.08707 | 1.0763 | 0.331 | 125.5819 |
| h3 | 0204 | 6.9 | 3.1209 | 8.0537 | 28.135 | 0.08242 | 1.0250 | 0.307 | 125.6454 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0209 | 6.8 | 1.4727 | 5.4448 | 31.331 | 0.04266 | 1.4885 | 0.121 | 129.4567 |
| flux | 0213 | 6.9 | 0.5548 | 1.4518 | 35.772 | 0.01605 | 0.7074 | 0.037 | 124.5441 |
| flux | 0211 | 7.0 | 1.0717 | 3.4848 | 33.290 | 0.03024 | 1.0476 | 0.086 | 124.6510 |
| flux | 0215 | 6.6 | 0.5312 | 1.3831 | 35.960 | 0.01555 | 0.6715 | 0.035 | 134.3887 |
| flux | 0101 | 13.6 | 0.4907 | 1.1993 | 36.152 | — | — | 0.035 | 129.2782 |
| flux | 0197 | 13.3 | 2.3220 | 6.4153 | 28.182 | 0.07508 | 1.2475 | 0.252 | 132.5340 |
| flux | 0205 | 6.9 | 2.0488 | 5.6835 | 28.616 | 0.06908 | 1.1487 | 0.249 | 124.2094 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| 0208 | 0212 | -3.1147 | 0.1267 | +2.920 | 0.037 | 100.0% |
| 0210 | 0214 | -1.7165 | 0.0858 | +2.107 | 0.025 | 100.0% |
| 0208 | 0210 | -1.4274 | 0.0715 | +0.930 | 0.014 | 100.0% |
| 0212 | 0214 | -0.0292 | 0.0107 | +0.118 | 0.002 | 98.7% |
| 0100 | 0212 | +0.1248 | 0.0116 | -0.270 | 0.004 | 1.1% |
| 0100 | 0214 | +0.0955 | 0.0111 | -0.152 | 0.004 | 4.3% |
| 0196 | 0208 | +1.1779 | 0.0697 | -0.546 | 0.012 | 0.9% |
| 0196 | 0210 | -0.2496 | 0.0360 | +0.384 | 0.005 | 99.3% |
| 0196 | 0212 | -1.9368 | 0.0888 | +2.373 | 0.028 | 100.0% |
| 0196 | 0214 | -1.9660 | 0.0897 | +2.491 | 0.029 | 100.0% |
| 0204 | 0210 | +0.1353 | 0.0293 | +0.054 | 0.004 | 78.6% |
| h3_stock | 0208 | +2.2147 | 0.1274 | -2.526 | 0.039 | 0.7% |
| h3_stock | 0210 | +0.7873 | 0.0906 | -1.596 | 0.029 | 2.0% |
| h3_stock | 0212 | -0.9000 | 0.0481 | +0.394 | 0.014 | 83.4% |
| h3_stock | 0214 | -0.9292 | 0.0486 | +0.511 | 0.014 | 89.0% |
| 0209 | 0213 | -0.9178 | 0.0470 | +4.441 | 0.044 | 100.0% |
| 0211 | 0215 | -0.5405 | 0.0261 | +2.669 | 0.028 | 100.0% |
| 0209 | 0211 | -0.4009 | 0.0263 | +1.960 | 0.026 | 100.0% |
| 0213 | 0215 | -0.0236 | 0.0030 | +0.188 | 0.005 | 96.9% |
| 0101 | 0213 | +0.0641 | 0.0040 | -0.380 | 0.009 | 0.5% |
| 0101 | 0215 | +0.0405 | 0.0032 | -0.193 | 0.007 | 8.7% |
| 0197 | 0209 | -0.8494 | 0.0589 | +3.149 | 0.052 | 95.1% |
| 0197 | 0211 | -1.2503 | 0.0627 | +5.109 | 0.045 | 100.0% |
| 0197 | 0213 | -1.7672 | 0.0735 | +7.590 | 0.055 | 100.0% |
| 0197 | 0215 | -1.7908 | 0.0738 | +7.778 | 0.055 | 100.0% |
| 0205 | 0211 | -0.9771 | 0.0561 | +4.674 | 0.048 | 99.7% |
| flux_stock | 0209 | +0.7586 | 0.0533 | -5.235 | 0.055 | 0.0% |
| flux_stock | 0211 | +0.3577 | 0.0335 | -3.275 | 0.038 | 0.1% |
| flux_stock | 0213 | -0.1592 | 0.0147 | -0.794 | 0.021 | 6.9% |
| flux_stock | 0215 | -0.1828 | 0.0143 | -0.606 | 0.019 | 11.5% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB rate 2e−5 instead of 6e−6 in High transfer | -0.7283 ± 0.0358 | -0.2123 ± 0.0132 | -17.40 ± 0.64 | -16.52 ± 0.57 | +1.06 ± 1.02 | +0.524 ± 0.007 | +1.074 ± 0.014 |
| 30 additional minutes of velocity training in High transfer | -2.4156 ± 0.1018 | -0.7292 ± 0.0356 | -60.20 ± 0.96 | -56.79 ± 0.89 | +8.58 ± 3.05 | +2.513 ± 0.031 | +3.555 ± 0.035 |
| RGB rate × velocity stage | +1.3982 ± 0.0731 | +0.3773 ± 0.0266 | +41.16 ± 2.46 | +31.57 ± 1.97 | -6.79 ± 2.02 | -0.812 ± 0.014 | -1.772 ± 0.025 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| 0208 | 0212 | -47.62 ± 0.63 | 99.8% | -0.5996 ± 0.0072 | 99.9% | -25.09 | -68.56 |
| 0210 | 0214 | -30.57 ± 0.46 | 100.0% | -0.3042 ± 0.0043 | 99.5% | -14.21 | -46.62 |
| 0208 | 0210 | -18.19 ± 0.23 | 99.8% | -0.3097 ± 0.0043 | 99.7% | -11.22 | -23.93 |
| 0212 | 0214 | -1.14 ± 0.04 | 93.1% | -0.0144 ± 0.0013 | 74.1% | -0.34 | -2.00 |
| 0196 | 0208 | +14.00 ± 0.19 | 0.2% | +0.2142 ± 0.0047 | 3.5% | +8.76 | +18.31 |
| 0196 | 0210 | -4.18 ± 0.11 | 96.4% | -0.0955 ± 0.0027 | 91.1% | -2.46 | -5.62 |
| 0196 | 0212 | -33.62 ± 0.49 | 99.8% | -0.3854 ± 0.0051 | 99.7% | -16.32 | -50.25 |
| 0196 | 0214 | -34.76 ± 0.50 | 100.0% | -0.3997 ± 0.0052 | 99.3% | -16.67 | -52.24 |
| 0204 | 0210 | +0.46 ± 0.08 | 45.9% | -0.0442 ± 0.0024 | 78.7% | -0.00 | +1.31 |
| h3_stock | 0208 | +39.58 ± 0.60 | 0.0% | +0.6182 ± 0.0100 | 1.6% | +20.26 | +57.78 |
| h3_stock | 0210 | +21.40 ± 0.43 | 0.5% | +0.3085 ± 0.0077 | 8.3% | +9.04 | +33.84 |
| h3_stock | 0212 | -8.04 ± 0.21 | 95.8% | +0.0186 ± 0.0058 | 48.8% | -4.82 | -10.78 |
| h3_stock | 0214 | -9.18 ± 0.22 | 96.9% | +0.0042 ± 0.0059 | 51.8% | -5.17 | -12.78 |
| 0209 | 0213 | -26.61 ± 0.45 | 100.0% | -0.7810 ± 0.0120 | 99.8% | -13.91 | -41.99 |
| 0211 | 0215 | -14.69 ± 0.27 | 100.0% | -0.3760 ± 0.0074 | 98.4% | -7.38 | -24.29 |
| 0209 | 0211 | -12.43 ± 0.21 | 99.9% | -0.4409 ± 0.0079 | 99.1% | -6.75 | -18.58 |
| 0213 | 0215 | -0.50 ± 0.01 | 93.8% | -0.0359 ± 0.0015 | 82.7% | -0.23 | -0.89 |
| 0197 | 0209 | -32.42 ± 0.75 | 99.0% | +0.2410 ± 0.0088 | 11.7% | -8.66 | -62.53 |
| 0197 | 0211 | -44.85 ± 0.88 | 100.0% | -0.1999 ± 0.0060 | 90.1% | -15.42 | -81.11 |
| 0197 | 0213 | -59.03 ± 1.11 | 100.0% | -0.5401 ± 0.0086 | 99.5% | -22.57 | -104.52 |
| 0197 | 0215 | -59.53 ± 1.12 | 100.0% | -0.5760 ± 0.0086 | 99.8% | -22.80 | -105.41 |
| 0205 | 0211 | -38.85 ± 0.82 | 99.9% | -0.1011 ± 0.0060 | 75.0% | -12.38 | -72.50 |
| flux_stock | 0209 | +30.20 ± 0.54 | 0.1% | +1.0743 ± 0.0141 | 0.0% | +14.01 | +49.68 |
| flux_stock | 0211 | +17.77 ± 0.36 | 0.3% | +0.6334 ± 0.0098 | 0.3% | +7.25 | +31.09 |
| flux_stock | 0213 | +3.58 ± 0.11 | 13.4% | +0.2933 ± 0.0062 | 4.7% | +0.10 | +7.68 |
| flux_stock | 0215 | +3.08 ± 0.10 | 16.7% | +0.2574 ± 0.0061 | 5.6% | -0.13 | +6.80 |

At each RGB learning rate, the extra velocity stage improved
PSNR on **every single image** for both sources. At 2e−5 it
also reduced LPIPS on all 1,000 images in each space, and
improved ΔE00 on 995 H3 and 984 FLUX.2 cases. Patch FID fell
from 3.2562 to 1.5397 on H3 and from 1.0717 to 0.5312 on FLUX.2.
The mean improvements over the two RGB rates were larger
than the effects of changing the rate alone.

The higher RGB rate helped most when there was no earlier
velocity training. With the earlier stage, the gain in patch
FID shrank to 0.0292 on H3 and 0.0236 on FLUX.2. The smaller
gain was accompanied by better LPIPS on 931 and 938 images.
Use 2e−5 as a starting rate for a short adaptation from this
donor. This result does not set the rate for long refinement
from a native predictor.

0214 and 0215 beat the original native controls on patch FID
but still trail the two-hour 0100 and 0101 models by 0.0955
and 0.0405. On FLUX.2, 0215 also trails native PSNR by 0.606 dB
and raises LPIPS by 0.00308. Retain per-image checks when
using the shorter transfer schedule. The next comparison
holds total training time fixed.

## 2026-12-24 update · Transfer with equal training budgets

Compare the same fitted Steppe predictor, context and fixed
native-to-base mapping. The 0098/99 checkpoints have only
received velocity supervision and use the original Ay High
renderer. Their half-hour snapshots are also the starting
point of 0212–15. At 30 minutes compare against 0208–11,
which start directly from calibration and train on images.
At 60 minutes compare against 0212–15, which change to RGB
at the halfway mark. The second stage resets the optimizer.
The update counts show the current stage only. The velocity
snapshot at minute 30 precedes the end of its schedule, while
each 30-minute RGB stage includes its decay. This matches GPU
time for the recipes. It leaves differences in the batch,
crop sizes and optimization schedules.

Axis v1 1k, 1,000 clean 1024² native means, seed 917, no HFF.
Use raw optimized BF16 CUDA graphs at four corrected calls,
shift 1.25, correction 0.55, noise 1. Measure synchronized
batch-one latency on an RTX 5090. Use the original eager
native reference. Phase is RMS bias on the encoder grid
in 8-bit levels. ΔE00 uses colors on a 32 × 32 grid.

| Source | Run | k updates | Patch FID | Whole FID | dB | LPIPS | ΔE00 | Phase | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | h3_stock | — | 2.4689 | 4.3671 | 29.785 | 0.06149 | 0.6723 | 0.616 | 46.2723 |
| h3 | 0098 30m | 21.9 | 2.4131 | 5.1750 | 28.720 | 0.06728 | 0.9244 | 0.227 | 128.5747 |
| h3 | 0098 | 43.6 | 2.0840 | 4.4482 | 29.207 | 0.06077 | 0.7741 | 0.127 | 123.2133 |
| h3 | 0208 | 6.7 | 4.6836 | 11.1873 | 27.259 | 0.10107 | 1.2905 | 0.369 | 130.6708 |
| h3 | 0210 | 6.9 | 3.2562 | 7.9321 | 28.189 | 0.08288 | 0.9808 | 0.308 | 124.3790 |
| h3 | 0212 | 6.9 | 1.5689 | 3.7245 | 30.178 | 0.05345 | 0.6909 | 0.191 | 125.8091 |
| h3 | 0214 | 6.8 | 1.5397 | 3.6784 | 30.296 | 0.05231 | 0.6765 | 0.222 | 125.9635 |
| flux | flux_stock | — | 0.7140 | 0.7155 | 36.566 | 0.01247 | 0.4142 | 0.189 | 172.9582 |
| flux | 0099 30m | 21.0 | 0.7320 | 2.1902 | 34.181 | 0.02050 | 1.0695 | 0.122 | 127.0425 |
| flux | 0099 | 41.8 | 0.6358 | 1.6323 | 35.111 | 0.01803 | 0.7582 | 0.061 | 123.3382 |
| flux | 0209 | 6.8 | 1.4727 | 5.4448 | 31.331 | 0.04266 | 1.4885 | 0.121 | 129.4567 |
| flux | 0211 | 7.0 | 1.0717 | 3.4848 | 33.290 | 0.03024 | 1.0476 | 0.086 | 124.6510 |
| flux | 0213 | 6.9 | 0.5548 | 1.4518 | 35.772 | 0.01605 | 0.7074 | 0.037 | 124.5441 |
| flux | 0215 | 6.6 | 0.5312 | 1.3831 | 35.960 | 0.01555 | 0.6715 | 0.035 | 134.3887 |

Changes are candidate minus reference. Each local patch FID
standard error treats a full image as one observation. A win
counts an image with higher PSNR.

| Reference | Candidate | Δ patch FID | Paired SE | Δ PSNR | SE | PSNR wins |
|---|---|---:|---:|---:|---:|---:|
| h3_stock | 0098 30m | -0.0558 | 0.0569 | -1.064 | 0.016 | 1.5% |
| h3_stock | 0098 | -0.3849 | 0.0545 | -0.578 | 0.014 | 6.8% |
| 0098 30m | 0098 | -0.3291 | 0.0254 | +0.486 | 0.008 | 98.7% |
| 0098 30m | 0208 | +2.2705 | 0.1145 | -1.462 | 0.032 | 3.2% |
| 0098 30m | 0210 | +0.8431 | 0.0747 | -0.532 | 0.020 | 21.6% |
| 0098 | 0212 | -0.5151 | 0.0286 | +0.971 | 0.007 | 99.9% |
| 0098 | 0214 | -0.5443 | 0.0303 | +1.089 | 0.008 | 99.9% |
| flux_stock | 0099 30m | +0.0180 | 0.0184 | -2.384 | 0.034 | 0.1% |
| flux_stock | 0099 | -0.0782 | 0.0158 | -1.455 | 0.021 | 1.9% |
| 0099 30m | 0099 | -0.0962 | 0.0071 | +0.929 | 0.025 | 99.1% |
| 0099 30m | 0209 | +0.7406 | 0.0470 | -2.851 | 0.036 | 0.6% |
| 0099 30m | 0211 | +0.3397 | 0.0255 | -0.891 | 0.027 | 9.1% |
| 0099 | 0213 | -0.0810 | 0.0061 | +0.661 | 0.008 | 98.1% |
| 0099 | 0215 | -0.1046 | 0.0068 | +0.849 | 0.009 | 98.9% |

Use matched contrasts to isolate the interventions at a fixed
training clock. This uncertainty excludes changes in training
seed, hyperparameter selection and hardware.

| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30 minutes of velocity vs 30 minutes of RGB at 6e−6 | +2.2705 ± 0.1145 | +0.7406 ± 0.0470 | +94.09 ± 4.56 | +101.18 ± 5.29 | +3.65 ± 3.42 | -1.462 ± 0.032 | -2.851 ± 0.036 |
| 30 minutes of velocity vs 30 minutes of RGB at 2e−5 | +0.8431 ± 0.0747 | +0.3397 ± 0.0255 | +34.94 ± 3.06 | +46.41 ± 3.02 | +8.50 ± 3.16 | -0.532 ± 0.020 | -0.891 ± 0.027 |
| 60 minutes of velocity vs switching to RGB at 6e−6 halfway | -0.5151 ± 0.0286 | -0.0810 ± 0.0061 | -24.72 ± 1.16 | -12.74 ± 0.92 | +15.90 ± 1.77 | +0.971 ± 0.007 | +0.661 ± 0.008 |
| 60 minutes of velocity vs switching to RGB at 2e−5 halfway | -0.5443 ± 0.0303 | -0.1046 ± 0.0068 | -26.12 ± 1.20 | -16.45 ± 1.03 | +13.08 ± 1.87 | +1.089 ± 0.008 | +0.849 ± 0.009 |

In the next table a win means the candidate has lower error.
LPIPS uses AlexNet, in thousandths. The first and last fifths
of target luminance detail are labeled smooth and textured.
Only pairs with both distance measurements enter this table.

| Reference | Candidate | Δ LPIPS × 1k | Win | ΔE00 change | Win | Δ LPIPS smooth | Δ LPIPS textured |
|---|---|---:|---:|---:|---:|---:|---:|
| h3_stock | 0098 30m | +5.79 ± 0.23 | 16.3% | +0.2521 ± 0.0060 | 7.6% | +1.13 | +10.12 |
| h3_stock | 0098 | -0.72 ± 0.17 | 57.7% | +0.1018 ± 0.0050 | 24.5% | -1.91 | +0.21 |
| 0098 30m | 0098 | -6.51 ± 0.12 | 99.4% | -0.1503 ± 0.0025 | 99.5% | -3.05 | -9.91 |
| 0098 30m | 0208 | +33.79 ± 0.45 | 0.1% | +0.3661 ± 0.0070 | 1.4% | +19.13 | +47.66 |
| 0098 30m | 0210 | +15.60 ± 0.28 | 0.4% | +0.0564 ± 0.0047 | 33.4% | +7.91 | +23.72 |
| 0098 | 0212 | -7.32 ± 0.15 | 98.4% | -0.0832 ± 0.0033 | 87.2% | -2.91 | -10.99 |
| 0098 | 0214 | -8.46 ± 0.16 | 99.1% | -0.0976 ± 0.0038 | 89.7% | -3.25 | -12.99 |
| flux_stock | 0099 30m | +8.03 ± 0.18 | 1.9% | +0.6554 ± 0.0086 | 0.2% | +2.58 | +14.81 |
| flux_stock | 0099 | +5.56 ± 0.16 | 6.6% | +0.3440 ± 0.0060 | 2.0% | +0.74 | +11.48 |
| 0099 30m | 0099 | -2.47 ± 0.04 | 99.9% | -0.3113 ± 0.0055 | 98.5% | -1.83 | -3.33 |
| 0099 30m | 0209 | +22.16 ± 0.39 | 0.0% | +0.4190 ± 0.0114 | 7.1% | +11.43 | +34.86 |
| 0099 30m | 0211 | +9.73 ± 0.20 | 1.0% | -0.0219 ± 0.0078 | 56.9% | +4.67 | +16.28 |
| 0099 | 0213 | -1.98 ± 0.06 | 96.6% | -0.0507 ± 0.0027 | 76.2% | -0.64 | -3.80 |
| 0099 | 0215 | -2.48 ± 0.06 | 97.4% | -0.0866 ± 0.0031 | 83.6% | -0.87 | -4.68 |

At 30 minutes the velocity checkpoint wins against either
RGB-only choice by patch FID and PSNR on both encoders. The
gap in patch FID versus native stock remains within one local
standard error for both. Stock is still substantially better
on PSNR, particularly for FLUX.2.

At one hour the best tested path uses the first half on
velocity and the second on RGB at 2e−5. Against a full
hour of velocity, patch FID falls from 2.0840 to 1.5397
on H3 and from 0.6358 to 0.5312 on FLUX.2. The corresponding
PSNR gains are 1.089 and 0.849 dB, with 999 and 989 wins.
LPIPS improves on 991 and 974 images, respectively. Use
this as the starting sequence on a new latent space with a
compatible donor. The test leaves open the best switch time
and whether a longer RGB-only schedule could catch up. These
are transfer probes. No deployment choice changed.

## 2026-12-24 update · How the RGB renderer changes during transfer

Use the same 37 screened 4KLSDB training frames as the previous transfer checks. These are outside the 512 fit and 64 calibration rows. The probe uses each 1024² clean native mean as context, predicts a centered 384² area, and scores the central 256² RGB crop against the corresponding original. Use raw BF16 on CPU, no HFF, unit noise, seed 2981, four calls, shift 1.25 and correction 0.55. These crops are diagnostic. Use the full Axis measurements for comparison of decoders.

All predictors start with the fit in 0098/99. The velocity-only row uses the raw checkpoint at minute 30. The direct route adapts on RGB for 30 minutes. The staged route includes the additional 30 minutes of velocity training. In the first table, code RMS compares each intermediate field with its clean Ay target. Fixed dB always uses the initial Ay High renderer. Own dB and LPIPS use the renderer trained alongside the predictor. The Ay target row renders the true intermediate field.

| Source | Run | Training | RGB rate | Code RMS | Fixed dB | Own dB | Own LPIPS |
|---|---|---|---|---:|---:|---:|---:|
| H3 | Ay | Clean target | — | 0 | 38.164 | 38.164 | 0.00723 |
| H3 | 0098 | Initial fit | — | 0.8509 | 19.092 | 19.092 | 0.42414 |
| H3 | 0098 | Velocity only | — | 0.5571 | 29.051 | 29.051 | 0.05884 |
| H3 | 0208 | RGB only | 6e−6 | 0.8351 | 25.076 | 27.694 | 0.08550 |
| H3 | 0212 | Staged | 6e−6 | 0.5381 | 30.001 | 30.375 | 0.04591 |
| H3 | 0210 | RGB only | 2e−5 | 0.7696 | 24.956 | 28.525 | 0.06987 |
| H3 | 0214 | Staged | 2e−5 | 0.5740 | 28.860 | 30.487 | 0.04493 |
| FLUX.2 | Ay | Clean target | — | 0 | 38.164 | 38.164 | 0.00723 |
| FLUX.2 | 0099 | Initial fit | — | 0.5734 | 23.474 | 23.474 | 0.15094 |
| FLUX.2 | 0099 | Velocity only | — | 0.2662 | 34.547 | 34.547 | 0.01693 |
| FLUX.2 | 0209 | RGB only | 6e−6 | 0.5274 | 25.414 | 32.357 | 0.03359 |
| FLUX.2 | 0213 | Staged | 6e−6 | 0.2383 | 35.538 | 35.978 | 0.01336 |
| FLUX.2 | 0211 | RGB only | 2e−5 | 0.4564 | 26.732 | 33.974 | 0.02448 |
| FLUX.2 | 0215 | Staged | 2e−5 | 0.2681 | 34.268 | 36.161 | 0.01280 |

For each predictor, replace its own renderer with the other route's renderer at the same RGB learning rate. The predicted intermediate tensor is unchanged. Positive LPIPS changes and negative PSNR changes favor using the original paired renderer. Uncertainty is the paired standard error across crops. The last column counts LPIPS increases after the swap.

| Source | RGB rate | Predictor | New renderer | Δ dB | Δ LPIPS | Higher LPIPS |
|---|---|---|---|---:|---:|---:|
| H3 | 6e−6 | 0208 | 0212 | -2.245 ± 0.162 | +0.05689 ± 0.00550 | 37/37 |
| H3 | 6e−6 | 0212 | 0208 | -2.326 ± 0.220 | +0.03347 ± 0.00217 | 37/37 |
| H3 | 2e−5 | 0210 | 0214 | -2.348 ± 0.186 | +0.04592 ± 0.00397 | 37/37 |
| H3 | 2e−5 | 0214 | 0210 | -2.945 ± 0.242 | +0.03723 ± 0.00168 | 37/37 |
| FLUX.2 | 6e−6 | 0209 | 0213 | -7.157 ± 0.357 | +0.06813 ± 0.00357 | 37/37 |
| FLUX.2 | 6e−6 | 0213 | 0209 | -8.194 ± 0.390 | +0.02837 ± 0.00207 | 37/37 |
| FLUX.2 | 2e−5 | 0211 | 0215 | -7.915 ± 0.377 | +0.07176 ± 0.00470 | 37/37 |
| FLUX.2 | 2e−5 | 0215 | 0211 | -9.396 ± 0.388 | +0.03905 ± 0.00318 | 37/37 |

The velocity stage reduces the error in the predicted Ay code
even when the renderer stays fixed. Direct RGB training learns
to compensate for a larger input mismatch. On FLUX.2 at
2e−5 the direct predictor gets 26.732 dB with the initial
renderer and 33.974 with its own. The staged predictor gets
34.268 and 36.161 dB, respectively.

The stronger RGB rate in the staged models increases the
internal code RMS error on **both** sources and improves final
RGB quality. Selecting the model on that intermediate distance
would prefer the other learning rate. All 296 exchanges
increased LPIPS. These reuse the same 37 images per source
and do not constitute 296 independent examples. Keep the
renderer paired with the predictor that trained it.
