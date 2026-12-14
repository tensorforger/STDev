# AR09 · Learning to upscale from frozen VAE codes

The [Steppe comparison](../../research/ar09_vae/steppe/README.md)
measures how the VAE affects 512→1024 upscaling. The
[generation comparison](ar09_generation.md) instead starts from noise
and a class label. The [roundtrip evaluation](ar09_vae.md) decodes a
code computed at full resolution. A model can do well on one of these
tasks and poorly on another.

## 2026-12-13 — local linear prediction before training Steppe

Use VAE posterior means and fixed linear readouts to test which
high-resolution information is readily available from low-resolution
codes. This diagnostic uses **128→256** center crops. Choose 128
equally spaced training images among the first 20,000 screened
4KLSDB rows and 128 equally spaced Axis v1 photographs. Crop HR RGB
to 256² and downsample with OpenCV bilinear interpolation on bytes.
Encode the two sizes independently in CPU float32 with released
weights or the raw two-hour AR09 checkpoints. No HFF, sampler or
decoder. All models see the same training and evaluation RGB arrays,
verified by SHA-256.

For each LR latent position, flatten a 3×3 neighborhood to 288 values,
with replicated boundaries. Fit two affine maps on all 32,768 training
positions using float64 ridge regression with penalty 1e−5 times the
diagonal of the centered feature cross-product. Evaluate on all
32,768 positions of the 128 Axis crops, with no tuning on those images.

* Predict a 2×2 block of the residual between the true HR codes and
  bilinearly interpolated LR codes. Scale each channel by its training
  residual standard deviation. **Reduction** measures the fractional
  MSE decrease relative to the zero-residual prediction. For **HR R²**,
  convert the errors to HR channel standard deviations, then compare
  to the error of always predicting the training HR channel mean.
  The two targets have different scales across VAEs, even after
  standardization.
* Predict the 16×16 HR RGB block directly from the same 288 inputs.
  Clip to [0,1] and average the PSNR of each photo without byte rounding.
  This measures linear access to pixel detail. The model's actual decoder
  has many more parameters and nonlinear layers.

| Frozen VAE | HR R² % ↑ | Reduction % ↑ | Direct RGB dB ↑ | Velocity ratio at 0.1 / 0.5 / 0.9 ↓ | Short DiT FID ↓ |
|---|---:|---:|---:|---|---:|
| FLUX.2 full | 52.91 | 30.92 | 18.70 | 0.987 / 0.730 / 0.688 | 116.52 |
| KVAE-2D-3.0 | 58.01 | 31.09 | 19.25 | 0.986 / 0.713 / 0.686 | 108.88 |
| 0128 local FLUX.2 | 39.25 | 35.26 | 20.80 | 0.990 / 0.761 / 0.649 | 149.31 |
| 0129 FLUX.2 target | 53.05 | 36.95 | 20.35 | 0.986 / 0.705 / 0.630 | 124.32 |
| 0130 scratch WiT | 58.14 | 61.07 | 25.50 | 0.963 / 0.542 / 0.392 | 189.28 |
| 0131 WiT + KVAE target | 59.80 | 38.64 | 22.55 | 0.980 / 0.660 / 0.612 | 154.00 |

Short DiT FID uses the independent [Imagenette 128² experiment](ar09_vae.md#2026-12-13--matching-30-and-120-minute-training)
with EMA weights after 15,136 updates and 3,925 generations using
24 uniform Euler steps, no guidance or HFF.

0130 exposes considerably more image detail to this simple predictor.
It gains 6.79 dB over FLUX.2 on direct RGB, with a paired 95% bootstrap
interval of 6.45 to 7.14 dB. It also starts with a large mismatch between
resolutions. In standardized HR units, bilinear interpolation of its
codes has MSE 1.356 vs 0.668 for FLUX.2. After fitting the local map,
the errors are 0.548 vs 0.470. That explains why the large reduction
alone cannot establish that the underlying task is easier. HR R²
also normalizes by the model-specific target energy on this subset.

Relative to FLUX.2, HR R² changes by −13.66, +0.14, +5.23 and +6.89
percentage points for 0128 through 0131. The corresponding 95%
intervals are [−14.74, −12.57], [−0.31, +0.62], [+2.66, +8.05] and
[+6.36, +7.44]. Use 10,000 paired resamples of the 128 Axis photos
at fixed fitted parameters, seed 20261212. Generalization to another
resolution or to diffusion sampling needs a separate test. In particular,
0130 has the worst generation FID in this group despite its strong RGB
readout. See `dev/ar09_vae/images/steppe/linear-256-flux2-kvae-0128-0129-0130-0131.png`.

### A linear velocity estimate

Estimate the single-step velocity error that a linear predictor could
achieve for a known noisy HR residual. Let r be the 128-vector of
standardized HR residuals in one 2×2 block, μ the frozen LR prediction
and C the empirical training covariance of r−μ. Approximate r given
LR by a Gaussian with mean μ and covariance C. For independent
standard normal noise n and a given s, set a = 1−s and x = ar + sn.
The linear estimate of the clean code is

    r̂ = μ + a C (a²C + s²I)⁻¹ (x − aμ)

and the estimated velocity is (x − r̂)/s. Score squared error against
n−r. Averaging over n exactly, the expected error in one eigendirection
of C with eigenvalue λ and test error e = r−μ in that direction is

    (s²e² + a²λ²) / (a²λ + s²)².

Average across directions and test images. Divide by the corresponding
MSE for μ = 0 and C = I on those same test codes. The denominator uses
no LR information. This compares a local linear predictor to a simple
Gaussian baseline. Ratios near one at s = 0.1 leave little improvement
for this linear rule. The high-noise results are more differentiated.
No Steppe training or sampling enters these estimates.

A [numerical check](../../scripts/analysis/ar09_vae/check_linear_upscale.py)
compares both formulas to solving directly and averaging squared
errors over 256 signed basis vectors with zero mean and unit covariance.
Maximum absolute difference on the synthetic test is below 6e−15. The
test also verifies the neighborhood and RGB tile order independently.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
folder=scripts/analysis/ar09_vae
models=(flux2 kvae 0128 0129 0130 0131)
.venv/bin/python -I "$folder/check_linear_upscale.py"
.venv/bin/python -I "$folder/linear_upscale.py" "${models[@]}"
.venv/bin/python -I "$folder/linear_upscale.py" --report-only "${models[@]}"
.venv/bin/python -I "$folder/linear_chart.py" "${models[@]}"
```

## 2026-12-13 — four more two-hour VAEs

Repeat the 128→256 experiment above unchanged. Each row uses the final
raw VAE weights from [round 34](../../research/ar09_vae/log.md#round-34--axis-v1-1k-120-minutes)
or the same released FLUX.2 control. Short DiT is the separate
class-conditional generation benchmark with EMA weights.

| Frozen VAE | HR R² % ↑ | Reduction % ↑ | Direct RGB dB ↑ | Velocity ratio at 0.1 / 0.5 / 0.9 ↓ | Short DiT FID ↓ |
|---|---:|---:|---:|---|---:|
| FLUX.2 full | 52.91 | 30.92 | 18.70 | 0.987 / 0.730 / 0.688 | 116.52 |
| 0132 local FLUX.2, Gram 9.6 | 39.95 | 35.23 | 20.77 | 0.990 / 0.761 / 0.650 | 146.33 |
| 0133 local KVAE | 56.94 | 35.98 | 21.26 | 0.987 / 0.715 / 0.640 | 122.35 |
| 0134 local FLUX.2 encoder + WiT | 53.03 | 37.49 | 21.86 | 0.985 / 0.691 / 0.624 | 143.82 |
| 0135 WiT + 16 KVAE targets | 62.96 | 44.14 | 24.50 | 0.977 / 0.647 / 0.559 | 158.25 |

0135 has the largest fraction of HR latent variance explained in the
two rounds. Its advantage against FLUX.2 is 10.05 percentage points
with a 95% paired interval of 8.83 to 11.33 points. 0130 retains the
best direct RGB and linear velocity results. The 0134 encoder differs
from 0129 by just 0.03 points in HR R² despite a 19.50 gap in short
generation FID. Reading out HR codes and generating new photos place
different demands on the VAE. See the combined plot in
`dev/ar09_vae/images/steppe/linear-256-flux2-kvae-0128-0129-0130-0131-0132-0133-0134-0135.png`.

### Choice of the four Steppe runs

Keep FLUX.2 full as the external reference. Choose 0132 by lowest
two-hour Axis roundtrip patch_fid, 0133 by lowest short DiT FID among
two-hour local candidates and 0130 by best scratch roundtrip patch_fid.
This comparison spans both initialization families and retains the
candidate with the strongest direct RGB fit. These selections were
made before training the upscalers. The four GPUs have no capacity in
this matched run for 0135 or the aligned FLUX.2 student 0129.

```bash
bash research/ar09_vae/steppe/run.sh all flux2 0132 0133 0130
```

## 2026-12-13 — full-frame linear controls and common targets

### Cache checks

Encode both resolutions of the same 20,000 ordered 4KLSDB training
photos and all 1,000 Axis v1 photos with the four selected VAEs.
Use released FLUX.2 full and raw 120-minute checkpoints. The
[matched protocol](../../research/ar09_vae/steppe/README.md)
uses bf16 posterior means in groups of eight, with training latents
stored at fp16 and validation at fp32. Check the original FLUX.2 Axis
maps for both resolutions. MSE is exactly zero. Across the four
parallel shards, encoding takes 1,136.86 seconds on training pairs
and 82.07 seconds on the Axis inputs. Peak allocated memory is
13,051.58 MiB. The following SHA-256 digests are shared across
caches.

| Array sequence | SHA-256 |
|---|---|
| Training names | `c1b88a71f6ca3dffb90b7530dbbb08c65e1954173860666d64670634edd8a79a` |
| Training pair batch digests | `d3baffbd5d52bbb8103d531151f2577a79b01d143b67b9719b2063553333bfef` |
| Axis names | `8f52b95c5c683df41a959c70500c64d07de968f2f76c012795a144155aafc794` |

### 512→1024 linear fit

Use [the same affine maps](#2026-12-13--local-linear-prediction-before-training-steppe)
on the cached full frames. Each fit sees 524,288 locations from
128 training images. Score on 128 distinct Axis photos with the
same indices as the small-crop controls. The normalizers for HR
and residual errors now come from the full training cache. There
is no sampling, HFF or decoder in this diagnostic.

| VAE | HR R² % ↑ | Reduction % ↑ | Direct RGB dB ↑ | Velocity ratio at 0.1 / 0.5 / 0.9 ↓ | Bilinear → fitted HR MSE ↓ |
|---|---:|---:|---:|---|---|
| FLUX.2 full | 57.69 | 32.38 | 19.34 | 0.987 / 0.729 / 0.675 | 0.577 → 0.398 |
| 0132 local FLUX.2 | 42.06 | 34.06 | 21.78 | 0.989 / 0.762 / 0.661 | 0.895 → 0.624 |
| 0133 local KVAE | 57.77 | 35.48 | 22.37 | 0.986 / 0.717 / 0.645 | 0.653 → 0.437 |
| 0130 scratch WiT | 64.51 | 62.69 | 28.29 | 0.951 / 0.516 / 0.376 | 1.139 → 0.444 |

0130 gains 8.95 dB on the RGB fit versus FLUX.2 (paired 95%
interval of 8.51–9.40 dB), and 6.82 percentage points in HR R²
(4.07–9.74). 0133 is close to FLUX.2 in HR R² (+0.08 points,
−0.45 to +0.63). These relative gains have different targets
and denominators. Measure them again with a fixed target.

### Predict identical HR targets from different LR encoders

Fit [one linear prediction per pair](../../scripts/analysis/ar09_vae/cross_upscale.py).
For a given column, hold the HR targets and scales fixed. Fit the
2×2 block of HR codes directly after subtracting their training
mean. A 3×3 input neighborhood can represent the entire bilinear
residual baseline. The diagonal results agree with the residual
fit to 0.01% relative tolerance in each photo's squared error.

As a fifth source, project each nonoverlapping 8×8 LR RGB block
onto the top 32 principal components of the training blocks. Those
32 directions capture 99.3% of the centered variance. This is a
linear control with no learned decoder. It has the same 288 inputs
per regression row as the deep encoders. Use the actual 512² Axis
PNGs. All 100,663,296 bytes agree with the training resize applied
to the corresponding 1024² ground truth.

| LR source ↓ / HR target → | FLUX.2 R² % | 0132 R² % | 0133 R² % | 0130 R² % | RGB dB |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | **57.69** | 34.27 | 49.15 | 36.75 | 19.34 |
| 0132 | 46.57 | **42.06** | 51.66 | 42.27 | 21.78 |
| 0133 | 51.59 | 40.19 | **57.77** | 41.57 | 22.37 |
| 0130 | 11.17 | 15.62 | 14.54 | **64.51** | 28.29 |
| RGB PCA | 10.24 | 14.33 | 13.57 | 64.09 | 30.61 |

The best source in each column is the matching encoder. On the 0130
target the raw patch control comes within 0.42 points, paired 95%
interval 0.18–0.69 points. For FLUX.2 the gap is 47.45 points
(46.33–48.58). In all four columns the scratch model's input is
within 1.3 points of RGB PCA. Its latent features offer substantial
linear access to pixel detail and may still carry other information
that needs a nonlinear map. Bilinear and bicubic interpolation of
the **uncompressed** LR RGB bytes give 32.55 and 34.00 dB after
clipping, without rounding. The scores do not estimate generative
perceptual quality. The trained upscalers are a separate test.

Report 95% intervals from 10,000 paired resamples of the 128
validation photos with seed 20261212. Keep all fitted weights
fixed. Plots are in `dev/ar09_vae/images/steppe/` under
`linear-1024-flux2-0132-0133-0130.png` and
`cross-flux2-0132-0133-0130.png`.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
folder=scripts/analysis/ar09_vae
models=(flux2 0132 0133 0130)
.venv/bin/python -I "$folder/linear_upscale.py" --full "${models[@]}"
.venv/bin/python -I "$folder/linear_upscale.py" --full --report-only "${models[@]}"
.venv/bin/python -I "$folder/linear_chart.py" --full "${models[@]}"
.venv/bin/python -I "$folder/cross_upscale.py" "${models[@]}"
```

### Nonlinear corrections on the same features

Freeze each linear prediction and fit a separate small network to
its residual in [nonlinear_upscale.py](../../scripts/analysis/ar09_vae/nonlinear_upscale.py).
For each of 25 source and target pairs, standardize the 288 input
coordinates on training images and divide the remaining error by
one training RMS. Keep HR target coordinates and spatial context
identical to the linear test. Use two hidden layers of 512 GELUs
and a zero-initialized output layer, predicting either 128 latent
coordinates or 768 pixel values. Fit all weights of the correction
with AdamW, β = (0.9, 0.99), weight decay 0.01, gradient clipping
at 1. Warm up to 0.001 over 100 updates and decay linearly in the
last half. Each network sees all 524,288 training positions in
each of eight permutations, batch 1,024 and 4,096 updates on CPU
in float32. Verify hashes of the initial weights for each target,
all permutations, the VAE weights and images. Evaluate the held-out
128 Axis photographs, with no inference sampler, HFF or decoder.

| LR source ↓ / HR target → | FLUX.2 R² % | 0132 R² % | 0133 R² % | 0130 R² % | RGB dB |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | **61.59** | 37.37 | 54.71 | 51.49 | 21.00 |
| 0132 | 49.49 | **45.85** | 57.69 | 60.16 | 24.99 |
| 0133 | 53.89 | 44.15 | **62.44** | 59.41 | 26.55 |
| 0130 | 34.72 | 38.92 | 44.31 | **67.65** | 30.03 |
| RGB PCA | 33.82 | 36.40 | 42.04 | 65.25 | 30.89 |

These are seed 8803 results. From 0130 inputs the correction
improves R² on FLUX.2 targets by 23.55 points (95% interval
22.63–24.47) and on 0133 by 29.77 points (28.88–30.67).
On those two targets it still trails the matching encoder by
26.87 and 18.13 points. RGB PCA trails 0130 by 2.40 points
(2.07–2.74) when predicting 0130 itself, and by just 0.90
points (0.54–1.27) on FLUX.2. The nonlinear readout recovers
more than a linear probe but still only sees a 3×3 neighborhood.
Its failure to recover a target does not establish that the
encoder discarded the information. All intervals use the same
paired image bootstrap as the linear controls.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
script=scripts/analysis/ar09_vae/nonlinear_upscale.py
.venv/bin/python -I "$script" --smoke 0130
for seed in 8803 8804; do
    .venv/bin/python -I "$script" --seed "$seed" flux2 0132 0133 0130 pca
    .venv/bin/python -I "$script" --seed "$seed" --report-only
done
```

See `dev/ar09_vae/images/steppe/nonlinear-8803.png` for the
paired matrix and RGB learning curves.

### 2026-12-13 — second readout seed

Seed 8804 preserves the full five-way ranking of sources on all five
targets. The largest absolute change from 8803 is 0.294 R² points
on the FLUX.2 target and 0.0183 dB on RGB. The four matching pairs
reach 61.62%, 45.87%, 62.45% and 67.66% respectively. RGB PSNR is
21.02, 24.98, 26.54 and 30.02 dB from the four VAEs in table order,
and 30.90 dB from RGB PCA. Only initialization and ordering of
training examples varied. The 128 training and 128 evaluation photos
are the same. See `dev/ar09_vae/images/steppe/nonlinear-8804.png`.

## 2026-12-13 — selected photographs after 30 minutes

Use [the CPU preview](../../research/ar09_vae/steppe/README.md#cpu-preview-of-an-intermediate-steppe-checkpoint)
of the four raw 30-minute Steppe snapshots. Take eight Axis v1
examples, 0350, 0841, 0292, 0002, 0006, 0008, 0013 and 0024.
Inputs are 512², outputs 1024², Euler 30, shift 2, temperature 1,
CPU float32 and seed 0, no HFF. Check equal initial noise across
the four models, quantize to bytes and measure the complete photos.
The gallery shows only selected 256² regions at native scale.

| Method | PSNR dB | Excess on own smooth regions, pp | Excess on source smooth regions, pp |
|---|---:|---:|---:|
| Original HR | — | −0.108 | −0.108 |
| Direct bicubic | 31.924 | 0.101 | −0.044 |
| Steppe with FLUX.2 full | 26.311 | 0.076 | −0.043 |
| Steppe with 0132 | 26.877 | −0.030 | −0.060 |
| Steppe with 0133 | 26.941 | 0.113 | 0.012 |
| Steppe with 0130 | 28.078 | 0.998 | 0.460 |

The step statistic compares coherent changes of at least four
byte levels on eight-pixel segments at multiples of eight and
at cell midpoints. The two columns condition on smoothness in
the output and in the original HR image respectively. In this
sample 0130 leads all four VAEs on PSNR for every photograph.
It improves particularly on the circuit photo 0841, with
28.19 dB vs 22.92 dB from FLUX.2. The portrait and neon text
still show artifacts. The 8-pixel pattern remains detectable.
Direct bicubic uses the uncoded 512² reference. That differs
from the repository's `pixel_bicubic` reference which passes the
LR image through a VAE first.

See `dev/ar09_vae/images/steppe/preview-30-cpu.png`. All 48
displayed regions were verified against the source files or
interpolated tensors. The main GPU benchmark has a separate RNG
stream, different precision and 1,000 images. Use its scores for
the final comparison.

### 2026-12-13 — uncoded bicubic on Axis v1 1k

The [direct interpolation check](../../scripts/analysis/ar09_vae/steppe_preview.py)
now covers all 1,000 photos. Use the original 512² RGB files, CPU
float32 bicubic scale factor 2 with `align_corners=False`, clamp
and round to bytes. No model, conditioning or HFF. Mean PSNR is
33.9683 dB. The excess at cell boundaries is +0.0065 points with
its own mask and +0.0024 with the HR mask. The HR originals give
+0.0157 points. Use a two-dimensional Hann window on luma and pool
the frequency moments before taking ratios or correlations.

| Radial band in cycles/pixel | Power relative to HR | Correlation with HR |
|---|---:|---:|
| 1/64–1/8 | 0.98768 | 0.99957 |
| 1/8–1/4 | 0.61956 | 0.94601 |
| 1/4–3/8 | 0.14055 | 0.55147 |
| 3/8–1/2 | 0.01870 | 0.03466 |

High PSNR here coexists with weak response in the top two bands.
Only use this control for these pixel and frequency comparisons.

## 2026-12-13 — matched two-hour Steppe training

Use the [training protocol](../../research/ar09_vae/steppe/README.md)
with the AR03 0016 network and raw weights. The four saved training
records agree exactly on initial model, architecture, RGB and image
list hashes, data indices and recorded draws. One 47,565,288-parameter
Steppe model per GPU, four pairs per update. Each saw 122,880 pairs
over 30,720 updates in 7,200.052 s. The three intermediate snapshots
are at updates 7,432, 14,736 and 22,824. Each model reached 15.43 GiB
of peak training memory. The following training loss values are from
reports during training, with the update indices
shown explicitly.

| VAE | 200 | 7,400 | 15,400 | 22,800 | 30,720 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 1.6106 | 0.9096 | 0.8632 | 0.8565 | 0.8528 |
| 0132 | 1.6557 | 1.0345 | 0.9952 | 0.9874 | 0.9872 |
| 0133 | 1.6189 | 0.8970 | 0.8498 | 0.8468 | 0.8421 |
| 0130 | 1.2983 | 0.4764 | 0.4295 | 0.4421 | 0.4279 |

The velocity target uses each VAE's own per-channel normalized
residual. These losses quantify the training problem posed by
each representation. They do not measure error in decoded RGB.

### 2026-12-13 — Steppe 2× on Axis v1 1k

Use raw Steppe weights at 120 minutes, the matching frozen VAE at
both resolutions for each model, the standard full FLUX.2 reference,
512² to 1024², Euler 30, shift 2, temperature 1, seed zero, no HFF.
Score all 1,000 PNG-quantized images, with sixteen 256² Inception
patches per image. Compare against HR RGB. Times are on this host
with four independent evaluations. Forward measures one Steppe
model evaluation, E2E is the reported p95 in milliseconds. Use
`outputs/analysis/ar09_vae/steppe-axis-1k-120min.csv` for full precision.

| VAE | VAE patch_fid | Steppe patch_fid | FID | PSNR dB | LR MSE ×10⁴ | Chroma ΔE00 | Forward ms | E2E ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 2.2439 | 2.6161 | 29.900 | 8.369 | 2.014 | 8.08 | 448.5 |
| 0132 local FLUX.2 | **0.2487** | 2.0135 | 1.6575 | 30.432 | 7.274 | 1.827 | 7.48 | 395.9 |
| 0133 local KVAE | 0.3076 | **1.9906** | 1.7077 | 30.386 | 7.536 | 1.866 | 7.28 | 385.4 |
| 0130 scratch WiT | 0.4206 | 4.2246 | **0.8425** | **30.973** | **6.000** | **1.700** | 7.59 | 348.2 |

0133 and 0132 lower patch_fid by 11.29% and 10.27% relative to
the FLUX.2 run. The two are close. In the fixed trained models,
the 0133 minus 0132 difference is −0.0229 with a group jackknife
SE of 0.0184. It ranges from −0.0337 to −0.0143 when omitting
each of twenty groups of 50 paired images. Both beat FLUX.2 in
every deletion. The paired SEs of their differences from FLUX.2
are 0.0278 and 0.0267. The 0130 difference from FLUX.2 is
+1.9807 ± 0.0774. The independent computation on the captured
features reproduces every official score within 2.2e−7. Training
seeds have not been replicated.

Relative to FLUX.2, mean PSNR rises 0.532 [0.503, 0.563] dB on
0132, 0.486 [0.452, 0.521] on 0133 and 1.073 [1.031, 1.117] on
0130. The student wins on 962, 915 and 993 of the 1,000 photos
respectively. Intervals use 10,000 paired resamples of photos.
On Axis 0841 the same order gives 23.74, 26.55 and 29.87 dB vs
23.28 with FLUX.2. The scratch model's superior fidelity on this
repeated pattern coexists with weak local realism across the set.
See `dev/ar09_vae/images/steppe/comparison-axis-1k-120min.png`,
`crops-axis-1k-120min.png` and `details-120-gpu.png`. All 42
native crops in the last grid were verified byte for byte.

### 2026-12-13 — texture and steps in the generated images

Use the same full 1k outputs. P is the pooled ratio of output
to reference luma power in the highest radial band (3/8 to 1/2
cycle per pixel). Correlation is between prediction and reference
in the same band. Use the same tests as in the direct bicubic
comparison above. G8 is gradient RMS at boundaries divided by that
at midpoints on the RGB error. Step excess columns are percentage
points, using the candidate's own mask or the common HR mask.

| Model | P | Correlation | G8 | Own excess | HR excess |
|---|---:|---:|---:|---:|---:|
| Original | 1 | 1 | — | 0.0157 | 0.0157 |
| FLUX.2 full | 0.9710 | 0.0921 | 1.0076 | 0.0168 | 0.0301 |
| 0132 | 1.1025 | 0.0979 | 1.0055 | 0.0264 | 0.0239 |
| 0133 | 1.0113 | 0.0978 | 1.0014 | 0.0272 | 0.0117 |
| 0130 | 0.8216 | 0.1048 | 1.0107 | 0.3327 | 0.1378 |

0130 has higher coherence with the target at the finest band but
too little power in aggregate. Its HR-masked step rates at boundaries
and midpoints are 0.8367% and 0.6989% vs 1.0749% and 1.0448% for
FLUX.2. There are fewer threshold crossings overall in 0130, with
a stronger dependence on position. Its excess relative to FLUX.2
is +0.1077 ± 0.0060 points. At exactly 1/8 cycle per pixel, 0130
has 0.995 correlation vs 0.935 for FLUX.2. Neither a single frequency
nor global sharpness captures the quality difference.

Recompute frequencies and steps independently from the first 32
PNGs per model. The step counts agree exactly. For the RMS field
check the exact integer numerators after undoing the scale factor
for two midpoint positions, 8 pixels and 3 channels. Floating-point
division of the same integer on CPU and GPU differs by roughly
one unit of double precision. This is a validation detail. The
reported scores and saved counts are unchanged.

### 2026-12-13 — held-out denoising

For each saved checkpoint take the same 128 evenly spaced Axis images
and match the exact standard normal draw at every noise level. Divide
the velocity MSE by the error of the optimal predictor for an
isotropic Gaussian target independent of conditioning. Use the
learned source path and the known HR target to construct the noisy
residual. Values in the table are for the raw 120-minute checkpoints,
no HFF or integration. The [full procedure](../../research/ar09_vae/steppe/README.md)
also covers 30, 60 and 90 minutes.

| Model | σ 0.1 | σ 0.3 | σ 0.5 | σ 0.7 | σ 0.9 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.889 | 0.590 | 0.420 | 0.365 | 0.377 |
| 0132 | 0.888 | 0.637 | 0.495 | 0.445 | 0.444 |
| 0133 | 0.878 | 0.584 | 0.415 | 0.357 | 0.362 |
| 0130 | 0.585 | 0.276 | 0.189 | 0.191 | 0.234 |

0130 wins this test by a wide margin, including on held-out photos.
Its 2× patch_fid is still the worst of the four. The discrepancy
does not require a train/validation reversal. The target distribution
and the decoder matter. See `dev/ar09_vae/images/steppe/velocity-axis-128.png`.

### 2026-12-13 — actual Steppe errors and Gaussian errors

On those same 128 images, replay the saved final predictions.
PSNR matches the benchmark within 1.5e−14 dB. Perturb the HR code
in units of training HR deviations with white noise, with the
prediction error from a different image, or with the actual error
direction. Scale each perturbation to RMS 0.1 per photo. The table
uses the top 10% of HR pixels by smoothed gradient for edges.
The energy fraction is the mean per-photo share of the clipped
RGB response on those pixels. Response dB uses each clean decode
as reference. There is also a full-scale column using the stored
prediction as is.

| Model | White edge % | Swapped edge % | Steppe edge % | Full edge % | White dB | Steppe dB | Full dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 40.09 | 36.65 | 37.04 | 43.24 | 40.73 | 43.87 | 30.31 |
| 0132 | 37.18 | 37.11 | 36.63 | 43.52 | 41.01 | 47.35 | 30.76 |
| 0133 | 37.79 | 37.74 | 38.25 | 43.91 | 40.04 | 45.47 | 30.77 |
| 0130 | 16.38 | 22.44 | 41.42 | 44.14 | 42.42 | 45.47 | 31.57 |

When changing white noise to actual errors at matched RMS, 0130
gains 25.05 [22.09, 28.13] points on edge energy. Its response
gradient boundary to midpoint ratio falls from 1.242 to 1.009.
With actual full-size errors the ratio is 1.026. The inter-image
swap removes most of the increased concentration near edges.
Gaussian error tests reveal a vulnerability to perturbations across
the latent space, while aligned prediction errors respond very
differently. Neither the edge fraction nor velocity error alone
predicts local image realism.

Measurements live in `outputs/analysis/ar09_vae/` under
`steppe_response/comparison.csv`, `steppe_velocity/comparison.csv`,
`frequency/axis-120-flux2-0132-0133-0130.csv` and the Steppe CSVs.

### 2026-12-13 — which photographs account for the difference?

Using only the same saved Steppe outputs and the corresponding
captured patch features, divide the 1,000 photographs by the HFF
rank of the HR ground truth into five groups of 200. No HFF was
used in training or sampling. Each row uses 3,200 patches. The
subset FIDs have much more finite-sample bias than the pooled
1k score. For KID use independent photo pairs and report paired
jackknife SEs as in the [native VAE diagnostic](ar09_vae.md#2026-12-13--transferring-late-changes-to-1024²-photos).
The [script](../../scripts/analysis/ar09_vae/steppe_hff.py) also
recomputes each original pooled FID before the group analysis.

| HFF | FLUX.2 subset FID | 0132 | 0133 | 0130 | 0132 ΔKID ×1M | 0133 ΔKID ×1M | 0130 ΔKID ×1M |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lowest | 5.973 | 4.570 | 4.733 | 7.164 | −229 ± 30 | −215 ± 30 | +223 ± 35 |
| 2 | 6.382 | 5.451 | 5.605 | 8.307 | −98 ± 16 | −91 ± 19 | +246 ± 30 |
| 3 | 7.684 | 7.144 | 7.108 | 10.866 | −33 ± 22 | −35 ± 25 | +528 ± 68 |
| 4 | 8.458 | 8.135 | 8.091 | 13.012 | +6 ± 28 | −41 ± 29 | +673 ± 91 |
| Highest | 10.472 | 10.050 | 10.297 | 17.035 | 0 ± 41 | −1 ± 41 | +1,016 ± 105 |

The conversions give the clearest KID gains in the lowest two
groups. The scratch model's gap grows in the high-detail groups.
It gains PSNR against FLUX.2 in all five groups. On 0130 the
HR-masked excess of 8-pixel color steps increases from 0.046
through 0.107, 0.167 and 0.236 to 0.356 points. In the highest
group it is 0.037 points for FLUX.2. These associations do not
measure how much of the FID difference is attributable to the
steps. Use a decoder intervention on identical latents for that.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
file=scripts/analysis/ar09_vae/steppe_hff.py
.venv/bin/python -I "$file" --smoke 0130
.venv/bin/python -I "$file" flux2 0132 0133 0130
.venv/bin/python -I "$file" --report-only flux2 0132 0133 0130
```

The summary chart at `dev/ar09_vae/images/steppe/three-tasks.png`
puts the official VAE, five-minute DiT and Steppe measurements on
one page with the two diagnostics. The chart uses the existing
`results_120min.csv` table, the full Steppe CSV, the matched error
replays and the HFF comparison. Rebuild with the final command above.

### 2026-12-13 — fixed Steppe outputs and a different decoder

Test the [four 0130 decoder fits](ar09_noise.md#2026-12-13--can-the-relative-penalty-transfer-to-0130)
on the exact same 128 predictions saved during the standard 120-minute
Steppe benchmark. Check the original encoder, hash the raw prediction
and HR codes, and match the original PSNRs, step counts and patch
features. Decoder batches are four, Inception batches use the 16
patches from each of eight photos for Steppe and four for roundtrip.
Using four photos for Steppe also produces the same RGB, but changes
the Inception features by about 0.00081 RMS on the first smoke test.
Restoring the original batch size reproduces all 128 photos' features
bit for bit on both tasks. All rows use BF16 weights at 1024², 8-bit
rounding, Euler 30, shift 2, temperature 1, seed 0, no HFF. Each VAE
family has its own upscaler. No generator weights were changed.

The 128 photos are evenly spaced in the 1k set. **Subset patch FID
uses 2,048 patches.** Compare within this table only. For KID ×1M
omit every pair of patches from the same photo. P denotes total
luma power in the 3/8 to 1/2 cycle/pixel band relative to HR. The
two percentages use each output's own smooth regions.

| Decoder | Patch FID | KID ×1M | PSNR | P | Boundary % | Midpoint % | Excess pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 11.676 | 289.2 | 30.014 | 1.226 | 0.888 | 0.881 | 0.007 |
| 0132 | 10.657 | 235.9 | 30.580 | 1.336 | 0.907 | 0.891 | 0.016 |
| 0133 | 10.731 | 232.7 | 30.525 | 1.150 | 0.981 | 0.950 | 0.032 |
| 0130 parent | 16.197 | 811.0 | 31.090 | 0.922 | 1.043 | 0.722 | 0.321 |
| Matched updates | 16.244 | 828.7 | 31.043 | 0.927 | 1.039 | 0.727 | 0.312 |
| Relative penalty | 16.228 | 825.1 | 31.047 | 0.929 | 0.872 | 0.790 | 0.082 |
| Stronger texture | 16.289 | 829.3 | 30.993 | 1.025 | 1.019 | 0.724 | 0.295 |
| Both | 16.291 | 828.8 | 30.994 | 1.021 | 0.898 | 0.744 | 0.155 |

Compared with matched updates, the relative penalty reduces
the excess by 0.230 ± 0.019 pp, retaining 100.2% of high-band
power. Part of the change is an increase at midpoints. Holding
the smooth mask fixed to the HR target, excess goes from +0.145 to
−0.054 pp. KID ×1M changes by −3.60 ± 3.48 against a baseline
gap to FLUX.2 of +539 ± 90. SEs use paired images and single
trained weights. Reducing the grid is useful but this intervention
explains little of the distributional gap.

On the exact HR posterior means, the matched update and relative
penalty give 2.284 and 2.280 subset patch FID. Power is 0.817
and 0.818 and step excess drops from 0.359 to 0.096 pp. Stronger
texture alone improves this direct patch FID to 2.244 and KID
×1M by 8.81 ± 1.12, yet gives no corresponding Steppe gain.
Compare [the same decoders on class-conditioned generations](ar09_generation.md#2026-12-13--original-0130-dit-with-alternate-decoders).

Use `dev/ar09_vae/images/steppe/decoder-response-0130.png` for the
paired summary and `fixed-predictions-0130.png` for the two native
216² details. The second grid uses the original saved Steppe codes
for 0350 and 0841 separately from the 128-photo metric subset.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
file=scripts/analysis/ar09_vae/steppe_decoder.py
.venv/bin/python -I "$file" parent --smoke
.venv/bin/python -I "$file" parent baseline relative texture texture_relative
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$file" --report
```
