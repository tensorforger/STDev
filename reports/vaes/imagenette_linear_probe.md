# Imagenette classification from frozen RGB codes · 2026-12-15 · RTX 5090

**AyVAE V1 scored 71.11% with channel means and 75.34% on the full grid.**
Qwen-Image 2.1 led both linear probes. KVAE-2D-3.0 led among the
32-channel, 8× encoders, ahead of AyVAE by 5.07 and 3.21 percentage points
respectively. This measures how easily a classifier can recover class labels.
It does not establish the ordering for diffusion training or reconstruction.

## Validation top-1 accuracy

| VAE | C × H × W | Mean (%) | Flat (%) | Mean + std (%) |
|---|---|---:|---:|---:|
| Qwen-Image 2.1 | 64 × 16 × 16 | 85.38 | 81.50 | 88.64 |
| Qwen-Image 2.1 texture-fix | 64 × 16 × 16 | 85.38 | 81.50 | 88.64 |
| KVAE-2D-3.0 | 32 × 32 × 32 | 76.18 | 78.55 | 85.04 |
| AyVAE high (teacher) | 32 × 32 × 32 | 71.11 | 75.34 | 80.46 |
| AyVAE medium (WiT) | 32 × 32 × 32 | 71.11 | 75.34 | 80.46 |
| AyVAE low (preview) | 32 × 32 × 32 | 71.11 | 75.34 | 80.46 |
| FLUX.2 | 32 × 32 × 32 | 67.29 | 76.10 | 80.31 |
| FLUX.2 small decoder | 32 × 32 × 32 | 67.29 | 76.10 | 80.31 |
| FLUX.2 tiny (TAEF2) | 32 × 32 × 32 | 64.36 | 69.02 | 72.43 |
| MiniMax-H3-Image | 24 × 16 × 16 | 49.07 | 57.12 | 59.52 |
| SD 3.5 | 16 × 32 × 32 | 40.13 | 36.71 | 50.70 |
| Wan 2.1 | 16 × 32 × 32 | 38.45 | 38.32 | 52.33 |
| Ming-Image 0.2 | 16 × 32 × 32 | 36.89 | 32.59 | 49.43 |
| FLUX.1 | 16 × 32 × 32 | 33.73 | 30.47 | 46.98 |
| SDXL | 4 × 32 × 32 | 26.80 | 32.15 | 34.01 |

The three AyVAE caches were bit-identical across both splits, as were
the two Qwen caches. FLUX.2 full and small had slightly different
normalized codes but identical predicted classes on all three probes.
These repeated rows reflect decoder variants and provide no extra trials.

### AyVAE compared with FLUX.2 full

| Probe | Difference in correct predictions | Difference in percentage points | Approximate 95% interval |
|---|---:|---:|---:|
| Mean | +150 | +3.82 | +2.50 to +5.14 |
| Flat | −30 | −0.76 | −1.94 to +0.41 |
| Mean + std | +6 | +0.15 | −1.08 to +1.38 |

AyVAE has an advantage over FLUX.2 when the classifier sees only channel
means. The other two differences are small relative to validation uncertainty.
Intervals use the mean paired difference in correctness per image ± 1.96
standard errors, conditional on the fitted probes. They do not account for
variation in the training sample or multiple comparisons.

## Protocol

- All 9,469 train and 3,925 validation images of Imagenette2-320. One view
  per image, full frame resized directly to 256×256 with OpenCV area
  resampling. No cropping or augmentation. Folder labels and splits matched
  the clean CSV annotations. No JPEG SHA-256 occurred in both splits.
- All 15 [Axis image roundtrip](image_vae_roundtrip.md) entries, with their
  original wrappers and bf16 setting. H3 keeps its encoder in FP32. Use
  deterministic posterior means or modes and the direct TAEF2 output.
  The probes see normalized FP32 codes. No decoder, sampling or HFF.
- AyVAE uses the raw V1 RGB selection at step 72,592 from R2 `vae_rgb_v1`.
  Each bundle runs its RGB encoder alone and uses its first 32 normalization
  constants. On 24 images these codes matched the RGB slice of each full
  wrapper exactly. Ming and Qwen jointly encode RGBA, with constant opaque
  alpha for every input. Wan runs in image mode.

## How to read the scores

Each number is top-1 accuracy on the same 3,925 held-out images. Uniform
guessing gives 10%. FLUX.2 full is the project reference.

- **Mean** fits a linear classifier to the spatial mean of each channel.
  This tests class information available with one weight per channel per
  class, shared across the image.
- **Flat** fits a separate weight per channel and position. This is also
  linear in the original codes. Feature count varies from 4,096 to 32,768,
  so a common penalty and training set need not suit every grid equally.
- **Mean + std** adds one spatial standard deviation per channel. It uses
  a linear classifier on nonlinear features, as in the
  [AR09 probe](../../research/ar09_vae/learnability/latent_probe.py).
  The earlier 128² center crops and this 256² full-frame input differ.

All three fits standardize each feature with its training mean and sample
standard deviation. Fit ten one-hot targets by ridge regression with a
free intercept and a fixed penalty of 0.01 on the mean squared objective,
following AR09. Solve in the smaller of feature and sample space. The
pooled fits use FP64 and the full grid uses FP32. Validation labels enter
only the accuracy calculation. No tuning on validation images.

## Reproduction

[Commands and cache format](../../docs/pipelines/vae.md#frozen-rgb-classification-on-imagenette-at-256²)
· [Encoding](../../scripts/benchmarks/encode_imagenette.py)
· [Ridge probes](../../scripts/benchmarks/imagenette_linear_probe.py)

## 2026-12-15 · Common 16×16 grid

Use the [DiT benchmark](imagenette_dit.md) token layout before computing
spatial means and standard deviations. For each 8× encoder, move the four
positions of every nonoverlapping 2×2 block into separate channels. Keep
16× encoders unchanged. The pooled probes can now distinguish four
positions within a patch, giving them four times as many input features
on 8× encoders. This matches the token grid and still allows different widths.

With the same images, weights, fixed penalty and no HFF or sampling, AyVAE
gains 0.66 percentage points on means and leads FLUX.2 by 3.77 points.
Qwen and KVAE remain first and second on means. Flattening is invariant to
the patch permutation, so the flat fit retains native column order to avoid
FP32 summation differences. Its recomputed logits match exactly in all 15 rows.

| VAE | C × H × W | Mean (%) | Flat (%) | Mean + std (%) |
|---|---|---:|---:|---:|
| Qwen-Image 2.1 | 64 × 16 × 16 | 85.38 | 81.50 | 88.64 |
| Qwen-Image 2.1 texture-fix | 64 × 16 × 16 | 85.38 | 81.50 | 88.64 |
| KVAE-2D-3.0 | 128 × 16 × 16 | 76.28 | 78.55 | 84.87 |
| AyVAE high (teacher) | 128 × 16 × 16 | 71.77 | 75.34 | 80.41 |
| AyVAE medium (WiT) | 128 × 16 × 16 | 71.77 | 75.34 | 80.41 |
| AyVAE low (preview) | 128 × 16 × 16 | 71.77 | 75.34 | 80.41 |
| FLUX.2 | 128 × 16 × 16 | 68.00 | 76.10 | 80.33 |
| FLUX.2 small decoder | 128 × 16 × 16 | 68.00 | 76.10 | 80.33 |
| FLUX.2 tiny (TAEF2) | 128 × 16 × 16 | 65.43 | 69.02 | 72.69 |
| MiniMax-H3-Image | 24 × 16 × 16 | 49.07 | 57.12 | 59.52 |
| SD 3.5 | 64 × 16 × 16 | 42.62 | 36.71 | 51.77 |
| Wan 2.1 | 64 × 16 × 16 | 42.24 | 38.32 | 53.89 |
| Ming-Image 0.2 | 64 × 16 × 16 | 38.68 | 32.59 | 50.29 |
| FLUX.1 | 64 × 16 × 16 | 35.69 | 30.47 | 47.95 |
| SDXL | 16 × 16 × 16 | 28.08 | 32.15 | 34.17 |

Reproduce with `.venv/bin/python -I scripts/benchmarks/imagenette_linear_probe.py --patchify`.
The separate outputs live in `outputs/benchmarks/imagenette2_320_vae_rgb_256/grid16/`.
