# AR09 decoder sensitivity to latent errors (2026-12-12, RTX 5090)

How much does a latent error change a decoded image? In [AR04](../../research/ar04_qwen_image_2_1/log.md),
Qwen-Image 2.1 turned small errors into visible color blotches. AR09 needs a separate robustness measurement
because its DCT shortcut produces channels with very different scales.

## Setup

[Noise test](../../scripts/analysis/ar09_vae/noise.py), raw checkpoints, posterior means,
no sampler or HFF. Compare the perturbed RGB decode with the clean decode of the same latents.
Clamp to [0,1] and keep floating-point precision. Higher PSNR is better. These are **sensitivity**
scores. They exclude the reconstruction error of the clean autoencoder. The [research log](../../research/ar09_vae/log.md)
has the full Axis 1k roundtrip results.

- 256 images spaced evenly through the fixed 49,691-example 4KLSDB cache, 1024², with 24 evenly
  spaced among those 256 for decoding. All candidates use the same examples. The earlier AR04 analysis
  used the same counts, but its scratch script and exact indices are unavailable. Rerun both references here.
- Use the repository wrappers for official FLUX.2 full and Qwen-Image 2.1. Supply constant opaque alpha
  to the Qwen reference and score only RGB. All AR09 models operate on RGB.
- **Mean scale** follows AR04. Estimate the standard deviation of each latent channel across images
  and spatial positions, then use the arithmetic mean of those deviations as one noise scale.
  For white noise add independent Gaussian entries with standard deviation equal to the indicated
  fraction of that scale. For smooth noise, pool white noise by 4, bilinearly interpolate and restore
  unit RMS per image before applying the 10% scale. PCA tests project white noise onto the leading or
  trailing half of directions with equal expected perturbation power.
- **Channel scale** uses a separate 10% scale for every channel. This models isotropic errors
  after standardization. It can inject more total power into a representation with unequal channel scales.
  The matched-power control multiplies all channel scales by their arithmetic mean divided by their RMS.
- **Residual scale** uses 10% of each channel's residual standard deviation after subtracting
  bilinearly aligned latents of the half-size image. This approximates noise in Steppe residual units.
  Actual model errors need not be Gaussian, independent or of equal relative size.
- For spatial color errors, average RGB in 16×16 nonoverlapping blocks and compute CIEDE2000 against
  the clean pooled decode. Report the average over images of the within-image 99th percentile
  and the worst such percentile. Smaller values indicate less severe local color drift.
- All random draws use CPU seed 9. Files under `outputs/analysis/ar09_vae/noise/` include per-image
  values and deviation vectors. A model's clean score alone cannot characterize its learnability.

## Commands

With the AR09 environment, cache and local run files available, use one GPU per command or run serially.

```bash
python -I scripts/setup/download_models.py --name qwen_image_2_1_vae
python -I scripts/analysis/ar09_vae/noise.py qwen --batch 1
python -I scripts/analysis/ar09_vae/noise.py flux2
python -I scripts/analysis/ar09_vae/noise.py 0003 0009 0013 0018 0022 --batch 4
```

## Single-image comparison on CPU

For the requested grid, encode Axis 0350 at native 1024², float32 on CPU. Add one
Gaussian tensor per model (seed 9) at 0, 10, 20 and 50% strength. Use the same draw for
both conventions and all strengths. Calibration for this CPU-only figure is independent of
the GPU analysis. It uses 32 evenly spaced 4KLSDB center crops at 256² encoded in CPU
float32. The 0% column is a clean roundtrip. Save the uncluttered full tiles and 320²
detail crops separately in `outputs/analysis/ar09_vae/noise/axis_0350_cpu/`.
The Qwen input is opaque, and the output grid shows only RGB.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12
for model in flux2 qwen 0003 0018 0022; do
    python -I scripts/analysis/ar09_vae/noise.py "$model" --size 256 --count 32 --decode-count 12 --device cpu --quick
    python -I scripts/analysis/ar09_vae/noise_grid.py --model "$model"
done
python -I scripts/analysis/ar09_vae/noise_grid.py
```

## Results at 1024 px

RTX 5090, bf16 model weights and float32 noise. All rows use the same calibration set and
the same 24 decodes specified above. The first six columns of measurements use a shared
scale. The last two change the scale to per-channel and to residual, respectively.

| Model | 2% dB | 5% dB | 10% dB | 20% dB | 10% smooth dB | Worst 10% dB | Channel 10% dB | Residual 10% dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 53.07 | 45.92 | 40.19 | 34.43 | 35.10 | 33.47 | 39.91 | 42.87 |
| Qwen-Image 2.1 | 43.02 | 36.01 | 30.83 | 25.20 | 36.56 | 25.33 | 30.64 | 33.92 |
| 0003 learned | 54.05 | 46.99 | 41.13 | 35.12 | 37.35 | 40.78 | 40.80 | 41.53 |
| 0009 DCT | 48.77 | 41.32 | 35.53 | 29.61 | 35.64 | 34.39 | 31.01 | 40.68 |
| 0013 DCT | 50.15 | 42.68 | 36.93 | 31.11 | 37.14 | 35.57 | 31.39 | 40.76 |
| 0018 DCT | 50.70 | 43.10 | 37.15 | 31.06 | 37.70 | 36.03 | 31.36 | 41.01 |
| 0022 DCT + two paths | 49.60 | 42.08 | 36.22 | 30.11 | 36.78 | 34.91 | 31.19 | 40.79 |

Block color error at 10% white noise. The first two measurements use the AR04 shared scale.

| Model | p99 ΔE00 ↓ | Worst p99 ↓ | Channel p99 ↓ | Worst channel p99 ↓ | Residual p99 ↓ |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 1.10 | 1.45 | 1.17 | 1.54 | 0.74 |
| Qwen-Image 2.1 | 2.22 | 2.85 | 2.49 | 3.15 | 1.39 |
| 0003 | 1.07 | 1.20 | 1.14 | 1.29 | 0.95 |
| 0009 | 1.03 | 1.30 | 3.01 | 3.25 | 0.58 |
| 0013 | 1.04 | 1.32 | 2.94 | 3.17 | 0.56 |
| 0018 | 1.06 | 1.32 | 2.97 | 3.23 | 0.56 |
| 0022 | 1.07 | 1.33 | 2.99 | 3.27 | 0.57 |

Each DCT shortcut has three DC channels carrying 8×8 block averages plus a learned correction.
Ablate the perturbation while leaving both weights and decoded clean targets fixed.

| Model | All channels 10% dB | Only DC dB | Only non-DC dB | DC at 2%, others 10% dB | Matched total power dB |
|---|---:|---:|---:|---:|---:|
| 0009 | 31.01 | 31.27 | 43.20 | 41.09 | 39.00 |
| 0013 | 31.39 | 31.69 | 43.16 | 41.25 | 39.33 |
| 0018 | 31.36 | 31.65 | 43.40 | 41.48 | 39.58 |
| 0022 | 31.19 | 31.48 | 43.16 | 41.22 | 39.40 |

Per-channel white noise disproportionately perturbs the DC channels in these models.
0022 is close to Qwen in mean PSNR under this convention and has worse pooled color
error. The shared scale, worst-image PSNR and residual scale separate them. Reducing
the DC perturbation removes most of the effect. This is a risk for downstream models
that standardize each latent independently. The residual test is encouraging for 2×
upscaling but says little about learning an unconditional distribution.

## CPU example, Axis 0350

Measurements from the [grid script](../../scripts/analysis/ar09_vae/noise_grid.py). The shared
and per-channel scores use the same Gaussian draw within each model. Qwen has a different
latent shape (64 channels at stride 16) from the four stride-8 models.

| Model | 10% shared | 20% shared | 50% shared | 10% channel | 20% channel | 50% channel |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 42.54 | 36.56 | 27.98 | 42.11 | 36.10 | 27.46 |
| Qwen-Image 2.1 | 32.13 | 25.92 | 10.74 | 32.10 | 25.90 | 10.76 |
| 0003 | 40.59 | 34.47 | 26.52 | 40.17 | 34.07 | 26.14 |
| 0018 | 37.47 | 31.21 | 22.90 | 32.01 | 25.91 | 18.33 |
| 0022 | 36.58 | 30.23 | 21.88 | 31.85 | 25.80 | 18.23 |

At 50%, Qwen loses image structure on this image. Both DCT models retain the subject but show
pronounced 8×8 color shifts under per-channel noise. All 20 tiles in each full PNG and each
detail PNG matched the separately saved CPU outputs pixel for pixel. Generate the 24-image
curves separately with `python -I scripts/analysis/ar09_vae/noise_plot.py`.

## Periodic seams

For each error field, measure the spatial first differences of RGB along both axes. Pool
squared differences by the location of the second pixel modulo the latent stride, then take
the square root. Divide the RMS jump at phase zero by the RMS over other phases. A value
of one means the error changes equally sharply across cell boundaries and within cells.
Also compare the largest and smallest phase RMS. This catches a grid shifted to another
phase. Large errors can have a ratio near one, so keep PSNR and absolute jumps as well.

Use the difference between a noisy and clean decode to isolate the effect of injected
noise. For clean reconstructions use the difference from the source. RGB jumps below use
0–255 units. [seams.py](../../scripts/analysis/ar09_vae/seams.py) reads the quantized CPU
grid tiles. [noise.py](../../scripts/analysis/ar09_vae/noise.py) computes the same statistic
on float RGB at all tested noise levels. Tests with Qwen use its native stride of 16.

Axis 0350, CPU float32, 10% noise. Last three columns use per-channel noise.

| Model | Shared ratio | Channel ratio | Boundary jump | Interior jump | Max / min |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.991 | 0.991 | 1.624 | 1.638 | 1.017 |
| Qwen-Image 2.1 | 0.991 | 0.992 | 4.942 | 4.982 | 1.107 |
| 0003 | 1.045 | 1.032 | 1.917 | 1.858 | 1.055 |
| 0018 | 1.075 | 4.417 | 8.153 | 1.846 | 4.984 |
| 0022 | 1.014 | 3.981 | 8.345 | 2.096 | 4.435 |

Reproduce the CPU crop sweep with the following commands. These results have a separate
calibration from the visual example above.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12
python -I scripts/analysis/ar09_vae/seams.py
python -I scripts/analysis/ar09_vae/noise.py flux2 qwen 0003 0010 0013 0018 0019 0022 \
    --size 256 --count 64 --decode-count 24 --device cpu --batch 2
```

4KLSDB crops, CPU float32, 24 at 256² from 64 calibration samples. Ratios in the first six columns compare jumps across cell boundaries with the rest. The last column also checks for a grid shifted off those boundaries.

| Model | Clean | 2% channel | 5% channel | 10% channel | 20% channel | 10% residual | Max / min at 10% channel |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.983 | 0.995 | 0.996 | 0.998 | 0.997 | 0.995 | 1.019 |
| Qwen-Image 2.1 | 1.006 | 0.976 | 0.972 | 0.992 | 1.000 | 0.977 | 1.065 |
| 0003 | 0.977 | 1.039 | 1.039 | 1.039 | 1.040 | 1.038 | 1.060 |
| 0010 | 0.980 | 1.051 | 1.052 | 1.053 | 1.056 | 1.054 | 1.079 |
| 0013 | 0.956 | 2.417 | 2.748 | 3.116 | 3.545 | 1.631 | 3.455 |
| 0018 | 0.917 | 3.029 | 3.371 | 3.804 | 4.292 | 1.917 | 4.234 |
| 0019 | 0.954 | 2.150 | 2.426 | 2.735 | 3.098 | 1.518 | 2.922 |
| 0022 | 0.931 | 2.541 | 2.932 | 3.399 | 3.953 | 1.785 | 3.788 |

The hard-grid DCT path introduces a periodic response at 2% noise. Lapping in 0019 reduces the jump but retains a clear grid even under residual-scaled noise. A ratio near one alone cannot establish robustness, as the Qwen example illustrates.

The lower-noise CPU grid includes all three DCT variants for comparison. The error view adds 8× the signed noisy-minus-clean PNG difference to neutral gray, clamped to byte range.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12
for model in flux2 0003 0018 0019 0022; do
    python -I scripts/analysis/ar09_vae/noise_grid.py --tag overlap --levels 0 2 5 10 --model "$model"
done
python -I scripts/analysis/ar09_vae/noise_grid.py --tag overlap --levels 0 2 5 10 --rows flux2 0003 0018 0019 0022 --detail-only --errors
```

## Sensitivity to latent coordinates

[coordinates.py](../../scripts/analysis/ar09_vae/coordinates.py) measures the effect of an
invertible, spatially local change of channel coordinates around the frozen VAE. Use 96
evenly spaced 256² center crops from 4KLSDB, shuffled with seed 9. Use 64 for channel
covariance and 32 disjoint crops for evaluation. All crops belong to the VAE training
distribution. Noise is 10% of each transformed channel's standard deviation. CPU float32.
We verified that the forward and inverse channel transforms cancel to less than 1e-5 RMS
in the absence of noise. Run once per model with, for example,
`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 python -I scripts/analysis/ar09_vae/coordinates.py 0022`.

Let C denote latent covariance and G the channel covariance of decoder input gradients from
random ±1 RGB probes on the first 24 calibration examples. After whitening, diagonalize
C^½ G C^½ and scale those coordinates by their eigenvalues raised to the power α/4. Apply
an orthonormal Hadamard matrix to mix the channels. Undo all operations before decoding.
At α = 1 this allocates more relative signal power to directions with a larger linearized
effect on RGB. The effective rank here is the squared trace of standardized covariance
divided by the sum of squared eigenvalues.

| Model | Native dB | Whitened dB | α = 0.5 dB | α = 1 dB | Native rank | α = 0.5 rank | α = 1 rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 39.76 | 39.39 | 41.29 | 42.22 | 19.35 | 29.26 | 19.67 |
| 0003 | 40.13 | 36.82 | 40.20 | 41.48 | 15.71 | 26.37 | 11.09 |
| 0018 | 31.90 | 31.90 | 36.52 | 38.40 | 30.42 | 23.48 | 7.63 |
| 0022 | 31.70 | 31.71 | 36.25 | 38.07 | 30.37 | 23.48 | 7.74 |

Diagonal rescaling alone reproduced native PSNR to 0.001 dB. The mixed coordinates improve
the score on these synthetic errors, but the DCT models lose much of their effective rank
and actual downstream errors need not be isotropic. Retain the native test for model selection.

## Why FLUX.2 errors concentrate at edges

With fixed Gaussian noise the decoded response depends on the local derivative of the
decoder at the clean latent. That derivative can depend strongly on the image.
[edge_response.py](../../scripts/analysis/ar09_vae/edge_response.py) uses a common spatial
mask for every VAE. Smooth the source RGB with a Gaussian of σ = 1 px, then rank pixels
by squared central differences summed over both axes and averaged across color. Define
flat as the lowest 50%, edge as the highest 10%. These masks also include texture. They
do not classify objects.

Axis 0350, CPU PNGs from the grid at 10% per-channel noise, RGB units 0–255. The mask
uses reflected borders. Earlier diagnostic values used circular differences at the frame
edges, moving the FLUX.2 edge fraction from 42.2% to 42.6%.

| Model | Flat RMS | Edge RMS | Edge share of error energy | Flat share | Extra edge error explained by shift |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 1.17 | 4.22 | 42.6% | 16.4% | 29.8% |
| 0003 learned | 2.49 | 2.66 | 11.0% | 48.4% | 5.5% |
| 0018 DCT | 6.32 | 6.71 | 11.0% | 48.6% | 5.0% |
| 0022 DCT + two paths | 6.40 | 6.88 | 11.1% | 48.1% | 3.3% |
| Qwen-Image 2.1 | 3.19 | 13.77 | 47.1% | 12.6% | 17.5% |

For each 8×8 tile, fit one offset per color and a common contrast change, then add the
horizontal and vertical gradients of the clean image as predictors. Fit on one half of
the checkerboard and evaluate on the other half, then swap. The last column is the
relative reduction of residual squared error on edge pixels. A translation of a small
fraction of a pixel gives this kind of gradient-aligned error. Other perturbations can
also give that response, so this test cannot identify physical motion.

Repeat on 24 float32 256² 4KLSDB crops, using the same sample indices and noise calibration
as the seam sweep above. Average each measurement over images. In the last two columns,
reduce input contrast around 0.5 by the stated factor, re-encode, and use the exact same
noise tensor in latent space. All numbers are against each input's own clean decode.

| Model | Flat RMS | Edge RMS | Edge share | Full RMS | ¼ contrast RMS | Uniform gray RMS |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 1.82 | 4.93 | 33.8% | 2.84 | 1.00 | 0.36 |
| 0003 | 2.53 | 2.72 | 11.2% | 2.58 | 2.57 | 2.55 |
| 0010 | 2.46 | 2.73 | 11.7% | 2.53 | 2.47 | 2.44 |
| 0018 | 6.78 | 7.18 | 10.8% | 6.92 | 6.81 | 6.70 |
| 0022 | 6.90 | 7.33 | 10.8% | 7.05 | 6.97 | 6.87 |

[edge_stages.py](../../scripts/analysis/ar09_vae/edge_stages.py) follows the same clean
and noisy decodes through the network. For consistent regions across layers, pool source
gradient energy into 8×8 cells after a 3×3 box blur. Compare the 102 highest with the 512
lowest energy cells per 256² crop. Pool squared differences between the two feature tensors
over channels and corresponding spatial positions, then compute the ratio of RMS at edges
to flat areas in each image.

- FLUX.2 mean ratio was 1.002 at input, 1.006 after middle attention and 1.026, 1.151,
  1.202 and 1.676 after each decoder up block. The final GroupNorm, SiLU and RGB projection
  gave 1.317, 1.665 and 2.826. Input to the output stage already has a spatially nonuniform
  response. The final RGB projection increases the contrast between regions.
- 0003 was 1.001 at input, 0.856 after window attention and its MLPs, 0.954 and 1.019
  after the two higher resolution residual blocks, and 1.056 after the final convolution
  and pixel shuffle. Its clipped RGB ratio was 1.054.

[posterior.py](../../scripts/analysis/ar09_vae/posterior.py) reads the released variance
heads and divides each predicted posterior standard deviation by the empirical standard
deviation of that channel's unnormalized posterior mean. On these 24 crops, median / RMS
was 23.15% / 27.67% for FLUX.2, 0.78% / 0.95% for 0003, 0.82% / 1.00% for 0010,
0.78% / 1.21% for 0018, and 0.78% / 1.20% for 0022. The FLUX.2 checkpoint does not
establish its training-time sampling schedule or KL weight. This points to two experiments
on fully learned models, altering the training noise and adding a local RGB output stage.
Architecture, training duration and data all differ, so the trace alone cannot assign causality.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16
python -I scripts/analysis/ar09_vae/edge_response.py --grid flux2 0003 0018 0022 qwen
python -I scripts/analysis/ar09_vae/edge_response.py flux2 0003 0010 0018 0022
python -I scripts/analysis/ar09_vae/edge_stages.py flux2 0003 0010 0018
python -I scripts/analysis/ar09_vae/posterior.py flux2 0003 0010 0018 0022
```

### Which operations respond to the noise?

[edge_ablation.py](../../scripts/analysis/ar09_vae/edge_ablation.py), same 24 crops,
paired clean and perturbed decodes, details defined by the cell masks above. All values
use CPU float32 and 10% per-channel noise. Hold the residual attention branch's update
fixed at its clean value, or use the clean GroupNorm statistics to normalize both branches.
The unperturbed output was bitwise identical in each intervention.

| Decoder response | Flat cell RMS | Detailed cell RMS | Mean ratio | Overall RMS |
|---|---:|---:|---:|---:|
| FLUX.2 full | 1.786 | 4.475 | 2.826 | 2.840 |
| Fixed attention | 1.754 | 4.435 | 2.858 | 2.811 |
| Fixed statistics | 1.760 | 4.458 | 2.875 | 2.822 |
| Both fixed | 1.732 | 4.419 | 2.898 | 2.795 |
| 0003 | 2.533 | 2.668 | 1.054 | 2.576 |

The response remains content-dependent when changes to the global operations are blocked.
These interventions reuse clean global features, so they cannot establish that FLUX.2
would have the same behavior if trained or evaluated without those features.

For the final linear 3×3 RGB projection, compare actual error energy before clipping to the
expected energy if input perturbations had independent random signs. Sum squared contributions
of each spatial offset to remove cross-location terms, then also remove cross-channel terms
by applying squared weights to squared differences. The FLUX.2 ratio falls from 2.826 to
2.402 to 1.653. For 0003 the ratios are 1.056, 1.047 and 0.999. The final layer converts
correlations between feature perturbations into stronger changes near detail in FLUX.2.
This suggests testing a full-resolution stage with a nonlinear activation and local RGB
projection. The original 0003 ends with a linear projection to 12 channels and a pixel shuffle.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=20
python -I scripts/analysis/ar09_vae/edge_ablation.py 0003 projection
python -I scripts/analysis/ar09_vae/edge_ablation.py flux2 projection attention statistics both
python -I scripts/analysis/ar09_vae/edge_plot.py
```

### Use as a learnability signal

24 CPU crops as above. True for each row, use the same paired 10% per-channel noise,
posterior means, no HFF, and the same gradient-aligned shift model with local color
and contrast as controls. Shift is the relative reduction in edge error energy after
adding the gradient predictors, averaged over crops. Model 0006 uses DINOv2 alignment,
0007 uses FLUX.2 alignment, 0010 uses the slower critic and 0011 uses LPIPS-VGG.

| Model | Flat RMS | Edge RMS | Gray RMS | Edge share | Shift |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 1.82 | 4.93 | 0.36 | 33.8% | 28.2% |
| Qwen-Image 2.1 | 6.11 | 16.85 | 1.42 | 33.6% | 18.4% |
| 0003 | 2.53 | 2.72 | 2.55 | 11.2% | 5.8% |
| 0006 | 2.79 | 3.06 | 2.80 | 11.4% | 6.3% |
| 0007 | 3.01 | 3.34 | 2.85 | 11.5% | 5.7% |
| 0010 | 2.46 | 2.73 | 2.44 | 11.7% | 6.1% |
| 0011 | 2.22 | 2.52 | 2.14 | 12.0% | 9.0% |
| 0018 | 6.78 | 7.18 | 6.70 | 10.8% | 3.3% |
| 0022 | 6.90 | 7.33 | 6.87 | 10.8% | 2.0% |

An error map concentrated around detailed regions can coexist with large absolute errors.
A reduction in flat noise at similar overall quality and a more coherent spatial response
would be encouraging. Neither measurement establishes learnability or the presence of
semantics. The 0006 training-only teacher improved the linear prediction probe while barely
changing this metric. Use actual downstream tasks before drawing a general conclusion.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 \
    python -I scripts/analysis/ar09_vae/edge_response.py qwen 0006 0007 0011
```

### Decoder width and first-round architecture controls

On the same 24 crops, swap just the full model's decoder and post-quantization convolution
for the official 96/192/384/384 small decoder. Keep the full encoder and latent scales,
the exact clean code and the noise fixed. The detailed / flat ratio by cells was 2.894
and overall RMS was 2.814, close to the unmodified model at 2.826 and 2.840. In a separate
native load of the small checkpoint, whole-image RMS was 2.815, flat pixel RMS 1.77,
gray RMS 0.33, edge energy share 34.3% and incremental shift R² 28.2%. The two distributed
encoder state dictionaries use different storage precision. All 106 encoder tensors,
both quantization convolution tensors and both running statistic tensors matched after
casting to bf16.

With 10% per-channel noise, the four round 1 models had 10.8%, 10.7%, 10.4% and 11.2%
of error energy in the strongest gradient decile. For pixel flow 0005, using the same
eight-step sampler as in the log and matched initial RGB noise for both decodes, the
share was 11.4% with flat RMS 2.45 and gray RMS 2.42. These specific trunk changes
did little to move the distribution of errors towards FLUX.2.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=18
python -I scripts/analysis/ar09_vae/edge_ablation.py flux2 projection small
python -I scripts/analysis/ar09_vae/edge_response.py flux2_small 0000 0001 0002 0005 0008 0017
```

### 2026-12-12 · Overlapping shortcuts before training

Check whether smoothing alone can remove the noise grid. Use 128 evenly spaced 4KLSDB
center crops at 256² on CPU float32, evaluate the inner 208² and clip outputs to [0,1].
Each row is a fixed 32-channel stride-eight filter bank used in isolation, without learned
residuals, stochastic posterior, sampler or HFF. Add Gaussian noise at 10% of each
coefficient's standard deviation using seed 710. Both PSNRs use pooled MSE. The jump and
pixel spreads are the largest RMS phase value divided by the smallest at period eight.

| Basis | Clean dB | Noise dB | G10 | Jump spread | Pixel spread | Max / min channel std |
|---|---:|---:|---:|---:|---:|---:|
| Hard 8×8 DCT as in 0018 | 31.395 | 31.334 | 8.980 | 9.215 | 1.061 | 100.40 |
| Sine-window modified DCT | 31.981 | 31.336 | 1.011 | 2.242 | 2.523 | 105.12 |
| 12-tap wavelet filters | 30.767 | 31.346 | 1.001 | 1.004 | 1.013 | 14.67 |

The [modified DCT](https://www.mathworks.com/help/audio/ref/mdct.html) uses overlapping
16×16 regions with stride eight. It removes the boundary jump but moves the periodic
sensitivity into the block. The third row is an overlapping filter bank without DCT.
It keeps 16 half-resolution brightness samples, four horizontal and four vertical detail
samples and four samples each for two opponent colors. Fit one 12-tap low-pass filter
by least squares on analytic constraints, without image supervision. Penalize unequal
phase variance of both the impulse response and its first difference at strides two
and four, even-lag correlation, DC error and high-frequency leakage. Use the same
filters for analysis and synthesis. This gives unusually flat noise by phase in the
isolated path. It still has high absolute noise, so test it as a candidate alongside
fully learned alternatives. Standard noise and Axis scores on trained VAEs take precedence.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 \
  .venv/bin/python -I scripts/analysis/ar09_vae/wavelet.py
```

### Update 2026-12-12 — localized FLUX.2 pairs

Use the original CPU float32 image 0350, posterior means, no HFF, seed 9,
per-channel noise after calibration on 32 crops. Each noisy reconstruction
is compared with the same decoder's clean result. Values are whole-image
PSNR in dB. This is a one-image visual stress test. The phase log contains
the separate multi-image diagnostic.

| Model | 10% | 20% | 50% |
|---|---:|---:|---:|
| FLUX.2 full | 42.11 | 36.10 | 27.46 |
| Qwen-Image 2.1 | 32.10 | 25.90 | 10.76 |
| 0022, hard DCT | 31.85 | 25.80 | 18.23 |
| 0045 | 42.06 | 36.02 | 27.72 |
| 0053 | 42.05 | 36.03 | 27.73 |
| 0054 | 41.94 | 35.93 | 27.64 |
| 0055 | 41.92 | 35.87 | 27.54 |

All four localized models show edge-focused deviations similar to FLUX.2
and preserve coherent color in this image. At 50% noise 0022 has visible
block boundaries, and the Qwen reconstruction has severe color errors.
The similar Gaussian perturbation scores coexist with a 27-point spread in
five-minute generation FID among the four local rows. Test generation directly.

In `dev/ar09_vae/images/` open `round14-channel-detail.png`,
`round14-channel-full.png`, `round14-mean-detail.png`, `round14-mean-full.png`
and `round14-errors-8x.png`. Both 28-tile detail sheets were checked against
their underlying PNGs. To reproduce them from the checkpoints, use the CPU
commands below. The source grids are written to
`outputs/analysis/ar09_vae/noise/axis_0350_cpu/round14/`.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
for name in flux2 qwen 0022 0045 0053 0054 0055; do
    .venv/bin/python -I scripts/analysis/ar09_vae/noise_grid.py --model "$name" --tag round14
done
.venv/bin/python -I scripts/analysis/ar09_vae/noise_grid.py --tag round14 --rows flux2 qwen 0022 0045 0053 0054 0055 --errors
```

### Update 2026-12-12 — losing periodic input detail

This check starts from clean pixels. The noise test above adds errors to the
latent code and looks for periodic detail created by the decoder. Here we
measure how much periodic detail survives when the input already contains it.
Use posterior means, raw weights, no sampler, no HFF and CPU float32.

On the standard bf16 Axis 1k comparison, 0065 improves PSNR over FLUX.2 full
on 999 images. The one loss is 0841, a circuit board with fine vertical lines,
at 30.96 vs 31.02 dB. A separate CPU fp32 comparison gives 30.94 vs 31.00
after byte rounding. The native crops include this exception, three other
difficult images and the original noise-test photograph. Their selection is
deliberate. They do not estimate the population mean.

Feed 256² gray sinusoids spanning 0.25 to 0.75. Fit the central 128² of output
luma to the sine and cosine at the input frequency. Amplitude is the norm
of the two coefficients divided by 0.25. It allows a phase offset. The lower
panel of the PNG shows the residual RMS after removing the fitted sinusoid
and the DC offset, divided by the input RMS about the mean. Average the two
axes and, at 8, 16, 32 and 48 cycles per 128 pixels, four starting phases per
axis. The other bins use cosine. None of these measurements use Inception.

| Model | 15 cycles | 16 cycles | 17 cycles | 32 cycles | 48 cycles |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 1.037 | 0.058 | 1.049 | 0.100 | 0.483 |
| 0003 learned | 0.990 | 0.986 | 0.991 | 0.896 | 0.884 |
| 0022 hard DCT | 0.995 | 0.997 | 0.996 | 0.952 | 0.784 |
| 0036 learned | 0.992 | 0.988 | 0.991 | 0.971 | 0.892 |
| 0056 local small | 1.006 | 0.042 | 0.999 | 0.159 | 0.415 |
| 0063 local full, aligned | 1.007 | 0.034 | 0.997 | 0.097 | 0.190 |
| 0065 local full, zero GAN | 0.990 | 0.027 | 0.988 | 0.039 | 0.206 |
| 0066 local full, zero Gram | 0.983 | 0.023 | 0.990 | 0.029 | 0.160 |

Sixteen cycles per 128 pixels means a period of exactly eight pixels.
Every stride-eight cell sees the same phase in this case. That can place
information about this pattern in a spatially constant code. The comparison
shows that some encoders and decoders can retain such patterns without a
fixed basis. It leaves open where the FLUX.2 pair loses contrast.

The sharp synthetic failure does **not** extend uniformly to natural detail.
Take the first 32 saved 1024² Axis pairs from each standard bf16 evaluation.
Apply the same Hann taper as in the [frequency analysis](../../scripts/analysis/ar09_vae/fidelity.py)
and use Fourier bins within a radius of 3 bins of each axial harmonic.
The transfer estimate is pooled real cross-power divided by pooled source power.
It is phase sensitive. Correlation divides by the geometric mean of the two
powers. The finite window mixes neighboring frequencies and real images
contain multiple patterns.

| Model | 1/8 transfer | 1/8 correlation | 1/4 transfer | 1/4 correlation | 3/8 transfer | 3/8 correlation |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.977 | 0.951 | 1.067 | 0.642 | 0.656 | 0.542 |
| 0022 | 0.986 | 0.998 | 0.958 | 0.976 | 0.693 | 0.755 |
| 0036 | 0.973 | 0.997 | 0.968 | 0.975 | 0.881 | 0.847 |
| 0063 | 0.969 | 0.987 | 0.857 | 0.760 | 0.649 | 0.712 |
| 0065 | 0.978 | 0.994 | 0.872 | 0.852 | 0.695 | 0.757 |

The hard DCT control can preserve a real input pattern and also produce false
patterns under noise. Continue to prefer a fully learned model and evaluate
the two risks separately.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10
folder=scripts/analysis/ar09_vae
for id in flux2 0063 0065 0066; do .venv/bin/python -I "$folder/detail.py" --model "$id"; done
.venv/bin/python -I "$folder/detail.py" --plot flux2 0063 0065 0066
for id in flux2 0003 0022 0036 0056 0063 0065 0066; do .venv/bin/python -I "$folder/contrast.py" --model "$id"; done
.venv/bin/python -I "$folder/contrast.py" --plot flux2 0022 0063 0065 0036
.venv/bin/python -I "$folder/harmonics.py" flux2 0003 0022 0036 0056 0063 0065 0066
```

The PNGs in `dev/ar09_vae/images/` are `axis-details-flux2-0063-0065-0066.png`,
`axis-errors-flux2-0063-0065-0066.png` and `contrast-flux2-0022-0063-0065-0036.png`.

### Update 2026-12-12 — KVAE and the DINO probe

[Five-minute generation](ar09_generation.md#update-2026-12-12--a-noise-conditioned-dinov2-b-probe)
and low-noise decoder stability can move independently. On Axis 0350 at
1024², compare the released FLUX.2 and KVAE-2D-3.0 with four local full
FLUX.2 conversions trained for 30 minutes. Use the same CPU float32
posterior-mean protocol and per-channel deviations as above. Noise PSNR
here is relative to each model's own clean decode. The final row uses
t=0 for the DINO probe during training. All four train with stochastic
posterior samples, KL, VGG and Gram losses. There is no HFF or sampling
step in the clean evaluation.

| Model | 2% dB | 5% dB | 10% dB | 5 min DiT FID ↓ |
|---|---:|---:|---:|---:|
| FLUX.2 full | 55.95 | 48.05 | 42.11 | 116.52 |
| KVAE-2D-3.0 | 55.64 | 47.71 | 41.72 | 108.88 |
| 0074 no teacher | 55.91 | 47.96 | 41.94 | 151.95 |
| 0075 FLUX.2 target | 55.95 | 48.02 | 42.02 | 121.40 |
| 0077 noisy DINO probe | 55.58 | 47.64 | 41.64 | 126.51 |
| 0078 DINO probe at t=0 | 55.01 | 47.11 | 41.18 | 125.01 |

The 10% difference between 0074 and 0075 is 0.09 dB on this image. Both
respond strongly at the frames of the glasses and at the hairline, and
neither shows the eight-pixel grid of the DCT controls. The 30.55 point
generation FID difference is much less apparent in visualizations of
additive noise. [The broader screen](ar09_generation.md#update-2026-12-12--comparing-screens-with-dit-fid)
measures how this behavior changes across architectures.

Open `dev/ar09_vae/images/round20-detail.png` for direct comparison and
`dev/ar09_vae/images/round20-errors-8x.png` for centered errors at 8× gain.
The clean image in the first column and all 18 error crops match their
source PNGs pixel for pixel.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10
script=scripts/analysis/ar09_vae/noise_grid.py
for model in flux2 kvae 0074 0075 0077 0078; do
    .venv/bin/python -I "$script" --model "$model" --tag round20 --levels 0 2 5 10
done
.venv/bin/python -I "$script" --tag round20 --levels 0 2 5 10 --detail-only --rows flux2 kvae 0074 0075 0077 0078 --errors
```

### Update 2026-12-12 — fine-tuning a local KVAE

Use the [same 10% per-channel Gaussian noise](#setup) on 24 images from
4KLSDB at 1024², relative to each clean posterior-mean decode. The local
KVAE models use the [round 21 settings](ar09_vae.md#update-2026-12-12--changing-the-kvae-encoder-and-decoder-together).
Report PSNR to clean for white noise, p99 color error, PSNR to clean for
spatially smooth noise, the 8-pixel boundary ratio G10 and max/min
RMS pixel error across the 64 phases of the latent stride. Each was
trained for 30 minutes from the corresponding official weights. References
use the original models. No HFF or denoising sampler.

| Model | White dB | p99 ΔE00 | Smooth dB | G10 | Pixel ratio |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 39.91 | 1.17 | 34.64 | 0.995 | 1.098 |
| KVAE-2D-3.0 | 40.07 | 1.30 | 34.01 | 1.003 | 1.183 |
| 0075 local FLUX.2 with teacher | 40.60 | 1.26 | 33.90 | 0.997 | 1.100 |
| 0080 local KVAE | 39.84 | 1.44 | 33.23 | 1.013 | 1.259 |
| 0081 lower LR | 39.95 | 1.41 | 33.27 | 1.007 | 1.223 |
| 0082 KVAE teacher | 39.75 | 1.40 | 33.20 | 1.002 | 1.217 |
| 0083 DINO probe | 39.35 | 1.42 | 33.24 | 1.004 | 1.209 |

0082 has little excess change across eight-pixel boundaries. Phase variation
in the magnitude of the error is more pronounced than in 0075. The local
KVAE family also has slightly higher p99 color error and greater sensitivity
to smooth perturbations. Those differences matter for model selection even
when generation FID favors the KVAE-based model.

The CPU float32 example on Axis 0350 is in `dev/ar09_vae/images/round21-detail.png`
and `dev/ar09_vae/images/round21-errors-8x.png`. Use the round 20 grid commands
with tag `round21` and rows `flux2 kvae 0075 0080 0082 0083`. All 24 tiles
were checked against their source images.

### Update 2026-12-12 — conditional DiT errors versus white noise

Use matched 30-minute EMA weights from the
[second DiT comparison](ar09_generation.md#update-2026-12-12--a-second-four-way-30-minute-comparison).
The [CPU protocol](../../research/ar09_vae/learnability/README.md#comparing-dit-estimation-errors-with-white-noise)
takes 100 held-out Imagenette examples at 128², ten per class. Estimate
the clean code in a single forward pass after interpolating standardized
posterior means with Gaussian noise at time t. Use the true class, no
guidance, no HFF and fp32 throughout inference. Compare the resulting
error with two controls. The shuffle moves the 256 error vectors to
different cells within each image. The Gaussian control uses independent
white noise, scaled to the same latent RMS per image. All changes are
relative to the clean decode. These are one-step estimates given real
images, a different test from 24-step free generation.

Below, z is RMS estimation error in standardized latent units.
RGB and edge are mean per-image RMS errors in byte units. Each triplet
is in the order DiT / shuffled / Gaussian. Edge uses the top 10% of
pixels ranked by gradient magnitude in the original image, after smoothing.
G compares boundary with interior gradients in the decoded error, pooled
across the 100 images, shown for DiT and Gaussian.

| VAE | t | z | RGB | Edge | G |
|---|---:|---:|---:|---:|---:|
| FLUX.2 | 0.10 | 0.107 | 4.72 / 4.58 / 4.62 | 7.98 / 7.68 / 7.77 | 1.015 / 1.011 |
| KVAE-2D-3.0 | 0.10 | 0.106 | 4.46 / 4.33 / 4.41 | 7.64 / 7.34 / 7.52 | 1.033 / 1.027 |
| 0075 | 0.10 | 0.107 | 4.61 / 4.47 / 4.52 | 7.80 / 7.51 / 7.63 | 1.024 / 1.024 |
| 0082 | 0.10 | 0.107 | 4.82 / 4.68 / 4.80 | 8.18 / 7.85 / 8.11 | 1.029 / 1.027 |
| FLUX.2 | 0.25 | 0.269 | 12.30 / 11.07 / 11.51 | 20.91 / 18.28 / 19.12 | 1.030 / 1.012 |
| KVAE-2D-3.0 | 0.25 | 0.262 | 11.50 / 10.35 / 10.86 | 19.66 / 17.20 / 18.25 | 1.039 / 1.039 |
| 0075 | 0.25 | 0.270 | 12.02 / 10.77 / 11.37 | 20.25 / 17.87 / 18.94 | 1.045 / 1.026 |
| 0082 | 0.25 | 0.265 | 12.22 / 10.95 / 11.84 | 20.74 / 18.11 / 19.75 | 1.029 / 1.043 |

At t = 0.10, the excess over the Gaussian control in mean RGB RMS
is 0.02–0.10 byte, at most 2.3%. The edge share differs by less than
0.5 percentage point. At t = 0.25, the edge RMS excess is 1.79 ± 0.22
for FLUX.2, 1.41 ± 0.21 for KVAE, 1.32 ± 0.21 for 0075 and 0.98 ± 0.20
for 0082. Each uncertainty is one paired sampling SE stratified by class.
Shuffling lowers edge error even further. The location and neighborhood
of larger latent errors matter. White noise remains useful as a cheap
low-noise sensitivity check. These edge responses do not establish which
latent space is easier to generate.

At the five-minute checkpoints the same single-pass test at t = 0.10
gives RGB RMS of 4.74, 4.50, 4.63 and 4.86 respectively. The 30-minute
values are within 0.05 byte despite substantial changes in generation
FID over that period. See the 48-tile PNGs in
`dev/ar09_vae/images/dit-comparisons/flux2-kvae-0075-0082-seed911/denoise/`
for both checkpoints and times. Each tile was compared with its source.

#### Earlier DCT and scratch controls

Repeat the same CPU protocol on the first matched 30-minute comparison
with seed 910. The three early latent caches predate weight fingerprints.
Regenerating each cache with the current weights reproduced every tensor
exactly, including 37,876 training views, 3,925 validation codes, channel
centers and deviations. Use the same 100 held-out images and white noise
draws as above. FID here is the original free-generation endpoint on
3,925 examples at 128², EMA 0.999 and 24 uniform Euler steps without
guidance or HFF. The other columns describe one-step estimates at t = 0.10.

| VAE | Generation FID ↓ | z | DiT RGB | DiT flat | Edge share % | DiT G | Shuffled G | Gaussian G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 | 70.75 | 0.107 | 4.72 | 3.08 | 30.05 | 1.014 | 1.007 | 1.011 |
| 0022 hard DCT | 160.10 | 0.095 | 5.02 | 4.31 | 14.91 | 2.185 | 2.510 | 3.007 |
| 0031 DINO | 145.78 | 0.096 | 3.09 | 2.69 | 14.88 | 1.031 | 1.031 | 1.019 |
| 0034 training noise | 153.89 | 0.098 | 3.00 | 2.49 | 17.79 | 1.039 | 1.037 | 1.030 |

For 0022 white noise exaggerates the grid, but the trained model still
makes visible seams. The ratio at t = 0.25 is 1.77 for actual estimates,
2.32 for shuffled errors and 3.25 for Gaussian noise. High edge share
separates FLUX.2 from the scratch VAEs here. Lower latent error or RGB RMS
would favor scratch models with much worse generation FID. Keep the
DCT model as an artifact control and retain the direct generation test.

Open `dev/ar09_vae/images/denoise/30min-flux2-0022-0031-0034-t10.png`
and `30min-flux2-0022-0031-0034-t25.png`. Both files show two fixed
examples with 48 verified tiles each.

### Update 2026-12-12 — stripe spacing near 8 pixels

The 0841 circuit board is unusual. In the 30-minute, screened training
runs, 0089 beats 0074 on just 3 of 1,000 Axis v1 images in roundtrip PSNR.
One is 0841, where 0089 wins by 4.51 dB. The table uses the standard bf16
1024² full image PSNR with 8-bit rounding, posterior means, raw weights
and no HFF. The central-right columns use a separate CPU fp32 pass
on the full frame followed by cropping to x = 374…629, y = 32…287.
This region contains straight vertical traces. Apply a horizontal Hann
taper after subtracting each row's mean luma. With zero padding to
2,048 samples, the largest mean magnitude above bin 39 occurs at 253,
about 8.095 pixels per cycle. Transfer is the real cross-power divided
by input power over that bin and 12 on either side. The two right columns
are independent tests using gray vertical gratings with four starting
phases. Measure the component in phase with each sinusoidal input.

| VAE | Axis PSNR | 0841 | Crop | Transfer | Grating 8.095 px | Grating 8 px |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 36.57 | 31.02 | 23.07 | 0.619 | 0.376 | 0.002 |
| KVAE-2D-3.0 | 37.33 | 34.23 | 29.43 | 0.814 | 0.253 | 0.000 |
| 0074 | 39.00 | 31.06 | 22.10 | 0.564 | 0.252 | 0.000 |
| 0093 | 38.77 | 31.24 | 22.41 | 0.589 | 0.252 | 0.000 |
| 0094 | 39.26 | 30.77 | 21.70 | 0.540 | 0.252 | 0.000 |
| 0082 | 38.45 | 35.07 | 28.79 | 0.836 | 0.192 | −0.001 |
| 0089 | 38.50 | 35.56 | 30.08 | 0.887 | 0.228 | 0.000 |

The pitch alone does not explain 0089's gain on 0841. On a pure sinusoid
at the measured spacing it recovers slightly less in-phase contrast than
0074. At exactly 8 pixels, the in-phase gain is essentially zero for all
seven tested VAEs. Here the reference is the input phase. The earlier
amplitude measurement also counts output at that frequency in quadrature.

For the local models, consider an infinite image repeating exactly every
eight pixels in both axes. With three stride-two transitions, all latent
sites see the same pattern. Windows with constant tokens preserve constant
features. Nearest upsampling and spatial convolution preserve a constant
field in the interior, as does KVAE's pointwise modulation by the same
latent. Such a decoder cannot restore this periodic pattern far from all
boundaries. Predicting separate subpixels could restore contrast. This
also creates a way to generate a periodic artifact, so check the noise
and generated images alongside the clean scores.

For the narrow sweep use 512² inputs with values between 0.25 and 0.75
and estimate offset, sine and cosine coefficients by least squares over
the middle 256². The measured in-phase gain for the identity operation
is one within 0.000001. All positions are fixed in the
[pitch script](../../scripts/analysis/ar09_vae/pitch.py). The wider
[contrast test](../../scripts/analysis/ar09_vae/contrast.py) still uses
256² inputs and the middle 128². Inspect
`dev/ar09_vae/images/pitch-flux2-kvae-0074-0093-0082-0089.png`,
`contrast-flux2-kvae-0074-0093-0082-0089.png` and
`axis-details-flux2-kvae-0074-0093-0082-0089.png`.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10
folder=scripts/analysis/ar09_vae
for id in flux2 kvae 0074 0093 0094 0082 0089; do
    .venv/bin/python -I "$folder/pitch.py" --model "$id"
    .venv/bin/python -I "$folder/detail.py" --model "$id"
done
.venv/bin/python -I "$folder/detail.py" --plot flux2 kvae 0074 0093 0082 0089
.venv/bin/python -I "$folder/detail.py" --plot flux2 0074 0093 0094 0089
for id in flux2 kvae 0074 0093 0082 0089; do
    .venv/bin/python -I "$folder/contrast.py" --model "$id"
done
.venv/bin/python -I "$folder/pitch.py" --circuit flux2 kvae 0074 0093 0094 0082 0089 --plot flux2 kvae 0074 0093 0082 0089
.venv/bin/python -I "$folder/contrast.py" --plot flux2 kvae 0074 0093 0082 0089
```

### Update 2026-12-13 — noise after two hours of training

Use the [1024² protocol](#setup) for the four [matched two-hour
models](ar09_vae.md#2026-12-13--matching-30-and-120-minute-training).
The table uses 24 photos from 4KLSDB. Report perturbation PSNR in dB
and the RMS gradient across latent cell boundaries divided by the RMS
over other phases in the same decoded error. Channel and residual use
10% of the respective scales. Edge share comes from the CPU 24-crop
[256² test](#why-flux2-errors-concentrate-at-edges) with 10% channel
noise. There is no sampler or HFF.

| Posterior means | Channel dB | Channel ratio | Residual dB | Residual ratio | Edge share % |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 39.91 | 0.995 | 42.87 | — | 33.82 |
| KVAE-2D-3.0 | 40.07 | 1.003 | 44.15 | 1.000 | 35.90 |
| 0128 | 40.50 | 1.003 | 43.86 | 0.996 | 31.82 |
| 0129 | 40.37 | 0.998 | 43.37 | 0.995 | 33.07 |
| 0130 | 42.04 | 1.128 | 43.85 | 1.110 | 15.20 |
| 0131 | 38.18 | 1.035 | 42.82 | 0.999 | 21.76 |

The low average sensitivity of 0130 coexists with a visible diffuse
response. Its edge alignment score is 5.57%, against 20.48% in 0131
and 28.18% in FLUX.2. The original 30-minute counterpart 0123 has
a channel gradient ratio of 0.930, with a max/min over phases of
1.27. At 120 minutes the same phase spread remains, but phase zero
now has extra gradient energy. The [checkpoint
curves](ar09_generation.md#update-2026-12-13--latent-changes-during-two-hour-vae-training)
show this change during training with fixed noise. The two local FLUX.2
models show a close spatial match to the reference even though their
five-minute generation FIDs differ by 24.99.

The second table uses the **one-image CPU grid**, Axis v1 image 0350 at
1024². Set independent channel scales from 32 training crops of 256².
Use one Gaussian draw per VAE with CPU seed 9 for all strengths.
Measure PSNR to the clean decode in float32 and compare gradients on the
saved byte outputs. Qwen uses its own 16-pixel period. Columns list 10%,
20% and 50% noise in that order. The 0% panel is the clean posterior
mean roundtrip.

| Model | Perturbation PSNR dB | Boundary ratio |
|---|---|---|
| FLUX.2 full | 42.11 / 36.10 / 27.46 | 0.991 / 0.999 / 1.013 |
| Qwen-Image 2.1 | 32.10 / 25.90 / 10.76 | 0.992 / 0.993 / 0.910 |
| 0022 hard DCT | 31.85 / 25.80 / 18.23 | 3.981 / 4.766 / 5.361 |
| 0128 | 41.92 / 35.86 / 27.45 | 1.001 / 1.003 / 1.021 |
| 0129 | 41.91 / 35.88 / 27.46 | 0.997 / 1.002 / 1.022 |
| 0130 | 41.78 / 35.59 / 26.90 | 1.123 / 1.133 / 1.129 |
| 0131 | 38.69 / 32.54 / 23.73 | 1.080 / 1.127 / 1.233 |

The grid shows two independent failure modes. At 50% noise Qwen loses
much of the original color while the boundary ratio stays below one.
0022 has pronounced eight-pixel squares at every tested strength. The
new scratch models have much smaller periodic errors. 0131's boundary
ratio rises with noise on this example. The local FLUX.2 models stay
near the released full decoder in both measures. One image cannot
establish failure rates.

View `dev/ar09_vae/images/long33-channel-detail.png`,
`long33-mean-detail.png` and `long33-errors-8x.png`. Both 28-tile detail
grids were checked byte for byte against the individual decodes. To
recreate the original files under the analysis directory, use

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=9
folder=scripts/analysis/ar09_vae
models=(flux2 qwen 0022 0128 0129 0130 0131)
for model in "${models[@]}"; do
    .venv/bin/python -I "$folder/noise_grid.py" --model "$model" --tag long33
done
.venv/bin/python -I "$folder/noise_grid.py" --rows "${models[@]}" --tag long33 --errors
.venv/bin/python -I "$folder/seams.py" --tag long33 "${models[@]}"
```

### Update 2026-12-13 — generated color steps and actual denoising errors

Repeat the [one-step comparison](#update-2026-12-12--conditional-dit-errors-versus-white-noise)
on the final 120-minute VAE weights and the two released references.
Each DiT uses its own five-minute EMA weights after 15,136 updates,
seed 910. Use 100 balanced Imagenette validation photos at 128² and
their true classes. At noise coefficient 0.1, measure a single step
toward clean codes in CPU float32 with no HFF. **z** gives RMS error
in channel-standardized units. **RGB** and **flat** give RMS in byte
units. The edge share uses the top 10% of source pixels by gradient
magnitude. The two G columns compare boundary and interior gradient
RMS of the error from a DiT or equal-RMS Gaussian perturbation,
each relative to the clean decode.

The last column uses a separate set of 3,925 free generations from
the same EMA weights with 24 uniform Euler steps, no HFF or guidance.
[Jump](../../research/ar09_vae/learnability/README.md#occasional-color-steps)
is the excess percentage of coherent color steps near smooth regions
at multiples of eight relative to the four-pixel midpoints. The ±
values give one standard error over generated images.

| VAE | z | RGB | Flat | Edge share % | DiT G | Gaussian G | Jump pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.108 | 4.74 | 3.09 | 30.10 | 1.014 | 1.011 | 0.20 ± 0.03 |
| KVAE-2D-3.0 | 0.107 | 4.50 | 2.96 | 30.45 | 1.033 | 1.027 | 0.17 ± 0.03 |
| 0128 | 0.108 | 4.57 | 3.09 | 28.61 | 1.029 | 1.029 | 0.14 ± 0.03 |
| 0129 | 0.108 | 4.71 | 3.13 | 29.39 | 1.024 | 1.022 | 0.12 ± 0.03 |
| 0130 | 0.099 | 3.11 | 2.60 | 17.20 | 1.124 | 1.120 | 2.41 ± 0.04 |
| 0131 | 0.105 | 4.88 | 3.65 | 22.91 | 1.116 | 1.121 | 1.61 ± 0.04 |

The independent short DiT draws give jump excesses of 0.97 and 0.96
points for the 30-minute parents 0123 and 0127. Both two-hour
scratch VAEs score worse on this measure even though clean patch_fid
improves. 0130 has smaller one-step RGB errors than the references,
but more periodic color steps. In 0131 the G ratio at 128² is visibly
higher than the 1024² channel-noise result. The image distribution,
noise and resolution differ between these tests.

At noise level 0.25, 0131 produces 8.17 bytes of flat-region RMS with
the DiT vs 9.78 with Gaussian noise. The difference is −1.61 ± 0.11
bytes, and the edge share increases by 4.26 ± 0.40 points. The
corresponding changes for FLUX.2 are +0.29 ± 0.09 byte and
+1.56 ± 0.47 points. Use these comparisons to distinguish sensitivity
to white noise from spatially correlated denoising errors.

Run the [independent short measurement](../../research/ar09_vae/learnability/README.md)
with `--quick`. The two grids under
`dev/ar09_vae/images/dit-5min/denoise/` begin with
`05min-flux2-kvae-0128-0129-0130-0131-` and end in `t10.png`
or `t25.png`. Both sets of 72 tiles were checked against their
floating-point source tensors after display scaling.

### Update 2026-12-13 — can decoder training reduce eight-pixel steps?

The scratch WiT produces more color steps near eight-pixel boundaries.
Take 0130 (unanchored) and 0131 (KVAE supervision), both at 120
minutes. Freeze the encoder in each. Continue training separate
decoder copies for 512 steps of batch four on CPU float32 at 128².
Use the first 2,048 training crops and the 192 test crops of the
[alignment pilot](../../research/ar09_vae/log.md). These test photos
are held out from the pilot only. Use AdamW with β = (0.9, 0.99),
weight decay 0.01, gradient clipping at one and learning rate 3e−5.
Warm up for 40 updates and decay over the last half to a 1% floor.
The shared loss is L1 + 0.25 × (VGG + 0.6 × Gram). Each batch uses
the same images and posterior draws across all conditions for that
seed. KL is constant with a frozen encoder. Discard all pilot weights.

The auxiliary losses use a second decode at z + ε, where z is the
posterior sample. Draw independent Gaussian noise with 15% of each
channel's standard deviation over the training posterior means.
Calibrate each auxiliary coefficient once per model. The median
of the ratio of auxiliary to ordinary gradient norms over the first
four seed-zero batches is 0.2 at initialization. This equalizes
initial gradient magnitude, with no later adjustments.

- **Jitter** adds L1 from the perturbed output to the original photo.
- **Sensitivity** penalizes the RMS change in RGB.
- **Symmetric** penalizes nonuniform gradient strength in that change.
  For both axes measure a one-pixel difference and its mean along
  eight pixels parallel to the boundary. Work on the central 112².
  Pool RMS over the batch, color and space, separately by position
  modulo eight, giving four length-eight profiles. With r a profile
  and m its detached mean, use mean((r−m)²/m) across phases and profiles.
- **Peaks** replaces r−m with max(r−m, 0). This only pushes down the
  stronger phases. **Half** halves the coefficient of this loss.

Use the 192 test crops to measure PSNR on clipped RGB reconstructions
from posterior means. G10 uses a shared 10% draw and measures the
boundary-to-interior gradient ratio in noisy minus clean decodes.
For coherent jumps, draw 640 new class-balanced samples from each
VAE's frozen five-minute DiT, EMA 0.999 after 15,136 updates. Use
uniform 24-step Euler with CPU seed 851, no guidance or HFF. Decode
those same codes for each condition. Count mean steps of at least
four byte values near smooth regions using the
[generated image measure](../../research/ar09_vae/learnability/README.md#occasional-color-steps).
List both the boundary rate and the midpoint rate. An increase at
midpoints can also narrow their difference.

Seed zero results follow. **All gradients** divides the RMS across
all generated boundary gradients by the RMS at midpoints. This
includes textured areas. The four auxiliary coefficients in the
order above are 1.080, 1.766, 41.096 and 24.676 on 0130, and 0.676,
1.405, 53.369 and 35.124 on 0131.

| VAE | Decoder | PSNR dB | G10 | Boundary % | Midpoint % | Excess pp | All gradients |
|---|---|---:|---:|---:|---:|---:|---:|
| 0130 | Before | 38.618 | 1.125 | 5.230 | 2.935 | 2.296 | 1.019 |
| 0130 | Standard | 38.700 | 1.123 | 5.221 | 2.862 | 2.359 | 1.018 |
| 0130 | Jitter | 38.724 | 1.120 | 5.132 | 2.859 | 2.273 | 1.014 |
| 0130 | Sensitivity | 38.469 | 1.109 | 4.946 | 2.751 | 2.195 | 1.001 |
| 0130 | Symmetric | 38.642 | 1.028 | 4.095 | 3.334 | 0.761 | 0.958 |
| 0130 | Peaks | 38.618 | 1.039 | 3.651 | 2.706 | 0.945 | 0.964 |
| 0131 | Before | 37.229 | 1.044 | 3.672 | 2.119 | 1.553 | 1.038 |
| 0131 | Standard | 37.309 | 1.043 | 3.706 | 2.187 | 1.519 | 1.036 |
| 0131 | Jitter | 37.268 | 1.040 | 3.630 | 2.158 | 1.472 | 1.031 |
| 0131 | Sensitivity | 36.483 | 1.040 | 3.431 | 2.170 | 1.262 | 1.020 |
| 0131 | Symmetric | 37.253 | 0.998 | 2.126 | 2.366 | -0.240 | 0.963 |
| 0131 | Peaks | 37.151 | 0.991 | 1.918 | 1.949 | -0.031 | 0.951 |

Jitter improves the 0131 noise-response PSNR from 37.65 to 38.15 dB
but reduces the excess by just 0.05 points. Sensitivity costs 0.826 dB
on clean decodes. Both phase losses reduce periodic jumps. The
symmetric loss on 0130 raises the midpoint rate from 2.86 to 3.33%.
The peaks loss lowers the rate at both locations. Against standard
training its clean PSNR cost is 0.082 ± 0.004 dB on 0130 and
0.159 ± 0.013 dB on 0131, with paired standard errors over the crops.
The all-gradient ratios below one raise the possibility of suppressing
legitimate detail at boundaries. Check the clean tradeoff, weaker
coefficients and behavior at full resolution before recommending
this intervention for training.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
export TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/subspace_pilot.py" prepare
.venv/bin/python -I "$folder/decoder_inputs.py" 0130 0131
for model in 0130 0131; do
    modes=(clean jitter sensitivity uniform excess)
    .venv/bin/python -I "$folder/decoder_pilot.py" "$model" calibrate
    .venv/bin/python -I "$folder/decoder_pilot.py" "$model" "${modes[@]}"
    .venv/bin/python -I "$folder/decoder_pilot.py" "$model" --report-only "${modes[@]}"
done
```

### Update 2026-12-13 — weaker penalty, fixed masks and 1024² transfer

Repeat with a new training shuffle, posterior samples and added noise
(seed 1). Keep the original calibrations and 640 generated codes per
VAE. **Half** targets a 10% auxiliary gradient at initialization.
Use the seed-zero protocol above. The first table uses each decoder's
own smooth regions.

| VAE | Decoder | PSNR dB | G10 | Boundary % | Midpoint % | Excess pp | All gradients |
|---|---|---:|---:|---:|---:|---:|---:|
| 0130 | Standard | 38.694 | 1.125 | 5.254 | 2.951 | 2.303 | 1.018 |
| 0130 | Half | 38.654 | 1.056 | 3.987 | 2.853 | 1.134 | 0.975 |
| 0130 | Peaks | 38.611 | 1.039 | 3.607 | 2.772 | 0.835 | 0.963 |
| 0131 | Standard | 37.310 | 1.046 | 3.626 | 2.060 | 1.566 | 1.039 |
| 0131 | Half | 37.265 | 1.001 | 2.256 | 1.959 | 0.297 | 0.973 |
| 0131 | Peaks | 37.151 | 0.992 | 1.867 | 1.910 | -0.043 | 0.953 |

Now freeze the smooth-region selection at the standard decoder's
output. Recount at exactly the same sites. Evaluate all eight phases
using offsets from −4 to +4 relative to multiples of eight, averaging
the counts at −4 and +4. The overall rate pools counts before dividing.
**Large** counts jumps of eight or more byte values among smooth
boundary segments. **Change** compares all phases to standard training
in percentage points with one paired SE over the same 640 generations.
The 640 codes are shared across the two training shuffles. These are
two decoder fits with a single set of generation draws.

| VAE | Decoder | Boundary % | Large % | Midpoint % | Overall % | Change pp |
|---|---|---:|---:|---:|---:|---:|
| 0130 | Standard | 5.254 | 0.333 | 2.951 | 3.682 | — |
| 0130 | Half | 4.045 | 0.219 | 2.932 | 3.263 | −0.420 ± 0.015 |
| 0130 | Peaks | 3.663 | 0.188 | 2.855 | 3.075 | −0.608 ± 0.019 |
| 0131 | Standard | 3.626 | 0.300 | 2.060 | 2.320 | — |
| 0131 | Half | 2.450 | 0.191 | 1.973 | 2.112 | −0.208 ± 0.009 |
| 0131 | Peaks | 2.074 | 0.160 | 1.914 | 1.970 | −0.350 ± 0.013 |

On 0130, one interior position gets worse at both strengths.
Position five rises from 3.43 to 3.58 and 3.64%. Even so the overall
rate falls. At half strength the boundary rate decreases by
1.21 ± 0.05 points on 0130 and 1.18 ± 0.05 on 0131. The midpoint
changes are −0.02 ± 0.02 and −0.09 ± 0.02 points.

Measure full-frame decodes of eight Axis v1 photographs at 1024²,
0350 followed by seven evenly spaced indices from 0000 to 0999.
Use CPU float32, posterior means, no HFF, clipping before PSNR,
no rounding. Perturb each channel by the indicated fraction of
its standard deviation from the 2,048 pilot training crops. Use
a common Gaussian draw with seed 9 for all levels. **Response**
uses each clean decode as reference at 10% noise. G compares
gradient RMS at the boundaries to all seven other positions.
Only the [standard Axis benchmark](ar09_vae.md) uses all 1,000
images.

| VAE | Decoder | Clean dB | Response dB | G5 | G10 | G20 |
|---|---|---:|---:|---:|---:|---:|
| 0130 | Standard | 40.014 | 41.831 | 1.134 | 1.134 | 1.133 |
| 0130 | Half | 39.976 | 42.018 | 1.064 | 1.061 | 1.052 |
| 0130 | Peaks | 39.931 | 42.114 | 1.047 | 1.042 | 1.030 |
| 0131 | Standard | 38.651 | 38.479 | 1.022 | 1.054 | 1.090 |
| 0131 | Half | 38.598 | 38.675 | 0.985 | 1.008 | 1.030 |
| 0131 | Peaks | 38.443 | 38.824 | 0.982 | 1.001 | 1.019 |

Half strength costs 0.038 ± 0.010 and 0.054 ± 0.023 dB clean
on these photos. The corresponding 10% response gains are
0.187 ± 0.010 and 0.196 ± 0.032 dB. The signal is promising for
decoder tuning. The reduction in RMS across most phases, lower
clean scores and reversal of the boundary vs midpoint comparison
on generated gradients make loss of detail a concern. Test jointly
with the encoder and inspect patch_fid before adopting this loss.

The charts are `dev/ar09_vae/images/decoder-phase-seed1.png`
and `dev/ar09_vae/images/decoder-0130-0131-seed1.png`. The latter
uses the same portrait as the earlier noise check with the new
calibration. All 24 tiles were verified against the decodes.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
export TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
for model in 0130 0131; do
    .venv/bin/python -I "$folder/decoder_pilot.py" "$model" clean half excess --seed 1 --native
done
.venv/bin/python -I "$folder/decoder_transfer.py" 0130 0131
.venv/bin/python -I "$folder/decoder_chart.py"
```

### Update 2026-12-13 — stripe contrast and generated artifacts in two-hour models

Repeat the [narrow pitch sweep](#update-2026-12-12--stripe-spacing-near-8-pixels)
on the raw 120-minute VAE checkpoints. Use exactly the same circuit-board
region and four phases for each synthetic frequency. The external
controls use released weights. All models use their posterior mean.
Axis PSNR and the individual score for 0841 use the native 1k
roundtrip protocol, bf16 and 8-bit RGB. The crop and both contrast
columns use an independent CPU fp32 pass. G10 measures the gradient
ratio at eight-pixel boundaries for a 10% per-channel perturbation
on 24 4KLSDB images. Jump is the percentage-point excess of smooth
color steps over midpoints in 3,925 Imagenette generations, five-minute
DiT, EMA 0.999 and 24 uniform Euler steps, no guidance or HFF.

| VAE | Axis dB | 0841 dB | Crop dB | Transfer | Gain 8.095 px | Gain 8 px | G10 | Jump pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 36.57 | 31.02 | 23.07 | 0.619 | 0.376 | 0.002 | 0.995 | 0.20 |
| KVAE-2D-3.0 | 37.33 | 34.23 | 29.43 | 0.814 | 0.253 | 0.000 | 1.003 | 0.17 |
| 0128 | 38.37 | 31.66 | 22.99 | 0.621 | 0.282 | 0.000 | 1.004 | 0.14 |
| 0129 | 38.31 | 31.33 | 22.67 | 0.621 | 0.286 | 0.000 | 0.998 | 0.12 |
| 0130 | 38.17 | 38.22 | 39.98 | 0.991 | 0.986 | 0.985 | 1.128 | 2.41 |
| 0131 | 36.89 | 34.59 | 33.42 | 0.967 | 0.955 | 0.949 | 1.035 | 1.61 |
| 0132 | 38.11 | 31.79 | 23.28 | 0.636 | 0.288 | 0.000 | 1.002 | 0.15 |
| 0133 | 38.27 | 35.50 | 29.88 | 0.887 | 0.232 | 0.000 | 1.004 | 0.24 |
| 0134 | 36.93 | 34.84 | 35.17 | 0.987 | 0.921 | 0.920 | 1.014 | 0.16 |
| 0135 | 36.76 | 35.26 | 34.52 | 0.959 | 0.965 | 0.961 | 1.107 | 1.47 |

The four WiT decoders keep substantial contrast at period eight.
0130 gives the best circuit detail of the ten VAEs, with a large
noise response at boundaries. 0134 combines 92% grating contrast
with small excess jumps. It uses a pretrained local FLUX.2 encoder
and a WiT decoder initialized from scratch. A decoder capable of
representing exact eight-pixel patterns can still have low
periodicity under both diagnostic perturbations. The large gap in
patch_fid between 0134 and 0132 makes this a design observation.
The main benchmark favors the standard local conversion.

Under `dev/ar09_vae/images/`, see the plots and matching photo crops
with stems `pitch-`, `axis-details-` and `axis-errors-` followed by
`flux2-kvae-0128-0129-0130-0131.png` or
`flux2-kvae-0132-0133-0134-0135.png`. Use the same commands as the
earlier spacing test with each group of four VAE names.

### Update 2026-12-13 — which half loses eight-pixel stripes?

Cross three encoders with three decoders. Use the released FLUX.2
full weights and the 120-minute raw 0129 and 0134 checkpoints.
Both students match raw FLUX.2 means during training and share
its encoder design with local normalization and attention.
0134 uses a fresh WiT decoder. Send the posterior means directly
to the decoder, before the optional FLUX.2 wrapper normalization.
There is no fitted map, rescaling, HFF or sampling. Compute on CPU
in float32. Every cell gives in-phase contrast in percent for the
eight-pixel sinusoid and crop PSNR on Axis 0841 in dB. These
are two different inputs. Use the same region and four phases
as the [narrow sweep](#update-2026-12-12--stripe-spacing-near-8-pixels).

| Encoder ↓ / decoder → | FLUX.2 full | 0129 local | 0134 WiT |
|---|---:|---:|---:|
| FLUX.2 full | 0.15 / 23.07 | 0.05 / 19.75 | 67.52 / 20.11 |
| 0129 local | 0.00 / 20.49 | 0.00 / 22.67 | 68.09 / 25.78 |
| 0134 local | −0.01 / 18.54 | −0.02 / 21.25 | 92.01 / 35.17 |

A change of decoder alone recovers the stripe signal from all
three encoders. With the FLUX.2 encoder, moving from its own
decoder to the WiT raises in-phase gain from 0.376 to 0.583 at
8.095 px and 0.002 to 0.675 at exactly 8 px. With a fixed WiT
decoder, the matching encoder brings a further improvement. The
original encoder still communicates substantial pattern information
even when the nearest-upsampling decoder cannot express it.
The unmatched photo decodes have substantial color shifts and
lower full-image PSNR than their matched controls. Training or
calibration would be needed before interchanging these weights.

The [cross test](../../scripts/analysis/ar09_vae/crossed_stripes.py)
replays each diagonal against independent measurements. Maximum
change over the grating metrics is below 0.00002, and the maximum
per-byte mean squared difference on 0841 is below 0.00004.
The PNG `dev/ar09_vae/images/crossed-stripes.png` includes the
nine native crops and the top strip of the original.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
script=scripts/analysis/ar09_vae/crossed_stripes.py
for encoder in flux2 0129 0134; do
    .venv/bin/python -I "$script" --encoder "$encoder"
done
.venv/bin/python -I "$script" --plot
```

### Update 2026-12-13 — Axis 0350 at four noise levels

Repeat the CPU grid with the raw two-hour checkpoints. As before,
scale each of the 32 channels by its own training standard deviation
and reuse the normal draw at the three noise levels. The table gives
PSNR vs the clean decode, then boundary to interior gradient RMS of
the **change** in decoded pixels at multiples of eight. Each triplet
uses 10%, 20% and 50% noise. These are one-image diagnostics.

| Model | Noise PSNR dB | Gradient ratio |
|---|---|---|
| FLUX.2 full | 42.11 / 36.10 / 27.46 | 0.991 / 0.999 / 1.013 |
| Qwen-Image 2.1 | 32.10 / 25.90 / 10.76 | 0.992 / 0.993 / 0.910 |
| 0022 hard DCT | 31.85 / 25.80 / 18.23 | 3.981 / 4.766 / 5.361 |
| 0132 | 41.91 / 35.85 / 27.44 | 0.997 / 1.001 / 1.020 |
| 0133 | 40.74 / 34.68 / 26.22 | 1.013 / 1.028 / 1.061 |
| 0134 | 40.66 / 34.52 / 25.78 | 1.028 / 1.036 / 1.052 |
| 0135 | 40.55 / 34.17 / 24.65 | 1.126 / 1.140 / 1.168 |

See `dev/ar09_vae/images/long34-channel-detail.png`,
`long34-channel-full.png` and `long34-errors-8x.png`. Each
panel was checked against its source pixels. The two
`long34-mean-*.png` files use a single mean channel scale.

### Update 2026-12-13 — round 34 under actual one-step DiT errors

Repeat the [conditional denoising test](#update-2026-12-12--conditional-dit-errors-versus-white-noise)
at t = 0.1. Use 100 balanced Imagenette 128² validation photos
and their class labels, CPU float32, the same corruption and the
five-minute EMA DiT for each frozen VAE after 15,136 updates.
No guidance or HFF. The errors are relative to the VAE's own clean
decode. z is the RMS error in standardized latent units.
RGB and flat are RMS changes in byte levels. Edge share refers to
the top 10% of source pixels by gradient strength. G compares RMS
gradient of the change at eight-pixel boundaries with the rest of
the grid. The last column uses separate 24-step free generation
draws with the same weights on 3,925 labels.

| VAE | z | RGB | Flat | Edge share % | DiT G | Gaussian G | Jump pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.108 | 4.74 | 3.09 | 30.10 | 1.014 | 1.011 | 0.20 |
| KVAE-2D-3.0 | 0.107 | 4.50 | 2.96 | 30.45 | 1.033 | 1.027 | 0.17 |
| 0132 | 0.108 | 4.60 | 3.11 | 28.46 | 1.031 | 1.027 | 0.15 |
| 0133 | 0.107 | 4.96 | 3.33 | 29.04 | 1.032 | 1.029 | 0.24 |
| 0134 | 0.107 | 4.50 | 3.21 | 26.00 | 1.045 | 1.034 | 0.16 |
| 0135 | 0.103 | 3.88 | 2.95 | 21.51 | 1.115 | 1.121 | 1.47 |

0135 has the lowest RGB error in this group along with the
most visible periodicity in the quantitative tests. At t = 0.25
its actual errors have 0.97 ± 0.06 byte lower RMS in smooth
regions and 3.60 ± 0.30 points greater edge concentration than
matched Gaussian noise. This redistribution does not remove
the boundary effect. G is 1.102 versus 1.126 with Gaussian noise.
For 0134, the flat RMS change is −0.48 ± 0.09 byte and the edge
share change is +2.38 ± 0.43 points. The errors are paired SE
over photographs. FLUX.2 full gives +0.29 ± 0.09 and +1.56 ± 0.47
respectively. The effect of denoising is specific to VAE and
noise level.

Use `denoising.py --quick` and `denoising_report.py --quick --models flux2 kvae 0132 0133 0134 0135`
under `research/ar09_vae/learnability/`. The two grids in
`dev/ar09_vae/images/dit-5min/denoise/` begin with
`05min-flux2-kvae-0132-0133-0134-0135-` and end with
`t10.png` and `t25.png`. Both 72-tile displays were verified.

### Update 2026-12-13 — training the encoder and decoder together

Continue the same 120-minute scratch WiT 0131 for 1,024 CPU steps.
Use the [late alignment experiment](ar09_vae.md#2026-12-13--reducing-teacher-supervision-late-in-training)
with seed 0. Keep everything trainable, including the encoder.
Teacher is the raw KVAE mean loss coefficient on one of the four
examples each step. Set the Gram coefficient to 0.6 or 2.4 in
the perceptual term. Preserve L1 and KL. Use 4,096 screened
4KLSDB crops, 128², and an independent 192-crop evaluation set.
Both sets come from the VAE training data. The class probe uses
1,280 train and 960 separate validation photos on Imagenette 128².

For peaks, use an extra decode of a posterior sample plus Gaussian
noise at 15% of each original channel deviation. Apply the
[excess gradient penalty](#update-2026-12-13--can-decoder-training-reduce-eight-pixel-steps)
to the difference from the original sample decode. Accumulate that
loss **only in decoder gradients**. Keep the ordinary full-model
gradients. Weight the penalty by 17.562206, half the 0131 coefficient
for the earlier decoder-only pilot. The perturbation scale and the
following 10% noise probe use training statistics fixed before
continuation. This lets us measure a response to the same perturbation
even if the encoder statistics change.

| Teacher | Gram | Peaks | Clean dB | Probe % | Response dB | G10 | Color steps pp | 8 px % | Drift |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.6 | No | 37.309 | 70.21 | 37.57 | 1.048 | 1.596 | 93.31 | 0.168 |
| 0.02 | 0.6 | No | 37.461 | 70.00 | 37.67 | 1.050 | 1.537 | 93.20 | 0.188 |
| 0.10 | 0.6 | Yes | 37.302 | 70.31 | 38.54 | 1.000 | 0.058 | 92.38 | 0.213 |
| 0.02 | 0.6 | Yes | 37.446 | 68.65 | 38.73 | 1.006 | 0.013 | 93.24 | 0.291 |
| 0.02 | 2.4 | No | 37.300 | 69.27 | 37.63 | 1.049 | 1.598 | 92.95 | 0.191 |
| 0.02 | 2.4 | Yes | 37.317 | 68.96 | 38.13 | 1.006 | 0.456 | 92.89 | 0.210 |

Use posterior means and clipped float RGB. Response measures
PSNR versus the clean decode, G10 is the gradient boundary
ratio of the noise response and 8 px is the in-phase sinusoid
contrast. No HFF. **Color steps** use the original 640 balanced
DiT samples from the decoder-only pilot, with their original raw
scale, 24 uniform Euler steps and no guidance. The encoder has
changed, so this is a decoder compatibility check. Drift is the
RMS change in the means in units of original channel deviation
on the 192 test crops. The largest drift occurs in the combination
with the lowest color-step excess. Check the effect of recalibration
and retraining the DiT before drawing conclusions for generation.

With Gram 0.6 the penalty costs 0.007 ± 0.008 dB at teacher
0.10 and 0.015 ± 0.009 dB at teacher 0.02 on the short crops.
At Gram 2.4 and teacher 0.02 it gains 0.016 ± 0.005 dB.
These SEs measure variation over paired crops from a single
continuation per setting. The outputs still recover over 92%
contrast on the test sinusoid in every condition.

A post-training assertion compared the SHA-256 of a VAE file
with a digest that also includes the VAE name. All six full
state dictionaries and the metric records were already on disk.
Check each against the original file, reconstruct the cache
identifier using the name and binary digest, verify the recorded
checkpoint hash, and replay the deterministic 1,024-draw
auxiliary noise stream from the seed. The auxiliary digest in
this batch was reconstructed. Posterior draw hashes, crop hashes,
step count and batch ordering come from training. The
[validation replay](../../scripts/analysis/ar09_vae/late_validate.py)
loads the saved weights again. All six color-step rates and clean
PSNRs match exactly. Maximum difference in noise PSNR is
0.000004 dB. The [training code](../../scripts/analysis/ar09_vae/late_phase.py)
now checks both forms of the identity directly before completing
a record.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
export TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
# Requires the 0131 decoder pilot calibration and late-alignment controls described above.
for mode in raw weak; do
    .venv/bin/python -I "$folder/late_phase.py" "$mode" --seed 0 --strength 0 10
done
.venv/bin/python -I "$folder/late_phase.py" weak --strong-texture --seed 0 --strength 0 10
tags=(raw_0_0 weak_0_0 raw_10_0 weak_10_0 weak_0_0_texture weak_10_0_texture)
.venv/bin/python -I "$folder/late_validate.py" "${tags[@]}"
.venv/bin/python -I "$folder/late_phase.py" --seed 0 --strength 0 10
.venv/bin/python -I "$folder/late_phase.py" --strong-texture --seed 0 --strength 0 10
```

### Update 2026-12-13 — recalibrating the changed encoder

Estimate each updated encoder's mean and population deviation per
channel on the same first 2,048 training crops used for the earlier
0131 calibration. Repeat the 10% Gaussian test on the 192 test crops
with the same draws and these new scales. Fit an affine 32×32
channel map with intercept from 0131 posterior means to each new
encoder, using all sites in the 2,048 training crops. Use the same
float64, relative 1e−5 ridge as the [linear upscaling test](ar09_steppe.md).
Report the held-out error in the updated coordinates. Apply that
training-only map to the 640 old DiT codes and decode again.

| Teacher | Gram | Peaks | Scale ratio | Drift before → after | Response dB | G10 | Boundary % | Midpoint % | Excess pp |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| 0.10 | 0.6 | No | 0.962 | 0.176 → 0.089 | 37.74 | 1.050 | 3.75 | 2.19 | 1.56 ± 0.09 |
| 0.10 | 0.6 | Yes | 0.997 | 0.214 → 0.106 | 38.24 | 1.004 | 2.14 | 2.03 | 0.12 ± 0.07 |
| 0.02 | 0.6 | No | 0.940 | 0.204 → 0.112 | 37.82 | 1.054 | 3.82 | 2.18 | 1.64 ± 0.09 |
| 0.02 | 0.6 | Yes | 0.997 | 0.285 → 0.161 | 38.26 | 1.012 | 2.14 | 2.01 | 0.13 ± 0.07 |
| 0.02 | 2.4 | No | 0.935 | 0.209 → 0.115 | 37.81 | 1.053 | 3.77 | 2.05 | 1.71 ± 0.09 |
| 0.02 | 2.4 | Yes | 0.960 | 0.224 → 0.131 | 38.04 | 1.010 | 2.39 | 1.90 | 0.49 ± 0.07 |

Scale ratio is the mean over channels of the new deviation divided
by the original. The response PSNR gains with peaks are 0.501 ±
0.012, 0.443 ± 0.011 and 0.224 ± 0.006 dB, in pair order. The
SEs for response use the 192 crops. The SEs on color-step excess
use the 640 generations. At all three settings the rates fall at
boundaries and midpoints. Mapping the codes absorbs only part of
their drift. Training fresh DiTs from each new cache controls for
more general changes in the latent distribution.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    .venv/bin/python -I scripts/analysis/ar09_vae/late_drift.py "${tags[@]}"
```

### Update 2026-12-13 — a drop in color steps can come from blur

Take the same 640 fixed 0131 DiT codes and **hold segment locations
fixed** using the original 0131 decode for the smoothness mask.
Use all eight offsets, including the average of positions −4 and +4
for the midpoint. Report fractions of eligible segments with a
coherent step of at least four byte levels. The overall rate pools
counts before division. Here each column compares the same material
at every VAE weight setting. All 128² decodes are CPU float32,
clipped and rounded to bytes.

| Teacher | Gram | Peaks | Boundary % | Midpoint % | Overall % | Highest-band power on old codes | On real photos |
|---:|---:|---|---:|---:|---:|---:|---:|
| Original 0131 | 0.6 | No | 3.67 | 2.12 | 2.34 | 1.000 | 0.780 |
| 0.10 | 0.6 | No | 3.89 | 2.18 | 2.41 | 1.035 | 0.777 |
| 0.10 | 0.6 | Yes | 0.82 | 0.56 | 0.60 | 0.192 | 0.672 |
| 0.02 | 0.6 | No | 3.74 | 2.15 | 2.37 | 0.954 | 0.788 |
| 0.02 | 0.6 | Yes | 0.58 | 0.33 | 0.40 | 0.103 | 0.700 |
| 0.02 | 2.4 | No | 3.85 | 2.22 | 2.46 | 1.058 | 0.862 |
| 0.02 | 2.4 | Yes | 1.33 | 0.93 | 1.04 | 0.367 | 0.821 |

The overall rate drops by 1.81 ± 0.06, 1.97 ± 0.06 and
1.42 ± 0.04 points with the peaks loss (paired SE over generated
images). Every measured position shows a reduction. The fixed-code
sample gallery shows smoothing across much of each image. See
`dev/ar09_vae/images/late-positions-0131.png` and
`dev/ar09_vae/images/late-steps-0131.png`. For the gallery, rank
the 640 images by the original excess **count** at boundaries vs
midpoints and take approximately the median, 90th and 98th
percentiles. This selects draws 295, 84 and 272. Each displayed
tile matches the original rendered pixels.

Measure pooled luma power from 3/8 to 1/2 cycle per pixel with a
separable Hann window. On the fixed codes normalize to the original
0131 decoder on the same codes. For the last column roundtrip
640 distinct Imagenette validation photos, 64 per class chosen by
seed 77361, through the **current** encoder and decoder. Normalize
to those input photos. Use posterior means, no HFF. Relative to the
corresponding ordinary continuation, the penalty with teacher 0.02
and Gram 0.6 leaves just 10.80% [10.59, 11.03] of the power on old
codes, versus 88.84% [88.47, 89.22] on real roundtrips. At Gram 2.4
the corresponding ratios are 34.72% [34.41, 35.05] and 95.18%
[94.90, 95.45]. Intervals resample images 10,000 times with seed
20261212. The old codes show the larger effect, but the
real-photo test confirms that some loss of detail persists.

The original peaks loss compares each gradient RMS to a detached
mean. A uniform reduction of sensitivity lowers its gradient-driven
cost. Test the same values with a differentiable normalization
and compare weaker coefficients. Keep the clean spectrum, true
generation and predicted latent errors as separate checks.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/late_steps.py" 0131 "${tags[@]}"
.venv/bin/python -I "$folder/late_steps.py" --report-only
.venv/bin/python -I "$folder/late_detail.py" 0131 "${tags[@]}"
.venv/bin/python -I "$folder/late_detail.py" --report-only
```

### Update 2026-12-13 — fine detail with the encoder frozen

Revisit the [seed 1 decoder pilots](#update-2026-12-13--weaker-penalty-fixed-masks-and-1024²-transfer)
using the same spectral measure as for the joint continuations.
Compare the original half and full penalty coefficients to each
VAE's ordinary decoder tune on the same 640 codes. The encoder
is unchanged so the DiT remains matched to its training target.

| Parent | Decoder | 1/8–1/4 | 1/4–3/8 | 3/8–1/2 | 95% interval for 3/8–1/2 |
|---|---|---:|---:|---:|---:|
| 0130 | Standard | 1.000 | 1.000 | 1.000 | — |
| 0130 | Half | 0.986 | 0.974 | 0.939 | 0.937–0.940 |
| 0130 | Full | 0.977 | 0.956 | 0.910 | 0.907–0.912 |
| 0131 | Standard | 1.000 | 1.000 | 1.000 | — |
| 0131 | Half | 0.942 | 0.908 | 0.844 | 0.842–0.847 |
| 0131 | Full | 0.894 | 0.833 | 0.740 | 0.736–0.744 |

For 0131, the half penalty weight is the same 17.562206 used in
the joint continuations. The pilots also differ in duration, data
order and noise. Repeat the frozen-encoder experiment under the
same conditions to isolate that factor. Reproduce the table with
`.venv/bin/python -I scripts/analysis/ar09_vae/late_detail.py --decoder-seed 1`
in the CPU environment.

### Update 2026-12-13 — calibrating the relative penalty

For each of four profiles let r denote the eight gradient RMS
values and m their mean. The original peaks loss averages
`relu(r − stop(m))² / stop(m)`. The alternative averages
`relu(r / m − 1)² × stop(m)`, where stop removes the gradient.
The loss values match for a given input. The relative version
has a zero derivative for uniform rescaling, up to the small
1e−10 stabilization in the RMS. The gradient can still affect
sharpness through the decoder parameters. Test the analytical
derivative on random signals, block offsets and zero signals.

Use fixed 0131 parameters on the first 16 batches of the seed 0,
128² CPU continuation, retaining the exact order, posterior and
noise draws. Compare the gradient norms for decoder parameters.
At the same coefficient the median of relative to original norms
is 0.391 (interquartile range 0.355–0.534). The median cosine
between gradients is 0.362. With coefficient 17.562206 the original
penalty gives 7.84% of the ordinary decoder gradient norm at the
median. The alternative gives 3.30% and reaches 6.61% at 35.124412.
Use both the equal-weight and approximately equal-norm comparisons.

For transfer to ordinary 256² training, retain the full batch of
16 for L1 and VGG plus Gram, and use only the first four examples
for the extra 15% perturbation. Estimate the per-channel scale
using the batch. Take four batches at the fixed weights of 0127 or
0131. All measurements are CPU float32 on 4KLSDB crops, with no
sampler or HFF. The following coefficients target a ratio of 0.10
to the ordinary decoder gradient at the median. They vary strongly
with the texture loss. Use them as approximate scales.

| Parent | Gram | Peaks | Relative |
|---|---:|---:|---:|
| 0127 | 0.6 | 19.92 | 47.72 |
| 0127 | 2.4 | 75.24 | 180.08 |
| 0131 | 0.6 | 27.22 | 74.94 |
| 0131 | 2.4 | 96.23 | 260.63 |

A CPU check of the prospective 256² training code in float32 and
bfloat16 confirmed identical initial parameters, the original
Gram values and gradients at both endpoints, and no direct encoder
gradient from the extra term. The ordinary reconstruction gradient
still reaches the encoder.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_HOME="$PWD/models/torch"
script=scripts/analysis/ar09_vae/phase_calibration.py
.venv/bin/python -I "$script" --pilot-seed 0
.venv/bin/python -I "$script" 0127 0131
.venv/bin/python -I "$script" --relative 0127 0131
```

### Update 2026-12-13 — relative normalization and a matched frozen encoder

Continue 0131 for 1,024 CPU steps with the exact same seed 0 crops,
posterior draws and independent noise draws as in the six original
continuations. Change only the strength or gradient of the penalty,
or freeze the encoder. All numbers use Gram 0.6 unless marked 2.4.
Use a teacher coefficient of 0.02 unless marked 0.10. The encoder
is bitwise unchanged in the frozen runs. Their classification
accuracy stays at 70.73%. All three show a mean-code drift of zero
at training precision. Verify all pilot identities, noise schedules
and output statistics on reload.

Use the same 640 fixed codes and 640 real validation roundtrips as
in the [blur comparison](#update-2026-12-13--a-drop-in-color-steps-can-come-from-blur).
Hold the smooth segment mask fixed to the original 0131 decoder on
the fixed codes. Power ratios compare each run with the control
in its own group. All steps pool counts at all eight positions.

| Update | Penalty | Boundary % | Midpoint % | Excess pp | All steps % | Fixed code power % | Real power % | G10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Joint | None | 3.736 | 2.154 | 1.582 | 2.371 | 100 | 100 | 1.050 |
| Joint | Peaks 3.51 | 1.829 | 1.165 | 0.665 | 1.299 | 48.9 | 96.8 | 1.018 |
| Joint | Peaks 8.78 | 0.987 | 0.635 | 0.351 | 0.720 | 23.7 | 93.8 | 1.008 |
| Joint | Peaks 17.56 | 0.575 | 0.325 | 0.251 | 0.401 | 10.8 | 88.8 | 1.006 |
| Joint | Relative 8.78 | 2.837 | 2.350 | 0.488 | 2.457 | 103.3 | 99.8 | 1.003 |
| Joint | Relative 17.56 | 2.747 | 2.524 | 0.222 | 2.530 | 103.7 | 99.3 | 0.998 |
| Joint | Relative 35.12 | 2.701 | 2.788 | −0.086 | 2.686 | 102.6 | 99.0 | 0.997 |
| Gram 2.4 | None | 3.847 | 2.216 | 1.631 | 2.456 | 100 | 100 | 1.049 |
| Gram 2.4 | Relative 17.56 | 3.014 | 2.401 | 0.613 | 2.531 | 102.8 | 99.2 | 1.001 |
| Teacher 0.10 | None | 3.888 | 2.181 | 1.707 | 2.409 | 100 | 100 | 1.048 |
| Teacher 0.10 | Relative 17.56 | 2.904 | 2.532 | 0.371 | 2.545 | 102.8 | 99.0 | 0.998 |
| Frozen | None | 3.735 | 2.101 | 1.634 | 2.350 | 100 | 100 | 1.043 |
| Frozen | Peaks 17.56 | 2.476 | 2.027 | 0.449 | 2.121 | 83.4 | 82.2 | 0.998 |
| Frozen | Relative 17.56 | 2.829 | 2.240 | 0.588 | 2.343 | 99.3 | 98.5 | 1.000 |

At teacher 0.02 and Gram 0.6, the revised loss at 17.56 reduces
the excess by 1.359 ± 0.054 points, but the overall color step
rate rises 0.159 ± 0.010 points. The gradient boundary to midpoint
ratio on all pixels, including textured areas, drops to 0.927 vs
1.032 for the matched continuation. Doubling the coefficient
makes the midpoint step rate higher than the boundary rate. The
fixed-code decoder must handle representations from before the
encoder changed. On real roundtrips with new encodes, power
relative to the matched baseline is 99.29% [99.16, 99.41].
The change in 4KLSDB validation PSNR is −0.005 ± 0.003 dB and
classification changes by −0.31 ± 0.40 points on Imagenette.

At the frozen encoder, relative 17.56 reduces excess by
1.046 ± 0.045 points, with the pooled rate essentially unchanged
(−0.007 ± 0.007). This condition gives a useful control for the
joint experiments. The references for frozen and joint tuning are
different. Keep per-position profiles and texture alongside the
single G10 statistic. All uncertainties refer to images at fixed
weights.

See `dev/ar09_vae/images/phase-choices-0131-frozen.png`,
`relative-steps-0131.png` and `relative-positions-0131.png`.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TORCH_HOME="$PWD/models/torch"
folder=scripts/analysis/ar09_vae
trial="$folder/late_phase.py"
.venv/bin/python -I "$trial" weak --strength 2 5
.venv/bin/python -I "$trial" weak --strength 5 10 20 --relative
.venv/bin/python -I "$trial" weak --strength 10 --strong-texture --relative
.venv/bin/python -I "$trial" raw --strength 10 --relative
.venv/bin/python -I "$trial" decoder --strength 0 10
.venv/bin/python -I "$trial" decoder --strength 10 --relative
extra=(weak_2_0 weak_5_0 weak_5_0_relative weak_10_0_relative weak_20_0_relative weak_10_0_texture_relative raw_10_0_relative decoder_0_0 decoder_10_0 decoder_10_0_relative)
.venv/bin/python -I "$folder/late_steps.py" "${extra[@]}"
.venv/bin/python -I "$folder/late_detail.py" "${extra[@]}"
.venv/bin/python -I "$folder/late_validate.py" "${extra[@]}"
.venv/bin/python -I "$folder/phase_choices.py" --frozen
.venv/bin/python -I "$folder/late_steps.py" --relative
```

### Update 2026-12-13 — recalibrated relative penalty

Repeat the 1×1 remap and the 10% noise probe above with the seven
additional joint treatments. Use 2,048 4KLSDB crops for fitting,
192 held-out crops for the noise response and the 640 old DiT
codes for the remapped step test. With teacher 0.02 and Gram 0.6,
the recalibrated G10 is 1.005, 1.000 and 0.999 at relative weights
8.78, 17.56 and 35.12, compared with 1.054 without a penalty.
Excess steps on each output's own smooth regions after remapping
are 0.589, 0.357 and 0.128 points vs 1.64 in the control. At
17.56 the boundary and midpoint rates are 2.58% and 2.22% vs
3.82% and 2.18%. The nominal response improvement is now
only 0.04 dB. The remapped drift for this case is 0.112, matching
the control to three decimals.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 \
    .venv/bin/python -I scripts/analysis/ar09_vae/late_drift.py weak_2_0 weak_5_0 weak_5_0_relative weak_10_0_relative weak_20_0_relative weak_10_0_texture_relative raw_10_0_relative
```

### 2026-12-13 — can the relative penalty transfer to 0130?

Take the unaligned two-hour scratch model. Freeze the entire encoder.
Fit each decoder with AdamW for 512 steps at batch four using the same
2,048 screened 128² training crops, seed 1, LR 3e−5, 40 warmup updates
and linear decay over the second half. Use sampled posteriors and
unchanged L1 + 0.25 × (VGG + Gram) reconstruction. The regularized
versions also penalize peaks in the relative phase profile of RGB
changes from adding Gaussian perturbations of 15% channel SD. The
coefficient is 12.3378 in both cases, half the 0130 calibration for
the old penalty. The KL term is constant with a frozen encoder.

Check the encoder tensors against 0130, compare all three hashes of
training draws and replay the matched control against the earlier
`clean_1` pilot. PSNR and noise response use posterior means on the
same 192 disjoint 128² crops in CPU float32. G10 is the ratio of
the RMS change in gradients at boundaries to that at midpoints
under 10% noise. Line averages each gradient over eight pixels
along the boundary first. Use 640 fixed Imagenette predictions from
0130's five-minute DiT, EMA 0.999 and 24 Euler steps, no guidance
or HFF, and each output's own smooth mask for the last three columns.

| Gram | Relative penalty | PSNR | G10 | Line | Boundary % | Midpoint % | Excess pp |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 0 | 38.694 | 1.125 | 1.195 | 5.254 | 2.951 | 2.303 |
| 0.6 | 12.34 | 38.675 | 1.060 | 1.041 | 4.378 | 3.274 | 1.105 |
| 2.4 | 0 | 38.598 | 1.122 | 1.193 | 5.175 | 2.874 | 2.301 |
| 2.4 | 12.34 | 38.581 | 1.077 | 1.091 | 4.604 | 3.030 | 1.573 |

The penalty lowers boundary counts and increases midpoint counts.
At Gram 0.6 it reduces G10 by 0.065 at a cost of 0.0190 ± 0.0011 dB
over images. At Gram 2.4 the reduction in G10 is 0.045. Gram alone
costs 0.0965 ± 0.0052 dB and lowers PSNR on all 192 crops. These
short extensions are outside the timed leaderboard.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7 TORCH_HOME="$PWD/models/torch"
script=scripts/analysis/ar09_vae/decoder_pilot.py
modes=(baseline relative texture texture_relative)
for mode in "${modes[@]}"; do
    .venv/bin/python -I "$script" 0130 "$mode" --seed 1
done
.venv/bin/python -I "$script" 0130 "${modes[@]}" --seed 1 --report-only
```

### 2026-12-13 — relative penalty during 30-minute scratch training

The [last round](../../research/ar09_vae/log.md#round-35--axis-v1-1k-30-minutes)
applied the relative penalty from scratch. Use the same 24 4KLSDB
1024² images, raw weights and posterior means as above. Noise scales
with each channel's training standard deviation. No HFF. Ratio is
the gradient RMS across eight-pixel boundaries divided by interior
RMS on the noisy minus clean output. Spread is the largest phase
RMS divided by the smallest at 10% noise. Compare to the excess
rate of smooth color steps at multiples of eight on the matching
3,925 Imagenette 128² generations, EMA 0.999 after 15,136 updates,
24 uniform Euler steps, no guidance or HFF.

| Model | Ratio, 2% | Ratio, 10% | Spread | Generated excess pp | Generation FID |
|---|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.997 | 0.995 | 1.022 | 0.20 | 116.52 |
| 0137, late teacher decay | 1.004 | 1.054 | 1.130 | 0.90 | 176.00 |
| 0139, add relative penalty | 0.981 | 0.996 | 1.016 | 0.42 | 176.45 |

The relative penalty reduces generated excess by 53% and leaves
about twice the FLUX.2 excess. This targets a specific artifact.
Generation FID barely changes and the 30-minute Axis v1 1k
roundtrip patch_fid rises from 0.8453 to 0.8635. Compare
`dev/ar09_vae/images/round35-errors-8x.png` on Axis 0350 at 0%,
2%, 5% and 10% noise. All 28 crops were verified against the CPU
PNG outputs. See [training details](ar09_vae.md#2026-12-13--transferring-late-schedules-to-scratch-training).
