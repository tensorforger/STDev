# Steppe 2× on Imagenette · 128→256 · 2026-12-15 · one RTX 5090

**FLUX.2 full led at 8.144 FID. AyVAE V1 teacher scored 8.819.**
The earlier advantage of AR09 0133 over FLUX.2 did not carry over to this
test of the production model. Both had width 128 per token, matching
initial parameters, training batches, noise fractions and Gaussian draws.

## Comparison with AR09

[AR09](ar09_steppe.md#2026-12-13--steppe-2-on-axis-v1-1k) trained for
120 minutes on 20,000 4KLSDB pairs and scored 512→1024 upscaling on
Axis v1 1k. Raw 0133 beat FLUX.2 on both 256² patch FID (1.9906 vs
2.2439) and whole-image FID (1.7077 vs 2.6161), with 30 Euler steps,
shift 2, temperature 1 and no HFF.

Here the AyVAE V1 RGB weights are the production raw selection from R2
`vae_rgb_v1` at step 72,592. The archived research checkpoint 0133
was unavailable locally. Training duration, images, resolution, batch size
and token packing also changed. This comparison tests whether the ordering
persists under those changes. It cannot identify the cause of the reversal.

**Paired check.** The AyVAE minus FLUX.2 difference was +0.675 FID.
Using AR09's group jackknife with 25 groups of 157 randomly permuted
validation images (seed 12345), the paired standard error was 0.116.
Omitting each group in turn from the real reference and both outputs
gave differences from +0.611 to +0.732. This checks sensitivity to the
validation images at fixed weights. Each upscaler had one training seed.

## All 3,925 validation images

Steppe FID compares the decoded upscales to the original 256² RGB
images. Width is the channel count per packed token. Roundtrip and DiT
FID come from the [earlier 256² test](imagenette_dit.md) with the same
reference. Roundtrip decodes the true HR code. The DiT generates from
class labels and noise with EMA and 24 uniform Euler steps, no HFF.

| VAE | Width | Steppe FID ↓ | KID × 1,000 ↓ | Roundtrip FID ↓ | DiT FID ↓ |
|---|---:|---:|---:|---:|---:|
| FLUX.2 | 128 | 8.144 | 1.405 | 1.088 | 128.50 |
| KVAE-2D-3.0 | 128 | 8.324 | 1.635 | 2.007 | 122.53 |
| FLUX.2 small decoder | 128 | 8.394 | 1.483 | 1.167 | 129.22 |
| AyVAE high (teacher) | 128 | 8.819 | 1.655 | 0.772 | 145.76 |
| AyVAE medium (WiT) | 128 | 9.695 | 2.094 | 1.124 | 146.41 |
| FLUX.2 tiny (TAEF2) | 128 | 12.798 | 3.676 | 2.696 | 163.38 |
| AyVAE low (preview) | 128 | 14.393 | 4.212 | 4.300 | 156.70 |
| Wan 2.1 | 64 | 17.091 | 5.885 | 2.855 | 173.60 |
| Ming-Image 0.2 | 64 | 17.220 | 5.787 | 4.009 | 178.60 |
| SD 3.5 | 64 | 19.494 | 7.105 | 1.690 | 181.23 |
| FLUX.1 | 64 | 24.523 | 9.190 | 1.246 | 186.40 |
| Qwen-Image 2.1 | 64 | 28.942 | 11.186 | 3.280 | 164.33 |
| Qwen-Image 2.1 texture-fix | 64 | 30.242 | 12.276 | 1.822 | 167.80 |
| MiniMax-H3-Image | 24 | 30.283 | 12.050 | 6.561 | 117.01 |
| SDXL | 16 | 67.266 | 40.628 | 4.583 | 171.23 |

AyVAE teacher had the lowest roundtrip FID, while FLUX.2 led this
upscaling experiment. H3 led class-conditional generation and ranked
14th of 15 decoder rows on Steppe. On fixed AyVAE predictions, WiT
added 0.876 FID relative to teacher and preview added 5.574. Qwen's
texture-fix decoder added 1.300 relative to the official decoder.
The decoder contributes to the measured score even when training
and latent predictions are identical.

## Protocol

- Imagenette2-320, 9,469 train and 3,925 validation images, one view
  each. Reuse the [full-frame 256² RGB cache](imagenette_linear_probe.md).
  Downsample those RGB bytes with OpenCV bilinear interpolation to
  128², then encode with each frozen wrapper independently. Use bf16
  settings, deterministic posterior means or modes and FP32 cached
  latents. H3 keeps its encoder in FP32. TAEF2 produces codes directly.
  AyVAE uses only RGB codes. Joint decoders receive fixed opaque codes.
  Ming and Qwen encode constant opaque alpha and are scored on RGB.
- Use the [AR09 Steppe architecture](../../research/ar09_vae/steppe/README.md)
  from AR03 0016, width 384, 12 blocks with alternating 8×8 windows,
  head width 64, convolutional MLP and a two-block learned source path.
  Pack 8× VAE latents as 2×2 patches and keep 16× VAE latents unchanged,
  giving every model 8×8 input and 16×16 output tokens. Compute bilinear
  interpolation on native latents before packing. Normalize LR by the
  training HR channel mean and population standard deviation. Train on
  HR minus bilinear LR divided by the native training residual standard
  deviation per channel. No class labels, HFF or source corruption.
- Train 12 independent models, 47.4–48.6M parameters, for 32,768 updates
  of 16 pairs with replacement (524,288 presentations). Training took
  570–579 seconds per model, excluding cache preparation, warmup and
  scoring. Use seed zero, bf16 autocast, fused AdamW (0.9, 0.95),
  weight decay 0.01, gradient clipping at 1, a 1,000-update warmup to
  0.0017 and linear decay over the final half. Predict the residual flow
  velocity at logit-normal noise levels. Each step draws 128 noise
  channels per token and takes the appropriate prefix.
- The shared initialization hash and the hash of all batch indices,
  sigmas and sampled noise values agreed across all 12 runs. Complete
  initialization hashes matched within width. Both resolutions and
  splits matched exactly within the three AyVAE variants and within
  the two Qwen variants, so each family shared its trained predictions.
  FLUX.2 full and small have slightly different normalized codes and
  trained independently.
- Use final raw Steppe weights, bf16 inference, 30 Euler steps with
  shift 2, temperature 1, seed zero repeated every eight samples as
  in AR09, and no HFF. Score byte-quantized RGB using the same 2048-D
  Inception reference. All 15 FIDs reproduced within 0.00001 using
  an independent symmetric eigensolve on saved features.

## Artifacts

[Commands](../../docs/pipelines/vae.md#matched-steppe-2-on-imagenette)
· [Paired inputs](../../scripts/benchmarks/imagenette_steppe_cache.py)
· [Training and evaluation](../../scripts/benchmarks/imagenette_steppe.py)
· [Verification](../../scripts/analysis/imagenette_steppe/compare.py)
· [Examples](../../scripts/analysis/imagenette_steppe/examples.py)

The 128² codes live in `data/cache/benchmarks/imagenette2_320_vae_rgb_256/bilinear_128/`.
The directory `outputs/benchmarks/imagenette_steppe_128_256/` contains
`results.json`, `paired.json`, `summary.md`, `comparison.png` (first
validation example per class), raw weights, normalization statistics,
training histories, upscaled codes and per-decoder features.
