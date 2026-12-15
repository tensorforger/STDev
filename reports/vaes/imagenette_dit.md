# Small DiT learnability at 256² · Imagenette · 2026-12-15 · one RTX 5090

**MiniMax-H3-Image led generation FID at 117.01.** Among encoders with
128 channels per token, KVAE led at 122.53, followed by FLUX.2 at 128.50
and AyVAE teacher at 145.76. AyVAE led reconstruction FID at 0.77.
The fixed 16×16 grid gives every transformer the same attention workload.

## Matched results

Each row scores 3,925 generated images and 3,925 validation reconstructions.
Class % measures prompt-free class conditioning on generated images. Mean
probe % comes from linear classification on pooled real latents. The
reference is FLUX.2 full.

| VAE | Token width | FID ↓ | KID × 1,000 ↓ | Class % ↑ | Roundtrip FID ↓ | Mean probe % ↑ |
|---|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image | 24 | 117.01 | 69.34 | 65.32 | 6.56 | 49.07 |
| KVAE-2D-3.0 | 128 | 122.53 | 84.37 | 65.45 | 2.01 | 76.28 |
| FLUX.2 | 128 | 128.50 | 86.28 | 62.27 | 1.09 | 68.00 |
| FLUX.2 small decoder | 128 | 129.22 | 86.60 | 62.32 | 1.17 | 68.00 |
| AyVAE high (teacher) | 128 | 145.76 | 103.63 | 54.55 | 0.77 | 71.77 |
| AyVAE medium (WiT) | 128 | 146.41 | 103.52 | 52.84 | 1.12 | 71.77 |
| AyVAE low (preview) | 128 | 156.70 | 112.11 | 49.68 | 4.30 | 71.77 |
| FLUX.2 tiny (TAEF2) | 128 | 163.38 | 122.85 | 48.74 | 2.70 | 65.43 |
| Qwen-Image 2.1 | 64 | 164.33 | 107.34 | 45.68 | 3.28 | 85.38 |
| Qwen-Image 2.1 texture-fix | 64 | 167.80 | 112.29 | 43.95 | 1.82 | 85.38 |
| SDXL | 16 | 171.23 | 126.02 | 51.75 | 4.58 | 28.08 |
| Wan 2.1 | 64 | 173.60 | 129.09 | 47.26 | 2.85 | 42.24 |
| Ming-Image 0.2 | 64 | 178.60 | 128.09 | 42.60 | 4.01 | 38.68 |
| SD 3.5 | 64 | 181.23 | 132.64 | 39.01 | 1.69 | 42.62 |
| FLUX.1 | 64 | 186.40 | 128.40 | 28.41 | 1.25 | 35.69 |

### What the scores show

- **AyVAE vs FLUX.2.** With the same token width, initialization and training
  draws, AyVAE teacher trails FLUX.2 by 17.26 generation FID and 7.72
  percentage points in generated class accuracy. The mean-pooled probe
  favors AyVAE by 3.77 points. The direction of that advantage does not
  carry over to this short generation test.
- **Linear probes alone give an unreliable ordering across these families.**
  Qwen has the highest mean probe accuracy at 85.38% and generation FID
  164.33. H3 scores 49.07% on that probe and has the lowest generation
  FID and KID. These results apply to this budget and fixed sampler.
- **Decoder sensitivity.** Holding the generated AyVAE codes fixed, WiT
  is within 0.65 FID of teacher. Preview costs 10.94 FID. Qwen texture-fix
  improves reconstruction but raises generation FID by 3.47. Using a
  different decoder changes an image-space measure of learnability.
- **Train and validation errors.** At noise fraction 0.5 on matched
  1,000-image class-balanced subsets, validation velocity MSE exceeded
  training MSE by 1.14% on AyVAE, 1.10% on FLUX.2, 1.31% on KVAE and
  3.03% on H3. Each comparison uses the same noise for both splits. Raw
  MSE scales differ across representations.

## Verification and outputs

All 12 DiTs completed 30,720 optimizer updates in 592.5–608.9 seconds
each. Training time includes a short overlap with smoke evaluation and
the grid probe for AyVAE. The 12 shared initial state hashes matched
(`8e0beb06c096` prefix), as did the complete hashes within each width.
Fingerprints of indices, noise fractions and Gaussian values sampled
every 16 updates also matched (`270b28feb4ec`). Parameter counts range
from 21,838,864 to 21,924,992.

The three AyVAE bundles had identical RGB codes in both splits and share
one DiT. Both Qwen variants likewise share one DiT. FLUX.2 full and small
had slightly different normalized codes and trained separately. The
[comparison script](../../scripts/analysis/imagenette_dit/compare.py)
verified all label orders and recomputed class accuracy from saved
features. On the original validation photos the class scorer gets 99.13%.

Results, EMA weights, generated codes, feature files and the first draw
per class (`comparison.png`) are in
`outputs/benchmarks/imagenette2_320_vae_dit_256/`. The original FP32
encoding cache and the original native-grid probe results are preserved.

## Matched training protocol

- Use the same [RGB codes and full-frame resize](imagenette_linear_probe.md)
  for all 9,469 training images and 3,925 held-out images of Imagenette2-320.
  One view per image. Match the [Axis roster](image_vae_roundtrip.md)
  with frozen deterministic encoders, including AyVAE V1 raw RGB step 72,592.
- Use exactly 256 tokens in a 16×16 grid. Unshuffle each 32×32 code map
  into nonoverlapping 2×2 patches. Leave 16×16 maps unchanged. Standardize
  each resulting channel using training images and positions only.
  Token widths are 16, 24, 64 and 128. The [updated probe table](imagenette_linear_probe.md)
  uses the same patches.
- Train the [AR09 DiT](../../research/ar09_vae/learnability/dit.py)
  with 16×16 sinusoidal positions, eight blocks, width 384, six heads,
  dense attention, QK RMS normalization, adaLN-Zero and class conditioning.
  Build the same 128-channel model with seed 910 before replacing the
  input and output projections where needed. Use Xavier uniform for
  input weights, zero output weights and zero projection biases.
- Sample with replacement in batches of 64. Use sigmoid-normal noise
  fractions and rectified flow MSE on noise minus clean tokens. Draw
  128 noise channels per token and take the requested prefix. This keeps
  the data indices, time draws and shared Gaussian coordinates aligned
  across widths. Initialize the CUDA generator at seed 911. Verify that
  graph capture and warmup preserve both initial models and reset AdamW.
- Use FP32 weights, bf16 autocast and bf16 standardized examples. Fused
  AdamW uses betas 0.9 and 0.95, weight decay 0.01, gradient clipping at
  norm 1 and EMA 0.999. Update the learning rate every 16 steps, warming
  up over 1,000 steps to 0.0003 and decaying linearly to 0.00003 over
  the last third. A 160-update smoke test measured about 19 ms per step.
  Fix the budget at 30,720 updates (1,966,080 examples) for every DiT.
  No machine-dependent stopping time or validation selection.

## Evaluation

Sample EMA weights with 24 uniform Euler steps, no guidance or HFF.
Use all 3,925 validation labels permuted with seed 710, with Gaussian
seed 810 and the same channel-prefix rule. Undo training normalization
and patchification. AyVAE teacher runs its RGB decoder alone. WiT and
preview receive the same RGB codes plus the fixed opaque code required
by their joint decoders. Only RGB is scored throughout.

Generation FID compares decoded, byte-quantized RGB to the original validation
images using the repository Inception-2048 evaluator. KID uses the full
unbiased cubic kernel estimate. Class accuracy measures agreement with
the requested class using nearest Inception centers fitted on training
photos. Roundtrip FID uses real held-out codes through the same decoder.
One training seed and sampler limit how far this ranking generalizes.
Different token widths change both the information per token and the
number of parameters in the two projections.

[Training](../../scripts/benchmarks/imagenette_dit.py) · [Evaluation](../../scripts/benchmarks/imagenette_dit_eval.py) · [Commands](../../docs/pipelines/vae.md#matched-dit-comparison)
