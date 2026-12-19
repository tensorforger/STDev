# Qwen Image 2.1 to AyVAE RGBA

2026-12-19 · 8 × RTX 5090 · [Reproduction](../../docs/pipelines/ayvae.md#qwen-image-21-to-ayvae-rgba)

## Training

The [102,207,872-parameter flow](../../src/stdev/pipelines/ayvae/translator.py) starts from the raw pre-DMD Ay 100M upscaler. It keeps the 48-channel Ay RGB and opacity outputs, folds the guidance embedding at CFG 1 into the time projection and resets the input projection for 64 Qwen channels. The source encoder receives the normalized Qwen stride-16 posterior mode directly. A [3×3 ridge skip](../../scripts/pipelines/ayvae/qwen_calibrate.py) fitted on 1,024 training pairs outputs 192 channels, rearranged to 48 channels at stride 8 by pixel shuffle. All layers train with real targets. No large translator teacher was used.

[Encoding](../../scripts/pipelines/ayvae/qwen_pairs.py) took 15m08s. PrismLayersPro supplies straight RGBA layers with random placement, premultiplied resampling and transparent padding. The other sources use opaque alpha and shared resizing, random framing, flipping and 20% JPEG augmentation before encoding. A few JPEGs triggered premature end warnings. All encoded shards passed finite checks. The two stages use the following counts before reuse.

| Pairs | ReLAION | 4KLSDB | Danbooru | PrismLayersPro | Total |
|---|---:|---:|---:|---:|---:|
| 1024² | 1,242 | 1,428 | 6,546 | 3,072 | 12,288 |
| Additional multiresolution | 3,724 | 6,126 | 7,814 | 5,888 | 23,552 |

The second stage also mixes 4,096 pairs from the first. The extra 27 buckets span 512² to 2048² equivalent area and aspect ratios through 4:1 in both orientations. Encoder checks found visible and transparent pixels in all 8,960 planned layer samples. Counts are examples, with source reuse. The holdout contains 64 layers and 64 opaque inputs separated from training by file digest. Different layers of the same original artwork may appear across the split.

[Training](../../scripts/pipelines/ayvae/translator_production.py) used all eight GPUs on one model for each stage. Both use BF16 autocast, AdamW (0.9, 0.95), weight decay .01, clipping 1, 10% HFF dropout, 15% pure noise and otherwise logit-normal times. The first stage ran for 45 minutes at 1024² with global batch 16, 300 warmup steps to .0006, linear decay over the second half to .00006 and EMA .98. The refinement started from the first EMA with a fresh optimizer, global batch 8–64, 200 warmup updates to .0002, constant through minute 30 and cosine decay to .00001 over the remaining 45 minutes, EMA .99. Both stages passed smoke and resume tests.

| Stage | Updates | Presentations | Transparent validation MSE | Opaque validation MSE |
|---|---:|---:|---:|---:|
| Initialization | 0 | 0 | 2.44262 | 1.79920 |
| Square | 8,667 | 138,672 | .23882 | .38860 |
| Multiresolution | 16,128 | 230,208 | .22941 | .37515 |

Validation uses fixed Gaussian draws and time strata with null HFF. Total timed training was 7,200 seconds including periodic validation. Preparation, smoke tests, final saves and full evaluation are separate.

## Evaluation

[Evaluator](../../scripts/pipelines/ayvae/qwen_axis.py). Axis v1 1k opaque 1024² compares straight RGB against reference images. Native uses the official Qwen Image 2.1 decoder. Translations use the Ay High RGBA teacher decoder. Seed 0 in eight recurring slots, corrected sampling with shift 1.25 and correction .55. Null HFF except for the row using measured target HFF, which requires reference pixels. Noise columns give initial standard deviations. Zero alpha noise leaves the alpha prediction active.

The same configurations also decode 64 held-out 1024² Prism layers. Alpha MAE is the mean absolute error on [0,1]. Edge MAE pools pixels where the reference alpha range within a 5×5 neighborhood exceeds .05. Composite PSNR averages per-image dB on black and white backgrounds after clipping. These are encoded real images. Generated Qwen latents and independent replications remain untested.

| Weights | Calls | RGB noise | Alpha noise | Patch FID ↓ | FID ↓ | RGB PSNR ↑ | Alpha MAE ↓ | Edge MAE ↓ | Composite dB ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | — | — | — | 2.4413 | 0.5956 | 35.837 | 0.005069 | 0.01910 | 43.032 |
| EMA | 1 | 0 | 0 | 1.7923 | 0.9626 | 34.688 | 0.001338 | 0.02577 | 41.866 |
| EMA | 2 | 0 | 0 | 1.7330 | 0.8647 | 34.884 | 0.001201 | 0.02372 | 42.459 |
| EMA | 2 | 0.5 | 0.5 | 1.4086 | 0.8806 | 34.686 | 0.001230 | 0.02466 | 42.267 |
| EMA | 2 | 0.5 | 0 | 1.4129 | 0.8815 | 34.686 | 0.001199 | 0.02377 | 42.342 |
| EMA | 2 | 0.75 | 0 | 1.1287 | 0.8973 | 34.453 | 0.001199 | 0.02386 | 42.194 |
| EMA + target HFF | 2 | 0 | 0 | 1.7266 | 0.8658 | 34.901 | 0.001201 | 0.02358 | 42.503 |
| EMA | 2 | 1 | 1 | 0.8719 | 0.9329 | 34.139 | 0.001339 | 0.02760 | 41.657 |
| EMA | 2 | 1 | 0 | 0.8803 | 0.9331 | 34.145 | 0.001202 | 0.02403 | 41.986 |
| EMA | 4 | 0 | 0 | 1.6799 | 0.8268 | 34.928 | 0.001046 | 0.02220 | 42.905 |
| EMA | 4 | 0.5 | 0.5 | 1.2171 | 0.8580 | 34.600 | 0.001117 | 0.02396 | 42.498 |
| EMA | 4 | 0.5 | 0 | 1.2196 | 0.8601 | 34.601 | 0.001049 | 0.02229 | 42.666 |
| EMA | 4 | 0.75 | 0 | 0.8927 | 0.9070 | 34.232 | 0.001054 | 0.02243 | 42.382 |
| EMA | 4 | 1 | 1 | 0.7079 | 0.9985 | 33.753 | 0.001341 | 0.02936 | 41.351 |
| EMA | 4 | 1 | 0 | 0.7099 | 0.9994 | 33.761 | 0.001063 | 0.02266 | 42.001 |
| RAW | 2 | 0 | 0 | 1.7565 | 0.8656 | 34.888 | 0.001197 | 0.02367 | 42.447 |

## Recommendation and artifacts

For faithful RGBA reconstruction use four-step EMA with both noise scales zero. Relative to native, this lowers patch FID and overall alpha MAE but gives up .91 dB RGB PSNR, .13 dB composite PSNR and increases edge MAE. Overall MAE includes broad uniform areas. The corresponding mean opacity error on 64 opaque validation images is .000002 versus .000501 for native. For stronger texture, use RGB noise only. At unit RGB noise, setting the 16 alpha noise channels to zero reduces edge MAE by 23% and gains .65 composite dB at a patch FID cost of .0020. A useful compromise is four calls at .5 RGB noise, zero alpha noise. These recommendations are based on the measured tradeoffs.

Local final EMA, raw and recovery files are in `outputs/training/ayvae_qwen_v1/` with the recovery file in its RAM-backed checkpoints directory. Size-verified copies on R2 are in bucket `checkpoints` under prefixes `ayvae_qwen_v1/` and `ayvae_qwen_v1_square/`, each containing `final.safetensors`, `raw.safetensors` and `checkpoints/latest.pt`. The [gallery generator](../../scripts/analysis/ayvae_scaling/qwen_gallery.py) writes `outputs/analysis/ayvae_qwen_v1/index.html` with 16 transparent PNG comparisons on selectable backgrounds and 30 Axis crops. Per-image validation rows and Axis summaries are in the corresponding subdirectories.
