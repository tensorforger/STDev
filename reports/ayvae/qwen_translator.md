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

## 2026-12-19 · Speed and patch FID on Qwen Image 2.1

**Two calls, Medium decoder and RGB noise scale .5** are a useful starting point. On Axis v1 1k this gives 1.6131 patch FID against 2.4413 native, with median batch-one latency of 78.4 ms against 221.2 ms. One call with Medium and zero noise reaches 43.2 ms and 2.1008. These are inference configurations of the existing final EMA. Neither requires distillation. Native retains better whole-image FID, RGB PSNR, alpha edge MAE and composite PSNR than every tested translated configuration. The lower mean alpha error on the translator includes the large uniform regions. Use native for edge-sensitive compositing when quality matters more than latency.

[Reproduction](../../docs/pipelines/ayvae.md#qwen-image-21-paired-speed-and-quality-checks) · [Timing](../../scripts/analysis/ayvae_scaling/qwen_speed.py) · [Evaluation](../../scripts/pipelines/ayvae/qwen_axis.py)

Two waves of eight independent GPUs used the evaluation protocol above with BF16 channels-last translation, null HFF and zero alpha noise. Unmarked rows use Ay High or native Qwen. Medium uses the WiT joint decoder. The numeric suffix after the call count is RGB noise scale. The first wave reused eight Gaussian draws with seed 0. Fresh rows use a draw per image with seed 917 and channels-last native convolution weights for the corresponding reference. That layout slowed native, so the isolated test kept the default native layout. Axis and 64 held-out transparent layers were re-evaluated for every row. No generated latents were evaluated.

All latencies cover normalized GPU-resident codes through 1024² straight RGBA, including the translator and decoder, excluding encoder, loading and transfers. The paired columns are medians of 20 synchronized alternating calls per path after five warmups on the same RTX 5090. Isolated medians and p95 come from one GPU running configurations in randomized order on identical inputs, eight warmups then 32 calls per configuration. The measured set comprises 16 Axis images and 16 held-out examples including eight transparent layers. Timings include noise generation. Use isolated results for speed comparisons because concurrent timings varied across GPUs.

| Path | Patch FID ↓ | FID ↓ | PSNR ↑ | Alpha MAE ↓ | Edge MAE ↓ | Composite dB ↑ | Paired native ms | Paired path ms | Isolated ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| multi_ema_1_0 | 1.7923 | 0.9626 | 34.688 | 0.001338 | 0.025771 | 41.866 | 215.0 | 198.2 | 207.1 | 207.4 |
| multi_ema_1_0.5_a0_medium_fresh | 2.0999 | 1.1682 | 34.527 | 0.001433 | 0.027731 | 41.382 | 232.8 | 41.4 | — | — |
| multi_ema_1_0_medium | 2.1008 | 1.1699 | 34.520 | 0.001444 | 0.027814 | 41.330 | 218.9 | 43.2 | 43.2 | 43.3 |
| multi_ema_1_1_a0_medium_fresh | 2.1025 | 1.1672 | 34.521 | 0.001421 | 0.027631 | 41.466 | 236.5 | 43.1 | — | — |
| multi_ema_2_0.5_a0_medium | 1.6089 | 1.0711 | 34.481 | 0.001569 | 0.026319 | 41.711 | 216.9 | 77.5 | — | — |
| multi_ema_2_0.5_a0_medium_fresh | 1.6131 | 1.0655 | 34.481 | 0.001569 | 0.026339 | 41.704 | 231.6 | 74.7 | 78.4 | 78.6 |
| multi_ema_2_0.75_a0_medium_fresh | 1.3229 | 1.0780 | 34.254 | 0.001570 | 0.026398 | 41.572 | 234.6 | 77.8 | 78.4 | 78.6 |
| multi_ema_2_0_medium | 1.9607 | 1.0672 | 34.680 | 0.001568 | 0.026304 | 41.810 | 214.7 | 74.7 | 78.3 | 78.5 |
| multi_ema_2_1_a0_medium_fresh | 1.0786 | 1.1004 | 33.964 | 0.001570 | 0.026535 | 41.384 | 236.1 | 78.6 | 78.4 | 78.6 |
| multi_ema_3_0_medium | 1.8987 | 1.0278 | 34.709 | 0.001290 | 0.024773 | 42.176 | 217.0 | 112.1 | 113.6 | 113.7 |
| multi_ema_4_0.5_a0_medium | 1.4104 | 1.0343 | 34.394 | 0.001279 | 0.024793 | 42.034 | 214.1 | 141.0 | 148.9 | 149.2 |
| multi_ema_4_0.75_a0_medium_fresh | 1.0856 | 1.0687 | 34.042 | 0.001288 | 0.024967 | 41.775 | 234.2 | 147.8 | — | — |
| multi_ema_4_0_medium | 1.9100 | 1.0180 | 34.714 | 0.001274 | 0.024716 | 42.239 | 218.6 | 148.6 | 148.9 | 149.1 |
| multi_ema_4_1_a0_medium_fresh | 0.9134 | 1.1532 | 33.603 | 0.001302 | 0.025216 | 41.433 | 231.6 | 141.8 | 148.8 | 149.1 |
| native | 2.4413 | 0.5956 | 35.837 | 0.005069 | 0.019103 | 43.032 | 219.5 | 219.6 | 221.2 | 221.5 |
| native_fresh | 2.4409 | 0.5948 | 35.837 | 0.005069 | 0.019103 | 43.032 | 238.4 | 238.9 | — | — |

## 2026-12-19 · Ten-minute RF self-distillation

[Reproduction](../../docs/pipelines/ayvae.md#qwen-four-step-to-one-step-self-distillation) · [Trainer](../../scripts/pipelines/ayvae/qwen_rf.py)

The four-call EMA generated 2,048 training targets (542 Prism layers) and 128 held-out targets in 86 seconds on eight RTX 5090s. Each target pairs a standardized residual endpoint with a fixed RGB Gaussian start of standard deviation 1, zero initial alpha noise and null HFF. Source codes matched all retained validation slices exactly. The same EMA initialized the one-step student. All weights trained at sigma 1 with velocity MSE, global batch 16, AdamW, gradient clipping at 1, 75 updates of warmup to .0001, cosine decay after 25% of time to .000005 and EMA .98.

Training took 600.1 s including validation for 1,956 updates and 15.28 mean passes. Held-out EMA endpoint MSE from minute 0 through minute 10 at two-minute intervals was .09808, .01762, .01544, .01443, .01363, .01333. Generation, the smoke test, exports and full Axis evaluation were separate.

Axis v1 1k 1024², null HFF, corrected sampling and fresh Gaussian protocol above. The translator and student use the same seed and zero initial alpha noise. Layer scores use the 64 Prism holdouts. Median batch-one ms include decoding in parallel jobs, with each timing measured locally on the GPU running that configuration.

| Path | RGB noise | Patch FID ↓ | FID ↓ | PSNR ↑ | Alpha MAE ↓ | Edge MAE ↓ | Composite dB ↑ | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | — | 2.4413 | 0.5956 | 35.837 | 0.005069 | 0.019103 | 43.032 | 219.6 |
| Original EMA 1× Medium | 0.5 | 2.0999 | 1.1682 | 34.527 | 0.001433 | 0.027731 | 41.382 | 41.4 |
| Original EMA 1× Medium | 1 | 2.1025 | 1.1672 | 34.521 | 0.001421 | 0.027631 | 41.466 | 43.1 |
| Original EMA 4× Medium | 1 | 0.9134 | 1.1532 | 33.603 | 0.001302 | 0.025216 | 41.433 | 141.8 |
| RF EMA 1× High | 0.5 | 1.2848 | 0.9592 | 34.478 | 0.001186 | 0.024686 | 42.062 | 200.3 |
| RF EMA 1× Medium | 0.5 | 1.4870 | 1.1485 | 34.288 | 0.001381 | 0.026964 | 41.508 | 44.0 |
| RF EMA 1× Medium | 0.75 | 1.1533 | 1.1638 | 33.958 | 0.001388 | 0.027062 | 41.320 | 41.9 |
| RF EMA 1× Medium | 0 | 1.9845 | 1.1504 | 34.590 | 0.001378 | 0.026912 | 41.665 | 41.6 |
| RF EMA 1× High | 1 | 0.7650 | 1.0633 | 33.685 | 0.001193 | 0.024977 | 41.542 | 214.2 |
| RF EMA 1× Medium | 1 | 0.9723 | 1.2232 | 33.540 | 0.001400 | 0.027238 | 41.055 | 43.6 |
| RF RAW 1× Medium | 0.5 | 1.4876 | 1.1504 | 34.287 | 0.001379 | 0.026987 | 41.512 | 44.9 |
| RF RAW 1× Medium | 1 | 0.9717 | 1.2249 | 33.537 | 0.001399 | 0.027258 | 41.056 | 43.6 |

At unit noise, the one-step EMA recovers 95% of the original one-to-four-step patch FID improvement, with worse whole-image FID and PSNR than the original one-step setting. At .5 noise the one-step EMA improves patch FID, whole FID and layer edge error with a .24 dB RGB PSNR cost relative to the matched original. Use .5 for balance and 1 for the strongest texture effect. Native still wins on whole FID, PSNR and edge MAE. R2 size checks passed for `checkpoints/ayvae_qwen_v1_rf4/{final,raw}.safetensors`. The comparison gallery is `rf4.html` in the speed directory.
