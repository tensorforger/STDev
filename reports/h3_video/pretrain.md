# MiniMax-H3 video upscaler pretrain, 1,000-clip AR8 benchmark

2026-12-06. Final s259m snapshot at step 105,670 from `h3_video_pretrain_1gpu_v1`.

Use the final raw weights for this setting. Raw scored better than EMA on all eleven quality metrics.
Relative to the AR8 handoff, raw reduced patch FID by 28.0%, FVD by 30.4% and high-motion FVD by
28.0%. Trilinear retained a 0.82 dB PSNR advantage and lower low-resolution color error.

## Canonical joint upscale

Each input is 22 clean frames at 256×256 and 12 fps. The target is 39 frames at 512×512 and 24 fps.
Both weights used 30 Euler steps, shift 2, noise scale 1 and null HFF. All rows use the same 1,000 held-out
vk-50k clips. The four reference rows come from the [AR8 research report](ar08_research.md).

| Weights or reference | Patch FID ↓ | FVD ↓ | Motion FVD ↓ | Frame FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Final raw | 6.62 | 29.50 | 125.10 | 8.61 | 25.71 | 22.24 | 3.28 |
| Final EMA | 6.79 | 29.83 | 129.05 | 8.90 | 25.65 | 22.66 | 3.33 |
| AR8 handoff, run_0016 raw | 9.19 | 42.4 | 173.8 | 10.59 | 25.12 | 26.5 | 3.56 |
| AR8 square-set best, run_0018 raw | 8.72 | 41.0 | 166.7 | 10.16 | 25.20 | 25.9 | 3.51 |
| Decode input and trilinearly upscale | 13.81 | 96.9 | 317.5 | 13.98 | 26.53 | 15.1 | 2.68 |
| Oracle, decode target latents | 1.40 | 3.1 | 12.7 | 2.41 | 33.10 | 4.2 | 1.64 |

| Weights | Latent MSE ↓ | Temporal MSE ↓ (×10⁴) | Motion PSNR ↑ (dB) | Motion temporal MSE ↓ (×10⁴) |
|---|---:|---:|---:|---:|
| Final raw | 0.15631 | 47.785 | 21.42 | 136.538 |
| Final EMA | 0.16379 | 47.869 | 21.38 | 136.972 |

The research evaluator compared full-VAE bf16 tiled decodes to the original RGB targets, with 39,000 frames
and 156,000 native 256-pixel patches. FVD uses StyleGAN-V I3D on all 1,000 videos. The motion subset comprises
the 200 clips with the largest mean absolute frame difference in the ground truth. The seed-8 selection and
43-frame windows follow AR8. Each four-clip sampling batch uses seed 0. The manifest digest is `ccb10219ce0a7e70877c0aa24620d54245d19295708954a3bc80a7da74d6dd13`.

## Run and inference costs

Training used one RTX 5090 for 24.00 hours and a second RTX 5090 for online
encoding and visual checks. The trainer processed 7,142,797,312 target tokens across
395,438 sampled windows. The 259M model trained on three modes, multiple resolutions and
clean and corrupted inputs. This evaluation covers the clean square joint-upscale setting.
[Single-trainer recipe](../../research/questions/q001_h3_video_single_trainer.md)

| Weights | One forward mean (ms) | One forward p95 (ms) | 30-step p95 (ms) | Eager peak (MiB) | Quality pass (min) |
|---|---:|---:|---:|---:|---:|
| Final raw | 35.4 | 35.6 | 1060 | 1406 | 64.7 |
| Final EMA | 34.3 | 34.3 | 1028 | 1406 | 63.0 |

Wall timings use batch one on an RTX 5090 with compiled transformer blocks and exclude the VAE. Peak allocated
memory includes the production model weights. The quality pass includes full VAE decoding and all metrics.

The verified final checkpoint is `s3://checkpoints/h3_video_pretrain_1gpu_v1/checkpoint_000105670.pt`.
The [production benchmark command](../../docs/pipelines/h3_video.md) writes
`outputs/training/h3_video_pretrain_1gpu_v1/evaluations/final_000105670/vk50k_1k_h3_video/{raw,ema}/`. Each directory contains
`metrics.json` and the first ten generated videos. The matching ground-truth videos are in
`outputs/benchmarks/vk50k_1k_h3_video/ground_truth/videos/`.

Both the dedicated one-step student and the timestep-conditioned student were initialized from these final raw weights. Their benchmarks use the same 1,000 clips, so the quality and latency measurements can be compared directly. [Student results and checkpoints](rf_distillation.md)
