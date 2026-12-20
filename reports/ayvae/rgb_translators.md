# Compact AyVAE RGB translators

2026-12-19 · 8 × RTX 5090 · [Reproduction](../../docs/pipelines/ayvae.md#compact-rgb-translator-series) · [Launcher](../../scripts/pipelines/ayvae/translator_series.py)

## Training

The first four sources used 45 minutes of 1024² transfer and 75 minutes of multiresolution training. The last four used 22.5 and 37.5 minutes. Encoding, smoke, resume, backup and evaluation took the total from 12 hours of timed training to 15h18m elapsed. Each source finished evaluation before the next started. Every run started from the pre-DMD 100M Ay upscaler with the RGB output retained and a fresh packed source convolution. The 3×3 stride-16 ridge fit uses 1,024 aligned training pairs. Its 128 output channels unpack to 32 at stride 8. All runs use the [Qwen recipe](qwen_translator.md#training) with the source-dependent channel count, RGB output and the stated time budgets. The 300 and 200 update warmups are unchanged. The four-source plan has 35,840 training pairs and 128 validation images. Prism layers are composited on random solid backgrounds shared by the source and target. EMA validation is fixed-noise velocity MSE relative to each model's own standardized residual.

KVAE exhausted memory in full attention during encoding. Splitting large query grids into 4,096-query chunks while retaining all keys and values allowed the original buckets to run. Completed shards were reused. KVAE validation fell from 1.831 to .401 after ten minutes and still improved through refinement.

| Source | R2 prefix | Square steps | Images seen | MSE | Multi steps | Images seen | MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Wan 2.1 image | `ayvae_wan21_v1` | 8,667 | 138,672 | 0.32610 | 16,154 | 230,616 | 0.31730 |
| MiniMax-H3-Image | `ayvae_h3image_v1` | 8,696 | 139,136 | 0.49687 | 16,200 | 231,328 | 0.48849 |
| SDXL | `ayvae_sdxl_v1` | 8,708 | 139,328 | 0.41980 | 16,211 | 231,536 | 0.41305 |
| FLUX.1 | `ayvae_flux1_v1` | 8,704 | 139,264 | 0.28943 | 16,170 | 230,888 | 0.27537 |
| SD 1.5 | `ayvae_sd15_v1` | 4,345 | 69,520 | 0.42946 | 8,092 | 115,448 | 0.42245 |
| SD 3.5 | `ayvae_sd35_v1` | 4,349 | 69,584 | 0.33139 | 8,091 | 115,432 | 0.32059 |
| KVAE 3.0 2D | `ayvae_kvae30_v1` | 4,341 | 69,456 | 0.36312 | 8,080 | 115,320 | 0.34579 |
| dinac3_96 | `ayvae_dinac3_v1` | 4,338 | 69,408 | 0.51041 | 8,062 | 115,064 | 0.49364 |

R2 bucket `checkpoints` has raw and EMA (`raw.safetensors`, `final.safetensors`) plus `checkpoints/latest.pt` under each prefix and its `_square` sibling. All 48 sizes verified. The local raw and EMA exports include calibration. Temporary training arrays and intermediate recovery snapshots were reclaimed. [Gallery script](../../scripts/analysis/ayvae_scaling/translator_gallery.py) compares 30 Axis crops per model using the Ming gallery's ground-truth crops.

## Evaluation

[Axis v1 1k](../../scripts/pipelines/ayvae/qwen_axis.py), 1024² RGB, posterior modes or deterministic encoding of real images. Native uses the matching VAE. Translation uses Ay High RGB and the corrected flow sampler with shift 1.25, correction .55, null HFF and seed 0 across eight noise slots. The suffixes identify weights, calls, and initial noise standard deviation. Evaluation seconds include quality metrics and crop saving with concurrent jobs. They measure throughput of the benchmark, not isolated batch-one latency. See the [native timing suite](../vaes/image_vae_roundtrip.md) and [compact timing study](flux_translator.md) for batch-one estimates.

H3 four-step unit noise beats native across all three metrics. KVAE two-call zero start is already close to four calls. Wan and SD 3.5 benefit from tuning the noise scale when local texture is important. Native SDXL, FLUX.1 and dinac3 retain the advantage on both FID metrics. The series did not test Medium decoding, more than four calls, self-distillation or generated latents.

### Wan 2.1 image

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 2.2961 | 0.6871 | 34.324 | 178.5 |
| multi_ema_1_0 | 2.7043 | 0.5902 | 34.345 | 167.1 |
| multi_ema_2_0 | 2.4496 | 0.5182 | 34.453 | 222.1 |
| multi_raw_2_0 | 2.4213 | 0.5168 | 34.447 | 221.0 |
| multi_ema_4_0 | 2.3343 | 0.5016 | 34.470 | 305.4 |
| multi_raw_4_0 | 2.3088 | 0.5027 | 34.460 | 322.0 |
| multi_ema_4_0.5 | 1.3742 | 0.5036 | 34.161 | 318.0 |
| multi_ema_4_1 | 0.6431 | 0.5760 | 33.415 | 305.9 |

### MiniMax-H3-Image

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 2.4785 | 4.3721 | 29.779 | 330.4 |
| multi_ema_1_0 | 9.0242 | 3.9283 | 31.188 | 167.1 |
| multi_ema_2_0 | 9.7648 | 3.4562 | 31.427 | 221.7 |
| multi_raw_2_0 | 9.7286 | 3.4781 | 31.425 | 220.7 |
| multi_ema_4_0 | 9.4820 | 3.3999 | 31.456 | 305.3 |
| multi_raw_4_0 | 9.4347 | 3.4073 | 31.454 | 321.7 |
| multi_ema_4_0.5 | 5.1017 | 3.2097 | 31.100 | 318.1 |
| multi_ema_4_1 | 1.5881 | 3.0931 | 29.948 | 305.5 |

### SDXL

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 1.7371 | 3.5984 | 30.519 | 166.8 |
| multi_ema_1_0 | 13.0780 | 6.1000 | 30.255 | 166.8 |
| multi_ema_2_0 | 13.9719 | 5.4144 | 30.515 | 221.1 |
| multi_raw_2_0 | 14.0233 | 5.4166 | 30.496 | 220.3 |
| multi_ema_4_0 | 14.1500 | 5.3489 | 30.549 | 305.4 |
| multi_raw_4_0 | 14.1739 | 5.3574 | 30.533 | 321.9 |
| multi_ema_4_0.5 | 7.3882 | 4.8417 | 30.204 | 317.6 |
| multi_ema_4_1 | 2.0324 | 4.2859 | 29.105 | 305.2 |

### FLUX.1

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 0.5778 | 0.3734 | 34.810 | 167.0 |
| multi_ema_1_0 | 1.3707 | 0.6649 | 35.158 | 167.5 |
| multi_ema_2_0 | 1.3477 | 0.5817 | 35.323 | 222.3 |
| multi_raw_2_0 | 1.3754 | 0.5856 | 35.311 | 220.7 |
| multi_ema_4_0 | 1.3226 | 0.5372 | 35.377 | 305.6 |
| multi_raw_4_0 | 1.3521 | 0.5417 | 35.362 | 322.8 |
| multi_ema_4_0.5 | 1.0368 | 0.5578 | 35.080 | 318.4 |
| multi_ema_4_1 | 0.6913 | 0.6432 | 34.323 | 306.0 |

### SD 1.5

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 2.5694 | 5.6103 | 28.992 | 166.9 |
| multi_ema_1_0 | 17.2698 | 7.4906 | 29.663 | 167.2 |
| multi_ema_2_0 | 16.2856 | 6.6224 | 29.857 | 222.1 |
| multi_raw_2_0 | 16.2992 | 6.6019 | 29.890 | 220.8 |
| multi_ema_4_0 | 15.5375 | 6.3970 | 29.767 | 305.6 |
| multi_raw_4_0 | 15.5735 | 6.3683 | 29.820 | 322.0 |
| multi_ema_4_0.5 | 7.3425 | 5.9323 | 29.568 | 318.7 |
| multi_ema_4_1 | 2.1338 | 5.6144 | 28.497 | 305.7 |

### SD 3.5

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 1.0085 | 0.6596 | 32.768 | 167.0 |
| multi_ema_1_0 | 2.1358 | 0.7243 | 34.619 | 167.1 |
| multi_ema_2_0 | 2.1386 | 0.6524 | 34.756 | 221.8 |
| multi_raw_2_0 | 2.1761 | 0.6547 | 34.762 | 220.1 |
| multi_ema_4_0 | 2.0861 | 0.6169 | 34.778 | 305.5 |
| multi_raw_4_0 | 2.1169 | 0.6203 | 34.783 | 321.3 |
| multi_ema_4_0.5 | 1.3692 | 0.6343 | 34.468 | 318.1 |
| multi_ema_4_1 | 0.7279 | 0.7450 | 33.681 | 306.1 |

### KVAE 3.0 2D

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 1.6984 | 0.9288 | 37.328 | 233.8 |
| multi_ema_1_0 | 0.5145 | 0.9352 | 36.893 | 167.5 |
| multi_ema_2_0 | 0.4830 | 0.8669 | 36.989 | 222.4 |
| multi_raw_2_0 | 0.4899 | 0.8699 | 36.988 | 220.9 |
| multi_ema_4_0 | 0.4794 | 0.8538 | 36.996 | 306.4 |
| multi_raw_4_0 | 0.4863 | 0.8574 | 36.996 | 322.4 |
| multi_ema_4_0.5 | 0.4864 | 0.9225 | 36.859 | 319.0 |
| multi_ema_4_1 | 0.5160 | 1.1586 | 36.439 | 306.6 |

### dinac3_96

| Variant | Patch FID ↓ | FID ↓ | PSNR dB ↑ | Evaluation s |
|---|---:|---:|---:|---:|
| native | 0.6835 | 0.9049 | 33.730 | 104.9 |
| multi_ema_1_0 | 3.2518 | 2.4451 | 31.854 | 167.5 |
| multi_ema_2_0 | 3.0653 | 2.3117 | 32.068 | 222.3 |
| multi_raw_2_0 | 3.0779 | 2.3203 | 32.084 | 220.6 |
| multi_ema_4_0 | 3.0606 | 2.2828 | 32.086 | 306.0 |
| multi_raw_4_0 | 3.0766 | 2.2878 | 32.097 | 321.5 |
| multi_ema_4_0.5 | 1.9705 | 2.4065 | 31.659 | 318.0 |
| multi_ema_4_1 | 1.1357 | 2.9199 | 30.571 | 306.2 |
