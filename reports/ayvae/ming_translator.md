# Ming Image 0.2 Design to AyVAE RGBA

2026-12-19 · 8 × RTX 5090 · [Reproduction](../../docs/pipelines/ayvae.md#ming-image-02-design-to-ay-rgba)

## Training

The 102,207,872-parameter translator used the [Qwen training recipe](qwen_translator.md#training) with a fresh input convolution and linear fit from 1,024 training examples. Ming's normalized 16-channel stride-8 posterior mode is packed 2×2 at stride 16. The 3×3 ridge filter predicts 192 channels, unpacked into 32 RGB and 16 alpha channels at stride 8. The model predicts the standardized residual. The initial trunk came from the raw pre-DMD 100M Ay upscaler.

Encoding took 16m19s for 35,840 training pairs, 128 validation images and Axis. All 8,960 training layers contained visible and transparent pixels. ReLAION, 4KLSDB, curated Danbooru 2026 and PrismLayersPro used the Qwen plan. The 128 validation images matched pixel for pixel. Splits exclude identical source files, though layers could share an originating artwork. Both stages passed smoke and resume.

| Stage | Updates | Presentations | EMA validation MSE | Layers | Opaque |
|---|---:|---:|---:|---:|---:|
| Initial | 0 | 0 | 1.99914 | 2.41203 | 1.58625 |
| 45 min 1024² | 8,664 | 138,624 | .25856 | .19699 | .32014 |
| 75 min multiresolution | 16,198 | 231,312 | .25041 | .18938 | .31145 |

## Evaluation

[Axis evaluator](../../scripts/pipelines/ayvae/qwen_axis.py) with the same [evaluation protocol](qwen_translator.md#evaluation). Axis v1 1k RGB at 1024² and 64 held-out transparent Prism plus 64 opaque images, encoded from real pixels. Native reverses the packing for the Ming decoder. Translation uses Ay High. Row suffixes give weights, corrected sampler calls (shift 1.25, correction .55), and noise standard deviation with seed 0. The a0 suffix zeros initial alpha noise. Only the hff row uses measured reference HFF. Other rows use null HFF.

| Variant | Patch FID | FID | PSNR dB | Layer α MAE | Edge MAE | Composite dB | Opaque α MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| multi_ema_1_0 | 2.7609 | 0.6611 | 34.6690 | 0.001234 | 0.022877 | 42.749175 | 0.000001 |
| multi_ema_2_0 | 2.6054 | 0.5645 | 34.8263 | 0.001127 | 0.020964 | 43.219711 | 0.000001 |
| multi_ema_2_0.5 | 1.9316 | 0.5687 | 34.6382 | 0.001139 | 0.021738 | 43.032106 | 0.000001 |
| multi_ema_2_0.5_a0 | 1.9361 | 0.5701 | 34.6381 | 0.001115 | 0.020993 | 43.099296 | 0.000001 |
| multi_ema_2_0.75_a0 | 1.4089 | 0.5807 | 34.4199 | 0.001107 | 0.021087 | 42.953551 | 0.000001 |
| multi_ema_2_0_hff | 2.6203 | 0.5660 | 34.8384 | 0.001129 | 0.020893 | 43.238832 | 0.000002 |
| multi_ema_2_1 | 0.9754 | 0.6077 | 34.1295 | 0.001224 | 0.024310 | 42.452208 | 0.000001 |
| multi_ema_2_1_a0 | 0.9844 | 0.6057 | 34.1351 | 0.001105 | 0.021262 | 42.745764 | 0.000001 |
| multi_ema_4_0 | 2.4869 | 0.5375 | 34.8640 | 0.000938 | 0.019356 | 43.691478 | 0.000002 |
| multi_ema_4_0.5 | 1.5366 | 0.5509 | 34.5627 | 0.001005 | 0.020998 | 43.312934 | 0.000002 |
| multi_ema_4_0.5_a0 | 1.5392 | 0.5522 | 34.5634 | 0.000942 | 0.019452 | 43.469303 | 0.000002 |
| multi_ema_4_0.75_a0 | 0.9686 | 0.5769 | 34.2292 | 0.000947 | 0.019580 | 43.209239 | 0.000002 |
| multi_ema_4_1 | 0.6573 | 0.6352 | 33.8034 | 0.001208 | 0.025877 | 42.254347 | 0.000002 |
| multi_ema_4_1_a0 | 0.6595 | 0.6326 | 33.8078 | 0.000955 | 0.019789 | 42.859065 | 0.000002 |
| multi_raw_2_0 | 2.5688 | 0.5672 | 34.8215 | 0.001161 | 0.021028 | 43.168806 | 0.000002 |
| native | 3.5724 | 0.8608 | 34.0864 | 0.002163 | 0.023349 | 41.654668 | 0.000746 |

Use four-step zero-start EMA for fidelity. It improves both RGB reconstruction and layer metrics over native. For texture, initial RGB noise .75 with zero alpha noise lowers patch FID to .9686 while keeping PSNR above native. At unit RGB noise the patch score improves further but PSNR drops below native. Adding noise to the alpha channels also increases edge error. This comparison leaves generated Ming latents untested.

R2 bucket `checkpoints` contains `ayvae_ming_v1` and `ayvae_ming_v1_square`, each with `final.safetensors` (EMA), `raw.safetensors` and `checkpoints/latest.pt`. All six sizes verified. The [gallery script](../../scripts/analysis/ayvae_scaling/qwen_gallery.py) renders 16 layers and 30 Axis crops.
