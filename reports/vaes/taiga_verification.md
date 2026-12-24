# Taiga · decoder measurements

2026-12-24 · [Taiga v1 selections](taiga.md) · [Protocol](../../research/ar12_taiga/instruction.md) · [Rebuild these tables](../../docs/pipelines/taiga.md#rebuild-the-dashboard-without-weights-or-images)

The six checkpoints and samplers were fixed before the reserved
set was decoded. Use Axis for comparisons made during model
selection. Use the reserved set to check the decisions on a
second population of photos. All quality comparisons are against
the native decoder on the same inputs. The last section lists
checkpoint variants and hashes. Large frames use the corrected
partial windows in the runtime.

| Source | High | Medium | Low |
|---|---|---|---|
| H3 | 0188 EMA, 2 calls, shift 2/3, correction 0.66, noise 1 | 0194 raw, 1 fixed call, noise 1 | 0192 EMA, direct |
| FLUX.2 | 0189 raw, 3 calls, shift 5/6, correction 0.4, noise 0.75 | 0191 raw, 3 calls, shift 5/6, correction 0.55, noise 0.3 | 0193 raw, direct |

Each decoder receives the frozen native encoder’s clean posterior mean. Use 1,000 images per set, 1024² RGB, no HFF, seed 917. Each image contributes 16 patches of 256². Paired differences subtract the corresponding stock score. The local patch FID standard error treats each image as one observation at fixed weights and seed. It excludes model selection and training randomness.

LPIPS uses AlexNet. ΔE00 measures the CIEDE2000 color difference after averaging RGB into a 32 × 32 grid. Lower is better for both.

## Quality and latency on Axis v1 1k

All rows here use CUDA graphs. Compare each reference's scored graph with the corresponding timings from the same shuffled blocks as Taiga. Latency is the median of 155 synchronized batch-one calls on one RTX 5090 per encoder. Both tiny references are by madebyollin. The paired checks below use the original eager stock outputs. BF16 rounding can shift patch FID slightly.

| Encoder | Decoder | Patch FID ↓ | Median ms ↓ | p95 ms | Whole FID ↓ | PSNR ↑ |
|---|---|---:|---:|---:|---:|---:|
| MiniMax-H3-Image | Stock | 2.4689 | 45.870 | 46.458 | 4.3671 | 29.785 |
| MiniMax-H3-Image | TAEH3 | 14.8231 | 5.698 | 5.901 | 11.5203 | 28.010 |
| MiniMax-H3-Image | Taiga High | 1.0694 | 95.479 | 96.434 | 2.5842 | 30.969 |
| MiniMax-H3-Image | Taiga Medium | 1.1572 | 23.163 | 23.538 | 2.5319 | 31.002 |
| MiniMax-H3-Image | Taiga Low | 4.5290 | 0.230 | 0.236 | 6.6692 | 28.569 |
| FLUX.2 | Stock | 0.7128 | 173.186 | 173.433 | 0.7159 | 36.566 |
| FLUX.2 | BFL Small | 0.6802 | 120.177 | 120.364 | 0.7813 | 36.534 |
| FLUX.2 | TAEF2 | 2.2523 | 7.161 | 7.308 | 3.6215 | 32.872 |
| FLUX.2 | Taiga High | 0.3444 | 316.209 | 316.792 | 0.6475 | 36.974 |
| FLUX.2 | Taiga Medium | 0.3675 | 113.397 | 113.776 | 0.7993 | 36.763 |
| FLUX.2 | Taiga Low | 4.0099 | 0.146 | 0.155 | 7.2354 | 30.195 |

## Paired comparisons on Axis v1 1k

This is the selection benchmark. Reconstructions from the deployed BF16 graphs were checked against the original sweep.

| Decoder | Patch FID ↓ | Δ ± SE | Whole FID ↓ | PSNR ↑ | Δ dB | LPIPS ↓ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image stock | 2.4689 | — | 4.3671 | 29.785 | — | 0.0615 | 0.672 |
| MiniMax-H3-Image High | 1.0694 | -1.3996 ± 0.0525 | 2.5842 | 30.969 | +1.185 | 0.0428 | 0.458 |
| MiniMax-H3-Image Medium | 1.1572 | -1.3118 ± 0.0513 | 2.5319 | 31.002 | +1.217 | 0.0436 | 0.428 |
| MiniMax-H3-Image Low | 4.5290 | +2.0601 ± 0.1288 | 6.6692 | 28.569 | -1.215 | 0.0948 | 0.828 |
| FLUX.2 stock | 0.7140 | — | 0.7155 | 36.566 | — | 0.0125 | 0.414 |
| FLUX.2 High | 0.3444 | -0.3696 ± 0.0132 | 0.6475 | 36.974 | +0.408 | 0.0118 | 0.400 |
| FLUX.2 Medium | 0.3675 | -0.3466 ± 0.0134 | 0.7993 | 36.763 | +0.198 | 0.0126 | 0.424 |
| FLUX.2 Low | 4.0099 | +3.2958 ± 0.1025 | 7.2354 | 30.195 | -6.371 | 0.0685 | 0.948 |

## Reserved 4KLSDB photographs

The same frozen choices and native references on separate photos held back until selection. A different image population changes the absolute FID scale.

| Decoder | Patch FID ↓ | Δ ± SE | Whole FID ↓ | PSNR ↑ | Δ dB | LPIPS ↓ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image stock | 2.2168 | — | 4.5104 | 29.552 | — | 0.0596 | 0.656 |
| MiniMax-H3-Image High | 0.9677 | -1.2491 ± 0.0281 | 2.5078 | 30.570 | +1.018 | 0.0414 | 0.442 |
| MiniMax-H3-Image Medium | 1.0499 | -1.1669 ± 0.0276 | 2.4457 | 30.640 | +1.089 | 0.0418 | 0.401 |
| MiniMax-H3-Image Low | 3.1144 | +0.8975 ± 0.0654 | 6.2118 | 28.763 | -0.788 | 0.0859 | 0.801 |
| FLUX.2 stock | 0.7659 | — | 0.6379 | 35.567 | — | 0.0138 | 0.369 |
| FLUX.2 High | 0.3612 | -0.4048 ± 0.0094 | 0.5716 | 35.935 | +0.368 | 0.0131 | 0.359 |
| FLUX.2 Medium | 0.3799 | -0.3860 ± 0.0094 | 0.6956 | 35.796 | +0.229 | 0.0137 | 0.386 |
| FLUX.2 Low | 3.2159 | +2.4499 ± 0.0653 | 6.1459 | 30.331 | -5.236 | 0.0641 | 0.904 |

## What the next effort buys

Compare the larger effort with the preceding one on the same native means at seed 917. Added time uses the two median Axis latencies. A negative patch FID or LPIPS change is better. A positive PSNR change is better. The final two columns count images with lower LPIPS in the smoothest and most textured fifths of the original images.

| Encoder | Set | Change | Added ms | Δ patch FID ± SE | Δ dB | Δ LPIPS × 1,000 | Lower LPIPS | Smooth | Textured |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image | Axis | Low → Medium | +22.93 | -3.3719 ± 0.1278 | +2.433 | -51.133 | 100.0% | 100.0% | 100.0% |
| MiniMax-H3-Image | Axis | Medium → High | +72.32 | -0.0878 ± 0.0094 | -0.032 | -0.789 | 75.7% | 70.0% | 77.5% |
| MiniMax-H3-Image | Reserved | Low → Medium | +22.93 | -2.0644 ± 0.0677 | +1.877 | -44.116 | 100.0% | 100.0% | 100.0% |
| MiniMax-H3-Image | Reserved | Medium → High | +72.32 | -0.0822 ± 0.0065 | -0.070 | -0.451 | 62.8% | 51.5% | 90.0% |
| FLUX.2 | Axis | Low → Medium | +113.25 | -3.6424 ± 0.1044 | +6.569 | -55.983 | 100.0% | 100.0% | 100.0% |
| FLUX.2 | Axis | Medium → High | +202.81 | -0.0231 ± 0.0026 | +0.210 | -0.739 | 96.2% | 91.5% | 95.0% |
| FLUX.2 | Reserved | Low → Medium | +113.25 | -2.8359 ± 0.0664 | +5.464 | -50.322 | 100.0% | 100.0% | 100.0% |
| FLUX.2 | Reserved | Medium → High | +202.81 | -0.0188 ± 0.0019 | +0.140 | -0.659 | 99.5% | 100.0% | 99.0% |

## Batch-one latency on RTX 5090

Five shuffled blocks of 31 timed calls per method on one card per encoder. Medians and 95th percentiles use all 155 synchronized CUDA graph calls. Inference includes input copy, sampling where applicable and independent RGB output. Speedups use the corresponding captured stock decoder.

| Decoder | Median ms | p95 ms | Block medians ms | Speedup |
|---|---:|---:|---:|---:|
| MiniMax-H3-Image stock | 45.870 | 46.458 | 45.003–46.437 | 1.00× |
| MiniMax-H3-Image High | 95.479 | 96.434 | 93.576–96.384 | 0.48× |
| MiniMax-H3-Image Medium | 23.163 | 23.538 | 22.776–23.495 | 1.98× |
| MiniMax-H3-Image Low | 0.230 | 0.236 | 0.228–0.231 | 199.51× |
| FLUX.2 stock | 173.186 | 173.433 | 172.331–173.394 | 1.00× |
| FLUX.2 High | 316.209 | 316.792 | 315.561–316.646 | 0.55× |
| FLUX.2 Medium | 113.397 | 113.776 | 111.389–113.689 | 1.53× |
| FLUX.2 Low | 0.146 | 0.155 | 0.145–0.147 | 1182.67× |

## Sensitivity to decoder noise

Each column is an independent pass over all 1,000 images. Direct decoders have no noise input and need one pass. The seeds control texture noise, while encoder means and trained weights stay fixed.

| Decoder | Set | Patch FID 917 | Patch FID 6129 | Patch FID 9337 | Range |
|---|---|---:|---:|---:|---:|
| MiniMax-H3-Image High | Axis | 1.0694 | 1.0683 | 1.0683 | 0.0010 |
| MiniMax-H3-Image High | Reserved | 0.9677 | 0.9671 | 0.9669 | 0.0008 |
| MiniMax-H3-Image Medium | Axis | 1.1572 | 1.1566 | 1.1614 | 0.0049 |
| MiniMax-H3-Image Medium | Reserved | 1.0499 | 1.0535 | 1.0524 | 0.0035 |
| MiniMax-H3-Image Low | Axis | 4.5290 | — | — | — |
| MiniMax-H3-Image Low | Reserved | 3.1144 | — | — | — |
| FLUX.2 High | Axis | 0.3444 | 0.3446 | 0.3441 | 0.0005 |
| FLUX.2 High | Reserved | 0.3612 | 0.3618 | 0.3607 | 0.0011 |
| FLUX.2 Medium | Axis | 0.3675 | 0.3679 | 0.3678 | 0.0005 |
| FLUX.2 Medium | Reserved | 0.3799 | 0.3804 | 0.3805 | 0.0006 |
| FLUX.2 Low | Axis | 4.0099 | — | — | — |
| FLUX.2 Low | Reserved | 3.2159 | — | — | — |

### Pixel variation across three passes

Compare all three pairs of outputs for each stochastic decoder. Report pooled root mean squared changes in byte levels for individual RGB values and 32 × 32 block means. The fifths use the weakest and strongest luminance edges in the original images. The noise share estimates the fraction of squared error to the original that varies with decoder noise. It divides sample variance across seeds by the three-pass mean squared error. The paired standard error covers images at these fixed seeds. Direct decoders have no sampling step.

| Decoder | Set | RMS to original | RMS between seeds | Smoothest fifth | Most textured fifth | Block RMS between seeds | Noise share |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image High | Axis | 10.469 | 4.308 | 1.429 | 7.543 | 0.366 | 8.46 ± 0.09% |
| MiniMax-H3-Image High | Reserved | 9.754 | 4.205 | 2.189 | 6.935 | 0.383 | 9.29 ± 0.08% |
| MiniMax-H3-Image Medium | Axis | 10.390 | 3.454 | 1.236 | 6.006 | 0.169 | 5.52 ± 0.08% |
| MiniMax-H3-Image Medium | Reserved | 9.657 | 3.319 | 1.807 | 5.382 | 0.161 | 5.91 ± 0.06% |
| FLUX.2 High | Axis | 5.042 | 0.724 | 0.415 | 1.147 | 0.112 | 1.03 ± 0.01% |
| FLUX.2 High | Reserved | 4.918 | 0.741 | 0.527 | 1.071 | 0.107 | 1.14 ± 0.02% |
| FLUX.2 Medium | Axis | 5.134 | 0.491 | 0.329 | 0.717 | 0.076 | 0.46 ± 0.01% |
| FLUX.2 Medium | Reserved | 4.992 | 0.495 | 0.383 | 0.670 | 0.075 | 0.49 ± 0.01% |

## Large images with 512-pixel tile centers

All large-frame measurements below use the current runtime. High and Medium mask the final partial attention windows. Low has no such windows.

The 4K test uses 16 real images in two orientations. Error is the mean absolute difference from a full-frame decode with identical noise, in 8-bit levels before clipping. Edge error compares the change in that difference across tile boundaries with adjacent-pixel differences across the full image.

The 8K stress test assembles four 4K latent maps. The 8K time and memory refer to whichever orientation used more memory. Peak allocated GPU memory includes weights and input. Extra memory excludes them. CPU output and host buffers are outside these counts.

| Decoder | 4K s | Peak MiB | Extra MiB | Error | Edge / all | 8K s | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image High | 1.181 | 685 | 349 | 0.1911 | 0.2445 / 0.2465 | 4.774 | 904 | 560 |
| MiniMax-H3-Image Medium | 0.432 | 390 | 196 | 0.1537 | 0.2008 / 0.1986 | 1.679 | 937 | 734 |
| MiniMax-H3-Image Low | 0.049 | 78 | 41 | 0.0099 | 0.0164 / 0.0162 | 0.178 | 210 | 164 |
| FLUX.2 High | 4.090 | 1465 | 349 | 0.0974 | 0.1421 / 0.1437 | 16.290 | 2239 | 1076 |
| FLUX.2 Medium | 1.443 | 698 | 349 | 0.1251 | 0.1740 / 0.1761 | 5.768 | 997 | 601 |
| FLUX.2 Low | 0.042 | 96 | 48 | 0.0001 | 0.0003 / 0.0002 | 0.201 | 286 | 190 |

## Reconstruction on the 16 real 4K photographs

Compare tiled Taiga with native H3 tiles and full-frame FLUX.2 on the same clean posterior means. Average PSNR per photograph after clipping and before byte rounding. Use BF16, no HFF, and seed 917 plus the photo index for stochastic Taiga. Uncertainty is the paired standard error over these 16 photos.

| Decoder | Stock dB | Taiga dB | Δ dB ± SE | Higher PSNR |
|---|---:|---:|---:|---:|
| MiniMax-H3-Image High | 30.153 | 30.572 | +0.419 ± 0.090 | 14/16 |
| MiniMax-H3-Image Medium | 30.153 | 30.624 | +0.471 ± 0.084 | 15/16 |
| MiniMax-H3-Image Low | 30.153 | 29.465 | -0.688 ± 0.107 | 0/16 |
| FLUX.2 High | 36.394 | 36.663 | +0.269 ± 0.073 | 14/16 |
| FLUX.2 Medium | 36.394 | 36.587 | +0.193 ± 0.067 | 12/16 |
| FLUX.2 Low | 36.394 | 31.715 | -4.679 ± 0.441 | 0/16 |

## Keep the image and sampler state in CPU RAM

These measurements use the same weights, one 4K landscape photograph and an 8K mosaic. Peak memory includes the model. Extra memory counts additional GPU allocations during the call. The input and assembled output live on CPU. As in the tiled test above, the stochastic models use pinned host buffers and groups of two blocks. Prepare matched texture noise before timing. Warm up once, then take the median time and highest memory usage over two calls. Error is measured against the matching full-frame 4K reconstruction.

| Model | 4K s | Peak MiB | Extra MiB | 4K MAE | 4K max | 8K s | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image High | 1.433 | 673.7 | 341.3 | 0.1964 | 13.95 | 6.030 | 673.7 | 341.3 |
| MiniMax-H3-Image Medium | 0.633 | 357.6 | 165.9 | 0.1492 | 5.10 | 2.759 | 357.6 | 165.9 |
| MiniMax-H3-Image Low | 0.052 | 42.5 | 8.6 | 0.0103 | 1.49 | 0.222 | 42.5 | 8.6 |
| FLUX.2 High | 4.474 | 1441.4 | 341.3 | 0.1008 | 6.97 | 18.820 | 1441.4 | 341.3 |
| FLUX.2 Medium | 1.768 | 674.3 | 341.3 | 0.1279 | 10.15 | 7.395 | 674.3 | 341.3 |
| FLUX.2 Low | 0.048 | 40.5 | 7.7 | 0.0001 | 1.00 | 0.181 | 40.5 | 7.7 |

## Deployed weights

| Decoder | Trial and checkpoint | Parameters M | Sampler | Noise scale | File MiB |
|---|---|---:|---|---:|---:|
| MiniMax-H3-Image High | 0188 · ema | 152.75 | 2 calls, shift 0.6666666666666666, correction 0.66 | 1 | 291.40 |
| MiniMax-H3-Image Medium | 0194 · model | 82.51 | fixed RF readout | 1 | 157.42 |
| MiniMax-H3-Image Low | 0192 · ema | 1.01 | direct | 0 | 1.94 |
| FLUX.2 High | 0189 · model | 553.22 | 3 calls, shift 0.8333333333333334, correction 0.4 | 0.75 | 1055.26 |
| FLUX.2 Medium | 0191 · model | 153.03 | 3 calls, shift 0.8333333333333334, correction 0.55 | 0.3 | 291.94 |
| FLUX.2 Low | 0193 · model | 0.46 | direct | 0 | 0.89 |

`taiga_h3_v1_high_bf16.safetensors`  
SHA-256 `df4ab2cf4d8b980d5196795dffc9ee0907c4352dc4e0d1c4223ad7b7ffd7fd03`

`taiga_h3_v1_medium_bf16.safetensors`  
SHA-256 `54efa2c543eb44b2e926f13917441fe4d5a3f9900cb0e4e6e0d76b1873e550da`

`taiga_h3_v1_low_bf16.safetensors`  
SHA-256 `3bfafdec33b962d832eacd1a021825851dfb71fa17f88037b4ba8f9bc67b501b`

`taiga_flux_v1_high_bf16.safetensors`  
SHA-256 `9df755ce861a0114f4636f4a0f19baf7dd047c86d875b42cebadd474f6f51cd4`

`taiga_flux_v1_medium_bf16.safetensors`  
SHA-256 `6df77ce01f1333d8278328aa7556c2063406ca22f3d241d3f4d4790db382fee3`

`taiga_flux_v1_low_bf16.safetensors`  
SHA-256 `75e46b20ce1d632e30e23e5c9f0652e93fa87ec891521db15493d1af34d421c6`
