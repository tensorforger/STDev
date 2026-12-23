# Steppe 2.0 release benchmark

2026-12-21 · 1 × RTX 5090 · [Evaluation script](../../scripts/release/benchmark_ayvae_2d.py) · [Plot](../../scripts/release/cards/make_steppe_ayvae_benchmark_plot.py) · [1× translation quality](translator_release.md)

## 2× upscaling from the same AyVAE codes

The 500M one-step model with High scores 1.456 patch FID in 185.8 ms. Medium takes 115.5 ms for 1.584. The lowest patch FID is 1.364 from the 500M six-step base with High. The strongest pixel baseline on patch FID is SPAN after High at 6.108. The trade-off changes with the metric. See the PSNR column for pixel agreement.

Use the released one-step 500M weights as the default. Keep the 100M student for a lower memory budget. At 2× the preview decoder limits detail even with the largest upscaler.

| Method | Decoder | Patch FID ↓ | FID ↓ | PSNR ↑ | Median ms ↓ |
|---|---|---:|---:|---:|---:|
| 500M base · 6 steps | High | 1.364 | 1.013 | 31.22 | 719.3 |
| 500M base · 6 steps | Medium | 1.463 | 1.164 | 31.20 | 649.6 |
| 500M base · 6 steps | Low | 3.486 | 4.020 | 30.21 | 642.8 |
| 500M · 1 step | High | 1.456 | 1.072 | 31.20 | 185.8 |
| 500M · 1 step | Medium | 1.584 | 1.226 | 31.19 | 115.5 |
| 500M · 1 step | Low | 3.661 | 4.019 | 30.22 | 109.2 |
| 100M · 1 step | High | 1.522 | 1.380 | 30.97 | 104.7 |
| 100M · 1 step | Medium | 1.659 | 1.540 | 30.97 | 35.2 |
| 100M · 1 step | Low | 3.772 | 4.420 | 30.06 | 29.2 |
| 20M · 1 step | High | 2.370 | 2.185 | 30.43 | 87.0 |
| 20M · 1 step | Medium | 2.729 | 2.389 | 30.47 | 17.3 |
| 20M · 1 step | Low | 5.258 | 5.310 | 29.75 | 11.4 |
| SPAN | High | 6.108 | 2.563 | 29.62 | 23.6 |
| SPAN | Medium | 6.452 | 3.024 | 29.23 | 6.7 |
| Real-ESRGAN x2 | High | 8.340 | 7.026 | 29.48 | 47.9 |
| Real-ESRGAN x2 | Medium | 8.417 | 7.296 | 29.29 | 31.1 |
| Bicubic | High | 7.675 | 0.974 | 32.04 | 19.2 |
| Bicubic | Medium | 8.022 | 1.539 | 31.38 | 2.5 |

The source is the [Axis-V1](https://huggingface.co/datasets/refine-axis/axis-v1_1k) 1k set by refine-axis (CC BY 4.0). Use the 512² bilinear input PNGs and 1024² RGB targets in `axis_v1_1k_flux2_2x`. Only the pixels are shared with the [FLUX.2 benchmark](../flux2/comparison_benchmark.md). Encode once with the release `ayvae_2d.safetensors` and no alpha input. Every row receives those same opaque codes. For the pixel controls, decode at 512² before PyTorch bicubic interpolation (`align_corners=False`), 2xNomosUni SPAN multijpg or RealESRGAN x2plus. The Steppe models upscale the codes before decoding. Quantize predicted RGB to 8 bits for all metrics. FID uses whole images, patch FID uses 16,000 native 256² tiles. No prompts, translators, generated examples, chained passes or transparency tests enter these scores.

| Release suffix | Run | Snapshot |
|---|---|---|
| `500M_base` | `ayvae_edge_v1` | 4201 EMA |
| `500M_1step` | `ayvae_rf_v1` | 2810 EMA |
| `100M_1step` | `ayvae_dmd_100_double_v1` | 1703 EMA |
| `20M_1step` | `ayvae_dmd_20_double_v1` | 1703 EMA |

All upscalers are BF16 exports. Use null HFF, guidance 1, unit Gaussian noise and the zero-based image index for the seed. The base uses six corrected Euler steps at shift 1.25, correction 0.55. The other models use one call. This evaluates the exported ComfyUI-Steppe implementation. Earlier [compact](compact.md), [DMD](dmd.md) and [teacher](edge.md) training runs use their own seed and sampling protocols.

## Steppe 1.x and 2.0 from the same source latent

The [route benchmark](../../scripts/release/benchmark_steppe_routes.py) and [plot](../../scripts/release/cards/make_steppe_route_benchmark.py) extend the comparison to all three image encodings supported by both generations. In each table, all models start from the same CPU latent. Report the full time through any translator, one spatial doubling and the final decode to RGB. The 34 standard configurations use the one-step releases. See the separate H3 settings table for four additional runs. The source encoder and model loading stay outside the timing.

Use the same 1,000 RGB photo pairs as above. Pack the FLUX.2 encodings from the existing benchmark. Encode the bilinear RGB inputs once per space for Wan 2.1 and MiniMax-H3-Image. The H3 wrapper uses 256 px tiles. For H3, the 1.x branch runs the 200M H3 → FLUX.2 translator and a FLUX.2 upscaler. Tiny denotes TAEF2 or TAEW2.1. Small denotes the FLUX.2 small decoder. The 2.0 paths use the 100M translator for the source VAE and the AyVAE upscaler. Set the translator seed to 917. Use the image index as upscaler seed, HFF off and guidance 1. Cache the upscaled codes across decoder variants for quality only. Rerun the whole path for each timing sample.

### FLUX.2

| Steppe | Upscaler | Decoder | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | ms ↓ |
|---|---|---|---:|---:|---:|---:|
| 1.x | 20M | Tiny | 3.805 | 5.162 | 29.48 | 18.6 |
| 1.x | 200M | Tiny | 3.219 | 4.494 | 29.74 | 54.5 |
| 1.x | 20M | Small | 2.175 | 2.670 | 30.47 | 97.1 |
| 1.x | 200M | Small | 1.711 | 2.038 | 30.81 | 133.3 |
| 1.x | 20M | Full | 2.205 | 2.609 | 30.41 | 132.9 |
| 1.x | 200M | Full | 1.751 | 1.982 | 30.73 | 168.8 |
| 2.0 | 20M | Medium | 3.426 | 3.720 | 29.68 | 26.2 |
| 2.0 | 100M | Medium | 2.259 | 2.956 | 29.88 | 43.8 |
| 2.0 | 500M | Medium | 2.232 | 2.715 | 29.96 | 123.8 |
| 2.0 | 20M | High | 2.991 | 3.502 | 29.62 | 95.5 |
| 2.0 | 100M | High | 2.072 | 2.786 | 29.84 | 113.4 |
| 2.0 | 500M | High | 2.045 | 2.556 | 29.94 | 193.9 |

### Wan 2.1

| Steppe | Upscaler | Decoder | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | ms ↓ |
|---|---|---|---:|---:|---:|---:|
| 1.x | 20M | Tiny | 10.103 | 5.776 | 28.54 | 25.6 |
| 1.x | 200M | Tiny | 8.327 | 4.704 | 28.83 | 59.4 |
| 1.x | 20M | Full | 6.000 | 3.518 | 29.16 | 141.5 |
| 1.x | 200M | Full | 4.179 | 2.682 | 29.48 | 174.1 |
| 2.0 | 20M | Medium | 4.473 | 4.147 | 28.40 | 26.3 |
| 2.0 | 100M | Medium | 3.195 | 3.435 | 28.39 | 43.9 |
| 2.0 | 500M | Medium | 3.221 | 3.232 | 28.41 | 123.9 |
| 2.0 | 20M | High | 3.952 | 3.987 | 28.32 | 95.7 |
| 2.0 | 100M | High | 2.971 | 3.325 | 28.32 | 113.4 |
| 2.0 | 500M | High | 2.990 | 3.139 | 28.36 | 193.8 |

### MiniMax-H3-Image

| Steppe | Upscaler | Decoder | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | ms ↓ |
|---|---|---|---:|---:|---:|---:|
| 1.x | 20M | Tiny | 6.484 | 10.009 | 25.91 | 30.8 |
| 1.x | 200M | Tiny | 5.732 | 9.505 | 25.88 | 67.0 |
| 1.x | 20M | Small | 4.505 | 8.322 | 26.31 | 108.8 |
| 1.x | 200M | Small | 3.863 | 7.909 | 26.28 | 144.3 |
| 1.x | 20M | Full | 4.606 | 8.418 | 26.27 | 145.1 |
| 1.x | 200M | Full | 3.950 | 7.980 | 26.21 | 180.8 |
| 2.0 | 20M | Medium | 8.184 | 10.217 | 26.00 | 26.3 |
| 2.0 | 100M | Medium | 6.653 | 9.465 | 25.93 | 43.9 |
| 2.0 | 500M | Medium | 6.718 | 9.354 | 25.94 | 123.9 |
| 2.0 | 20M | High | 7.542 | 10.048 | 25.93 | 95.5 |
| 2.0 | 100M | High | 6.325 | 9.367 | 25.87 | 113.4 |
| 2.0 | 500M | High | 6.387 | 9.275 | 25.89 | 193.5 |

## H3 settings

These five tests start from the same 1,000 MiniMax-H3-Image latents as the table above. Each uses the 100M H3 → AyVAE translator, a single 2× pass with the one-step 500M upscaler and the High decoder. HFF and guidance apply only to the upscaler. The first row repeats the default setting. The other four rows are separate from the 34 configurations in the plot.

| Translation steps | HFF | Guidance | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | ms ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | Off | 1 | 6.387 | 9.275 | 25.89 | 193.5 |
| 4 | Off | 1 | 5.944 | 8.914 | 25.92 | 218.1 |
| 1 | 0.80 | 1 | 6.743 | 9.308 | 25.78 | 194.2 |
| 1 | 0.90 | 1 | 7.481 | 9.364 | 25.55 | 194.1 |
| 1 | 0.90 | 1.6 | 8.233 | 9.387 | 25.38 | 194.2 |

The four-step translator with HFF off gave the lowest patch FID in this group. For H3 at 2×, Steppe 1.x through FLUX.2 with the small decoder scored 3.863 patch FID in 144.3 ms. These numbers measure the whole enlargement path. Use the 1× comparison on the translator card to judge translation alone.

## Isolated translation latency

Use the [22 released EMA models](translator_checkpoints.csv) and the [reference quality table](translator_release.md#results). Each timing starts from a fixed CPU Gaussian tensor of the indicated shape for a 1024² source image, batch one, seed 917. Use the same input for each pair. The two outputs correspond to one model call and four corrected Euler steps at shift 1.25 with correction 0.55. Null HFF, guidance 1 and default noise. The GPU call includes CPU input and the return of 48 × 128 × 128 AyVAE codes to CPU. No encode, upscale or decode. These are **median / p95 milliseconds**.

| Source | C × H × W | One step, ms | Four steps, ms |
|---|---:|---:|---:|
| FLUX.2 | 128 × 64 × 64 | 32.61 / 32.83 | 125.49 / 126.00 |
| FLUX.1 | 16 × 128 × 128 | 32.50 / 33.09 | 125.30 / 125.59 |
| Wan 2.1 | 16 × 128 × 128 | 32.49 / 32.78 | 125.35 / 126.02 |
| Qwen-Image 2.1 | 64 × 64 × 64 | 33.20 / 34.06 | 125.52 / 126.28 |
| Ming-Image 0.2 | 16 × 128 × 128 | 33.12 / 33.35 | 125.82 / 126.50 |
| MiniMax-H3-Image | 24 × 64 × 64 | 32.45 / 32.92 | 125.31 / 126.22 |
| SDXL | 4 × 128 × 128 | 32.46 / 32.70 | 125.18 / 125.89 |
| SD 3.5 | 16 × 128 × 128 | 32.61 / 33.08 | 125.29 / 125.99 |
| SD 1.5 | 4 × 128 × 128 | 32.49 / 32.81 | 125.18 / 126.06 |
| KVAE-2D-3.0 | 32 × 128 × 128 | 32.67 / 33.09 | 125.43 / 126.06 |
| dinac3_96 | 96 × 64 × 64 | 32.57 / 33.17 | 125.19 / 125.98 |

## Reproduction

Use the Steppe 2.0.0 node package and the corresponding exported model repository trees. The evaluators read `ComfyUI-Steppe` and `Steppe2HF` next to the STDev checkout by default. The paired test also uses `Steppe-Flux.2`, `Steppe-Wan2.1` and `Steppe-H3-to-Flux.2` in the same parent directory. See the [cards guide](../../scripts/release/cards/README.md#steppe-20) for rendering commands. Run quality and timing separately. Reserve the GPU for the timed phases.

```bash
.venv/bin/python -I scripts/release/benchmark_ayvae_2d.py --phase quality
.venv/bin/python -I scripts/release/benchmark_ayvae_2d.py --phase time
.venv/bin/python -I scripts/release/benchmark_ayvae_2d.py --phase translators
.venv/bin/python -I scripts/release/benchmark_steppe_routes.py --phase quality
.venv/bin/python -I scripts/release/benchmark_steppe_routes.py --phase time
.venv/bin/python -I scripts/release/benchmark_steppe_routes.py --phase quality --h3-settings
.venv/bin/python -I scripts/release/benchmark_steppe_routes.py --phase time --h3-settings
```

Eager BF16, batch one. Each timing uses 10 warmups followed by 60 synchronized wall-clock calls. Upscaling times cover the entire path from a CPU latent to RGB on GPU, including the selected decoder. The models stay resident. Model loading, compilation, file I/O and quality metrics are outside the timed interval. Raw measurements go to `outputs/benchmarks/steppe2_release_axis/`. Existing rows are skipped and the input cache contains the encoded dataset. Use a fresh `--output-directory` after changing the weights or dataset. Add `--smoke` for an isolated eight-image test.

## 16 MP VRAM check

On 2026-12-21 the compact [hero workflow](../../scripts/release/cards/README.md#steppe-20-hero) enlarged the entire 896 × 1152 poster to 3584 × 4608 with a sampled process peak of **1,436 MiB**. The 2 GB figure on the poster refers to 20M one-step, Medium decoding, tiling and CPU offload. The comparison crops use the separate 500M base workflow with High decoding. Background generation is outside this measurement.

| Input → output | Model and decoder | Channels | Tile (px) | PyTorch cap (MiB) | NVML peak (MiB) |
|---|---|---|---:|---:|---:|
| Poster → 3584 × 4608 | 20M one-step, Medium | RGB | 192 | 1,024 | 1,436 |
| 1024² → 4096² | 20M one-step, Medium | RGB and RGBA separately | 192 | 564 | 1,266 each |
| 1024² → 4096² | 20M one-step, Medium | RGBA | 192 | 1,024 | 1,442 |
| 1024² → 4096² | 100M one-step, Medium | RGBA | 192 | 1,024 | 1,712 |
| 1024² → 4096² | 500M base, High | RGB | 256 | 3,100 | 3,736 |
| 1024² → 4096² | 500M one-step, High | RGBA | 256 | 3,100 | 3,738 |

**Scope.** The lowest repeatable allocator cap in the square test was 564 MiB. Both modes passed twice at that cap and failed at 563 MiB. The process also needs memory for the CUDA context and other allocations. These results estimate a budget on an RTX 5090. A physical 2 GB card remains untested. Architecture, drivers, display use and other processes affect headroom.

**Method.** Run ComfyUI with Steppe 2.0.0, BF16, batch one and `--disable-cuda-malloc --disable-dynamic-vram --disable-smart-memory --lowvram --preview-method none --cache-classic`. Start a fresh process for each cap. Load only the upscale workflow and unload models between cases. Sample the server PID’s GPU bytes via NVML compute process queries every 5 ms throughout encode, both 2× passes and decode. The peak includes the CUDA context and excludes other processes. Shorter spikes may go unobserved.

Use the compact poster workflow with seeds 200 and 201, guidance 1 and HFF 0.80 then 0.62. For square runs, fit `steppe_fox.png` to 1024 × 1024 with Lanczos, use seeds 132 and 133, guidance 1, HFF 0.80 then 0.70 and the default step counts. Set both encoder and decoder tiles as listed. Enable alpha at both ends for RGBA. Check the saved PNG dimensions, channel count and transparency.

For the capped tests the launcher ran the following before loading ComfyUI. Set `LIMIT_MIB` to the allocator cap. Limiting the free memory reported to the tile planner matters because it otherwise sizes outer tiles for the physical GPU. The extra 728 MiB approximates overhead in the reported total. NVML reads the actual process usage independently.

```python
import os
import torch

limit = int(os.environ["LIMIT_MIB"]) * 2**20
torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory)
real_info = torch.cuda.mem_get_info

def limited_info(dev=None):
    actual, _ = real_info(dev)
    available = max(0, limit - torch.cuda.memory_reserved(dev))
    return min(actual, available), limit + 728 * 2**20

torch.cuda.mem_get_info = limited_info
```
