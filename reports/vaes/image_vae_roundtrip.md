# Image VAE roundtrip on Axis v1 1k · 2026-12-15 · one RTX 5090

All image VAEs of `src/stdev/vaes/` in one evaluation pipeline: our three AyVAE decoders, the FLUX.2 full, small and
tiny decoders, KVAE-2D-3.0, SD 3.5, FLUX.1, SDXL, Ming-Image 0.2, Wan 2.1 (image mode), Qwen-Image 2.1 (official and
texture-fix decoder) and MiniMax-H3-Image. Every row ran in the same process, with the same code and the same settings.

## Setup

- Set: the 1,000 ordered 1024² ground truths of `axis_v1_1k_flux2_2x`. Encode, then decode; bf16 weights,
  deterministic latents (posterior mode / mean), no HFF and no sampling noise. Reconstructions are clamped and rounded
  to bytes.
- RGBA VAEs (AyVAE, Ming, Qwen-Image 2.1) get an opaque alpha channel of ones and are scored on RGB. AyVAE uses the
  STDev V1 bf16 bundles, the same weights as the AyVAE-2D release file `ayvae_2d.safetensors` (R2 `vae_rgb_v1`,
  `vae_alpha_v1`, `vae_wit_v1`, `vae_preview_v1`).
- Metrics:
  - Patch FID uses all 16,000 non-overlapping 256² tiles (main metric). FID is computed on whole images.
  - PSNR and per-pixel ΔE00 are image means.
  - LPIPS uses AlexNet on the full 1024² image.
  - Color shift is the ΔE00 between 32×32 px block means. It measures low-frequency tone and colour error and is
    insensitive to lost detail.
- Time and memory:
  - Batch 1 at 1024², eager, with each wrapper as it ships. Latency is the mean of 10 synchronized calls after 3
    warmups.
  - Peak is the CUDA allocation above the loaded weights. Weights cover the encoder and the decoder.
  - The H3 wrapper runs the released diffusers 256 px tiling for both encode and decode.
  - The AyVAE wrapper runs both encoders (RGB and opacity) on every encode. It is the plain STDev wrapper, not the
    tiled ComfyUI-Steppe implementation.
- Code: [evaluator](../../scripts/benchmarks/vae_roundtrip.py) (`--vae all --speed`), [plot and table](../../scripts/analysis/vae_roundtrip/plot.py), [release card](../../scripts/release/cards/make_ayvae_benchmark_plot.py) (AyVAE-2D `assets/ayvae_benchmark_plot`).
  Results: `outputs/benchmarks/vae_roundtrip_axis_v1_1k_suite/` (`<vae>/{metrics,per_image}.json`, the first 32
  reconstructions, `summary.md`, `patch_fid_vs_time.png`, `run.log`). One evaluation per row, about 65 minutes in total.

## Results

Sorted by patch FID. Reference: FLUX.2 full, 0.715 (the upscaler benchmarks' oracle).

| VAE | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | LPIPS ↓ | ΔE00 ↓ | Color shift ↓ | Encode ms ↓ | Decode ms ↓ | Encode peak MiB ↓ | Decode peak MiB ↓ | Weights MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AyVAE high (teacher) | 0.295 | 0.185 | 38.44 | 0.0084 | 1.330 | 0.109 | 63.1 | 150.2 | 1,061 | 1,676 | 326 |
| AyVAE medium (WiT) | 0.474 | 0.415 | 37.14 | 0.0115 | 1.501 | 0.168 | 63.0 | 6.3 | 1,052 | 261 | 152 |
| FLUX.1 | 0.580 | 0.374 | 34.81 | 0.0164 | 1.747 | 0.383 | 64.4 | 121.1 | 1,542 | 2,434 | 160 |
| FLUX.2 small decoder | 0.681 | 0.780 | 36.53 | 0.0127 | 1.628 | 0.437 | 64.6 | 85.6 | 1,542 | 1,829 | 119 |
| FLUX.2 | 0.715 | 0.715 | 36.57 | 0.0125 | 1.577 | 0.414 | 64.5 | 121.0 | 1,542 | 2,438 | 160 |
| SD 3.5 | 1.012 | 0.659 | 32.77 | 0.0240 | 2.099 | 0.650 | 70.5 | 125.0 | 1,542 | 2,434 | 160 |
| Qwen-Image 2.1 texture-fix | 1.067 | 0.549 | 35.56 | 0.0183 | 1.580 | 0.193 | 50.5 | 202.2 | 2,338 | 6,719 | 644 |
| KVAE-2D-3.0 | 1.701 | 0.931 | 37.33 | 0.0191 | 1.407 | 0.364 | 72.5 | 178.7 | 2,534 | 3,207 | 163 |
| SDXL | 1.736 | 3.609 | 30.52 | 0.0537 | 2.623 | 0.470 | 64.5 | 121.1 | 1,542 | 2,434 | 160 |
| FLUX.2 tiny (TAEF2) | 1.977 | 2.932 | 32.58 | 0.0344 | 2.298 | 1.049 | 8.2 | 9.7 | 646 | 641 | 5 |
| Wan 2.1 | 2.297 | 0.690 | 34.32 | 0.0293 | 1.845 | 0.262 | 81.1 | 131.4 | 2,705 | 4,231 | 242 |
| Qwen-Image 2.1 | 2.440 | 0.596 | 35.84 | 0.0311 | 1.649 | 0.239 | 50.5 | 202.2 | 2,338 | 6,719 | 644 |
| MiniMax-H3-Image | 2.469 | 4.366 | 29.78 | 0.0615 | 2.917 | 0.672 | 305.0 | 122.2 | 339 | 36 | 1,458 |
| AyVAE low (preview) | 2.887 | 3.654 | 32.31 | 0.0439 | 2.404 | 0.521 | 63.0 | 0.4 | 1,052 | 61 | 134 |
| Ming-Image 0.2 | 3.572 | 0.860 | 34.09 | 0.0434 | 1.953 | 0.547 | 81.2 | 131.6 | 2,725 | 4,230 | 242 |

Plot: `outputs/benchmarks/vae_roundtrip_axis_v1_1k_suite/patch_fid_vs_time.png`. It plots patch FID against decode
time and against encode + decode time, both on log scales.

## Reproduction of earlier numbers

Every row with an earlier Axis v1 1k number reproduced it:
- FLUX.2 0.715, small decoder 0.681 and KVAE 1.701 ([production references](production.md#2026-12-14--reference-reproduction));
- AyVAE teacher 0.2948, WiT 0.4744 and preview 2.8873 ([decoder comparison](production.md#2026-12-14--which-decoder-to-use));
- Qwen-Image 2.1 texture-fix 1.07 and official 2.44 ([AR04](../../research/ar04_qwen_image_2_1/log.md));
- H3 2.47 / fid 4.37 ([AR06](../../research/ar06_h3_translator/log.md));
- Ming 3.57 ([AR05](../../research/ar05_ming_image/log.md)).

The Wan 2.1 oracle of 1.30 in [AR02](../../research/ar02_wan2_1/log.md) used another set (`axis_v1_1k_wan_2x`), so it
is not comparable with 2.30 here.

## Findings

- **AyVAE high is the best VAE on every quality metric.**
  - Patch FID 0.295 is −59% vs FLUX.2 (0.715) and −49% vs the best third-party VAE, FLUX.1 (0.580).
  - FID 0.185 and LPIPS 0.0084 are also the best; FLUX.2 has 0.0125 LPIPS.
  - PSNR 38.44 dB is +1.1 dB over KVAE (37.33), the most faithful third-party VAE, and +1.9 dB over FLUX.2.
  - Color shift 0.109 is the lowest. The next are WiT 0.168 and Qwen texture-fix 0.193; FLUX.2 has 0.414.
- **AyVAE medium is second on quality and the fastest full-quality decoder.**
  - Patch FID 0.474 / PSNR 37.14 beats every third-party VAE.
  - Decode takes 6.3 ms with a 261 MiB peak. FLUX.2 takes 121 ms / 2,438 MiB (19× slower) and the small decoder
    85.6 ms / 1,829 MiB.
  - The only other decoder under 10 ms is TAEF2 (9.7 ms), which scores 1.977.
- **AyVAE low decodes in 0.4 ms.** Its patch FID 2.887 is in the range of Wan 2.1, Qwen-Image 2.1 and H3 (2.30-2.47),
  which decode 300× slower. Its FID 3.654 is worse than theirs: it is a preview decoder.
- **Encoding is not faster.**
  - AyVAE encoding takes 63 ms, the same as the FLUX-family encoders (64-70 ms), because both encoders run. Its peak
    is 1,052 MiB vs 1,542 MiB for FLUX.2.
  - Only TAEF2 (8.2 ms) and Qwen-Image 2.1 (50.5 ms) encode faster.
- **Third-party notes.**
  - FLUX.1 has a lower patch FID than FLUX.2 (0.580 vs 0.715) and a
    slightly lower color shift (0.383 vs 0.414), but a lower PSNR (34.81 vs 36.57 dB).
  - SDXL, H3 and TAEF2 have the largest global FID (2.9-4.4).
  - TAEF2 has by far the largest color shift (1.049).
  - Qwen-Image 2.1 is the most memory-hungry decoder (6.7 GiB peak at 1024²). The texture-fix decoder halves its patch
    FID at the same cost.
- **Speed caveats.**
  - The H3 times are the released diffusers path. AR06 measured 40 ms for a batched-tile decode, and history 24 a 4.7×
    faster encoder; neither is in the wrapper.
  - The AyVAE teacher decode here (150 ms) is faster than the 197.71 ms of the production report's timing code. Both
    use eager bf16 at batch 1, but the code differs.
  - No row is compiled.
