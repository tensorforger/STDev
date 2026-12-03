# KVAE-2D-3.0 vs FLUX.2 VAE: roundtrip quality

Setup: 1000 Axis-V1 images at 1024 px (`data/benchmarks/axis_v1_1k_flux2_2x/ground_truth`), encode (posterior mode) -> decode, bf16, PNG quantization, RTX 5090, batch 1 eager speed. FID statistics are the cached ones of the upscaler benchmarks, so the FLUX.2 row equals the `oracle` row (0.71). Script: `scripts/benchmarks/vae_roundtrip.py`; results: `outputs/benchmarks/vae_roundtrip_axis_v1_1k/<vae>/`. Wrapper: `src/stdev/vaes/kvae_image_3_0_vae.py` (vendored model `kvae_image_model.py`, per channel statistics from 100 4klsdb crops, raw global std 0.90).

| VAE | patch_fid | fid | PSNR | ΔE00 | enc ms / MiB | dec ms / MiB |
|---|---|---|---|---|---|---|
| FLUX.2 | **0.715** | **0.715** | 36.57 | 1.577 | 73 / 1542 | **136 / 2438** |
| KVAE-2D-3.0 | 1.701 | 0.931 | **37.33** | **1.407** | 72 / 2535 | 178 / 3207 |

- KVAE is more faithful (+0.76 dB PSNR, -11% ΔE00, -20% MSE) but its decodes are statistically further from real photo texture: patch FID is 2.4x worse (not inspected visually; saved samples in `images/`).
- Decode is 31% slower and uses 32% more VRAM (global single head bottleneck attention at 128x128 latents).
- Vendored model matches the official code to ~1e-3 (fp32).
