# Multi-resolution border benchmark

Paired original high-resolution Axis-V1 photos (one per category), center fit at each target H×W.
ComfyUI native H3, FLUX.2 small decoder round-trip, released translators and spatial upscalers. RGB error units 0–255.
All tuples top / bottom / left / right. Local reference distance 32–63 px; corners excluded.

| H×W | Model | N | 4px MAE excess | 16px MAE excess | 16px blue-red bias excess | Max individual 16px MAE excess | Packed latent MAE excess (16px) |
|---|---|---:|---|---|---|---|---|
| 1024x1024 | native_h3 | 8 | +0.15 / -0.20 / -0.63 / -0.12 | -0.05 / -0.32 / -0.69 / -0.26 | +0.04 / +0.13 / +0.08 / +0.20 | +0.29 / +0.05 / +0.28 / +0.09 | — / — / — / — |
| 1024x1024 | flux_oracle | 8 | +0.10 / +0.09 / +0.11 / +0.19 | +0.04 / +0.01 / -0.05 / +0.04 | +0.16 / +0.14 / +0.23 / +0.10 | +0.15 / +0.70 / +0.28 / +0.56 | — / — / — / — |
| 1024x1024 | steppe_1step | 8 | +0.50 / +0.07 / +0.04 / +0.52 | +0.15 / -0.11 / -0.20 / +0.02 | +0.29 / +0.31 / +0.29 / +0.50 | +0.47 / +0.60 / +0.71 / +1.12 | +0.00 / -0.01 / -0.00 / +0.01 |
| 1024x1024 | steppe_base | 8 | +0.43 / +0.10 / -0.01 / +0.50 | +0.13 / -0.08 / -0.23 / +0.01 | +0.33 / +0.33 / +0.29 / +0.58 | +0.52 / +0.56 / +0.69 / +1.10 | +0.00 / -0.01 / -0.01 / +0.01 |
| 1024x1040 | native_h3 | 8 | +0.10 / -0.07 / -0.55 / -0.02 | -0.11 / -0.23 / -0.66 / -0.20 | +0.04 / +0.11 / -0.09 / +0.25 | +0.17 / +0.76 / +0.29 / +0.75 | — / — / — / — |
| 1024x1040 | flux_oracle | 8 | +0.11 / +0.18 / +0.09 / +0.16 | +0.03 / +0.05 / -0.03 / +0.04 | +0.16 / +0.15 / +0.22 / +0.09 | +0.16 / +0.69 / +0.27 / +0.61 | — / — / — / — |
| 1024x1040 | steppe_1step | 8 | +0.45 / +0.22 / +0.18 / +3.96 | +0.14 / -0.00 / -0.05 / +2.49 | +0.08 / +0.37 / +0.30 / +0.38 | +0.46 / +1.56 / +0.84 / +5.94 | -0.00 / -0.01 / +0.01 / +0.14 |
| 1024x1040 | steppe_base | 8 | +0.39 / +0.22 / +0.07 / +4.07 | +0.12 / +0.02 / -0.11 / +2.61 | +0.12 / +0.37 / +0.27 / +0.40 | +0.46 / +1.51 / +0.80 / +6.16 | -0.00 / -0.01 / +0.01 / +0.15 |
| 1040x1024 | native_h3 | 8 | +0.20 / -0.40 / -0.61 / -0.10 | -0.01 / -0.47 / -0.69 / -0.24 | +0.02 / +0.03 / +0.04 / +0.19 | +0.22 / +0.12 / +0.40 / +0.10 | — / — / — / — |
| 1040x1024 | flux_oracle | 8 | +0.12 / +0.04 / +0.10 / +0.18 | +0.04 / -0.05 / -0.07 / +0.04 | +0.19 / +0.11 / +0.22 / +0.12 | +0.15 / +0.72 / +0.28 / +0.47 | — / — / — / — |
| 1040x1024 | steppe_1step | 8 | +0.56 / +3.94 / +0.03 / +0.40 | +0.18 / +2.28 / -0.19 / +0.09 | +0.21 / -0.06 / +0.48 / +0.29 | +0.62 / +4.95 / +1.02 / +1.05 | -0.00 / +0.11 / -0.00 / -0.01 |
| 1040x1024 | steppe_base | 8 | +0.52 / +4.02 / -0.06 / +0.39 | +0.17 / +2.43 / -0.25 / +0.10 | +0.23 / -0.03 / +0.51 / +0.38 | +0.57 / +5.10 / +1.01 / +1.00 | -0.00 / +0.12 / -0.00 / -0.00 |
| 1056x1072 | native_h3 | 8 | +0.13 / -0.07 / -0.49 / -0.11 | -0.05 / -0.24 / -0.63 / -0.21 | +0.09 / +0.05 / -0.08 / +0.18 | +0.21 / +0.54 / +0.35 / +0.92 | — / — / — / — |
| 1056x1072 | flux_oracle | 8 | +0.12 / +0.18 / +0.08 / +0.16 | +0.04 / +0.04 / -0.06 / +0.03 | +0.16 / +0.11 / +0.21 / +0.09 | +0.15 / +0.70 / +0.24 / +0.57 | — / — / — / — |
| 1056x1072 | steppe_1step | 8 | +0.40 / +4.41 / +0.14 / +3.61 | +0.12 / +2.49 / -0.13 / +2.17 | -0.01 / -0.10 / -0.00 / +0.20 | +0.41 / +4.43 / +0.74 / +6.12 | -0.00 / +0.11 / -0.00 / +0.09 |
| 1056x1072 | steppe_base | 8 | +0.35 / +4.44 / +0.07 / +3.78 | +0.09 / +2.61 / -0.18 / +2.28 | +0.04 / -0.10 / -0.05 / +0.21 | +0.48 / +4.39 / +0.69 / +6.27 | -0.00 / +0.11 / -0.00 / +0.10 |
| 2032x4080 | native_h3 | 8 | -0.04 / -0.06 / -0.03 / -0.06 | -0.12 / -0.10 / -0.17 / -0.08 | +0.01 / +0.04 / -0.01 / +0.06 | +0.06 / +0.19 / +0.01 / +0.08 | — / — / — / — |
| 2032x4080 | flux_oracle | 8 | +0.16 / +0.20 / +0.12 / +0.11 | +0.04 / +0.07 / +0.01 / +0.02 | +0.00 / +0.13 / +0.12 / +0.10 | +0.19 / +0.23 / +0.16 / +0.11 | — / — / — / — |
| 2032x4080 | steppe_1step | 8 | +0.30 / +3.97 / +0.25 / +2.61 | +0.08 / +2.42 / +0.05 / +1.80 | -0.04 / -0.09 / +0.03 / +0.36 | +0.28 / +4.08 / +0.45 / +4.04 | +0.00 / +0.07 / -0.00 / +0.06 |
| 2032x4080 | steppe_base | 8 | +0.22 / +4.00 / +0.19 / +2.72 | +0.04 / +2.50 / +0.02 / +1.92 | -0.02 / -0.08 / +0.10 / +0.38 | +0.21 / +4.43 / +0.26 / +4.43 | +0.00 / +0.07 / -0.00 / +0.07 |
| 2048x4096 | native_h3 | 8 | -0.09 / -0.00 / -0.07 / -0.07 | -0.12 / -0.10 / -0.21 / -0.11 | +0.01 / +0.07 / -0.01 / +0.05 | +0.06 / +0.13 / +0.00 / +0.02 | — / — / — / — |
| 2048x4096 | flux_oracle | 8 | +0.15 / +0.20 / +0.13 / +0.11 | +0.05 / +0.07 / +0.02 / +0.01 | -0.04 / +0.15 / +0.16 / +0.10 | +0.19 / +0.24 / +0.12 / +0.09 | — / — / — / — |
| 2048x4096 | steppe_1step | 8 | +0.26 / +0.25 / +0.26 / +0.27 | +0.10 / +0.09 / +0.09 / +0.15 | -0.06 / +0.18 / +0.03 / -0.19 | +0.30 / +0.41 / +0.45 / +0.49 | +0.00 / -0.01 / +0.00 / -0.00 |
| 2048x4096 | steppe_base | 8 | +0.19 / +0.25 / +0.19 / +0.22 | +0.05 / +0.10 / +0.06 / +0.10 | -0.06 / +0.18 / +0.10 / -0.09 | +0.20 / +0.42 / +0.32 / +0.38 | +0.00 / -0.01 / +0.00 / -0.00 |
| 768x1344 | native_h3 | 8 | +0.02 / -0.37 / -0.61 / +0.13 | -0.29 / -0.47 / -0.77 / +0.05 | +0.05 / +0.26 / -0.25 / +0.11 | +0.53 / +0.07 / +0.36 / +0.62 | — / — / — / — |
| 768x1344 | flux_oracle | 8 | +0.11 / +0.14 / +0.06 / +0.26 | -0.01 / +0.03 / -0.08 / +0.11 | -0.07 / +0.11 / +0.11 / +0.06 | +0.21 / +0.68 / +0.16 / +0.36 | — / — / — / — |
| 768x1344 | steppe_1step | 8 | +0.46 / +0.04 / +0.24 / +0.46 | -0.01 / -0.16 / -0.21 / +0.16 | -0.21 / +0.25 / -0.13 / +0.39 | +1.04 / +0.38 / +0.62 / +0.85 | +0.00 / -0.01 / +0.00 / -0.00 |
| 768x1344 | steppe_base | 8 | +0.41 / +0.03 / +0.26 / +0.50 | -0.04 / -0.16 / -0.21 / +0.19 | -0.12 / +0.23 / -0.10 / +0.44 | +1.00 / +0.37 / +0.61 / +0.85 | +0.00 / -0.01 / +0.00 / -0.00 |
| 784x1360 | native_h3 | 8 | -0.06 / -0.37 / -0.62 / +0.08 | -0.28 / -0.48 / -0.74 / -0.05 | +0.04 / +0.15 / -0.25 / +0.04 | +0.46 / +0.07 / +0.35 / +0.19 | — / — / — / — |
| 784x1360 | flux_oracle | 8 | +0.08 / +0.15 / +0.02 / +0.27 | -0.01 / +0.01 / -0.12 / +0.12 | -0.11 / +0.13 / +0.10 / +0.04 | +0.23 / +0.71 / +0.13 / +0.35 | — / — / — / — |
| 784x1360 | steppe_1step | 8 | +0.34 / +4.94 / +0.12 / +4.11 | -0.02 / +2.64 / -0.15 / +2.75 | -0.24 / +0.02 / +0.07 / +0.02 | +1.08 / +4.55 / +0.61 / +4.55 | +0.01 / +0.12 / -0.00 / +0.11 |
| 784x1360 | steppe_base | 8 | +0.30 / +4.89 / +0.12 / +4.22 | -0.04 / +2.71 / -0.15 / +2.89 | -0.23 / +0.09 / +0.10 / +0.07 | +1.10 / +4.47 / +0.64 / +4.90 | +0.01 / +0.13 / -0.00 / +0.12 |
| padding_1056x1072 | replicate_br | 8 | +0.40 / +4.41 / +0.14 / +3.61 | +0.12 / +2.49 / -0.13 / +2.17 | -0.01 / -0.10 / -0.00 / +0.20 | +0.41 / +4.43 / +0.74 / +6.12 | -0.00 / +0.11 / -0.00 / +0.09 |
| padding_1056x1072 | reflect_br | 8 | +0.40 / +7.01 / +0.15 / +5.91 | +0.11 / +3.53 / -0.13 / +3.73 | -0.00 / +0.34 / -0.01 / +1.35 | +0.41 / +8.95 / +0.74 / +11.07 | -0.00 / +0.12 / -0.00 / +0.14 |
| padding_1056x1072 | replicate_tl | 8 | +5.58 / +0.18 / +4.53 / +0.50 | +3.48 / -0.03 / +2.44 / +0.15 | +1.04 / +0.20 / +0.61 / +0.16 | +9.53 / +1.16 / +4.43 / +2.49 | +0.16 / -0.01 / +0.09 / -0.00 |
| padding_1056x1072 | reflect_tl | 8 | +7.89 / +0.19 / +8.05 / +0.50 | +4.70 / -0.03 / +4.27 / +0.15 | +1.76 / +0.19 / +0.45 / +0.17 | +11.44 / +1.16 / +7.56 / +2.48 | +0.14 / -0.01 / +0.13 / -0.00 |
| padding_1056x1072 | zero_br | 8 | +0.33 / +12.09 / +0.08 / +10.61 | +0.08 / +6.13 / -0.13 / +7.22 | -0.05 / +1.96 / -0.04 / +1.67 | +0.41 / +9.77 / +0.69 / +12.31 | -0.00 / +0.33 / -0.00 / +0.37 |
| upscale_flux_1024x1024 | flux_bicubic | 8 | +0.27 / -0.08 / +0.02 / +0.24 | +0.08 / -0.23 / -0.06 / -0.02 | -0.11 / -0.14 / -0.04 / -0.25 | +0.31 / +0.12 / +0.83 / +0.82 | — / — / — / — |
| upscale_flux_1024x1024 | flux_1step | 8 | +0.40 / -0.11 / -0.02 / +0.38 | +0.15 / -0.22 / -0.15 / +0.09 | +0.05 / -0.04 / -0.07 / -0.11 | +0.55 / +0.25 / +0.71 / +0.94 | — / — / — / — |
| upscale_flux_1024x1056 | flux_bicubic | 8 | +0.20 / +0.05 / +0.20 / +0.31 | -0.02 / -0.03 / +0.01 / +0.03 | +0.00 / -0.16 / +0.06 / -0.18 | +0.31 / +1.63 / +0.64 / +1.28 | — / — / — / — |
| upscale_flux_1024x1056 | flux_1step | 8 | +0.27 / -0.02 / +0.15 / +1.75 | +0.06 / -0.06 / -0.11 / +1.09 | +0.02 / +0.08 / +0.14 / -0.01 | +0.59 / +1.54 / +0.61 / +4.09 | — / — / — / — |
| upscale_flux_1056x1024 | flux_bicubic | 8 | +0.31 / -0.24 / +0.01 / +0.37 | +0.13 / -0.40 / -0.01 / +0.13 | +0.03 / -0.08 / -0.00 / -0.22 | +0.30 / +0.08 / +0.74 / +1.16 | — / — / — / — |
| upscale_flux_1056x1024 | flux_1step | 8 | +0.35 / +0.86 / -0.10 / +0.51 | +0.17 / +0.54 / -0.12 / +0.22 | +0.09 / +0.30 / +0.10 / -0.23 | +0.56 / +3.56 / +0.64 / +1.17 | — / — / — / — |
| upscale_flux_1056x1376 | flux_bicubic | 8 | -0.07 / -0.36 / +0.23 / +0.44 | -0.20 / -0.50 / +0.02 / +0.24 | +0.00 / +0.00 / +0.01 / -0.23 | +0.32 / -0.03 / +0.46 / +0.68 | — / — / — / — |
| upscale_flux_1056x1376 | flux_1step | 8 | +0.07 / +0.97 / +0.31 / +1.85 | -0.09 / +0.57 / +0.03 / +1.23 | -0.15 / +0.31 / +0.05 / -0.23 | +0.61 / +3.63 / +0.57 / +3.93 | — / — / — / — |
| upscale_flux_2048x4096 | flux_bicubic | 8 | +0.17 / +0.14 / +0.18 / +0.28 | +0.06 / -0.01 / -0.03 / +0.13 | -0.23 / -0.05 / +0.17 / -0.14 | +0.38 / +0.33 / +0.25 / +0.52 | — / — / — / — |
| upscale_flux_2048x4096 | flux_1step | 8 | +0.23 / +0.16 / +0.32 / +0.37 | +0.13 / +0.03 / +0.09 / +0.21 | -0.37 / +0.03 / +0.11 / -0.10 | +0.72 / +0.34 / +0.41 / +1.09 | — / — / — / — |
| upscale_flux_2080x4064 | flux_bicubic | 8 | +0.63 / +0.13 / +0.23 / +0.29 | +0.22 / +0.02 / -0.00 / +0.13 | -0.24 / -0.02 / +0.15 / -0.13 | +1.04 / +0.25 / +0.24 / +0.52 | — / — / — / — |
| upscale_flux_2080x4064 | flux_1step | 8 | +0.55 / +1.21 / +0.38 / +1.41 | +0.25 / +0.99 / +0.11 / +1.04 | -0.32 / +0.10 / +0.03 / -0.18 | +0.78 / +3.24 / +0.46 / +3.03 | — / — / — / — |
| upscale_wan_1024x1024 | wan_bicubic | 8 | +0.67 / +0.32 / +0.73 / +0.31 | +0.16 / -0.14 / +0.03 / -0.13 | +0.13 / -0.13 / -0.11 / -0.06 | +0.79 / +0.36 / +1.06 / +0.82 | — / — / — / — |
| upscale_wan_1024x1024 | wan_1step | 8 | +0.65 / +0.30 / +0.84 / +0.48 | +0.12 / -0.16 / -0.05 / -0.07 | +0.12 / -0.02 / -0.12 / +0.10 | +0.63 / +0.17 / +1.17 / +0.88 | — / — / — / — |
| upscale_wan_1024x1056 | wan_bicubic | 8 | +0.62 / +0.47 / +1.05 / +0.39 | +0.06 / +0.09 / +0.19 / -0.05 | +0.07 / -0.16 / -0.06 / -0.06 | +0.77 / +2.13 / +0.99 / +1.28 | — / — / — / — |
| upscale_wan_1024x1056 | wan_1step | 8 | +0.50 / +0.42 / +1.13 / +2.21 | +0.05 / +0.08 / +0.09 / +1.45 | +0.10 / -0.03 / -0.08 / -0.82 | +0.65 / +2.06 / +1.14 / +4.18 | — / — / — / — |
| upscale_wan_1056x1024 | wan_bicubic | 8 | +0.68 / +0.06 / +0.81 / +0.57 | +0.20 / -0.35 / +0.13 / +0.10 | +0.06 / -0.16 / -0.11 / -0.09 | +0.84 / +0.04 / +1.05 / +1.13 | — / — / — / — |
| upscale_wan_1056x1024 | wan_1step | 8 | +0.53 / +1.88 / +1.01 / +0.72 | +0.14 / +1.26 / +0.12 / +0.13 | +0.12 / -0.76 / -0.15 / +0.07 | +0.54 / +3.66 / +1.41 / +1.15 | — / — / — / — |
| upscale_wan_1056x1376 | wan_bicubic | 8 | +0.29 / -0.04 / +0.98 / +0.61 | -0.13 / -0.52 / +0.20 / +0.21 | +0.00 / -0.24 / -0.06 / +0.02 | +0.77 / +0.02 / +1.86 / +0.75 | — / — / — / — |
| upscale_wan_1056x1376 | wan_1step | 8 | +0.37 / +2.04 / +1.04 / +2.36 | -0.08 / +1.31 / +0.18 / +1.51 | +0.02 / -1.14 / -0.11 / -0.61 | +0.80 / +4.15 / +1.79 / +3.43 | — / — / — / — |
| upscale_wan_2048x4096 | wan_bicubic | 8 | +0.31 / +0.32 / +0.54 / +0.33 | +0.06 / +0.04 / +0.03 / +0.06 | -0.01 / -0.19 / -0.26 / +0.12 | +0.29 / +0.47 / +0.44 / +0.25 | — / — / — / — |
| upscale_wan_2048x4096 | wan_1step | 8 | +0.26 / +0.38 / +0.62 / +0.35 | +0.03 / +0.05 / +0.07 / +0.06 | +0.03 / -0.09 / -0.13 / +0.12 | +0.22 / +0.42 / +0.41 / +0.37 | — / — / — / — |
| upscale_wan_2080x4064 | wan_bicubic | 8 | +0.72 / +0.30 / +0.56 / +0.33 | +0.21 / +0.05 / +0.04 / +0.06 | -0.04 / -0.16 / -0.28 / +0.12 | +1.04 / +0.39 / +0.37 / +0.32 | — / — / — / — |
| upscale_wan_2080x4064 | wan_1step | 8 | +0.56 / +2.13 / +0.76 / +1.60 | +0.14 / +1.67 / +0.15 / +1.08 | +0.04 / -0.68 / -0.16 / -0.22 | +0.77 / +3.49 / +0.68 / +2.80 | — / — / — / — |

## Findings (2026-12-03)

CUDA was healthy: the standard command sandbox hides NVIDIA character devices, whereas outside it both torch 2.14.1+cu130 and nvidia-smi detect the RTX 5090. No dependencies were changed.

- **Confirmed resolution-dependent defect** in the released H3 translator. 64 aligned (1024x1024, 768x1344, 2048x4096) are clean except for the tiny outermost-pixel effect already reported. Non-aligned dimensions raise the error only on the corresponding padded bottom/right side. This holds from ~1 MP to ~8 MP, both 1-step and base.
- At 1056x1072, student first 4 px MAE excess is +4.41 bottom and +3.61 right; first 16 px +2.49/+2.17, with error decaying by ~40 pixels from the edge. Native H3 and the exact same FLUX.2 small-decoder oracle remain essentially flat. Positive packed-latent error excess is present *before* decoding, so this is not just a pixel decoder artifact. Mean signed chroma is small on these non-aligned samples: the error is not solely a uniform color cast.
- At 2048x4096 (8.39 MP), student 16px excess is +0.09 bottom/+0.15 right; 2032x4080 (8.29 MP), +2.42/+1.80. Large size is not the determining factor.
- **Padding intervention:** same 1056x1072 source latents and target, moved the padding from bottom/right to top/left before translation, then cropped the corresponding target latent. The error moved to top/left. Replicate BR: 16px excess (+0.12,+2.49,-0.13,+2.17); replicate TL: (+3.48,-0.03,+2.44,+0.15). Placement changes the noise's spatial phase as well, but this side-specific transfer across eight photos is strong evidence for the padded boundary. Reflection BR increases bottom/right excess to +3.53/+3.73, raw-zero BR +6.13/+7.22. Simply changing pad mode is not a fix.
- **Both upscalers have the same issue** on non-64-aligned *output* resolutions. Released 200M one-step models, null hff, guidance 1, bilinear anti-aliased LR, full native VAE, paired decode+bicubic control. At 1056x1376, FLUX.2 first-16-pixel excess bottom/right +0.57/+1.23 vs bicubic -0.50/+0.24; Wan +1.31/+1.51 vs -0.52/+0.21. At 2080x4064 (8.45 MP), Flux +0.99/+1.04 and Wan +1.67/+1.08, while aligned 2048x4096 is approximately flat. This overturns the apparent clean upscaler result at 1024 squares alone.
- Practical workaround: choose dimensions divisible by 64 for H3 translation and target dimensions divisible by 64 for 2x upscaling (source divisible by 32). To fix generally, investigate mask-aware partial windows and boundary convolution behavior or training with inference-style padding on varied shapes; no production changes made. Pixel-space padding and cropping post-decode is another possible workaround, not benchmarked here.

## Artifacts and reproducibility

- `outputs/analysis/border_multires/overview.png`: side-by-side resolution summary for the translator and two upscalers.
- Each resolution subdirectory contains average signed RGB and MAE maps in NPZ, per-image profiles, plotted maps and edge curves, manifest and first two example images. Latent profiles are saved for translation and padding ablation.
- Full benchmark: 8 photos × 8 resolutions × 4 paths for H3, 8 × 6 × 2 paths per upscaler, 8 × 5 padding variants.
- Run (from ComfyUI directory, with GPU access):
  - `./.venv/bin/python ~/ML/STDev/scripts/analysis/border_errors/benchmark_border_multires.py --limit 8 --base`
  - `./.venv/bin/python ~/ML/STDev/scripts/analysis/border_errors/benchmark_translator_padding.py`
  - `./.venv/bin/python ~/ML/STDev/scripts/analysis/border_errors/benchmark_upscaler_border_multires.py --limit 8`
- Summarize from STDev: `MPLCONFIGDIR=/tmp/mpl-border .venv/bin/python scripts/analysis/border_errors/summarize_border_multires.py`.
