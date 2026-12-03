# Border error benchmark

Axis-V1 1k, 1024×1024. Re-scored existing decoded benchmark PNGs against their exact paired ground truth (no new inference: CUDA unavailable). H3 paths are the December 1 ComfyUI release benchmark, including FLUX.2 small decoder for Steppe. Flux oracle is a 32-image subset with full decoder, not a matched small-decoder control.

RGB errors are in 8-bit units. Strips exclude 64 px at corners; baseline is distance 32–63 px from the same side. Interior is not a fair baseline due to centered subjects. Positive excess means worse error than nearby content. All tuples are top/bottom/left/right.

| Model | N | MAE excess first 4 px | MAE excess first 16 px | % images with 16px excess >5 |
|---|---:|---|---|---|
| flux_decode_bicubic | 1000 | 0.28 / 0.24 / 0.29 / 0.31 | 0.02 / -0.06 / 0.03 / 0.01 | 0.20 / 0.60 / 0.10 / 0.10 |
| flux_oracle_subset | 32 | 0.23 / 0.10 / 0.10 / 0.21 | 0.12 / -0.07 / -0.06 / 0.06 | 0.00 / 0.00 / 0.00 / 0.00 |
| flux_ours_base_30_steps_200m | 1000 | 0.27 / 0.30 / 0.37 / 0.34 | 0.04 / -0.02 / 0.07 / 0.02 | 0.10 / 0.70 / 0.00 / 0.30 |
| flux_ours_distilled_1_step_200m | 1000 | 0.26 / 0.30 / 0.36 / 0.33 | 0.03 / -0.02 / 0.07 / 0.02 | 0.10 / 0.70 / 0.00 / 0.30 |
| flux_ours_distilled_1_step_20m | 1000 | 0.27 / 0.32 / 0.37 / 0.35 | 0.04 / -0.01 / 0.08 / 0.04 | 0.10 / 0.70 / 0.00 / 0.30 |
| h3_h3 | 1000 | -0.21 / -0.43 / -0.24 / -0.28 | -0.27 / -0.44 / -0.30 / -0.34 | 0.10 / 0.70 / 0.00 / 0.00 |
| h3_ostris | 1000 | 0.22 / 0.10 / 0.20 / 0.18 | -0.02 / -0.09 / -0.03 / -0.04 | 0.10 / 0.70 / 0.00 / 0.20 |
| h3_p_h3 | 1000 | 0.19 / 0.14 / 0.20 / 0.21 | -0.02 / -0.07 / 0.00 / -0.03 | 0.10 / 0.70 / 0.00 / 0.10 |
| h3_steppe_1step | 1000 | 0.39 / 0.22 / 0.32 / 0.51 | 0.09 / -0.01 / 0.11 / 0.11 | 0.10 / 0.70 / 0.10 / 0.30 |
| h3_steppe_base | 1000 | 0.38 / 0.23 / 0.31 / 0.52 | 0.09 / -0.00 / 0.11 / 0.12 | 0.10 / 0.70 / 0.10 / 0.30 |
| wan_decode_bicubic | 1000 | 0.52 / 0.62 / 0.84 / 0.36 | -0.01 / -0.05 / 0.11 / -0.11 | 0.50 / 1.10 / 0.20 / 0.50 |
| wan_ours_base_20_steps | 1000 | 0.40 / 0.60 / 0.87 / 0.37 | -0.04 / -0.03 / 0.12 / -0.10 | 0.20 / 1.20 / 0.50 / 0.50 |
| wan_ours_distilled_1_step_200m | 1000 | 0.40 / 0.59 / 0.87 / 0.36 | -0.04 / -0.04 / 0.12 / -0.10 | 0.20 / 1.20 / 0.50 / 0.40 |
| wan_ours_distilled_1_step_20m | 1000 | 0.46 / 0.61 / 0.93 / 0.37 | -0.02 / -0.02 / 0.15 / -0.09 | 0.40 / 1.20 / 0.60 / 0.40 |

## Signed color shift

Mean signed RGB in first 16 px minus same-side 32–63 px band (positive = brighter channel).

| Model | Top RGB | Bottom RGB | Left RGB | Right RGB |
|---|---|---|---|---|
| flux_decode_bicubic | -0.03 / +0.00 / +0.05 | -0.06 / -0.02 / -0.21 | -0.05 / +0.11 / -0.06 | +0.25 / +0.13 / -0.04 |
| flux_oracle_subset | -0.04 / +0.04 / -0.14 | -0.09 / +0.02 / -0.21 | -0.15 / +0.08 / -0.16 | +0.20 / +0.12 / +0.02 |
| flux_ours_base_30_steps_200m | +0.04 / +0.01 / +0.04 | -0.08 / +0.04 / -0.11 | -0.08 / +0.04 / -0.08 | +0.26 / +0.12 / +0.05 |
| flux_ours_distilled_1_step_200m | +0.02 / -0.01 / +0.02 | -0.01 / +0.08 / -0.07 | -0.06 / +0.07 / -0.07 | +0.30 / +0.16 / +0.09 |
| flux_ours_distilled_1_step_20m | +0.06 / +0.03 / +0.07 | -0.02 / +0.08 / -0.06 | -0.06 / +0.07 / -0.04 | +0.32 / +0.18 / +0.11 |
| h3_h3 | -0.09 / -0.06 / -0.10 | -0.19 / -0.10 / -0.11 | -0.13 / -0.15 / -0.08 | -0.16 / -0.12 / -0.01 |
| h3_ostris | -0.01 / +0.01 / -0.06 | -0.01 / +0.05 / +0.08 | -0.12 / -0.12 / -0.03 | -0.10 / -0.05 / -0.01 |
| h3_p_h3 | +0.08 / +0.03 / -0.02 | +0.17 / +0.15 / +0.15 | +0.02 / +0.04 / +0.10 | +0.03 / +0.05 / +0.01 |
| h3_steppe_1step | -0.16 / -0.13 / +0.04 | -0.33 / -0.14 / -0.02 | +0.08 / +0.19 / +0.43 | -0.14 / +0.16 / +0.42 |
| h3_steppe_base | -0.23 / -0.17 / +0.08 | -0.30 / -0.14 / -0.03 | +0.08 / +0.19 / +0.42 | -0.24 / +0.09 / +0.43 |
| wan_decode_bicubic | -0.04 / -0.13 / -0.10 | +0.04 / -0.19 / -0.08 | -0.15 / -0.21 / -0.37 | -0.08 / -0.21 / -0.12 |
| wan_ours_base_20_steps | -0.03 / -0.00 / -0.04 | -0.05 / -0.16 / -0.02 | +0.03 / +0.03 / -0.14 | -0.01 / -0.07 / +0.03 |
| wan_ours_distilled_1_step_200m | -0.05 / -0.02 / -0.06 | -0.06 / -0.18 / -0.05 | -0.00 / -0.01 / -0.18 | -0.00 / -0.08 / +0.03 |
| wan_ours_distilled_1_step_20m | -0.05 / -0.02 / -0.07 | -0.04 / -0.19 / -0.06 | -0.04 / -0.05 / -0.23 | +0.01 / -0.05 / +0.04 |

## Artifacts

- `outputs/analysis/border_errors/`: full-resolution average MAE, MSE, signed RGB arrays (NPZ), per-image edge profiles, numeric JSON summaries, heatmaps and edge profile plots.
- Reproduce: `MPLCONFIGDIR=/tmp/mpl-border .venv/bin/python scripts/analysis/border_errors/benchmark_border_errors.py`, then `.venv/bin/python scripts/analysis/border_errors/summarize_border_errors.py`.

## Findings

- H3 translator has a reproducible narrow edge penalty, especially the rightmost 4 px (+0.51 MAE, ~10% over nearby content) and a cyan/blue color bias. At the outermost right column mean RGB difference vs ground truth is (-1.01, +1.05, +1.60) for the student; in the first 16 px it is (-0.03, +0.49, +1.26). The extra blue-minus-red bias relative to the nearby band is +0.56 in the first 16 px. Both teacher and student track one another closely, so distillation is not the likely cause.
- Bottom absolute error is higher than top, but this holds for all baselines; controlling for nearby content, the translator has only +0.22 MAE in the outer 4 pixels and essentially zero 16 px excess. 7/1000 images have bottom 16 px excess >5, exactly the same count as the native H3 and P-H3 baselines. This statistic is not a localized glitch detector.
- Visually inspected five paired edge crops (0292, 0982, 0235 bottom; 0210, 0562 right), selected among high translator vs native H3 edge-excess differences. Ordinary reconstruction differences dominate; no obvious wide corrupted band. Sheet: `outputs/analysis/border_errors/h3_worst_edge_examples.png`.
- FLUX.2 and Wan upscalers also have a narrow outer edge error; their penalties closely follow decode+bicubic controls. FLUX.2 has opposite, slightly warmer right-edge bias; Wan has modest left edge excess, also present in bicubic. No evidence of an additional substantial upscaler-specific border defect on these samples.
- The full FLUX.2 oracle subset shows a narrow edge error even without translation. It does not establish the small decoder's contribution to the translator effect. Small-decoder oracle and predicted-vs-target latent maps are needed to isolate the cause.

## Untested resolution-dependent mechanism

All evaluated images are 1024 squares (window-aligned). The public `steppe/translation.py` pads H3 latent height and width on bottom/right only via replicate padding to a multiple of four (64 image pixels), samples on that grid, then crops the translated latent before decoding. Non-aligned resolutions can therefore put the physical bottom/right edge inside a network window and provide synthetic replicated context unlike the aligned benchmark. The upscaler sampling path also pads bottom/right. This is a plausible explanation for intermittent reports, not evidence that padding causes the artifact.

Next GPU experiment: encode matched image crops at 1024, 1040, 1056 and 1072 pixels on one axis (also rectangular and larger sizes). Compare the exact same-image FLUX.2 small-decoder oracle, native H3, base/student translations; capture predecode latent error strips. Run current replicate-pad/crop against reflection padding and decoding before cropping (with matched noise where possible). Separate image-size effects from padding phase, and collect low-frequency signed/chroma error and local tail statistics. Fresh inference is blocked here because CUDA devices are absent.

## Follow-up

The GPU was available outside the sandbox. Fresh multi-resolution benchmarks and padding-direction ablation confirmed the non-aligned boundary defect in H3 and both upscalers. See [multi-resolution border benchmark](border_multires.md).
