# AyVAE translator release pairs

2026-12-20 · 8 × RTX 5090 · [Reproduction](../../docs/pipelines/ayvae.md#compact-four-step-and-one-step-release-pairs) · [Trainer](../../scripts/pipelines/ayvae/qwen_rf.py) · [Batch evaluation](../../scripts/pipelines/ayvae/translator_release.py)

[Checkpoint manifest and SHA-256](translator_checkpoints.csv) · [Full-precision Axis results](translator_metrics.csv) · [Restore on a fresh machine](../../docs/pipelines/ayvae.md#restoring-the-2026-12-20-translator-candidates)

## Scope

There are 11 compact four-call bases and 11 separate one-call students. All reported translations use the final EMA. The FLUX.2 base is the compact production model. Wan uses single-frame image mode. Ming and Qwen use RGBA. Each student starts from its own teacher's weights. The [Qwen pilot](qwen_translator.md#2026-12-19--ten-minute-rf-self-distillation) was retained. For each of the ten new sources the approximately ten-minute slot included encoding, four-call target generation, training, validation and export. Sequential runs with backups took 100m54s, followed by one 20m09s batch for all models including Qwen. Qwen's earlier ten minutes of optimization excluded generation.

## Results

At fixed unit RGB noise, switching from four to one call increased patch FID by a median 6.3% with High and 6.4% with Medium across the 11 sources. Median PSNR losses were .050 and .041 dB. Compared to native, one-call High won on patch FID for eight sources and one-call Medium for six. H3 Image won on all three metrics with both decoders. SDXL, FLUX.1 and dinac3 did worse than native on all three metrics for all configurations. All comparisons are on encoded real images. Generated latents, additional noise settings and isolated latency were outside this batch.

Axis v1 1k, 1024² RGB. Each cell gives **patch FID ↓ / FID ↓ / PSNR dB ↑** from one configuration. Native scores are retained references on the same images. High uses the RGB teacher branch for RGB and the full teacher pair for RGBA. Medium uses the WiT joint decoder with a fixed opaque code for RGB sources. The translator uses BF16 channels-last weights, null HFF, guidance 1, corrected sampling with shift 1.25 and correction .55, fresh Gaussian RGB starts at scale 1 and zero initial alpha noise. Seed 917 and matched order within each source. FLUX.2 native uses the small decoder.

| Source | Native | Base 4 High | RF 1 High | Base 4 Medium | RF 1 Medium |
|---|---:|---:|---:|---:|---:|
| Qwen Image 2.1 | 2.4413 / 0.5956 / 35.84 | 0.7195 / 0.9970 / 33.76 | 0.7650 / 1.0633 / 33.69 | 0.9134 / 1.1532 / 33.60 | 0.9723 / 1.2232 / 33.54 |
| Ming 0.2 | 3.5724 / 0.8608 / 34.09 | 0.6628 / 0.6301 / 33.81 | 0.7091 / 0.6909 / 33.73 | 0.8391 / 0.7861 / 33.63 | 0.8936 / 0.8543 / 33.56 |
| Wan 2.1 image | 2.2961 / 0.6871 / 34.32 | 0.6422 / 0.5812 / 33.42 | 0.6758 / 0.6150 / 33.37 | 0.8028 / 0.7146 / 33.27 | 0.8430 / 0.7538 / 33.23 |
| MiniMax-H3-Image | 2.4785 / 4.3721 / 29.78 | 1.5838 / 3.1015 / 29.96 | 1.7169 / 3.2308 / 29.93 | 1.7898 / 3.2002 / 29.98 | 1.9661 / 3.3524 / 29.97 |
| SDXL | 1.7371 / 3.5984 / 30.52 | 2.0658 / 4.2782 / 29.12 | 2.3066 / 4.5168 / 29.08 | 2.3244 / 4.3452 / 29.17 | 2.6413 / 4.6051 / 29.13 |
| FLUX.1 | 0.5778 / 0.3734 / 34.81 | 0.6879 / 0.6430 / 34.33 | 0.7333 / 0.7370 / 34.25 | 0.8732 / 0.7821 / 34.14 | 0.9306 / 0.8870 / 34.07 |
| SD 1.5 | 2.5694 / 5.6103 / 28.99 | 2.1247 / 5.6062 / 28.52 | 2.3109 / 5.7181 / 28.51 | 2.4085 / 5.6940 / 28.57 | 2.6535 / 5.8143 / 28.56 |
| SD 3.5 | 1.0085 / 0.6596 / 32.77 | 0.7273 / 0.7456 / 33.69 | 0.7663 / 0.8150 / 33.63 | 0.8929 / 0.8725 / 33.56 | 0.9434 / 0.9425 / 33.51 |
| KVAE 3.0 2D | 1.6984 / 0.9288 / 37.33 | 0.5171 / 1.1961 / 36.43 | 0.5237 / 1.2294 / 36.41 | 0.7206 / 1.4203 / 35.59 | 0.7271 / 1.4509 / 35.57 |
| dinac3_96 | 0.6835 / 0.9049 / 33.73 | 1.1332 / 2.9549 / 30.58 | 1.1826 / 3.0558 / 30.51 | 1.3156 / 3.0511 / 30.58 | 1.3830 / 3.1592 / 30.53 |
| FLUX.2 small | 0.6805 / 0.7821 / 36.53 | 0.5400 / 1.1252 / 35.84 | 0.5532 / 1.1728 / 35.80 | 0.7207 / 1.3327 / 35.25 | 0.7336 / 1.3840 / 35.22 |

## Transparent layers

On 64 held-out Prism layers, both students improve mean absolute alpha error over native. Qwen has worse edge error and compositing PSNR across configurations. Ming RF High improves both metrics over native. Ming RF Medium gives slightly worse edge error while retaining a compositing gain. Edge MAE pools pixels with a reference alpha range over .05 within 5×5. Composite PSNR averages over black and white.

| Source | Configuration | Alpha MAE ↓ | Edge MAE ↓ | Composite dB ↑ |
|---|---|---:|---:|---:|
| Qwen Image 2.1 | native | 0.005069 | 0.019103 | 43.032 |
| Qwen Image 2.1 | base4_high | 0.001065 | 0.022694 | 41.991 |
| Qwen Image 2.1 | rf1_high | 0.001193 | 0.024977 | 41.542 |
| Qwen Image 2.1 | base4_medium | 0.001302 | 0.025216 | 41.433 |
| Qwen Image 2.1 | rf1_medium | 0.001400 | 0.027238 | 41.055 |
| Ming 0.2 | native | 0.002163 | 0.023349 | 41.655 |
| Ming 0.2 | base4_high | 0.000952 | 0.019750 | 42.870 |
| Ming 0.2 | rf1_high | 0.001078 | 0.022116 | 42.452 |
| Ming 0.2 | base4_medium | 0.001215 | 0.022382 | 42.203 |
| Ming 0.2 | rf1_medium | 0.001297 | 0.024364 | 41.830 |

## Training and checkpoints

The Qwen four-source square plan provided 2,048 training examples and 128 held out, including 542 and 64 Prism layers respectively. The RGB sources use the same background for both paths. All students used matched Gaussian starts, one-call velocity MSE at sigma 1, global batch 16, AdamW, 75 warmup steps, .0001 peak LR and cosine decay to .000005 after a quarter of training, EMA .98. Validation measures EMA error against the fixed four-step endpoints in each source's standardized residual space.

R2 bucket `checkpoints` holds both `final.safetensors` (release EMA) and `raw.safetensors` under each prefix. Append `_rf4` to the base prefix for the one-call student. Both variants contain calibration. All 44 remote sizes were checked against local files. The records below refer to the student's optimization time excluding generation.

| Source | Training s | Updates | Initial MSE | Final MSE | R2 base prefix |
|---|---:|---:|---:|---:|---|
| Qwen Image 2.1 | 600.1 | 1956 | 0.09808 | 0.01333 | `ayvae_qwen_v1` |
| Ming 0.2 | 501.5 | 1637 | 0.07258 | 0.00999 | `ayvae_ming_v1` |
| Wan 2.1 image | 495.4 | 1615 | 0.09499 | 0.00500 | `ayvae_wan21_v1` |
| MiniMax-H3-Image | 442.5 | 1442 | 0.21745 | 0.00972 | `ayvae_h3image_v1` |
| SDXL | 502.5 | 1634 | 0.15190 | 0.00870 | `ayvae_sdxl_v1` |
| FLUX.1 | 502.5 | 1640 | 0.06193 | 0.00464 | `ayvae_flux1_v1` |
| SD 1.5 | 503.0 | 1636 | 0.15458 | 0.00694 | `ayvae_sd15_v1` |
| SD 3.5 | 502.7 | 1637 | 0.08835 | 0.00454 | `ayvae_sd35_v1` |
| KVAE 3.0 2D | 498.2 | 1628 | 0.12335 | 0.00651 | `ayvae_kvae30_v1` |
| dinac3_96 | 522.3 | 1699 | 0.21344 | 0.00939 | `ayvae_dinac3_v1` |
| FLUX.2 small | 503.4 | 1639 | 0.06850 | 0.00421 | `ayvae_flux_v1_production` |

## Release handoff · 2026-12-20

The 22 EMA checkpoints are internal release candidates. The matching raw exports are retained for research. No public release or downstream integration was performed. Each manifest record was checked against the local safetensors metadata and R2 object length. SHA-256 values were computed locally for verification on download. High and Medium decoder bundles passed their own restore-manifest checks. The table above uses unit noise throughout, while the individual source reports also cover alternative settings. Zero-start results and unit-noise results cannot be interchanged.

The main remaining quality checks are generated source latents, non-square and large images for the distilled models, and visual inspection of alpha edges on real generated layers. Batch-one speed was directly profiled for Qwen and selected FLUX.2 paths. The 44-job batch provides quality scores only. Avoid general speed claims from its wall time. Prior to distributing files, verify the downstream loader's normalization and step selection against the saved evaluation implementation, and review source-specific distribution terms.
