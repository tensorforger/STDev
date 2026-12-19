# Steppe–AyVAE internals at hour 20

2026-12-17 · Frozen 502M RGBA upscaler · Step 95,608 of the 48-hour pretrain.

**Continue pretraining unchanged.** None of the 432 heads is silent on the measured inputs. Removing one head at a time raised mean velocity loss in 405 cases. A smaller subset of 261 has a simultaneous 95% interval entirely above zero. Every source and transformer block mattered. The measurements establish what this checkpoint uses, with no recovery training.

- [2×2 patterns](#a-learned-22-grid) mix matching positions across source cells. They help RGB prediction. A mild trainable initialization is worth comparing in a later experiment.
- [Block effects](#effect-of-each-residual-block) include loss and decoded quality. Skipping B01 produces an 8-pixel stripe, while skipping B23 improves PSNR but worsens mask accuracy.
- [Channel responses](#individual-mlp-channels) identify interpretable associations with orientation, fine detail and repetition.
- [Opacity](#opacity-specialization) reveals a tradeoff between velocity error and sampled mask error. The latter improved on removing two selected heads in both the original and a separate test bank.

The offline viewer, PDF and tables are under `outputs/analysis/ayvae_internals/hour_20/`. [Methods and reproduction](#what-was-tested) give the sampling and uncertainty conventions. The [training report](pretrain.md) covers the full Axis benchmark.

## Attention health

The strongest evidence against a general collapse comes from three independent checks. The attention weights still vary across keys. The heads send different, spatially varying signals into the residual stream. Removing most heads makes the velocity prediction worse.

| Inputs and weights | Median entropy | Heads above 0.99 | Heads over 90% on the same 2×2 offset | Largest within-block output CKA |
|---|---:|---:|---:|---:|
| Exact uniform average, reference | 1.000 | 432 | 0 | — |
| Mixed 96, hour 1 EMA, step 4,800 | 0.881 | 0 | 0 | 0.818 |
| Mixed 96, hour 12 EMA, step 58,435 | 0.903 | 26 | 3 | 0.870 |
| Mixed 96, hour 20 EMA | 0.898 | 22 | 7 | 0.856 |
| Mixed 96, hour 20 raw | 0.897 | 23 | 5 | 0.856 |
| Axis 32, hour 20 EMA, all four calls | 0.913 | 38 | 4 | 0.877 |

The mixed inputs use validation corruptions and HFF dropout. Axis uses the clean, opaque, null-HFF four-call sampler described below. The first three mixed rows track the same training run. Source, noise, time, conditioning and sampled windows match exactly.

- **No persistent single-key sink.** At hour 20 EMA on the mixed set, per-head mean normalized entropy ranges from 0.628 to 0.998. The effective key counts range from 14.8 to 63.6 of 64. The largest average incoming share of a window's most popular key is 14.84%. Even the most extreme head puts more than 99% weight on one key in just 0.0132% of queries. A key collects over half the window’s mass in at most 0.8% of windows per head. Boundary-window median entropy is 0.895 after accounting for the valid key count.
- **No silent projection or perfect duplicate.** The smallest spatial RMS after the output projection and gate is 0.0133, with a median of 0.104. Effective output rank runs from 1.55 to 21.63, median 9.08. Across [3,672 within-block pairs](internals/pairs.csv), the strongest centered attention cosine, output CKA and projected cosine are 0.649, 0.856 and 0.586. B03.H16 and B03.H17 lead all three.
- **The closest pair compensates in part.** On the separate 64-image routing split, losing H16 adds 0.001091 to mean loss and losing H17 adds 0.000071. Losing both adds 0.001741. The excess over the sum is 0.000579 with a paired 95% interval of 0.000509 to 0.000660. This is evidence of a non-additive interaction. It does not establish identical functions.
- **Low rank can still help.** Only B24.H03 and B24.H13 have effective output rank below two. Their removals add 0.000052 and 0.000058 to loss on this separate split. Both have positive simultaneous lower limits. Spatial rank alone would have flagged two useful heads.

### Near-uniform attention

B23 contains five of the 22 heads above 0.99 entropy, B24 contains 17. All 22 remain above 0.99 at hour 12 EMA, hour 20 raw and on Axis at hour 20 EMA. The cutoff is descriptive. Moving it to 0.98 flags 36 and to 0.995 flags 11. The difference between a very small deviation from uniform and exactly uniform weighting matters.

| Replace all heads of the given block | Δ MSE with exact uniform weights | Δ MSE with spatially constant output | Δ MSE with output zero |
|---|---:|---:|---:|
| Intact, mixed 64 EMA, MSE 0.469383 | 0 | 0 | 0 |
| B23 | +0.000176 | +0.000280 | +0.000382 |
| B24 | +0.001059 | +0.001034 | +0.001144 |
| Both | +0.001634 | +0.001667 | +0.001858 |

Uniform uses only valid keys, separately for each shifted region. Constant retains the spatial mean of that head’s actual output across the image. Zero preserves the shared projection bias. The table includes all 18 heads of each edited block. The [individual controls](internals/routing.csv) include shifting window outputs, six more selective heads and the 22 heads above the threshold.

### How a nearly uniform head can work

On a [fresh split of 96](internals/late_edits.csv) the 17 near-uniform heads in B24 move an average of **7.49% of the probability mass** away from equal weights. The 95% interval is 7.39–7.59%. For a matrix of attention probabilities P, masked uniform matrix U and values V, the output is the sum of the window average UV and a correction (P − U)V. The correction can be large when the different value vectors would cancel under equal weights.

| Change only those 17 heads, retaining H02 | Δ velocity MSE | RMS prediction change |
|---|---:|---:|
| Intact, mixed 96 EMA, MSE 0.406295 | 0 | 0 |
| Recompute softmax and value mixture in FP32 | +0.00000004 | 0.00139 |
| Zero | +0.001084 | 0.03680 |
| Uniform average alone | +0.001117 | 0.03521 |
| Correction alone | +0.000074 | 0.01576 |
| First-order expansion around equal weights | +0.0000059 | 0.00402 |
| Only relative bias | +0.001138 | 0.03548 |
| Only QK content logits | +0.0000038 | 0.00489 |
| Reassign queries within each 4×4 quadrant | +0.001425 | 0.03948 |
| Cycle learned weights across heads, keep each head's V | +0.001737 | 0.04294 |

The [first-order rule](../../scripts/analysis/ayvae_internals/late.py) uses (1 + logit − mean valid logit) / number of valid keys for each valid key and zero elsewhere. It can yield negative weights. It removes 99.5% of the excess loss from forcing equal attention. Swapping the heads' weights is worse than zeroing them. Small, content-dependent changes in attention differ between heads and carry most of the measurable benefit. This study does not establish a speedup from replacing the production attention kernel.

## What changes when a head is removed

Each of 128 full mixed validation images was evaluated intact and with 506 changes, one at a time. The sample has 32 images per source, 86 distinct shapes and 1,642,048 target tokens. The [individual measurements](internals/heads.csv) use the stored corruptions and HFF dropout, with no sampler. A positive change favors keeping the head. The last two columns use simultaneous 95% intervals across the tested heads.

| Weights and sample | HFF active | Intact MSE | Linear reference | Mean Δ > 0 | Higher | Lower |
|---|---:|---:|---:|---:|---:|---:|
| EMA, all heads on 128 images | 120 | 0.422173 | 1.956286 | 405/432 | 261 | 6 |
| Raw, 21 selected heads on 128 separate images | 119 | 0.484185 | 2.045238 | 20/21 | 19 | 0 |

With each image weighted equally, removing B03.H16, B07.H14, B11.H07 and B19.H13 raises MSE the most, by 0.001114, 0.001095, 0.000798 and 0.000576. Every head affected every image. For 165 heads the direction of the average loss effect remains uncertain. Weighting by tokens yields an intact 0.465758, with 264 simultaneous increases, 247 of which also held under image weighting. Effect ranks agree closely across weighting schemes (Spearman 0.989).

The six decreases under both weightings are B23.H05, H08, H13, H14, H16 and B24.H11. The largest decrease is just 0.000038. Five of those six change sign in the [raw check](internals/raw_heads.csv), which changes both weights and sample. None show a clear decrease there. Removing them together or after training could have different effects. There is insufficient evidence for pruning any specific head.

## A learned 2×2 grid

The model doubles both latent dimensions. Each input cell produces four positions after pixel shuffle. Within an 8×8 window, 16 of 64 keys match both the query's row parity and its column parity. The seven strongest [matching heads](internals/phase.csv) are B05.H17, B06.H10, B07.H03, B08.H14, B09.H09, B11.H09 and B12.H06. The preference for B08.H14 grew from 27.6% at hour 1 to 91.6% at hour 12 and 93.7% at hour 20 on the same mixed inputs.

[Source interventions](../../scripts/analysis/ayvae_internals/phase.py) show that this pattern depends on both the learned relative bias and a consistent arrangement of the four source features. These measurements average the seven heads over 64 Axis inputs, first call, pure noise target, null HFF, hour 20 EMA. They include the shifted-window boundary mask.

| Source-encoder output | Full attention | Relative bias alone | QK term alone |
|---|---:|---:|---:|
| Uniform attention reference | 25.0% | 25.0% | 25.0% |
| Intact | 89.0% | 63.7% | 59.1% |
| Same swap within every cell | 89.5% | 63.7% | 60.0% |
| Independent swaps by cell | 67.4% | 63.7% | 30.0% |
| Average each group of four | 65.5% | 63.7% | 26.5% |

The modified cells preserve their mean. The bilinear input path is unchanged. The independent swaps use a random row flip, column flip, both or neither within each 2×2 cell. The position and QK numbers are separate softmax calculations, so their percentages do not add. A pattern on the token grid alone does not establish a visible checkerboard artifact.

The causal test alters all seven heads simultaneously, across the full image and, on Axis, during every sampler call. The loss split contains 64 different mixed validation images with HFF on for 57. The image scores use the standard 30-case inspection panel. A positive loss change or negative PSNR change means performance deteriorated.

| Replacement | Δ velocity MSE | Δ Axis PSNR (dB) |
|---|---:|---:|
| Intact, MSE 0.443187 and 25.915 dB | 0 | 0 |
| Learned weights renormalized on matching offsets | +0.000076 | −0.0012 |
| Equal weights on matching offsets | +0.000539 | +0.0018 |
| Equal weights on opposite offsets | +0.009578 | −0.0728 |
| Equal weights on all valid positions | +0.002045 | −0.0238 |
| Remove the seven outputs | +0.002288 | — |

Opposite means both row and column parity change. It uses the same number of keys as the matching case. Its additional loss over equal matching weights is 0.009039 (95% interval 0.008304 to 0.009794). All seven heads individually do worse on opposite than matching positions. Their preference for the same offset has a measurable role in reconstruction.

### What the matching positions carry

The [follow-up study and proposed experiment](../../research/questions/q004_ayvae_offsets.md) separate a repeated position signal from image-dependent mixing. The seven heads send 82.25% of attention to the same offset in **other** cells and 9.90% to the current position. Only 0.64% goes to the other three slots in the same cell. About 42.70% reaches a matching slot beyond the immediate neighboring cells.

On 64 new mixed test images, removing the seven heads changes the hour-20 EMA velocity MSE from 0.429832 to 0.431983. Each comparison retains the native sizes, corruption, noise and HFF draws (54 active). [Retained benefit](internals/offsets.csv) is relative to the cost of removing the seven outputs. The fixed position signal below is a four-vector pattern estimated on other images, repeated across cells and added to each image's mean. The fixed attention map instead mixes new image values with a stored 64×64 matrix for each head.

| Replacement | Share of the benefit retained |
|---|---:|
| Intact | 100% |
| Learned attention restricted to matching positions | 96.8% |
| Fixed attention pattern from 96 other images | 85.1% |
| Matching-slot average | 74.6% |
| Matching-slot average excluding self | 65.5% |
| Average over 3×3 positions, dilation 2 | 31.3% |
| Fixed position signal plus image mean | 2.6% |
| Remove all seven | 0% |

The [cell and offset decomposition](internals/offset_components.csv) identifies a strong interaction. Preserving each cell's average and the image-wide four-slot pattern retains only 23.9% of the benefit. The model uses changes in the slot differences across cells. This motivates comparing a simple initialization of the existing relative bias with explicit mixing within each of four position groups. The frozen interventions cannot establish which would train better.

Removing the seven outputs changed RGB velocity MSE by +0.003242 from 0.599710 and alpha by −0.000032 from 0.090076. The latter is small relative to its uncertainty. In the [Axis grid measurement](internals/grid.csv), averaging opposite positions raises the 16-pixel component of the decoded error from 1.085 to 1.133 RMS. Matching averages give 1.086. These are small changes in 8-bit levels.

A [direct bias edit](internals/relative.csv) cautions against hard-coding a large bonus. Removing position bias in those heads retained 77.8% of their contribution. Replacing all seven tables with +0.75 for matching slots retained 80.7%, and +1.50 retained 77.2%. Subtracting 1.5 from learned matching entries with the rest of the learned bias intact retained 97.0%. The full position preference is a poor guide to the strength of the initial bias.

## Effect of each residual block

One row removes a complete residual block in the frozen hour-20 EMA model. The branch columns remove only the attention or only the MLP update. Δ loss is the change in standardized RGBA velocity MSE over 128 full validation images. The percentages use the intact mean. Update is the mean per-image ratio of residual update RMS to input RMS.

The final three columns give changes from the intact four-call sampler with null HFF. PSNR uses the full 30 Axis images and LPIPS their fixed detail crops. Mask MAE is the relative change in decoded opacity error across 96 Prism pairs. Lower PSNR or higher loss, LPIPS or MAE means the edit hurt that score.

| Skip | Update | Δ loss | Loss change | Attention only | MLP only | Δ PSNR (dB) | Δ LPIPS | Δ mask MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact scores | — | 0.422173 | — | — | — | 25.9150 | 0.07732 | 0.001486 |
| S1 | 1.01 | +0.085885 | +20.34% | — | — | −2.3395 | +0.06138 | +87.4% |
| S2 | 1.43 | +0.152615 | +36.15% | — | — | −3.7662 | +0.10197 | +149.5% |
| B01 | 1.86 | +0.603782 | +143.02% | +0.007728 | +0.652407 | −3.9581 | +0.19690 | +181.9% |
| B02 | 0.30 | +0.065478 | +15.51% | +0.002069 | +0.063274 | −0.6764 | +0.00748 | +27.0% |
| B03 | 0.24 | +0.047621 | +11.28% | +0.004332 | +0.044344 | −0.4965 | +0.00688 | +13.4% |
| B04 | 0.12 | +0.010044 | +2.38% | +0.000812 | +0.009328 | −0.2947 | +0.00472 | +5.4% |
| B05 | 0.14 | +0.013483 | +3.19% | +0.004229 | +0.010535 | −0.2437 | +0.00310 | +2.5% |
| B06 | 0.14 | +0.010248 | +2.43% | +0.001312 | +0.008921 | −0.2051 | +0.00295 | +1.6% |
| B07 | 0.15 | +0.011584 | +2.74% | +0.004201 | +0.008600 | −0.2200 | +0.00305 | +1.2% |
| B08 | 0.17 | +0.011430 | +2.71% | +0.004066 | +0.008493 | −0.1390 | +0.00257 | +1.3% |
| B09 | 0.18 | +0.010583 | +2.51% | +0.001963 | +0.008622 | −0.1109 | +0.00172 | +1.4% |
| B10 | 0.19 | +0.010325 | +2.45% | +0.001692 | +0.008583 | −0.0368 | +0.00004 | +1.4% |
| B11 | 0.23 | +0.013235 | +3.13% | +0.006244 | +0.007716 | −0.0717 | +0.00110 | +1.7% |
| B12 | 0.24 | +0.011269 | +2.67% | +0.003437 | +0.007942 | −0.0941 | +0.00078 | +2.4% |
| B13 | 0.24 | +0.010345 | +2.45% | +0.002428 | +0.007983 | −0.0379 | +0.00019 | +3.0% |
| B14 | 0.25 | +0.010350 | +2.45% | +0.002011 | +0.008066 | +0.0088 | −0.00009 | +5.9% |
| B15 | 0.29 | +0.009517 | +2.25% | +0.001017 | +0.008224 | +0.0865 | +0.00092 | +8.2% |
| B16 | 0.26 | +0.008432 | +2.00% | +0.000542 | +0.007805 | −0.0004 | +0.00143 | +11.0% |
| B17 | 0.24 | +0.007871 | +1.86% | +0.000741 | +0.007149 | +0.0741 | +0.00019 | +9.2% |
| B18 | 0.22 | +0.006653 | +1.58% | +0.000453 | +0.006203 | +0.0407 | +0.00074 | +8.4% |
| B19 | 0.18 | +0.005581 | +1.32% | +0.001049 | +0.004723 | +0.0177 | +0.00009 | −0.7% |
| B20 | 0.17 | +0.004791 | +1.13% | +0.000501 | +0.004244 | +0.0533 | −0.00151 | −2.3% |
| B21 | 0.15 | +0.004546 | +1.08% | +0.000153 | +0.004457 | +0.0745 | −0.00102 | −2.7% |
| B22 | 0.14 | +0.009810 | +2.32% | +0.000330 | +0.009928 | +0.1160 | −0.00071 | +17.6% |
| B23 | 0.13 | +0.006424 | +1.52% | +0.000424 | +0.006435 | +0.1970 | −0.00039 | +46.6% |
| B24 | 0.95 | +0.471715 | +111.74% | +0.001182 | +0.454357 | −0.5532 | +0.03874 | +80.1% |

[Block effects](internals/block_effects.csv) align all three experiments. [Mixed validation](internals/blocks.csv) adds RGB, alpha, individual sources, uncertainty and token weighting. A large update can be canceled by downstream layers. The two branch effects interact because the MLP sees the state after attention.

All 26 individual block removals and 48 separate branch removals raise mean loss with simultaneous lower limits above zero in their respective families. The MLP hurts more when removed in every transformer block, by the sample means. B01 is particularly important. Its MLP alone causes more loss on removal than skipping both branches. B01 and S2 are also the two most important blocks for full-frame PSNR on this panel. [Raw block measurements](internals/raw_blocks.csv) cover an additional 128 images.

### Decoded image checks

The [decoded table](internals/decoded.csv) covers 41 interventions and controls on 30 fixed, challenging Axis cases. These results are specific to the image panel and have no full-benchmark FID interpretation. We use the clean, null-HFF four-call sampler described below. LPIPS measures perceptual distance to the target on the selected 256 px crop. Gradient ratio is the RMS of adjacent-pixel differences divided by the target's RMS, averaged across images.

| Axis 30, hour 20 | Full-frame PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|
| [Ay high oracle](pretrain.md#hourly-visual-diagnostics) | 34.38 | 1.1691 | 1.165 |
| Decoded Ay low + bicubic | 27.41 | 8.4138 | 2.289 |
| Raw, scheduled visual check | 25.8967 | 12.9491 | 2.63048 |
| Raw, repeated with diagnostic batching | 25.8969 | 12.9488 | 2.63053 |
| EMA, intact | 25.9150 | 12.3353 | 2.56306 |

The raw diagnostic uses two images per batch versus eight in the scheduled job. The difference was 0.00022 dB. All comparisons below use identical batch sizes and noise for both members of a pair.

The biggest PSNR losses come from B01 (−3.96 dB), S2 (−3.77) and S1 (−2.34). B24 is more important to fine detail than its −0.55 dB PSNR loss suggests. Skipping it moves crop LPIPS from 0.07732 to 0.11606. Skipping B01 moves it to 0.27423. No skip improves crop LPIPS with a simultaneous interval excluding zero across the 26 comparisons.

Skipping B15, B17, B18 or B20–B23 **increases** PSNR with a simultaneous interval above zero. In each case the output has weaker gradients. The largest gain is +0.197 dB for B23, while the gradient ratio falls from 0.967 to 0.925. The B23 crop LPIPS difference of −0.00039 has a pointwise interval of −0.00207 to +0.00151. A smoother image can be closer to a single pixel reference. These results give no guarantee about texture realism, full Axis FID or the performance of a retrained student.

### A repeating error when B01 is skipped

The [periodic error test](../../scripts/analysis/ayvae_internals/grid.py) aligns every 256 px RGB error crop to the original global coordinates. For each period it averages the errors at matching positions, then subtracts the mean pattern that already repeats at half that period. This separates patterns at 4, 8 and 16 pixels. The RMS below is measured separately per image, then averaged. Units are pixel levels on a 0–255 scale.

The 8-pixel component increases from 0.524 to 7.683 when B01 is skipped. Its paired change is +7.159, with a 95% interval of +5.711 to +8.675. Even averaging the signed patterns across all 30 aligned images before computing RMS gives 7.426, versus 0.145 intact. The new pattern repeats at the width of one Ay latent token, distinct from the 16-pixel period of the 2×2 attention preference. The source block skips also raise the 8-pixel component, to 2.057 for S1 and 2.804 for S2.

**How much does the same pattern explain across images?** For each of the 30 crops we estimate the signed 8×8 RGB error from the other 29 crops in the same condition. We subtract that pattern at its original coordinates in the held-out error array, leaving the result in floating point without clipping or rounding. As a control we also shift it down four pixels. Raster subtraction agrees with the [folded calculation](internals/grid.csv) on all four conditions.

| Condition | Mean crop MSE (8-bit levels²) | Aligned MSE reduction | Mean dB gain | Crops helped | Four-pixel shift, dB gain |
|---|---:|---:|---:|---:|---:|
| Intact | 353.93 | −0.001 | −0.0004 | 11 | −0.0011 |
| Skip S1 | 486.26 | 3.60 | +0.0196 | 24 | −0.1134 |
| Skip S2 | 616.20 | 6.99 | +0.0408 | 26 | −0.1362 |
| Skip B01 | 773.82 | 53.56 | +0.1146 | 24 | −1.1524 |

A single 8×8 pattern predicts **12.8% of excess crop MSE** from skipping B01, 53.56 / (773.82 − 353.93). The shifted version hurts every one of the 30 B01 skips. An intact network has negligible average gain from the same procedure. This is a diagnostic of a shared error. Most of the block's contribution lies outside this fixed template.

### Which branch causes the stripes?

These [branch removals](internals/branches.csv) reuse the same 30 images and the same four sampling calls. PSNR measures the full image. LPIPS and 8-pixel RMS use the 256 px details. A is attention and F is the MLP including its depthwise convolution.

| Removed | PSNR (dB) | Crop LPIPS | 8 px RMS | Shared 8 px RMS |
|---|---:|---:|---:|---:|
| intact | 25.91496 | 0.07732 | 0.52354 | 0.14518 |
| B01.A | 26.11223 | 0.07438 | 0.54109 | 0.19648 |
| B01.F | 20.62353 | 0.39937 | 7.21571 | 6.85076 |
| B01 | 21.95684 | 0.27423 | 7.68293 | 7.42617 |
| B12.A | 25.94115 | 0.07588 | 0.52843 | 0.16443 |
| B12.F | 25.81044 | 0.07981 | 0.53071 | 0.13858 |
| B12 | 25.82087 | 0.07811 | 0.53152 | 0.15049 |
| B23.A | 26.06596 | 0.07690 | 0.50770 | 0.13200 |
| B23.F | 25.98512 | 0.07719 | 0.54541 | 0.19210 |
| B23 | 26.11193 | 0.07694 | 0.52683 | 0.17498 |
| B24.A | 26.05090 | 0.07729 | 0.50890 | 0.13679 |
| B24.F | 25.04141 | 0.11375 | 0.98535 | 0.57519 |
| B24 | 25.36173 | 0.11606 | 0.95291 | 0.57372 |

Removing **B01's MLP** is sufficient to expose the stripe. It increases the 8-pixel component from 0.524 to 7.216 RMS, and PSNR falls by 5.29 dB. Removing attention alone gives 0.541 RMS and +0.197 dB. Skipping attention also weakens image gradients, from 0.967 to 0.937 relative to the target. Crop LPIPS improves by 0.00295 on average, but its simultaneous interval over the seven variants in the branch check is −0.00643 to +0.00054. The evidence for a perceptual improvement is weak. The B24 MLP accounts for most of the last block's effect on crop LPIPS. In each of the four comparisons, keeping the MLP and skipping attention gives a lower mean LPIPS than keeping attention and skipping the MLP.

## Image structure inside the network

### Head responses

The [head probe](../../scripts/analysis/ayvae_internals/head_features.py) compares two spatial signals with ten image measurements. For each head it freezes the strongest association and its sign on 128 Axis discovery images. The two signals are attention concentration (one minus normalized entropy) and RMS output after subtracting that head's spatial mean. Each of 128 further images contributes one spatial correlation. These are hour-20 EMA measurements on the first call with null HFF.

- **428 of 432** associations replicate with simultaneous 95% intervals. Four remain uncertain, B03.H01, B03.H03, B03.H09 and B24.H04. The median correlation aligned to the discovery sign is 0.334. The median magnitude of the corresponding mean after a half-frame circular shift is 0.065. Comparing aligned and shifted scores directly leaves 419 heads with positive simultaneous lower limits for both the original association and the paired difference.
- Edge strength wins for 316 heads and contrast for 80. B05.H05's concentration tracks contrast at r = 0.810. B05.H02 tracks edge strength at r = 0.711. B12.H05 tracks vertical versus horizontal edges at partial r = 0.564. The same activation can carry several correlated signals. These tests show spatial structure. The loss interventions establish whether removing that signal hurts the objective.

### Individual MLP channels

The [full channel search](internals/features.csv) covered 110,592 channels on the discovery set. Nine different channels won ten measurements. The second sample below contains 128 independent validation images. These signs describe the original activation. The figures reverse the color direction for negative correlations to help compare maps.

| Measurement | Channel | Held-out r | 95% interval | Half-frame shift | New noise |
|---|---|---:|---:|---:|---:|
| Horizontal vs vertical gradient energy | B04.N0638 | −0.650 | −0.666 to −0.633 | −0.020 | −0.649 |
| Diagonal direction | B04.N1951 | −0.625 | −0.643 to −0.607 | −0.023 | −0.626 |
| Fine energy | B18.N3941 | −0.467 | −0.490 to −0.444 | −0.026 | −0.469 |
| Fine fraction of nonconstant energy | B18.N3941 | −0.332 | −0.356 to −0.308 | −0.016 | −0.332 |
| Periodicity | B12.N4001 | +0.226 | +0.205 to +0.247 | +0.005 | +0.231 |
| Edge strength, raw correlation | B24.N1402 | −0.720 | −0.742 to −0.695 | −0.010 | −0.714 |

**Orientation.** Rotating another 64 inputs by 90° and spatially realigning the activations produced correlations of −0.779 and −0.751 between changes in the two B04 channels and changes in their direction fields. With 8 px sinusoidal stripes of identical contrast and four starting phases, channel 638 averaged +0.671 for horizontal stripes and −0.135 for vertical stripes. Here a vertical edge has a horizontal gradient.

**Texture.** A Gaussian blur with σ = 1.2 input pixels changed B18.N3941 and local fine energy together at r = −0.595. Its high responses fall on smooth areas, with low responses on textured masonry, fabric, foliage and granular surfaces. B12.N4001 shows a weaker preference for repeated lines. The [ranked input regions](internals/patches.csv) were selected algorithmically. These are sensitivities to local statistics, without evidence of semantic texture labels.

**Localization.** Replacing each selected unit’s activation by its spatial mean changed first-call RGB velocity. For B04.N0638 the RMS effect was 0.00689 in the most deviant fifth of tiles and 0.00628 in the least deviant fifth. The ordering held in 63 of 64 inputs. For B18.N3941 it held in 57 of 64. A single-unit intervention establishes sensitivity of the prediction. Other channels can represent the same property.

### When these specific channel responses emerged

Take the same ten measurement and channel pairs selected at hour 20, then measure them at identical spatial locations in the 128 validation images with the same noise. The [comparison](internals/features.csv) fixes the index across checkpoints, with the same four-call Axis settings and null HFF. Only the first call enters this table.

| Measurement | Channel | Hour 1 EMA | Hour 12 EMA | Hour 20 EMA | Hour 20 raw |
|---|---|---:|---:|---:|---:|
| Brightness | B03.N3906 | −0.721 | −0.801 | −0.750 | −0.758 |
| Direction | B04.N0638 | −0.433 | −0.654 | −0.650 | −0.651 |
| Diagonal direction | B04.N1951 | −0.266 | −0.586 | −0.625 | −0.615 |
| Periodicity | B12.N4001 | +0.019 | +0.217 | +0.226 | +0.217 |
| Fine energy | B18.N3941 | −0.101 | −0.325 | −0.467 | −0.470 |
| Edge strength | B24.N1402 | −0.054 | −0.715 | −0.720 | −0.702 |

The selected brightness and orientation responses are already visible at hour 1. The selected edge response is strong by hour 12. The correlation magnitude of B18.N3941 continues to increase between hours 12 and 20, by 0.142 with a paired 95% interval of 0.129 to 0.155. Raw and averaged weights agree on the direction. Earlier checkpoints could have used other channels for the same properties.

## Opacity specialization

An early subset suggested B19.H13 was unusually important to opacity. The [counterfactual test](../../scripts/analysis/ayvae_internals/opacity.py) uses 96 separate PrismLayersPro pairs. Both source and target alpha are replaced with the teacher's all-opaque code at the same size. RGB codes, time, injected noise and HFF are held fixed, with HFF active for 88 pairs. This isolates the presence of opacity information across both inputs. It cannot distinguish the two pathways by itself.

| Removal, hour-20 EMA | Native Δ alpha MSE | Opaque Δ alpha MSE | Native alpha prediction Δ RMS | Native RGB prediction Δ RMS |
|---|---:|---:|---:|---:|
| Intact, alpha MSE 0.352253 and 0.002738 | 0 | 0 | 0 | 0 |
| B19.H13 | +0.007075 | +0.000002 | 0.08769 | 0.00883 |
| B20.H06 | +0.001665 | +0.000125 | 0.05281 | 0.00683 |
| B03.H16 | +0.000209 | +0.000014 | 0.01854 | 0.04364 |
| B01.H08 | +0.000151 | +0.002027 | 0.01721 | 0.00852 |
| B21.H09 | −0.000292 | +0.000029 | 0.02830 | 0.00635 |

For B19.H13, the native-minus-opaque gap is +0.007073 with a paired 95% interval of +0.006055 to +0.008143. The native RGB MSE effect is about +0.00000015, with its interval crossing zero. The change in alpha velocity is 3.26× stronger near opacity transitions, 0.16725 RMS versus 0.05136 elsewhere. We decode target alpha and pool it to the latent grid. The range must exceed 0.15 within a 3×3 neighborhood to count as a transition. The ratio uses the 95 masks with each region covering more than 0.2% of the image. The [full table](internals/opacity.csv) includes all ten tested heads.

### A different result after sampling

[Decoded masks](internals/alpha_decode.csv) tell a different story. On the same 96 native Prism inputs, removing B19.H13 **decreased** mask error in every image. Removing B20.H06 in addition improved the mean absolute error by 5.85% relative to the intact model. The absolute improvement is small, 0.0000869 on a 0–1 scale. The [native-size sampler](../../scripts/analysis/ayvae_internals/alpha_decode.py) uses the Axis four-call recipe with null HFF and shape-specific seed-0 noise, validated at exact equality to the shared sampler on an Axis input. The reference is the high-resolution Ay-decoded matte. We do not have the pre-encoding mask in this cache.

| Hour-20 EMA, sampled alpha | Mean absolute error ↓ | Mean image RMSE ↓ | Boundary MAE ↓ |
|---|---:|---:|---:|
| Decoded low alpha + bilinear | 0.004357 | 0.020330 | 0.047405 |
| Intact | 0.001486 | 0.009180 | 0.014242 |
| Remove B19.H13 | 0.001433 | 0.008838 | 0.013675 |
| Remove B20.H06 | 0.001446 | 0.008916 | 0.013817 |
| Remove both | 0.001399 | 0.008605 | 0.013313 |
| Remove B03.H16 | 0.001487 | 0.009186 | 0.014252 |

Boundary MAE measures pixels within a 7×7 neighborhood where the range of target alpha exceeds 0.1. The 95 images with any such pixels contribute equally. The paired 95% interval for the MAE change on removing both heads is −0.000106 to −0.000070. Lower error against one decoded target can coexist with worse denoising on noisy training inputs.

### Replication on new Prism images

The [controlled repeat](../../scripts/analysis/ayvae_internals/alpha_verify.py) uses 64 different native-size Prism inputs from the excluded test bank. The decoder, shift 1.25 and Euler correction 0.55 stay fixed. One row changes the noise seed, one the number of calls, one supplies the cached HFF, and one uses raw weights. The columns below remove B19.H13 and B20.H06 together for the entire trajectory. The [full table](internals/alpha_test.csv) also tests B19.H13 alone.

| Setting | Intact MAE | Both removed | Paired Δ MAE, 95% interval | Improved images |
|---|---:|---:|---:|---:|
| EMA, four calls, seed 0, null HFF | 0.002313 | 0.002183 | −0.000221 to −0.000068 | 62/64 |
| EMA, four calls, seed 234991, null HFF | 0.002283 | 0.002156 | −0.000217 to −0.000068 | 62/64 |
| EMA, 16 calls, seed 0, null HFF | 0.002323 | 0.002196 | −0.000218 to −0.000068 | 62/64 |
| EMA, four calls, seed 0, supplied HFF | 0.002313 | 0.002181 | −0.000225 to −0.000070 | 62/64 |
| Raw, four calls, seed 0, null HFF | 0.002562 | 0.002446 | −0.000196 to −0.000062 | 62/64 |

With four calls, seed 0 and null HFF, the mean absolute error fell 5.59%. Near edges it fell from 0.015753 to 0.014805 over the 62 images with boundaries. The RGB PSNR against decoded Ay targets rose by 0.017 dB, from 37.650 to 37.667. The mean normalized alpha latent MSE fell from 1.416 to 1.204. In the same examples with null HFF, the **velocity** error on alpha increased from 0.373226 to 0.390648 (paired Δ +0.017422, 95% interval +0.013203 to +0.022797). That test averages two draws per image with opposite time logits. It uses ground-truth residuals corrupted by Gaussian noise, whereas sampling feeds each prediction into later steps.

Most of the *squared* mask error difference reflects a change in how far two seeded outputs differ. For two pixel predictions a and b with target t, the mean of their squared errors equals (a−b)²/2 + (a−t)(b−t). We use the two four-call seeds above and average over all pixels within each image and then over images.

| [Error components](internals/alpha_variance.csv), units of 10⁻⁶ | Mean single-draw MSE | Half squared difference | Cross product of errors | MSE of the two-draw average |
|---|---:|---:|---:|---:|
| Intact | 377.44 | 170.07 | 207.37 | 292.40 |
| Remove B19.H13 | 354.37 | 149.71 | 204.66 | 279.52 |
| Remove both | 342.38 | 139.11 | 203.27 | 272.82 |

The spread term accounts for 30.96 of the 35.06 reduction, or **88.3%** (paired 95% interval 85.5–93.4%). This identity describes two draws. It does not identify the true conditional variance from two samples. Lower variation can improve agreement with a particular reference while giving up plausible alternative outputs. Future sampling or distillation tests should check boundary accuracy against original masks and inspect difficult transparency examples before changing the model.

## What was tested

The frozen model comes from `ayvae_pretrain_v1` at 20.0000 active hours,
step 95,608, 683,228 presentations and 14,740,233,984 target tokens.
It has 502,302,560 parameters, two residual blocks in the source
encoder, 24 transformer blocks, width 1,152, 18 attention heads per
block and 4,608 MLP channels per block. S1–S2 denote the source blocks.
B01–B24, H01–H18 and N0001–N4608 are one-based transformer, head and
post-GELU channel numbers. Axis image IDs start at zero.

The main measurements use the BF16 evaluation copy of the exponential
moving average (EMA). Raw denotes the unaveraged training weights.
These forward passes use the [production predictor](../../src/stdev/pipelines/ayvae/pretrain/benchmark.py)
in evaluation mode. All interventions affect that private copy on the
encoder GPU. The training weights, optimizer and schedule stay untouched.

### Mixed validation and attention

The 1,024 cached validation examples are excluded from online pretraining
by digest. The [split](../../scripts/analysis/ayvae_internals/common.py)
independently shuffles each source with NumPy seed 874923, then interleaves
4KLSDB, PrismLayersPro, ReLAION and curated Danbooru. Each mixed experiment
draws equal numbers from all four. The native aspect ratios, sizes,
corrupted inputs and HFF values are those in the validation cache. This
sample gives each source equal importance, even though their contributions
to the online token count differ.

| Experiment | Images | Half-open indices in the interleaved bank |
|---|---:|---|
| Crop pilot, excluded from main results | 64 | [0, 64) |
| Main EMA removal tests and separate raw controls | 128 + 128 | [256, 384) and [608, 736) |
| Exact averaging and head-pair tests | 64 | [384, 448) |
| Seven-head grid controls | 64 | [448, 512) |
| Attention measurements at all checkpoints | 96 | [512, 608) |
| Last-block mixing controls | 96 | [928, 1024) |
| Opacity controls | 96 | Prism only from [64, 256) and [736, 928) |

The mixed loss is MSE on standardized flow velocity over the 32 RGB and
16 opacity channels. Each whole image gets one logit-normal time,
Gaussian noise and an HFF mask drawn with probability 0.9 of retaining
the supplied value. All variants of an image share them. We also report
means weighted by the number of target tokens. The linear reference
predicts velocity from the noisy residual alone with coefficient
`(2σ − 1) / (σ² + (1 − σ)²)`, the least-squares solution for independent
unit-variance signal and noise. Mixed tests do not use a sampler.

[Attention](../../scripts/analysis/ayvae_internals/attention.py) uses two
draws with opposite time logits per image, with HFF retained in 166 of
192 calls. Every head sees 3,072 complete 8×8 windows and 768 separate
boundary windows. That gives 196,608 interior queries per head. Positions
are matched across checkpoints. The FP32 reconstruction includes the
trained Q/K RMS norms, relative bias and shifted-window mask. Its largest
per-draw, per-head relative RMS discrepancy from fused BF16 attention
was 0.48% on the mixed hour-20 EMA sample.

Entropy is divided by the log of the valid key count. Effective keys are
the exponential of the original row entropy averaged over queries.
Linear centered kernel alignment (CKA) compares outputs after centering
spatial samples within an example. Effective rank is `tr(C)² / tr(C²)`
for the 64-by-64 covariance matrix C. The projected RMS and cosine
include the output projection and the learned gate. Exact window masks
also apply to the interventions.

### Interventions and uncertainty

[One head](../../scripts/analysis/ayvae_internals/interventions.py) means
zeroing its 64 channels before the output projection, keeping the shared
bias. One branch means removing the whole projected attention or MLP
update, including bias. A block skip returns its input. The next layers
see the edited state. Caching the prefix saves compute and selected
checks compare [replayed suffixes](../../scripts/analysis/ayvae_internals/ablate.py)
against complete forward passes at exact BF16 equality. Damage from a
joint edit can differ from the sum of individual edits. These effects
measure this checkpoint's sensitivity, with no retraining.

The [selection](../../scripts/analysis/ayvae_internals/confirm.py) for the separate raw check used the eight largest and smallest head effects in the first sample, plus controls. It also included all 26 block removals. Only the complete sets enter this report. We stopped before a further full EMA sweep and excluded the partially completed spatial-mean follow-up. This is an exploratory study.

Uncertainty uses 10,000 paired image bootstrap replicates, preserving
source counts for mixed data. Times from one image stay together. The
simultaneous limits use the 95th percentile of the largest absolute
standardized bootstrap error across a family, with each component's
bootstrap standard deviation as its scale. Heads (432), full blocks
(26) and individual branches (48) form separate families. Intervals
without that label are pointwise. We calculate separate simultaneous limits for the image means and the token-weighted means. The latter weight each image by its area, matching the weighting within a training update. The validation source mix remains fixed. The two analyses are sensitivity checks on the same outcomes. All estimates condition on this
training run, its weights and the sampled data. The 30 visual examples
are deliberately chosen and support comparisons within the panel.

### Axis and image features

All Axis checks use `axis_v1_1k_ayvae`, clean opaque 512×512 inputs,
1024×1024 output, the Ay teacher, seed 0, the production noise slot
`index % 8` and null HFF. The [sampler](../../src/stdev/pipelines/ayvae/sampling.py)
makes four corrected Euler calls with shift 1.25 and correction 0.55.
Only the first call, at σ = 1, is needed for feature discovery. The
target contains pure noise then. All 26 block skips are also evaluated
over all four calls on the same [30 inspection cases](../../src/stdev/pipelines/ayvae/pretrain/selection.py).
The [rollouts](../../scripts/analysis/ayvae_internals/rollout.py) round
output to 8-bit RGB before scoring. AlexNet LPIPS uses fixed 256×256
details before JPEG display encoding.

From the remaining Axis images, a stratified split with seed 78216
selects 128 discovery, 128 validation and 64 control images spanning
eight classes. The 32-image trajectory probe uses the first half of
the control images. [Channel discovery](../../scripts/analysis/ayvae_internals/features.py)
tests all individual MLP outputs after the depthwise convolution and
GELU, before the down projection. Each 4×4 token mean corresponds to
one 16×16 input region. Pearson correlations use the inner 30×30
regions of each 32×32 map, then average across images.

For the six detail and orientation measurements, both maps are
residualized against the same luminance, two chromatic axes, log
contrast, log gradient energy, coordinates, squared coordinates and
window phase covariates. The four basic color and contrast measurements
use raw correlations. Fine energy is log RMS of DCT components at
periods up to four input pixels. Direction and coherence use the
Sobel structure tensor. Periodicity measures the strongest Fourier
component above 2.5 cycles per tile relative to the tapered spectrum.
The [control tests](../../scripts/analysis/ayvae_internals/tuning.py)
re-encode transformed images with identical noise, and test 12 grating
periods, 12 gradient angles and four phases. The displayed extrema
rank mean activation on 3×3 adjacent tiles, with one patch per image
per tail. Extreme patches illustrate the result and do not enter model
selection.

## Reproduction

The hour-20 snapshot has SHA-256
`8b29e71254a5b819920d4a147ce966197718e59d589417f981465d104bec2233`.
It was pinned locally for this study before hourly rotation. The run's
R2 checkpoints are three hours apart. An adjacent R2 checkpoint will
give different numbers. Exact reproduction requires this snapshot,
the hour-1 and hour-12 snapshots, the original mixed validation bank,
Ay teacher, the mixed test bank and Axis cache. See the [pretraining guide](../../docs/pipelines/ayvae.md#production-pretrain).
The [source](../../scripts/analysis/ayvae_internals/) keeps the same
device guard across studies. The scripts wait for the encoder buffer
and scheduled benchmarks. On a separate machine with a dedicated GPU,
expose a single device, pass `--standalone` and supply the appropriate
file with `--snapshot` for each hour.

```bash
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
probe=scripts/analysis/ayvae_internals
.venv/bin/python -I scripts/setup/download_models.py --name alexnet
.venv/bin/python -I "$probe" checks
.venv/bin/python -I "$probe" attention
.venv/bin/python -I "$probe" attention --mode axis
.venv/bin/python -I "$probe" attention --weights raw
.venv/bin/python -I "$probe" attention --hour 1
.venv/bin/python -I "$probe" attention --hour 12
.venv/bin/python -I "$probe" features
.venv/bin/python -I "$probe" features --mode transfer --hour 1
.venv/bin/python -I "$probe" features --mode transfer --hour 12
.venv/bin/python -I "$probe" features --mode transfer --weights raw
.venv/bin/python -I "$probe" tuning
.venv/bin/python -I "$probe" examples
.venv/bin/python -I "$probe" head_features
.venv/bin/python -I "$probe" opacity
.venv/bin/python -I "$probe" alpha_decode
.venv/bin/python -I "$probe" alpha_decode --mode blocks
.venv/bin/python -I "$probe" alpha_verify
.venv/bin/python -I "$probe" alpha_verify --weights raw
.venv/bin/python -I "$probe" phase
.venv/bin/python -I "$probe" offsets
.venv/bin/python -I "$probe" relative
.venv/bin/python -I "$probe" late
.venv/bin/python -I "$probe" rollout --weights raw --mode intact
.venv/bin/python -I "$probe" rollout
.venv/bin/python -I "$probe"/details.py
.venv/bin/python -I "$probe" rollout --mode branches
.venv/bin/python -I "$probe"/details.py --branches
.venv/bin/python -I "$probe" ablate
.venv/bin/python -I "$probe" ablate --mode full
.venv/bin/python -I "$probe" ablate --mode routing
.venv/bin/python -I "$probe" ablate --mode phase
.venv/bin/python -I "$probe"/confirm.py
.venv/bin/python -I "$probe" ablate --mode confirm --weights raw
.venv/bin/python -I "$probe"/summarize.py
.venv/bin/python -I "$probe"/grid.py
.venv/bin/python -I "$probe"/figures.py
.venv/bin/python -I "$probe"/atlas.py
.venv/bin/python -I "$probe"/archive.py
```

The reader files live under `outputs/analysis/ayvae_internals/hour_20/`. There, the local HTML is self-contained and the companion PDF gives the main figures. The ZIP collects per-example measurements, code and report without the checkpoint or original images. The CSV tables and [summary](internals/summary.json) can be read directly.
