# Steppe-AyVAE-Recursive

[AR13 protocol](../../research/ar13_recursive/instruction.md) · [Evidence by experiment](../../research/ar13_recursive/log.md) · [Reproduction](../../docs/pipelines/ayvae.md#ar13-frozen-ayvae-fine-tuning)

The upscaler needs to handle two kinds of errors. The first enlargement
starts from a translated native latent. Later enlargements start from a
sample the same upscaler produced. The distribution of that sample depends
on the weights, its noise and all earlier steps. This study keeps the
released Steppe translators and the complete AyVAE fixed at evaluation.
The [component study](recursive_components.md) covers the independent
translator experiments and their optional exports.

## Recommendation · 2026-12-25

[Download and verify the selected exports](#selected-exports--2026-12-25)

Keep the existing Steppe 2.0 translators. Change the one-step upscaler.
Use **500M** for the best quality, **100M** for a smaller model and
**20M** where model size matters most. Translate once, reuse the chosen
upscaler for each doubling and decode at the end. Use automatic detail
(null HFF) and guidance 1 for the measured operating point. The translator
still gives exactly the released result at 1×. No model has been published.

On **Axis v1 1k**, 1024² RGB, start with 512² for 2× and 256² for 4×.
Use the released one-call H3, FLUX.2 and Wan 2.1 translators, the EMA
student, frozen High decoder, CUDA seed 917 for translation and per-image
unit Gaussian starts with a 100,000 offset per additional doubling. Each
patch FID below is a geometric mean across those three sources. PSNR
and AlexNet LPIPS changes are arithmetic means against Steppe 2.0 at
the same size. Timing is the mean of the three batch-one medians on
RTX 5090 from latent input through RGB, in ms. The architecture is
unchanged and small timing differences between runs are inconclusive.

| Size | Scale | EMA | Stock patch FID | Recursive | Change | Δ dB | Δ LPIPS | Stock → recursive ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500M | 2× | 0162 | 3.371 | 2.436 | −27.74% | +0.521 | −0.00889 | 231.3 → 220.1 |
| 500M | 4× | 0162 | 13.621 | 6.968 | −48.84% | +0.617 | −0.03361 | 245.7 → 247.1 |
| 100M | 2× | 0165 | 3.349 | 2.636 | −21.28% | +0.528 | −0.00679 | 127.1 → 127.6 |
| 100M | 4× | 0165 | 13.102 | 7.429 | −43.30% | +0.734 | −0.02890 | 135.0 → 133.0 |
| 20M | 2× | 0167 | 4.384 | 3.127 | −28.67% | +0.330 | −0.00450 | 106.4 → 107.4 |
| 20M | 4× | 0167 | 17.380 | 9.168 | −47.25% | +0.489 | −0.01372 | 110.9 → 111.9 |

All 18 translated and six direct Ay comparisons improved patch FID.
See the [per-source results](#full-axis-v1-1k-matched-comparison).
The separate Axis 192 screen also improved in 162 of 162 matched
comparisons. That count includes all eleven one-call translators,
three four-call translators, direct Ay, 8× and 16× tests and damaged
inputs. The screen overlaps Axis 1k and does not provide an independent
estimate of generalization.

The strongest evidence concerns recursion with released Steppe 2.0
translation. A universal win over the native Steppe 1.x models remains
unproven. Very noisy H3 inputs can still fail. The 20M student loses
more than .02 LPIPS on 46 of 1,000 clean images at 4× after averaging
over sources. Treat high-frequency details at deep zoom as synthesized.
Use the [component study](recursive_components.md) for the 22 optional
translator candidates and [the log](../../research/ar13_recursive/log.md#final-recipe)
for the exact training recipe.

### How often does fidelity improve?

On the same full clean Axis runs, match the 1,000 images for each
of the 18 translated comparisons. Every translated and direct Ay
comparison has a higher mean PSNR and a lower mean LPIPS. For each
size and scale the table gives the **smallest** fraction of individual
image wins among the three translated sources. The source can differ
across the columns. The last column gives the smallest drop in patch
FID divided by its paired local standard error. It measures uncertainty
from image sampling at fixed model and noise. It does not include
fine-tuning seed variance.

| Size | Scale | Higher PSNR | Lower LPIPS | Patch FID drop / SE |
|---|---:|---:|---:|---:|
| 500M | 2× | 93.4% | 95.0% | 10.8 |
| 500M | 4× | 86.0% | 88.5% | 18.2 |
| 100M | 2× | 96.8% | 94.9% | 6.3 |
| 100M | 4× | 90.2% | 89.4% | 15.5 |
| 20M | 2× | 93.4% | 85.6% | 11.0 |
| 20M | 4× | 86.9% | 78.6% | 20.7 |

The 20M model improves distributional quality substantially at 4×.
The individual perceptual win rate is lower. Prefer 100M or 500M
when fidelity to small structures matters. See the
[per-image calculation](../../scripts/analysis/ar13_recursive/paired.py)
and the [tail analysis](#what-the-aggregate-misses).

## Selected exports · 2026-12-25

Use these files with the existing Steppe 2.0 translators and AyVAE.
Choose one size. Each exported EMA differs from the measured parent
only in the four manual HFF projection tensors. The parent supplies
the automatic path in the full benchmark. The 1× route bypasses the
upscaler entirely.

| Size | EMA | Measured parent | File | SHA-256 |
|---|---:|---:|---|---|
| 500M | 0179 | 0162 | `steppe_ayvae_recursive_500M_1step.safetensors` | `ff903012c9ff37b2bd5df817e070aa377e56099628e26e0887a22ff8806bf84c` |
| 100M | 0176 | 0165 | `steppe_ayvae_recursive_100M_1step.safetensors` | `4e29c6b974b3ad121a3ff4a9dfaeeeff27cfae0cbd25218654f080b620374e03` |
| 20M | 0177 | 0167 | `steppe_ayvae_recursive_20M_1step.safetensors` | `8794280ca6dfe788d76ada9c1fdaf0386199199b22b7be95d83eeeeb35aad47e` |

Use the private R2 prefix `ar13_recursive_upscalers_20261225`. The
[artifact tool](../../scripts/analysis/ar13_recursive/artifacts.py)
stored each inference file, each original calibration EMA and each
round 19 parent. It read every object back and compared its SHA-256.
A separate download of the inference files passed the release checks.
The manifest pins the public runtime and the AyVAE digest.

```bash
folder=outputs/exports/Steppe-AyVAE-Recursive
python -I scripts/analysis/ar13_recursive/artifacts.py restore \
  --prefix ar13_recursive_upscalers_20261225 \
  --digest fe689dbbe6b164b3adcb1b3967cf62f7e5263596e9b9aac7ff7eba1d9a05b41b \
  --directory "$folder" --only exports
python -I scripts/analysis/ar13_recursive/check_release.py --family upscalers --release "$folder"
python -I scripts/analysis/ar13_recursive/bundle.py
```

The first command only needs the project environment and R2 credentials.
The second compares with locally prepared Steppe 2.0 controls.
[Verification commands](../../docs/pipelines/ayvae.md#verify-the-selected-ar13-weights)
describe the checks. The last command creates a local ZIP with a usage
example and checksums. Omit `--only exports` to recover the six
training-format EMAs too. They allow further fine-tuning from weights.
The package does not include optimizer state or the separate AyVAE.

## Design

Start from an existing one-step Steppe 2.0 Ay student. Translate once.
At each call the student uses its existing normalized input, bilinear
baseline and a fresh unit Gaussian to predict the new 48-channel Ay latent.
The same weights handle every step. Each step doubles both dimensions.
A user can decode just the final result and never round-trip an intermediate
image through pixels. The architecture and the number of neural network calls
stay the same as in the release.

To train, choose an original image and a starting resolution. A training
pair for 4× begins at quarter size. Run the student on the full observation,
then use the resulting latent to condition a second enlargement. An
aligned 512² output crop passes through the frozen High decoder. Gradients
from reconstruction and realism losses update the student. Ordinary
second-pass training stops gradients at the preceding prediction.
Transparent layers use a random background with a separate opacity loss.
The [error experiment](../../research/ar13_recursive/residual_v20.py) can
also supply a previous pass from a different student, or exaggerate the
displacement from the corresponding clean Ay encoding.

Measure three distinct properties.

1. In the [standard test](../../research/ar13_recursive/evaluate.py), start
   at 512² or 256² on Axis v1 and finish at 1024². Compare the same student
   sizes with identical draws and frozen translation. A second set uses
   disjoint 4klsdb photos. [Deeper tests](../../scripts/analysis/ar13_recursive/depth.py)
   start at 128² and 64² for the same target.
2. In a [virtual zoom](../../scripts/analysis/ar13_recursive/zoom_panel.py),
   start at 1024² and enlarge the center four times. The original photo
   measures coarse structure and color. It supplies no truth for the new
   fine detail. For true generator latents the reference is their native decode.
3. In the [2048² check](../../scripts/analysis/ar13_recursive/detail.py),
   the original files supply real detail above 1024². Compare measured
   texture, patch FID and fidelity against this higher-resolution truth.

## 2026-12-25 · Matching the input errors

All of the students here started at the same 100M released EMA and saw the
same order of 7,200 training buckets. The first column describes training
inputs. At inference every row uses the **released** one-call translators
or direct Ay, High, guidance 1, null HFF, unit starts, CUDA seed 917 for
translation, image index plus 100,000 per subsequent enlargement. Use EMA
checkpoints. These scores use the **192-image Axis screen** at 1024². Its
patch FID values have different sampling bias from the full test. Compare
within each column. Each translated cell is a geometric mean.

| Training | H3, FLUX.2, Wan 2× | Same 4× | H3, FLUX.2 8× | Same 16× | Direct Ay 2× | Direct Ay 4× |
|---|---:|---:|---:|---:|---:|---:|
| Release | 11.395 | 28.497 | 58.242 | 94.548 | 6.510 | 18.904 |
| 0117 · tuned translations | 10.599 | 24.599 | 49.410 | 81.463 | 6.141 | 16.631 |
| 0128 · released translations | 10.393 | 23.316 | 45.005 | 69.527 | 6.529 | 17.324 |
| 0129 · equal mixture | 10.436 | 23.634 | 46.146 | 74.956 | 6.378 | 16.843 |
| 0130 · damaged inputs | 10.485 | 23.493 | 44.351 | 67.409 | 6.647 | 17.715 |
| 0132 · larger prior error | 10.448 | 23.282 | 44.456 | 67.986 | 6.622 | 17.480 |
| 0135 · another student for 35% of prior predictions | 10.472 | 23.526 | 45.197 | 69.158 | 6.623 | 17.611 |

Two findings affect recipe choice. First, using the released translator
inputs during training gets 26.46% lower 16× patch FID against the stock
student, despite training never going past 4×. Both fidelity metrics
improve across the six translated 2× and 4× tests (+.529 dB, −.01560
AlexNet LPIPS). On direct Ay 2×, PSNR improves by .567 dB while patch
FID is roughly flat. A mixture can be useful if multiple translator
revisions need to work with one model.

Second, restoration depends on the defect. Against 0128, exposing the
student to extra damaged translations in 0130 cuts severe-noise patch FID
by 5.40% on H3, but increases JPEG patch FID by 3.71% on H3 and 6.44%
on FLUX.2. These numbers combine both primary scales, with the same
defect on both sides. The [full intervention table](../../research/ar13_recursive/log.md#round-15--which-input-errors-belong-in-training-2026-12-25)
also shows a benefit from 0128 with real prior enlargements. Small
differences between 0128 and 0132 on the primary scales are ties.

## 2026-12-25 · How much recursion?

[Round 16](../../research/ar13_recursive/log.md#round-16--learning-from-third-and-fourth-passes-2026-12-25)
uses the 100M EMA, release T1, null HFF and the same 192-image protocol
above. All four columns use the **same three sources**, H3, FLUX.2 and
Wan, with input widths 512, 256, 128 and 64 pixels respectively. Each
entry is geometric mean patch FID. The two rightmost columns show
average fidelity changes against release across 8× and 16×.

| Training share at 8× / 16× | 2× | 4× | 8× | 16× | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| Release | 11.395 | 28.497 | 57.213 | 90.678 | — | — |
| 0128 · 0 / 0% | 10.393 | 23.316 | 43.341 | 65.979 | +.596 | −.05354 |
| 0137 · 6 / 0% | 10.421 | 23.253 | 42.522 | 64.725 | +.627 | −.05696 |
| 0138 · 4 / 2% | 10.410 | 23.376 | 42.801 | 64.907 | +.631 | −.05789 |
| 0140 · 8 / 4% | 10.537 | 23.353 | 41.276 | 62.113 | +.699 | −.06132 |
| 0141 · as 0138, also differentiate previous pass | 10.505 | 23.609 | 42.281 | 63.220 | +.631 | −.06648 |
| 0143 · as 0138, add color loss | 10.407 | 23.417 | 43.028 | 64.846 | +.613 | −.05481 |

The lowest cost change is to take six percentage points from second-pass
training and use them for the third pass. The 2× and 4× scores tie. Both
deeper scores improve. At twice this training share the 16× gain reaches
31.50% over stock at some cost to 2× patch FID. The extra gradient
through the previous call improves deep LPIPS, with mixed effects on
patch FID. For three or four passes, reporting perceptual scores alone
would hide a persistent color problem. The mean absolute channel bias
at those depths is 1.703 levels on stock, 1.984 in 0138 and 1.832 in
0143. Penalizing mean RGB shift helps while preserving the main scores.

## 2026-12-25 · Full Axis comparison with frozen release translation

On Axis v1 1,000, use the same native posterior means, released T1,
unit starts, High, seed 917 and null HFF. Each row changes only the
100M one-call upscaler EMA. All other settings are as above. The two
rightmost columns geometrically average the ratios to release across
the two encoders. Keep the smaller screen separate.

| Student | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Δ 2× | Δ 4× |
|---|---:|---:|---:|---:|---:|---:|
| Release | 6.240 | 20.392 | 2.036 | 8.932 | — | — |
| 0117 | 5.646 | 16.367 | 1.842 | 6.927 | −9.52% | −21.10% |
| 0128 | 4.832 | 12.547 | 1.933 | 6.575 | −14.25% | −32.70% |
| 0137 | 4.812 | 12.342 | 1.915 | 6.424 | −14.81% | −34.02% |
| 0140 | 4.905 | 12.096 | 1.992 | 6.636 | −12.29% | −33.62% |

0137 has the best joint result. In the order of the four score columns,
PSNR improves .337, .476, .475 and .636 dB over release. AlexNet LPIPS
improves on 93.3%, 90.3%, 90.2% and 88.6% of images. Going from 0128
to 0137 at 4× reduces H3 patch FID by .205 ± .046 and FLUX.2 by
.152 ± .037. These are local standard errors over paired images. The
same difference at 2× is small. The additional deeper supervision of
0140 helps H3 4× at some expense to FLUX.2. The [complete table](../../research/ar13_recursive/log.md#full-axis-confirmation)
compares the models directly.

## 2026-12-25 · Keeping the detail control independent

A learned HFF setting lets users change texture strength at inference.
Repeated null-HFF training can shrink that response. The
[calibration stage](../../research/ar13_recursive/calibration_v22.py)
freezes everything except the two weights and biases of the manual HFF
projection. At a common noise draw and input, compute the change from
the released student's default to a random manual setting. Train the
new projection to reproduce that change relative to its **own** default.
Only compare the first 32 channels in calibrated residual units. The
null branch bypasses this projection.

On 32 evenly spaced Axis 1k inputs with public CPU seeds, measure the
difference in normalized Immerkaer between requested HFF .25 and .90.
Use released T1 when translating and a single 100M enlargement, High,
guidance 1. Each manual response rises strictly on every image at
.25, .55, .80 and .90.

| U | Direct Ay | H3 | FLUX.2 | Calibration time |
|---|---:|---:|---:|---:|
| Release | .263 | .283 | .277 | — |
| 0117 | .128 | .143 | .132 | — |
| 0150 · latent response | .238 | .256 | .247 | 2.92 min |
| 0151 · also decoded response | .244 | .262 | .254 | 11.29 min |

Across 2,000 updates of batch two, 0150 restores about 90% of release
range. In both calibrations the other checkpoint tensors match 0117
bit for bit. In the standard Axis 192 null-HFF test, patch FID, PSNR
and LPIPS are unchanged on H3 4× and FLUX.2 2×. Keeping the manual
control separate leaves the main training budget available for repeated
enlargements.

## 2026-12-25 · Training all three sizes for longer

[Round 18](../../research/ar13_recursive/log.md#round-18--longer-fine-tuning-at-three-sizes-2026-12-25)
starts directly at the released one-step checkpoints. Train for
39,200 updates of one image at 500M, 40,000 updates of two at
100M and 48,800 updates of two at 20M. The learning rates are
3e−5, 3.5e−5 and 4e−5. Warm up over 3.5% of the run, then hold
until 45% and decay linearly. The optimizer updates on individual
batches. Update the .99 EMA every eight steps.

Use all 11 release translators, their one-call and four-call
versions, direct Ay and 512² through 2048² scenes from several
domains. Keep the final loss crop at 512². Roughly one in ten
targets now comes from a registered 2048² original. Include
translated native decode and re-encode errors and transparent
inputs. Penalize increases in local RGB error measured after
downsampling to the previous scale. Defer manual HFF calibration.
The exact source weights are in the
[500M default plan](../../research/ar13_recursive/runs/run_0152.py).

On **Axis 192**, keep the same H3, FLUX.2 and Wan single-call paths,
frozen High decoder, null HFF, guidance 1 and CUDA seeds as above.
The table reports geometric mean changes in patch FID relative to
the released student at the same size. Fidelity is averaged over
both scales and all three sources. Each row uses the final EMA.

| Student | Pass 1 / 2 / 3 / 4 | DINO weight | Δ 2× | Δ 4× | Δ dB | Δ LPIPS |
|---|---|---:|---:|---:|---:|---:|
| Release per size | — | — | 0% | 0% | 0 | 0 |
| 0152 · 500M | 80 / 14 / 6 / 0 | .2 | −14.7% | −25.6% | +.68 | −.0221 |
| 0153 · 500M | 74 / 14 / 8 / 4 | .2 | −14.7% | −25.1% | +.63 | −.0222 |
| 0154 · 500M | 80 / 14 / 6 / 0 | .5 | −15.7% | −27.1% | +.53 | −.0224 |
| 0155 · 100M | 80 / 14 / 6 / 0 | .2 | −12.2% | −21.0% | +.60 | −.0173 |
| 0156 · 100M | 74 / 14 / 8 / 4 | .2 | −11.4% | −20.2% | +.60 | −.0174 |
| 0157 · 100M | 80 / 14 / 6 / 0 | .5 | −12.5% | −21.1% | +.50 | −.0170 |
| 0158 · 20M | 80 / 14 / 6 / 0 | .2 | −17.1% | −25.3% | +.35 | −.0079 |
| 0159 · 20M | 74 / 14 / 8 / 4 | .2 | −16.5% | −24.3% | +.38 | −.0077 |

The stronger distribution loss helps the 500M model, especially
on H3 4×. Its patch FID changes from 28.905 to 27.832, with
38.915 at release. On 100M the difference is small and the weaker
loss has a .1 dB advantage. Moving more examples to deep recursion
costs the smaller students some second-pass performance. Each
configuration still improved every one of the six translated and
two direct Ay primary scores relative to release.

### Full Axis v1 1k results for round 18

For each of H3, FLUX.2 and Wan 2.1, apply the released one-call
translator once at 512² or 256². Use the same student for both
enlargements at 4×. Keep the High decoder, null HFF and guidance 1.
Use matched CUDA draws with seed 917 for translation and the image
index plus 100,000 per additional enlargement for the students.
Report 1024² patch FID and relative changes vs the released student
at each size. Net is the geometric mean change across all six routes.
PSNR and AlexNet LPIPS differences are arithmetic means.

| U | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 6.308 | 21.140 | 2.030 | 9.259 | 2.990 | 12.911 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0152 | 500M | 4.292 | 10.084 | 1.685 | 5.378 | 2.178 | 6.336 | -25.63% | -48.58% | -38.16% | +0.695 | -0.02114 |
| 0153 | 500M | 4.326 | 10.149 | 1.737 | 5.512 | 2.217 | 6.406 | -24.23% | -47.85% | -37.14% | +0.662 | -0.02076 |
| 0154 | 500M | 4.147 | 9.769 | 1.668 | 5.359 | 2.139 | 6.148 | -27.17% | -49.69% | -39.47% | +0.552 | -0.02118 |
| Release | 100M | 6.240 | 20.392 | 2.036 | 8.932 | 2.956 | 12.348 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 4.430 | 10.520 | 1.794 | 5.818 | 2.261 | 6.659 | -21.78% | -43.41% | -33.47% | +0.598 | -0.01715 |
| 0156 | 100M | 4.496 | 10.532 | 1.865 | 6.089 | 2.332 | 6.891 | -19.55% | -41.87% | -31.61% | +0.581 | -0.01682 |
| 0157 | 100M | 4.331 | 10.433 | 1.787 | 5.847 | 2.254 | 6.649 | -22.55% | -43.50% | -33.85% | +0.491 | -0.01663 |
| Release | 20M | 7.372 | 24.160 | 2.930 | 13.254 | 3.902 | 16.395 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 5.200 | 12.911 | 2.221 | 7.383 | 2.754 | 8.611 | -27.73% | -46.13% | -37.60% | +0.374 | -0.00809 |
| 0159 | 20M | 5.301 | 13.069 | 2.285 | 7.613 | 2.840 | 8.901 | -25.82% | -44.75% | -35.98% | +0.389 | -0.00806 |

All 48 translated measurements improved over their release controls.
At 500M, 0154 has the lowest patch FID on every path. On 100M,
the stronger distribution loss buys slightly better H3 2× but costs
about .1 dB. On 20M the more frequent first enlargement wins across
all six paths. Compare direct Ay inputs separately under the same
protocol, omitting translation.

| U | Size | Ay 2× | Ay 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 1.451 | 6.160 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0154 | 500M | 1.326 | 4.617 | -8.60% | -25.05% | -17.23% | +0.504 | -0.01655 |
| Release | 100M | 1.510 | 6.350 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 1.493 | 5.093 | -1.16% | -19.80% | -10.97% | +0.630 | -0.01311 |
| Release | 20M | 2.356 | 11.073 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 1.903 | 6.497 | -19.24% | -41.33% | -31.16% | +0.452 | -0.00811 |

The gain from updating the upscaler is larger for translated inputs.
H3 4× has the largest absolute improvement of the three sources,
from 21.140 to 9.769 at 500M. The model still has a failure mode on
already compressed observations. On the Axis 192 stress test with
quality 72 JPEG, FLUX.2 2× patch FID is 34.2% worse than release
for 0154 and 28.7% worse for 0155. This motivates a controlled
comparison with native compression during training.

## Round 19 · restoration in a recursive upscaler, 2026-12-25

Start from 0154, 0155 and 0158. Match the seed, schedule, batch and
order of training geometries within each size. Keep all encoders,
translators and the High decoder frozen. Only the one-step Ay
upscaler changes at inference. The original 80% / 14% / 6% split
supervises the first, second and third applications of the same model.
[Full training record](../../research/ar13_recursive/log.md#round-19--learning-to-repair-errors-in-an-intermediate-image-2026-12-25).

| Size | Parent | Continuation | Directional loss | JPEG mix | Updates | Batch | Peak rate |
|---|---|---|---|---|---:|---:|---:|
| 500M | 0154 | 0160 | 0161 | 0162 | 26,400 | 1 | 1.6e−5 |
| 100M | 0155 | 0163 | 0164 | 0165 | 27,840 | 2 | 1.8e−5 |
| 20M | 0158 | 0166 | — | 0167 | 32,800 | 2 | 2.1e−5 |

The directional penalty measures how much of the previous image
error survives after a doubling. It discourages keeping more than
65% of the error in each local frequency band. It improved PSNR,
but patch FID was worse than the matched continuation on each of
12 translated H3, FLUX.2 and Wan 2.1 paths on the 192-image screen.

The other intervention substitutes native decode → byte JPEG →
native encode → released RF1 for clean observations on 3.21–3.29%
of training examples. Use H3, FLUX.2 and Wan, vary the quality from
45 to 96 and randomize the block origin half the time. Use the same
clean target. [Training cache builder](../../scripts/data/recursive_compression.py).

### Compression test

Axis v1 first 192 at 1024², native decode and JPEG quality 72 at the
input scale, native re-encode, released RF1, one or two enlargements
and High. Use null HFF, guidance 1, translation seed 917 and matching
enlargement noise by image index, offset 100,000 at the second pass.
Report patch FID and mean fidelity differences relative to the original
student on the same damaged images. Quality 72 is absent from training.
JPEG is a trained type of corruption in 0162, 0165 and 0167.

| Student | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Δ dB | Δ LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 500M | 23.896 | 49.706 | 15.471 | 36.565 | 0 | 0 |
| 0160 | 500M | 25.665 | 41.551 | 21.051 | 35.267 | 0.457 | -0.01080 |
| 0162 | 500M | 18.801 | 33.224 | 13.111 | 25.147 | 0.422 | -0.03641 |
| Release | 100M | 23.416 | 47.410 | 15.188 | 35.295 | 0 | 0 |
| 0163 | 100M | 24.513 | 40.378 | 20.502 | 34.397 | 0.551 | -0.00591 |
| 0165 | 100M | 19.981 | 34.548 | 14.426 | 27.360 | 0.501 | -0.02891 |
| Release | 20M | 26.393 | 52.970 | 18.832 | 43.450 | 0 | 0 |
| 0166 | 20M | 25.670 | 44.174 | 20.231 | 38.149 | 0.474 | 0.00494 |
| 0167 | 20M | 21.456 | 38.450 | 15.408 | 30.847 | 0.362 | -0.01600 |

Before JPEG training every student increased FLUX.2 2× patch FID
over release, by 36.1%, 35.0% and 7.4%. After it, all 12 JPEG paths
improved, including both H3 and FLUX.2 at both scales on all sizes.

### Strong latent noise test

Same images and seeds. Inject independent Gaussian noise with
standard deviation .16 in normalized native coordinates. Decode,
clip and re-encode at the starting size without JPEG. This is an
artificial stress test. Its severity differs between codecs.

| Student | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Δ dB | Δ LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 500M | 157.947 | 158.149 | 10.695 | 26.219 | 0 | 0 |
| 0160 | 500M | 61.825 | 73.145 | 8.839 | 18.320 | 1.669 | -0.07387 |
| 0162 | 500M | 61.601 | 74.241 | 8.875 | 18.431 | 1.684 | -0.07293 |
| Release | 100M | 157.358 | 157.002 | 10.882 | 26.277 | 0 | 0 |
| 0163 | 100M | 98.631 | 91.036 | 9.390 | 19.884 | 1.542 | -0.05217 |
| 0165 | 100M | 99.339 | 91.906 | 9.381 | 19.929 | 1.555 | -0.05208 |
| Release | 20M | 156.623 | 157.417 | 12.576 | 32.070 | 0 | 0 |
| 0166 | 20M | 135.136 | 124.538 | 10.050 | 22.784 | 0.883 | -0.02510 |
| 0167 | 20M | 135.715 | 125.828 | 10.076 | 22.896 | 0.887 | -0.02483 |

JPEG training had little effect on this different error source.
Even the strongest 500M result on H3 at 2× remains far above its
clean result. The 20M student is especially vulnerable.

### Full Axis v1 1k matched comparison

Use the complete clean set at 1024², seed 917 with per-index enlargement
noise and a 100,000 offset at the next scale. Freeze the released
RF1 translation. Keep the same upscaler at every scale, guidance 1,
null HFF and the frozen High decoder. Δ 2× and Δ 4× use geometric
means of ratios against the corresponding released student over
H3, FLUX.2 and Wan. Net pools all six translated routes. Fidelity
differences are arithmetic means over the same routes.

| U | Size | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× | Wan 2× | Wan 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 6.308 | 21.140 | 2.030 | 9.259 | 2.990 | 12.911 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0154 | 500M | 4.147 | 9.769 | 1.668 | 5.359 | 2.139 | 6.148 | -27.17% | -49.69% | -39.47% | +0.552 | -0.02118 |
| 0160 | 500M | 4.137 | 9.983 | 1.640 | 5.308 | 2.112 | 6.235 | -27.93% | -49.25% | -39.52% | +0.578 | -0.02161 |
| 0161 | 500M | 4.195 | 10.249 | 1.644 | 5.340 | 2.155 | 6.346 | -27.07% | -48.39% | -38.65% | +0.652 | -0.01998 |
| 0162 | 500M | 4.149 | 10.063 | 1.647 | 5.371 | 2.115 | 6.260 | -27.74% | -48.84% | -39.20% | +0.569 | -0.02125 |
| Release | 100M | 6.240 | 20.392 | 2.036 | 8.932 | 2.956 | 12.348 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 4.430 | 10.520 | 1.794 | 5.818 | 2.261 | 6.659 | -21.78% | -43.41% | -33.47% | +0.598 | -0.01715 |
| 0163 | 100M | 4.454 | 10.405 | 1.789 | 5.822 | 2.277 | 6.711 | -21.52% | -43.46% | -33.39% | +0.631 | -0.01789 |
| 0164 | 100M | 4.533 | 10.746 | 1.809 | 5.960 | 2.298 | 6.864 | -20.52% | -41.96% | -32.08% | +0.713 | -0.01651 |
| 0165 | 100M | 4.464 | 10.422 | 1.794 | 5.832 | 2.287 | 6.746 | -21.28% | -43.30% | -33.19% | +0.631 | -0.01784 |
| Release | 20M | 7.372 | 24.160 | 2.930 | 13.254 | 3.902 | 16.395 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 5.200 | 12.911 | 2.221 | 7.383 | 2.754 | 8.611 | -27.73% | -46.13% | -37.60% | +0.374 | -0.00809 |
| 0166 | 20M | 5.116 | 12.520 | 2.196 | 7.263 | 2.730 | 8.500 | -28.60% | -47.19% | -38.60% | +0.417 | -0.00903 |
| 0167 | 20M | 5.106 | 12.479 | 2.196 | 7.269 | 2.729 | 8.495 | -28.67% | -47.25% | -38.66% | +0.410 | -0.00911 |

Direct Ay inputs remove translation from the comparison.

| U | Size | Ay 2× | Ay 4× | Δ 2× | Δ 4× | Net | Δ dB | Δ LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Release | 500M | 1.451 | 6.160 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0154 | 500M | 1.326 | 4.617 | -8.60% | -25.05% | -17.23% | +0.504 | -0.01655 |
| 0160 | 500M | 1.303 | 4.517 | -10.20% | -26.67% | -18.85% | +0.540 | -0.01739 |
| 0161 | 500M | 1.306 | 4.587 | -10.04% | -25.53% | -18.15% | +0.521 | -0.01621 |
| 0162 | 500M | 1.307 | 4.562 | -9.94% | -25.94% | -18.33% | +0.533 | -0.01711 |
| Release | 100M | 1.510 | 6.350 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0155 | 100M | 1.493 | 5.093 | -1.16% | -19.80% | -10.97% | +0.630 | -0.01311 |
| 0163 | 100M | 1.475 | 5.118 | -2.36% | -19.40% | -11.29% | +0.665 | -0.01410 |
| 0164 | 100M | 1.493 | 5.242 | -1.16% | -17.46% | -9.68% | +0.641 | -0.01279 |
| 0165 | 100M | 1.475 | 5.126 | -2.30% | -19.27% | -11.19% | +0.657 | -0.01393 |
| Release | 20M | 2.356 | 11.073 | +0.00% | +0.00% | +0.00% | +0.000 | +0.00000 |
| 0158 | 20M | 1.903 | 6.497 | -19.24% | -41.33% | -31.16% | +0.452 | -0.00811 |
| 0166 | 20M | 1.866 | 6.442 | -20.83% | -41.82% | -32.13% | +0.506 | -0.00922 |
| 0167 | 20M | 1.868 | 6.448 | -20.72% | -41.77% | -32.05% | +0.500 | -0.00920 |

### Separating time, directional feedback and compression

The next table uses the reference in each row. Positive percentages
mean worse patch FID. ± is one first-order paired standard error for
resampling benchmark images, keeping all routes and patches of an
image together. It excludes training and sampler seed variation.
LPIPS tail counts images whose average LPIPS increased more than .02.

| Size | Reference | Trial | 2× % | 4× % | Net % | Δ dB | Δ LPIPS | LPIPS tail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500M | 154 | 160 | -1.05 ± 0.55 | 0.88 ± 0.81 | -0.09 ± 0.58 | 0.026 | -0.00044 | 1 |
| 500M | 160 | 161 | 1.20 ± 0.26 | 1.68 ± 0.33 | 1.44 ± 0.24 | 0.074 | 0.00163 | 0 |
| 500M | 160 | 162 | 0.27 ± 0.19 | 0.79 ± 0.31 | 0.53 ± 0.21 | -0.009 | 0.00036 | 0 |
| 100M | 155 | 163 | 0.33 ± 0.41 | -0.08 ± 0.57 | 0.12 ± 0.43 | 0.033 | -0.00074 | 0 |
| 100M | 163 | 164 | 1.27 ± 0.17 | 2.64 ± 0.26 | 1.95 ± 0.18 | 0.082 | 0.00138 | 0 |
| 100M | 163 | 165 | 0.31 ± 0.12 | 0.28 ± 0.16 | 0.30 ± 0.12 | -0.000 | 0.00005 | 0 |
| 20M | 158 | 166 | -1.21 ± 0.36 | -1.98 ± 0.55 | -1.59 ± 0.40 | 0.043 | -0.00094 | 0 |
| 20M | 166 | 167 | -0.09 ± 0.09 | -0.10 ± 0.13 | -0.10 ± 0.09 | -0.007 | -0.00008 | 0 |

- Additional steps alone helped the 20M student most. For 500M and
  100M the net change in patch FID is too small to call.
- Projected residual feedback increased PSNR by .074–.082 dB and
  worsened both LPIPS and patch FID. Keep the earlier drift penalty.
- The JPEG substitution costs .53% / .30% / −.10% on clean
  translated patch FID vs the matched continuation. This is small
  beside the 192-image restoration gain. Use 0162, 0165 and 0167
  as starting points. Retain 0154 as the best clean 500M 4×
  reference across these three sources.

### What the aggregate misses

Average within each image over the three released translators.
The last columns give the ratio of summed adjacent-pixel gradient
magnitudes to those in the target, in the smoothest and most highly
textured 100 targets. An exact match in amount does not establish
that details are in the right places. Compare LPIPS and PSNR too.

| U | Scale | LPIPS worse | By >.02 | Lost >1 dB | Smooth stock → tuned | Textured stock → tuned | Textured Δ dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 162 | 2× | 19 | 0 | 0 | 112.2% → 103.0% | 77.7% → 85.2% | 0.159 |
| 162 | 4× | 73 | 20 | 11 | 129.0% → 109.9% | 55.6% → 78.1% | -0.107 |
| 165 | 2× | 31 | 1 | 0 | 110.6% → 103.4% | 80.5% → 84.0% | 0.262 |
| 165 | 4× | 65 | 15 | 3 | 129.8% → 111.8% | 58.9% → 75.2% | 0.073 |
| 167 | 2× | 103 | 2 | 0 | 112.7% → 102.1% | 80.0% → 83.6% | 0.088 |
| 167 | 4× | 174 | 46 | 1 | 131.7% → 110.6% | 58.3% → 74.3% | -0.041 |

At 4× the 500M model reduces excess texture on smooth images
and restores more contrast on the most textured tenth. The latter
group loses .107 dB despite an average .102 reduction in LPIPS.
In 20M there are 46 out of 1,000 images with more than .02 worse
LPIPS. Aggregate patch FID alone would hide these regressions.

Axis rows 0263, 0572 and 0437 have the three largest 20M LPIPS
increases at 4× after averaging over H3, FLUX.2 and Wan. Row 0263
is the worst for all three sizes. LPIPS rises .090, .084 and .143
for 500M, 100M and 20M. In the FLUX.2 20M crop the grain over the
dunes becomes an unusually dense, regular pattern. Enlarging the
student alone does not solve this case. For row 0572 both larger
students improve LPIPS while 20M gets .092 worse. The side-by-side
viewer includes all three examples under Research, FLUX.2, 4×.

## Recovery of the measured checkpoints · 2026-12-25

The private R2 prefix `ar13_recursive_r19_20261225` contains the original
training-format EMAs and their three inference exports. This is the
**pre-calibration** snapshot. It reproduces the measured automatic setting.
The contents were read back from R2. A separate restore passed the tensor
and metadata checks against the released files.

```bash
folder=outputs/exports/Steppe-AyVAE-Recursive-R19
python -I scripts/analysis/ar13_recursive/artifacts.py restore \
  --prefix ar13_recursive_r19_20261225 \
  --digest 0b61255768ed07e08902e1682bf10fd6b419f5a8ed32a986d0517e6027ac3a1b \
  --directory "$folder" --only exports
python -I scripts/analysis/ar13_recursive/check_release.py --family upscalers --release "$folder"
```

Use repository credentials for recovery. The second command requires the
[reference exports](../../docs/pipelines/ayvae.md#ar13-frozen-ayvae-fine-tuning).
Omit `--only exports` to recover the training checkpoints too. Each folder
contains a manifest with filenames, size, training run and both SHA-256
digests. Keep the translator and upscaler folders separate.

## Public loader and manual controls · 2026-12-25

### Manual response on the public runtime

Use released one-call translation, the public CPU draws and High.
For each scale use the same 32 evenly spaced Axis examples in each
of three groups, direct Ay, H3 and FLUX.2. At 4× set the same label
on both calls. The span is mean decoded normalized Immerkaer at .90
minus that at .25. Retained averages the group ratios to Steppe 2.0.
Minimum monotonicity is the lowest fraction of images in a group with
strict increases over .25, .55, .80 and .90 at guidance 1. Level MAE
compares the four group means with their release counterparts.
Guidance Δ is the response to 1 → 1.6 at .90. Compare clipped pixel
fractions at this upper setting to release in percentage points.
The PSNR change compares .90 at guidance 1 to automatic detail on
the same candidate.

| Size | U | Gain | Scale | N | Stock span | New span | Retained | Min monotone | Level MAE | Guidance Δ | Clip Δ pp | PSNR .90 vs null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100M | 176 | 1.17 | 2× | 3 | 0.274 | 0.258 | 94.2% | 100.0% | 0.0133 | 0.036 | -0.108 | -0.28 |
| 100M | 176 | 1.17 | 4× | 3 | 0.551 | 0.528 | 95.8% | 100.0% | 0.0339 | 0.052 | -0.228 | -0.44 |
| 20M | 177 | 1.17 | 2× | 3 | 0.261 | 0.244 | 93.4% | 100.0% | 0.0198 | 0.034 | -0.113 | -0.31 |
| 20M | 177 | 1.17 | 4× | 3 | 0.535 | 0.489 | 91.4% | 100.0% | 0.0225 | 0.047 | -0.199 | -0.43 |
| 500M | 178 | 1.17 | 2× | 3 | 0.281 | 0.159 | 56.3% | 100.0% | 0.0492 | 0.005 | -0.102 | -0.10 |
| 500M | 178 | 1.17 | 4× | 3 | 0.541 | 0.364 | 67.3% | 100.0% | 0.0942 | 0.010 | -0.238 | -0.21 |
| 500M | 179 | 1.32 | 2× | 3 | 0.281 | 0.191 | 67.6% | 100.0% | 0.0400 | 0.006 | -0.104 | -0.13 |
| 500M | 179 | 1.32 | 4× | 3 | 0.541 | 0.420 | 77.7% | 100.0% | 0.0786 | 0.011 | -0.240 | -0.26 |

Use 0179 for 500M, 0176 for 100M and 0177 for 20M. The higher 500M gain retains 67.6% and 77.7% of the
released slider span at 2× and 4×, compared with 56.3% and 67.3% for
0178. It also gives smaller level errors. Every tested image showed a
strictly increasing response across the four settings. The 100M and
20M models retain 91–96% of the original span. Expect a narrower range
and weaker guidance response on 500M. Use automatic detail for the
benchmark operating point.

On the 192-image Axis screen with the standard research sampler,
the six selected comparisons with the corresponding uncalibrated
parents have identical patch FID, FID, PSNR, LPIPS and all nine
saved per-image arrays. These are FLUX.2 2× and H3 4× at each size.
The [verification script](../../scripts/analysis/ar13_recursive/qualification.py)
also checks matching tensor fingerprints before manual conditioning.

### Non-square inputs and tiled decoding

The public runtime is ComfyUI-Steppe 2.0.0. For each size, test each
of the eleven translators at one and four calls and direct Ay. Use
both 4D and singleton-time 5D translation inputs. Require identical
outputs. Run two successive 2× steps, automatic detail, guidance 1,
seed 917 for translation and independent seeds for the two steps.
Decode the same final latent with High, Medium and Low, both full
frame and with 512-pixel decoder tiles. This produces 69 pairs per
size. Use 208×304 crops from Axis row 0323 for opaque inputs and
208×240 crops of a reserved Prism layer with substantial transparency
for Ming and Qwen.

Cells compare the stock and recursive upscalers at the same size.
Errors measure the difference between full and tiled decoding in
8-bit pixel levels. Peak MAE is the worst per-pair mean error.
Largest RGB error is a single-channel pixel maximum. The final column
is the minimum standard deviation of the High alpha channel in
[0, 1] across the transparent inputs.

| Size | Paths | Pairs | Mean RGB MAE | Peak RGB MAE | Peak opacity MAE | Largest RGB error | Min opacity σ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500M | 23 | 69 | 0.0095 → 0.0114 | 0.0279 → 0.0332 | 0.0094 → 0.0093 | 6.97 → 3.36 | 0.497 → 0.497 |
| 100M | 23 | 69 | 0.0103 → 0.0111 | 0.0300 → 0.0332 | 0.0100 → 0.0133 | 9.96 → 1.81 | 0.497 → 0.497 |
| 20M | 23 | 69 | 0.0099 → 0.0106 | 0.0285 → 0.0297 | 0.0099 → 0.0121 | 5.73 → 3.24 | 0.497 → 0.497 |

The check verifies shapes, finite values, metadata, nonuniform
transparency and loader compatibility. The results measure decoder
tiling after upscaling the full latent. This test does not establish
equivalence of independently upscaled tiles.

### Four central doublings

Use the city photograph at Axis v1 row 0720. Encode the 1024² input in
FLUX.2 and compare native Steppe 1.x 200M with stock and Recursive
Steppe 2.0. For the latter two, translate once with the released
one-call translator, seed 917. Use public CPU draws, guidance 1,
automatic detail and seeds 720, 100720, 200720 and 300720. Keep up
to 2048² of central context before each doubling and save the center
1024² from each decode. Use Ay High on the translated paths.

Each column shows RMS RGB error in 8-bit levels after averaging the
result back to the original photograph's central region. The last
column instead compares with the previous enlargement. Lower is better.

| Model | 2× | 4× | 8× | 16× | 16× change from 8× |
|---|---:|---:|---:|---:|---:|
| 1.x 200M | 8.51 | 13.65 | 19.43 | 29.98 | 12.71 |
| 2.0 500M | 10.46 | 12.89 | 14.90 | 16.73 | 2.34 |
| Recursive 500M | 9.79 | 11.64 | 13.32 | 14.88 | 2.44 |
| 2.0 100M | 10.66 | 13.26 | 15.29 | 17.29 | 2.91 |
| Recursive 100M | 9.92 | 11.72 | 13.43 | 15.29 | 4.08 |
| 2.0 20M | 11.10 | 13.91 | 16.44 | 19.13 | 3.58 |
| Recursive 20M | 10.59 | 13.00 | 15.15 | 17.14 | 4.13 |

Here Recursive 500M keeps the rows of windows more regular than stock
500M. Both avoid the strong red cast that appears on the native path.
The new models reduce cumulative error at all four scales for each
size, even though every final step changes slightly more than stock.
The windows still soften and the 16× rendering synthesizes texture.
This checks stability on one example. It cannot establish what the
building actually looks like up close.

Open `outputs/analysis/ar13_recursive/zoom.html` or inspect the PNGs
under `outputs/analysis/ar13_recursive/zoom/flux2/0720/` in
`native`, `stock500`, `stock`, `stock20`, `final500`, `final100`
and `final20`. For the deepest crop choose `16x.png`.

## Public sampling and restoration · 2026-12-25

The exported 100M checkpoint 0176 uses the one-call Steppe 2.0
translators and the unchanged AyVAE High decoder. Evaluate at 1024²
on Axis v1 1k with the actual ComfyUI-Steppe 2.0.0 loader, automatic
detail, guidance 1, CPU draws, translation seed 917 and image-index
enlargement seeds with the usual 100,000 offset. Stock uses the
same translator and 100M student. The legacy column uses a 200M
native Steppe 1.x model, a small FLUX.2 decoder and the H3-to-FLUX.2
translator when required. These rows directly compare the deployed
paths. The primary research numbers use different random draws.

| Public chain | T/U | 1.x | 2.0 | AR13 | vs 1.x | vs 2.0 | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2:100:2:upscaler | —/176 | 1.7102 | 2.0714 | 1.7963 | +5.0% | -13.3% | 30.43 | +0.60 | 0.0546 | -0.0065 | 129.8 |
| flux2:100:4:upscaler | —/176 | 4.9189 | 8.5878 | 5.6142 | +14.1% | -34.6% | 26.62 | +0.76 | 0.1396 | -0.0272 | 137.2 |
| h3image:100:2:upscaler | —/176 | 3.8676 | 6.3235 | 4.4634 | +15.4% | -29.4% | 26.33 | +0.47 | 0.1166 | -0.0076 | 127.9 |
| h3image:100:4:upscaler | —/176 | 12.7123 | 19.3053 | 10.1020 | -20.5% | -47.7% | 23.55 | +0.69 | 0.2307 | -0.0303 | 136.5 |

### Independent photographs

Repeat the 4× public comparison on 1,000 disjoint 4klsdb photographs
at 1024². Use the same models and settings, without a legacy control.

| Public chain | T/U | 1.x | 2.0 | AR13 | vs 1.x | vs 2.0 | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2:100:4:upscaler | —/176 | — | 6.8641 | 3.9968 | — | -41.8% | 26.93 | +0.75 | 0.1282 | -0.0283 | 139.0 |

### Damaged inputs on all 1,000 Axis images

Use 100M EMA 0176 at 2× with released RF1, automatic detail, guidance
1, High, CUDA seed 917 for translation and the image index for the
enlargement. Use the same damaged input for stock and Recursive. Keep
the clean 1024² target for both. JPEG is quality 72. Noisy is the
strong latent perturbation used in the restoration screen.

| Input | Defect | Stock | Recursive | Δ patch FID | Δ dB | Δ LPIPS |
|---|---|---:|---:|---:|---:|---:|
| h3image | jpeg | 9.875 | 7.147 | -27.63% | +0.413 | -0.01261 |
| h3image | noisy | 124.489 | 76.294 | -38.71% | +2.460 | -0.08573 |
| flux2 | jpeg | 5.561 | 4.817 | -13.38% | +0.518 | -0.01151 |
| flux2 | noisy | 3.277 | 2.497 | -23.82% | +0.375 | -0.00638 |

### Untouched generated latents

Use the original AR12 generator outputs directly, with released
one-call translation, stock or exported 100M, public CPU seeds,
automatic detail, guidance 1 and High. The maximum output side is
4096. For each generator, all 40 inputs fit at 2× and 16 square
1024² inputs fit at 4×. Match the latent hash, random seed, model
hashes and crop positions. Compare median drift in coarse RGB levels
to the native decode. Measure also the 90th percentile over images,
the number with less drift, chroma error, activity on quiet regions
and the fraction of clipped channels. The reference does not supply
ground truth for the new texture.

| Source | M | Scale | N | Drift | p90 | Lower drift | Chroma | Flat activity | Clipped | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3image | 100 | 2× | 40 | 2.05 → 2.22 | 2.90 → 2.94 | 7 | 7.33 → 7.77 | 2.68 → 2.92 | 0.27% → 0.09% | 8.15 |
| h3image | 100 | 4× | 16 | 2.09 → 2.43 | 2.46 → 3.01 | 2 | 7.33 → 7.79 | 1.92 → 2.65 | 0.50% → 0.09% | 8.12 |
| flux2 | 100 | 2× | 40 | 1.35 → 1.32 | 2.29 → 2.13 | 34 | 5.19 → 5.26 | 2.06 → 1.94 | 0.08% → 0.05% | 8.15 |
| flux2 | 100 | 4× | 16 | 1.41 → 1.32 | 2.02 → 1.95 | 14 | 5.06 → 5.18 | 2.44 → 1.71 | 0.22% → 0.10% | 8.12 |

### Held-out transparent layers

Use 256 reserved Prism layers at 512². Start at 256² or 128² with
direct Ay or a released one-call Ming or Qwen translator. Use EMA,
automatic detail, guidance 1, frozen High, translation seed 917 and
zero opacity noise in the translator. The last 2× seed is 7081. At
4× the earlier pass uses 107081. The count column lists source groups.
Each cell averages those groups and compares Steppe 2.0 to Recursive.
Alpha, edge and interior errors use unit range. Composite PSNR averages
the black and white backgrounds. The interior statistic normalizes
off-edge error by all pixels.

| Student | Scale | Count | Alpha MAE | Edge MAE | Interior MAE | Composite dB |
|---|---:|---:|---:|---:|---:|---:|
| 500M | 2× | 3 | 0.00303 → 0.00248 | 0.04785 → 0.03973 | 0.00028 → 0.00020 | 33.77 → 35.06 |
| 500M | 4× | 3 | 0.00798 → 0.00612 | 0.12611 → 0.10071 | 0.00074 → 0.00033 | 27.95 → 29.41 |
| 100M | 2× | 3 | 0.00301 → 0.00256 | 0.04767 → 0.04114 | 0.00027 → 0.00019 | 33.37 → 34.79 |
| 100M | 4× | 3 | 0.00772 → 0.00631 | 0.12283 → 0.10363 | 0.00067 → 0.00035 | 27.81 → 29.23 |
| 20M | 2× | 3 | 0.00306 → 0.00269 | 0.04830 → 0.04324 | 0.00028 → 0.00021 | 33.44 → 34.10 |
| 20M | 4× | 3 | 0.00775 → 0.00659 | 0.12341 → 0.10800 | 0.00066 → 0.00039 | 27.80 → 28.70 |

### Interpretation

On Axis with the public sampler, 100M improves both scales after both
translators relative to Steppe 2.0. The gap to the legacy 200M
pipeline depends on the source and depth. H3 4× is 20.5% better on
patch FID, with a paired difference of −2.610 ± .278 local standard
error and +1.00 dB PSNR. At H3 2×, FLUX.2 2× and FLUX.2 4× the
legacy pipeline still has lower patch FID. These are end-to-end
comparisons with different decoders and parameter counts.

On the independent 4klsdb photographs, FLUX.2 100M 4× improves
patch FID 41.8% over Steppe 2.0, or −2.867 ± .109, and improves
LPIPS on 994 of the 1,000 images. This is a check on one specific
chain. The H3 holdout replay did not fit in the remaining allocation.

JPEG and strong latent perturbation results both improve on Axis.
A patch FID of 76.29 for severe H3 damage still leaves a large error.
On generated FLUX.2 latents the new model reduces coarse drift in
34 of 40 comparisons at 2× and 14 of 16 at 4×. The inspected canopy
crop keeps the same major veins with less granular foliage between
them. On generated H3 the results are mixed. Clipping drops and color
drift grows. Only 7 of 40 and 2 of 16 have less coarse drift, and
activity in quiet regions increases. Check those regions before
deploying on unfamiliar generated inputs. The same 16 square samples
appear at both scales.

All 18 matched transparency paths reduce both opacity and edge MAE.
Composite PSNR increases between .56 and 1.96 dB across individual
paths. The gain includes direct Ay as well as both translated sources.
This covers reserved Prism layers at 512² and two backgrounds.

### FLUX.2 with the selected 500M model

Repeat the public Axis v1 1k comparison at 1024² with 500M EMA
0179 and the same released one-call translator, guidance 1,
automatic detail, public CPU seeds and Ay High as in the 100M
comparison. Changes in the first table use the 500M Steppe 2.0
baseline unless labeled 1.x. The legacy reference remains the
native 200M FLUX.2 pipeline.

| Public chain | T/U | 1.x | 2.0 | AR13 | vs 1.x | vs 2.0 | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux2:500:2:upscaler | —/179 | 1.7102 | 2.0461 | 1.6487 | -3.6% | -19.4% | 30.49 | +0.55 | 0.0525 | -0.0085 | 216.5 |
| flux2:500:4:upscaler | —/179 | 4.9189 | 8.9114 | 5.2292 | +6.3% | -41.3% | 26.63 | +0.63 | 0.1366 | -0.0323 | 245.5 |

Against the native Steppe 1.x reference, using the same 1,000 images
and local standard errors from the paired image influences, the
measurements are as follows.

| Public | T/U | Base | New | Δ patch FID ± SE | Δ PSNR | Δ LPIPS | LPIPS wins | Time ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flux2:500:2:upscaler | —/179 | 1.7102 | 1.6487 | -0.0615 ± 0.0328 | -0.316 | +0.00144 | 34.3% | 1.57× |
| flux2:500:4:upscaler | —/179 | 4.9189 | 5.2292 | +0.3102 ± 0.1379 | +0.052 | -0.00594 | 64.1% | 1.58× |

At 2× the 500M model reaches a slightly lower patch FID than 1.x.
The difference is less than two local standard errors and the
legacy model retains better PSNR and LPIPS. At 4× the patch FID
gap to 1.x narrows from 14.1% with 100M to 6.3% with 500M. The
500M model improves average LPIPS at 4× but costs about 58% more
time than 1.x here. Both scales clearly improve over Steppe 2.0.
Use [the public comparison commands](../../docs/pipelines/ayvae.md#reproduce-the-final-ar13-public-sampling-comparisons)
to reproduce these results.
