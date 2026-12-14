# Experiment log — AR10 RGBA

[Protocol](instruction.md)

## Status

**Finished on 2026-12-14** after seven rounds on four RTX 5090s.
[Production handoff](handoff.md) · [Final recipe](#ar10-summary-after-seven-rounds) · [Complete results](../../reports/vaes/ar10_rgba.csv).

All 28 timed VAEs and the untuned two-copy control were measured.
Each received a separate real-layer DiT test. Evaluate RGB alone
using the original 32-channel code. Round 7 was the last round.
All weights stayed local. Production is a separate session.

## Key findings

- With frozen RGB 0133, 0042 (32 + 16) gives 1.960 native
  composite FID, .882 thin-text Dice and .3076 on Axis v1 1k.
  0041 (32 + 8) gives the best short layer DiT FID, 69.84
  versus 74.44 for 0042 and 74.93 for Ming. One training seed.
  Both use a reversible opacity curve, L1 in transformed
  grayscale units and KL at the narrow width.

- On 0133 photo means, 32 + 16 channels with noise and prediction
  loss on the extra zeros gave 131.62 FID versus 122.35 on RGB
  alone. Keeping padding zero and masking its loss gave 121.59
  or 122.25 depending on the input weight scale. Use FP16 to
  store shifted alpha. Use training RMS scaling without centering
  to retain an exact zero.

- On Imagenette, training on the original 32-channel RGB part of
  0028 or 0037 gives 122.351715 FID and bitwise identical DiT EMA
  tensors to 0133 at 15,136 updates. Learning all 64 channels of
  0028 gives 151.75. Substituting clean zeros gives 141.30.
- Zero opaque coordinates work on 0037 and 0038 up to 1080p,
  including all borders. The effect on composite FID is under
  .003 in both models. See [the standalone codecs](alpha/README.md).

- The linear 32 → 16 → 32 alpha maps of 0037 give 2.6083 composite
  FID versus 4.3679 direct, 3.9595 nonlinear and 2.7883 for Ming.
  The linear model erases more genuine faint opacity, 15.9% versus
  2.1% for 0039. Preserve the full teacher through projection tests.

- With 32 + 8, 0031 has 73.41 layer FID and 79.05 mask FID at
  15,136 DiT updates. Full 32 + 32 after tuning gives 99.61 and
  104.32. Photo FID improves from 154.82 to 131.44. The layer FID
  difference against Ming (74.93) needs a seed repeat.

- Tuning the full alpha copy 0029 gives .00173 opacity MAE, .00907
  edge error and .956 thin-text Dice. FID rises to 4.164 from 3.269.
  0030 transmits 16 opacity coordinates with .880 text Dice. At
  four coordinates 0015 still beats the directly pruned full network.

- Two unmodified local copies (0028) excel on alpha and fine detail
  but generated layers lose quality (89.22 vs 80.42 FID for 0015).
  The full reconstruction FID falls from 3.27 to 1.74 when removing
  only byte-one opacity. On 14 layers with very faint interiors this
  increased the share of those pixels erased from 1.6% to 32.5%.

- 0015 trained a 1.21M opacity path separately, leaving 0133 exact.
  Its 30-minute composite FID was 3.21 versus 4.12 for 0016, which
  read 60 RGB features. 0016 led at equal updates, tolerated noise
  better and had a strong failure on color hidden under transparent text.

- With 32 + 4, rendering random color composites for the auxiliary
  VGG loss without Gram (0009) reached 86.62 matched layer FID. The
  smooth base (0011) scored 104.99. It reproduces flat levels well
  directly and performs poorly once codes are imperfect.

- Remove only the auxiliary Gram term. The proposed RGA loss with
  VGG (0008) moved from 9.91 to 5.58 FID, close to the 5.35 of
  direct alpha supervision with eight side channels (0010). The
  smooth base (0011) preserved opaque photos exactly but more than
  doubled the alpha response to noise relative to 0010.

- With 0004 the matched layer DiT FID reached 88.55 from 100.84
  for 0002. Thin text Dice still favors shared 36 over 0004 (.621 vs
  .384). The independent branch has low error on smooth translucency.

- A split 32 + 4 model with direct alpha L1 (0004) reached 6.78
  composite FID. Adding perception on random composites (0006) tied
  on FID, improved LPIPS and reduced jitter. Both improve on the
  starting RGA loss. Restoring only alpha at source edges moves 0004
  to 1.96. Restoring only color moves it to 6.68.

- Round 1 favors shared 36 on native composite FID and independent
  32 + 4 on Axis and several natural matte sets. Both miss fine native
  edges that Ming can preserve. A single independent alpha channel is
  particularly weak with the starting loss and budget.

- At a fixed 15,136 DiT updates, 0000 is near AR09 0133 on photo FID,
  but Ming leads the three tested AR10 models on generated layer FID.
  Shared representations currently depend strongly on hidden colors.
- The held-out sample separates 1,024 design assets with native foreground color
  from 660 photo mattes and two authored controls. The original photograph
  at intermediate opacity is unsuitable as an isolated color label.

## Source checks · 2026-12-13

The [inspection script](../../scripts/analysis/rgba/inspect_sources.py)
uses public byte ranges in two pinned Parquet shards. It reads row group
zero only. All counts below are local measurements of this convenience
sample. They do not estimate the fraction of the full dataset that
passes. Only aggregate counts were saved.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/inspect_sources.py
```

**Designed layers.** [Crello](https://huggingface.co/datasets/cyberagent/crello/blob/main/README.md)
contains pre-rendered elements from graphic design templates. In the first
100 training designs, all 390 text elements were RGBA PNGs with both
zero and partial alpha. Of those, 183 measured at least 256 pixels on
the longer side. Of 485 SVG raster layers, 369 had partial alpha and
85 had at least one alpha value in 26–229 after eroding the positive
support by four pixels. Nine of 87 image layers also met that interior
test. These are candidates for inspection. The test alone cannot
identify a transparent object. The stored per-layer opacity can
differ from unity. Check its rendering semantics before applying it.
Split by template and remove repeated art across splits. Preserve
thin strokes at native resolution.

**Fur and hair.** [AM-2k](https://github.com/JizhiziLi/GFM#am-2k)
provides natural animal photos and manually labeled mattes.
In the first 19 [training examples](https://huggingface.co/datasets/nobg/am2k-rgba)
all masks contained intermediate alpha. Every RGBA file was exactly
the supplied RGB photograph plus its corresponding mask, including
the fractional-alpha pixels. Treat it as a matte annotation. For
high-confidence color supervision use sources with isolated foreground
color or separately validated color recovery.

**Transparent objects.** [Transparent-460](https://github.com/AceCHQ/TransMatting#transparent-460-dataset)
is a candidate for this category. Its authors specify noncommercial
research conditions and a separate process for commercial use.
Kept out of the training pool pending a suitable source and terms
for the intended model. No request for commercial access was sent.
The [Alpha Matting site](https://www.alphamatting.com/datasets.php)
also supplies training foreground colors under noncommercial terms.
Neither source was counted as verified production data. Prefer
original artist layers, licensed cutouts and actual transparent
elements for the production pool.

Before freezing a benchmark, inspect real examples composited over
black, white, complementary colors and new photo backgrounds. Reject
baked-in checks, visible halos, masks with lost fine structures and
near duplicates. Include both edges and variable opacity away from
edges. Synthetic masks over opaque photographs cannot establish
the quality of this use case.

## Distinguishing soft edges from transparent interiors

**2026-12-13.** The second source check uses the same pinned training rows. Remove
four pixels from the boundary of the positive support. Require at
least 1,024 surviving pixels, at least 10% of them in [26, 229],
and 32 or more code values between the 5th and 95th percentiles.
These thresholds are a screening heuristic. Store the statistics
for each candidate so they can be inspected later. Thin lettering,
fur and uniformly translucent panels belong in separate strata even
when they fail this screen.

| Source | Examined | Any interior alpha in [26, 229] | Varied interior | Varied and longer side ≥ 256 |
|---|---:|---:|---:|---:|
| Crello image | 87 | 9 | 0 | 0 |
| Crello SVG | 485 | 85 | 5 | 1 |
| Crello text | 390 | 28 | 0 | 0 |
| AM-2k animal masks | 19 | 19 | 0 | 0 |

A few genuinely semitransparent layers provide positive controls.
The [script](../../scripts/analysis/rgba/inspect_sources.py) verifies
each PNG's SHA-256 digest before decoding. The artwork pages below
identify the three layers as CC0. Each result uses the native stored
alpha plane. No source PNGs or training examples were retained.

| Artist layer | Native size | Remaining pixels | Midrange share | p05 / p50 / p95 |
|---|---:|---:|---:|---|
| [aloknarula](https://opengameart.org/content/transparent-bubble-soap-bubble) | 512² | 141,761 | 78.9% | 8 / 65 / 183 |
| [cogitollc](https://opengameart.org/content/bubble) | 256² | 45,855 | 89.5% | 13 / 92 / 213 |
| [AlejandroHaibi](https://opengameart.org/content/bubble-0) | 64² | 0 | — | — |

The first two supply independent examples of authored opacity. The
third confirms that a fine outline can have an empty interior. Keep
these as sanity checks outside the training pool. The sample is too
small and too similar in subject to estimate reconstruction quality.
Finding and inspecting a diverse collection of real transparent
foregrounds is still open. In particular, alpha-edge counts alone
would give a misleading impression of how much of this case is covered.

## Round 0 · approved setup and storage · 2026-12-13

The user authorized cleanup and the start of the proposed comparisons.
Before deleting any checkpoint, matched all 25 final SHA-256 digests in
the AR09 release-options CSV. Retained all their checkpoints, including
the nine rows in the [short table](../../reports/vaes/ar09_distillation.md#choosing-a-decoder),
as well as the 0133 DiT and Steppe models. Deleted 193.6 GiB of
superseded AR09 weights, development scripts, smoke artifacts, old logs
under `dev/` and derived arrays. All 25 final digests matched again.
Preserved AR09 reports, run files, benchmark scores, local PNGs, RGB
training data, native references, Imagenette pixels and the KVAE moments.
Deleted weights have no off-machine backup from this search. No uploads.

### Data freeze

[Acquisition](../../scripts/data/download_ar10.py) checked 57 pinned
Parquet shards and four additional artwork files. [Indexing](../../scripts/data/index_ar10.py)
found 70,396 text layers, 44,647 artwork layers and 3,108 image layers
after the first size, format and opacity checks. The [splitter](../../scripts/data/split_ar10.py)
respects Crello's template cluster splits and prioritizes held-out
subjects. It rejects exact RGB or tight alpha duplicates and compares
tight 32² alpha thumbnails up to reflection and scale, using a cosine
threshold of 0.985 or a 64-bit DCT hash distance of at most five bits.
It excluded 2,599 exact repetitions including within-train duplicates and
8,617 close matches to the evaluation set. Such screening cannot rule
out every reuse of a subject. The [view cache](../../scripts/data/cache_ar10.py)
contains 81,556 training and 3,372 evaluation crops. No fully empty or
fully opaque crop. Constant-plane tests are separate.

| Source or stratum | Training assets | Test assets | Supervision or scoring |
|---|---:|---:|---|
| Crello lettering | 8,192 | 384 | Native color and matte |
| Crello art | 8,192 | 384 | Native color and matte |
| Crello cutout | 1,501 | 160 | Native color and matte |
| Crello varied interior | 796 | 96 | Native color and matte |
| AM-2k | 1,631 | 160 | Train alpha and fully opaque color, test alpha |
| Kenney effects | 77 | 0 | Native layer |
| AIM-500 | 0 | 500 | External matte check, 34 transparent objects |
| Two bubble controls | 0 | 2 | Excluded from the native composite distribution |
| **Total** | **20,389** | **1,686** | |

[Kenney's sprites](https://opengameart.org/content/particle-pack-80-sprites)
and [smoke pack](https://opengameart.org/node/28000) supply authored
transparency. [AIM-500](https://github.com/JizhiziLi/AIM) adds real
glass, smoke, drops and netting as well as natural photographs. Use its
[source fields](https://huggingface.co/datasets/nobg/AIM-500)
only for the held-out matte tests. Qualitative inspection used two-color
composites. [Repeat the grid](../../scripts/analysis/rgba/compare.py) to
inspect foregrounds. The soft-interior heuristic also captures shadows
and gradients. Use the separate AIM transparent stratum for object mattes.

| Cache | SHA-256 of RGBA bytes including NPY header |
|---|---|
| Training | `0dbd7c1783a52b23eb3f97dd52d0719499847b6872bb33b3de439a9e687e4304` |
| Evaluation | `5490d0d846d96e3d3fc8120b7433021d6c960b7105f4fbc7f0af57cc082f09e6` |

### Numerical and implementation checks

The initial GPU covariance solver failed on a single background with
2,048 samples for 2,048 features. The centered covariance is singular.
Before the first round, adopted FP64 CPU centered cross-matrix singular
values for groups with at most 2,048 renders. Use the AR09 symmetric
covariance implementation above that size. The pooled reference and the
black subset both returned zero self-distance. Ming on black gave
5.5860735 by direct SVD and 5.5860712 by the covariance identity. The
first failed reference pass contributed no results. Kept the standard
Axis metric code unchanged.

CPU 64 × 128 FP32 [initialization test](../../scripts/analysis/rgba/initialization.py)
for each candidate gave zero maximum error in the original 32 means,
log variance and RGB output. Initial alpha was one. After randomizing
the new output head, neither independent branch passed gradients to
the other in either half. These are structural checks on initialization.
Post-training response and learnability remain separate tests.

### Reference measurements

All rows use [the fixed protocol](instruction.md#measures-used-for-selection),
bf16 raw weights, posterior means and no HFF. Native is 1,024 held-out
design layers, two crops and four backgrounds each. The photo score
uses 1,000 opaque 1024² Axis v1 images. Decoder time is one batch-one
forward on an RTX 5090 at 1024². Alpha errors use the 0–1 scale.

| Reference | Axis patch FID | PSNR | Decode ms | Composite patch FID | Composite PSNR | LPIPS | Native alpha MAE | Edge MAE | AIM transparent MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial local KVAE, always opaque | 3.8944 | 32.45 | 82.84 | 42.9345 | 9.36 | .48961 | .79779 | .55236 | .81470 |
| 0133, always opaque | .3076 | 38.27 | 90.96 | 40.9885 | 9.36 | .48799 | .79779 | .55236 | .81470 |
| 0133 with true alpha | .3076 | 38.27 | 89.65 | 1.3645 | 51.20 | .00176 | 0 | 0 | 0 |
| Ming / Qwen-Image-Layered, 16 channels | 3.5760 | 34.09 | 142.70 | 2.7883 | 39.07 | .01169 | .00797 | .04478 | .01943 |

The two replays of 0133 gave exactly the original Axis patch FID
0.3075724542 and PSNR 38.268161. The oracle has an external lossless
matte, hence a decisive advantage on transparency. The Ming reference
had mean opaque leakage 0.001209, 0.05174% of Axis pixels below
0.99 opacity, and worst leakage 0.929412. Check outliers independently.

### First four smoke tests and timing controls

[Training specification](instruction.md#training-controls-for-the-first-comparisons).
The standard four-worker smoke ran a complete forward, loss, backward,
optimizer, save, reload, Axis subset, transparency subset and latency
check on each device. At initialization all four produced identical
hashes for the training batch, the first 32 opaque posterior means and
the reconstructed opaque RGB. Smoke weights are excluded from rankings.

| Run | Latent | Added parameters | 48 updates, s | Peak allocated GB |
|---|---|---:|---:|---:|
| 0000 | Shared 32 | 2,305 | 6.52 | 8.97 |
| 0001 | 32 + 1 | 1,205,459 | 6.74 | 9.14 |
| 0002 | 32 + 4 | 1,213,241 | 6.44 | 9.14 |
| 0003 | Shared 36 | 129,289 | 7.10 | 8.98 |

The pretrained path has 85,568,323 parameters. One stability check
about 580 seconds into the timed trials showed 26.6 to 29.5 images/s,
finite losses and full utilization on all four GPUs.

On the 0000 and 0002 smoke checkpoints, FP32 CPU perturbation of all
pixels or codes beyond the aligned 256-pixel context gave zero maximum
central change in both directions. The aligned crop also reproduced
the center exactly. The reference sensitivity test recovered the
full native composite FID difference for oracle minus Ming, −1.42379,
with delete-group SE 0.08594 and the same sign in 16 of 16 omissions.
The unit is one foreground with its eight renders. The smaller-sample
FID is biased, so the omitted values need not bracket the full value.

### Color versus opacity

[Continuous black/white diagnostic](../../scripts/analysis/rgba/composition.py)
on the 1,024 held-out native layers. Use the same byte-rounded RGBA
planes as the benchmark, but average squared error per pixel on black
and white **before** rounding the final composite. Write the signed
color error as `u = a (F̂ − F)`, the matte error as `d = â − a` and
the matte contribution as `v = d (F̂ − 0.5)`. For every channel,

```
0.5 (error_black² + error_white²) = (u + v)² + 0.25 d²
```

The last term is a lower bound with the current matte for any color.
The MSE with a perfect matte is `u²`. A third term `2 u v` can have
either sign. This decomposition uses the estimated foreground color
to account for opacity errors where the source is transparent and the
foreground label is undefined. It does not decompose FID.

| Reference | Region | RMS in 8-bit levels | Irreducible fraction at current matte | Fraction remaining with source matte |
|---|---|---:|---:|---:|
| 0133 with true alpha | All | 2.363 | 0 | 1 |
| Ming | All | 6.335 | .493 | .313 |
| 0133 with true alpha | Edge | 5.025 | 0 | 1 |
| Ming | Edge | 16.746 | .590 | .178 |

The reference pair uses raw bf16 posterior means, no HFF. The matte
dominates edge error for Ming on this composition test.

### Hidden colors and cell complexity

[Source-only diagnostic](../../scripts/analysis/rgba/capacity.py).
Testing whether any RGB byte differs from 128 rejects every zero-alpha
pixel by construction. It also recovers ≥99.96% of the positive support
in each held-out category. A coupled encoder could use this as a shortcut.
It provides little information about opacity within the positive region.
A deterministic gray fill is a possible inference convention. It must
be stated explicitly if a model needs it.

For a separate complexity check, fit 63 within-cell principal components
on 4,000 training views drawn with replacement in the foreground mixture.
Reserve a first coordinate for the mean. Compute held-out RMS from the
discarded energy without quantization. This linear calculation estimates
how much detail one would discard by storing only cell averages. The
VAEs do not use these modes. A nonlinear codec can use neighboring cells
and has no obligation to follow this curve.

| Group | Cells varying in alpha | Gray cue as binary alpha MAE | 1 coordinate RMS | 4 RMS | 8 RMS | 16 RMS |
|---|---:|---:|---:|---:|---:|---:|
| Text | .176 | .0165 | .1481 | .0901 | .0649 | .0424 |
| Artwork | .164 | .0350 | .1240 | .0790 | .0576 | .0391 |
| Cutouts | .233 | .0328 | .1526 | .1001 | .0784 | .0591 |
| Varied interior | .379 | .1722 | .1329 | .0923 | .0730 | .0543 |
| Animal fur | .177 | .0402 | .0954 | .0484 | .0330 | .0221 |
| AIM transparent | .580 | .3259 | .1022 | .0659 | .0487 | .0327 |

These are pixel-weighted continuous errors in [0,1] before an output
clamp. Use the fixed byte-rounded benchmark to compare trained models.

## Round 1 · How should the VAE carry alpha? · 2026-12-13

30 minutes per arm. [Protocol](instruction.md#training-controls-for-the-first-comparisons).
Raw bf16 posterior means, no HFF. Native composites use 1,024 held-out
design layers × 2 views × 4 backgrounds. Axis v1 uses 1k 1024² opaque
photos. Times are mean batch-one 1024² encode and decode milliseconds
on RTX 5090s. All arms started from the initial local KVAE and used
RGA auxiliary supervision.

| Run | Parent | Change | Updates | Composite FID | PSNR | LPIPS | Axis patch FID | Axis PSNR | Encode / decode ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ming | External | 16 channels | — | 2.7883 | 39.07 | .01169 | 3.5760 | 34.09 | — / 142.70 |
| 0133 oracle | AR09 full | Source opacity | — | 1.3645 | 51.20 | .00176 | .3076 | 38.27 | — / 89.65 |
| 0000 | Local conversion | Shared 32 | 12,352 | 8.9462 | 35.63 | .03063 | .4830 | 37.36 | 33.05 / 82.86 |
| 0001 | 0000 | Split 32 + 1 | 12,112 | 16.8569 | 30.22 | .09056 | .3654 | 37.86 | 33.22 / 88.15 |
| 0002 | 0001 | Split 32 + 4 | 13,216 | 9.9117 | 34.53 | .04763 | .3603 | 37.86 | 32.61 / 90.15 |
| 0003 | 0000 | Shared 36 | 11,912 | 7.8524 | 35.54 | .02848 | .3951 | 37.62 | 33.52 / 97.27 |

| Run | Native alpha MAE | Edge | Fringe | Text | Soft | Fur | AIM transparent | Opaque MAE | Worst leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ming | .00797 | .04478 | .02518 | — | — | — | .01943 | .001209 | .9294 |
| 0000 | .01091 | .07780 | .03946 | .00791 | .02326 | .00638 | .02754 | .001217 | .5333 |
| 0001 | .02134 | .18979 | .08469 | .02298 | .03518 | .00686 | .03379 | .00000149 | .0588 |
| 0002 | .01279 | .10828 | .04924 | .01153 | .02488 | .00522 | .02249 | .00000093 | .0353 |
| 0003 | .01070 | .07821 | .04074 | .00773 | .02365 | .00608 | .02533 | .000716 | .3412 |

All four had the same initial signatures and same step-8,192
batch hash beginning `838908d`. At that step, the smaller balanced
subset gave composite LPIPS .04041 / .10231 / .07292 / .03739 and
edge MAE .09059 / .20846 / .19575 / .08881 respectively. Both
shared versions learn fine alpha detail substantially faster.
The 32 + 4 side path catches up partway during the remaining updates.
Its 29.37 images/s versus 26.46 for 0003 gives it 11% more examples.

On the fixed examples, 0002 lost strokes in thin lettering and blurred
partially covered outlines, while preserving color detail inside the
owl and the broad bubble gradient. The small mean leak on opaque
photos still includes a few wrong pixels. Check flat planes and
perturbations before claiming exact opaque preservation.

### Error attribution and hidden-color stress

0000 minus 0003 composite FID was +1.094 (delete-group SE .106) and
0002 minus 0003 was +2.059 (SE .177). Both signs held in all 16
omissions. On the 34 transparent AIM mattes, 0002 minus 0003 alpha
MAE was −.00285 (paired bootstrap SE .00096). No training replicate yet.
At the edges of native layers, replacing the predicted matte with the
source matte leaves 10.3%, 1.1%, 2.7%, 10.5% of continuous black/white
MSE for 0000 through 0003 respectively. The 0002 residual is small
enough to prioritize opacity learning.

[Stress test](learnability/README.md#perturbations), unrounded clipped
outputs, 128 native foregrounds, average change in [0,1] alpha. The
first three perturbations replace RGB under zero opacity. Noise is
10% of each latent channel's training standard deviation. Near is the
mean fraction of alpha-change energy within four pixels of an edge,
among changing images. Half is the worst MAE of the four RGB fields
at exactly 50% opacity. Report KL per channel separately for the
first 32 and any additions on 320 training foregrounds.

| Run | Hidden black | White | Random | 10% noise | Near | Half | KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ming | .00414 | .00413 | .00647 | .00287 | 94.7% | .12099 | .0046 |
| 0000 | .02878 | .02922 | .01710 | .00493 | 92.3% | .17110 | 6.64 |
| 0001 | 0 | 0 | 0 | .00778 | 91.0% | .00227 | 2.88 / 6.85 |
| 0002 | 0 | 0 | 0 | .00604 | 85.3% | .00474 | 2.89 / 6.02 |
| 0003 | .02491 | .03832 | .02599 | .00424 | 90.8% | .21314 | 5.50 / 8.31 |

The split models gave zero cross-path changes in the encoder and
decoder, as intended. A color change under transparent pixels can
still affect neighboring visible colors through RGB convolutions.
Mean black/white composite change from hidden white for 0002 was
.00316 versus .02124 for 0003. Standardizing hidden RGB upstream
would remove that particular input variation. On constant 50%
opacity and spatially random RGB, the mean predicted opacity of
0003 was .694 versus .504 for 0002. This test changes visible colors.
At 10% noise 0002 moved opacity more than 0003 but leaked less on
opaque photos (.000237 versus .001114). The alpha 8-pixel boundary
gradient ratios were 1.019 / 1.093 / 1.030 / 1.018 versus .985 for
Ming. All four passed the same-shape bf16 locality assertion in
both halves. Changing tile size introduced a small RMS rounding
difference, .00353–.00472 on decoded RGBA. Ming showed nonzero
exterior sensitivity even at fixed shape.

Raw posterior sampling on Ming moved alpha by .4282 on average,
while its posterior mode performs well. This differs substantially
from 10% empirical-scale jitter. The external model's published
variance head should not be assumed to have the same calibration
as this experiment. Keep using its deterministic mode.

### Matched native replay

The final-weight replay of 0000 reproduced all 8,192 Inception feature
vectors exactly. At update 8,192 the full native composite FIDs were
10.9590 / 17.7201 / 11.8472 / 7.4847. The test-set mean alpha MAEs
were .01432 / .02531 / .02174 / .01345. The 0003 composite score
increased to 7.8524 by the timed endpoint as MAE improved to .01070.
Treat the two objectives separately.

### Downstream controls

Each 128-update smoke on both tasks passed, including the 33-channel
projection. The four candidate widths had the same initial trunk
hash prefix `4883c9f1`, example, time and noise draw fingerprints for
each task. The [real train-to-held-out layer control](learnability/README.md)
gave composite / alpha FID of 17.95 / 22.42 with two views per subject,
17.48 / 22.48 with one independent draw per subject. Neither is a
calibrated lower bound. Keep scores separate from 256² reconstruction.
The 0000, 0002 and 0003 probes span both shared widths and the stronger
independent path. Include Ming in that block for an external reference.

### Checking where the auxiliary loss puts its gradients

[Derivative audit](../../scripts/analysis/rgba/gradients.py) on the same
0002 byte roundtrips for 12 held-out native crops per stratum, FP32
CPU. Differentiate only the auxiliary with respect to signed decoded
alpha. Divide by the magnitude of an active alpha L1 derivative,
accounting for the two transparent examples versus four total.
The calculation uses clipped byte roundtrips. Optimizer gradients see
unclipped stochastic outputs, decoder Jacobians and clipping, so treat
this as a diagnostic of loss weighting only.

| Auxiliary at 0.25 | Median edge | Median empty, off edge | Edge p95 | Empty p95 |
|---|---:|---:|---:|---:|
| RGA, Gram 2.4 | 1.59 | 18.93 | 9.12 | 190.3 |
| RGA, no Gram | .70 | .58 | 4.47 | 3.51 |
| AAA, Gram 2.4 | 8.98 | 167.1 | 51.78 | 1,195 |
| AAA, no Gram | 5.90 | 26.12 | 34.14 | 155.7 |
| Color composite, Gram 2.4 | 3.31 | 4.89 | 24.81 | 83.59 |
| Color composite, no Gram | 1.61 | .18 | 14.49 | 1.93 |

The color branch always keeps the AR09 Gram term. A direct ablation
of Gram in the auxiliary is warranted. High gradients can suppress
faint background haze, but can also dominate scarce edge gradients.
First complete the four-way matched-weight comparison.

### Scratch constant-field control

A CPU-only prototype gives the first four side coordinates the averages
of 4×4 subcells. The side encoder sees the residual from bilinear
interpolation and the learned convolutions have no bias. The decoder
predicts detail from the difference between each code and a local
neighborhood mean. This gives a continuous cross-cell interpolation
path without a fixed DCT. Even after randomizing both heads, seven
flat fields from −1 to +1 in signed units roundtripped exactly on
64×128 FP32 and bf16 images. A random nonuniform input gave finite
nonzero gradients in all 28 branch tensors. Whether the base transmits
noise too literally is an open question. No training result yet.

### First DiT results

Use the [two generation protocols](learnability/README.md), raw frozen
VAE means, generator seed 910, EMA, 24 uniform Euler steps, no CFG or HFF.
Every model matched the DiT trunk hash and the same final draw per task.
The first number uses 15,136 updates. The second uses the 300-second
checkpoint. The 16 / 32 / 36-channel models have 21.876 / 21.925 /
21.937M parameters. This is a one-seed screen.

| VAE | 128² clean layer FID / alpha FID | Generated layer FID | Alpha FID | Matched KID, render / alpha | Photo FID | Photo class % | Photo leakage |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR09 0133 | — | — | — | — | 122.35 / — | 58.14 | — |
| Ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 155.13 / 155.51 | 39.11 | .000628 |
| 0000 | 36.14 / 54.43 | 96.40 / 96.10 | 123.45 / 122.89 | .05203 / .06585 | 122.11 / 120.96 | 56.53 | .002270 |
| 0002 | 43.01 / 82.03 | 100.84 / 100.90 | 133.83 / 133.64 | .05330 / .07208 | 126.28 / 127.29 | 55.01 | .000060 |
| 0003 | 34.16 / 48.01 | 94.16 / 92.24 | 118.47 / 116.27 | .05045 / .06451 | 126.74 / 123.16 | 55.39 | .001114 |

The held-out layer population has mean coverage .242, mean gradient
.0240 and .703 exactly empty pixels. Ming generated .215 / .0213 / .622,
0000 .193 / .0249 / .490, 0002 .203 / .0174 / .474 and 0003 .191 /
.0247 / .514. Thin text in 0002 samples tends to have broken strokes
and the alpha masks are softer than the target. The reconstruction
gap at 128² already accounts for a major difference in the outputs.
These FIDs include decoder quality and are not additive. The very low
extra-coordinate velocity MSE for 0002 on photos (.003 at t=.5)
reflects the nearly deterministic alpha plane. It does not imply
a globally easier latent space.

Priority for round 2 is 0002's alpha loss. Split coordinates improve
opaque stability, give almost exact independence under perturbation,
and do well on the independent natural mattes. They need a substantial
edge improvement. Keep shared 36 as a viable alternative and test its
sensitivity to hidden-color training. Run the one-channel DiT in a
later comparison with the color-only deployment controls.

### Real hidden values

For 224 native-detail views, restore original RGB from file only at
zero-alpha locations. All original pixels with positive alpha matched
the frozen detail view exactly. Changed 39.9% of native pixels and
31.4% of photo pixels. Each result is mean alpha error on the canonical
gray fill followed by the identical geometry with source fill.

| VAE | 128 native assets | 96 real photo mattes | Of these, 32 AIM transparent |
|---|---:|---:|---:|
| Ming | .01283 → .01348 | .01118 → .01179 | .02500 → .02589 |
| 0000 | .01662 → .03158 | .01520 → .02164 | .03354 → .03960 |
| 0002 | .01775 → .01775 | .01178 → .01178 | .02583 → .02583 |
| 0003 | .01640 → .02739 | .01426 → .01963 | .03146 → .03705 |

On native detail views, 0003's increase of .01099 had paired SE .00062.
0002 changed RGB near some edges but its alpha was unchanged. Keep this
control for future paths where alpha can read RGB.

## Round 2 · Where should perceptual supervision act? · 2026-12-13

From 0002, retain both trainable paths, the same RGB loss, four extra
latent channels and no feature exchange. 0004 drops auxiliary perceptual
supervision. 0005 uses replicated alpha. 0006 uses matching random
uniform solid colors and the predicted matte on the prediction side.
It uses a separate CUDA generator for backgrounds. The evaluation still
includes black, white, color and held-out photograph composites. 0007
is an independent seed of 0002. Every arm passed initialization, cross
gradient isolation and the 48-update SMOKE with full losses and both
benchmark subsets. Timings 6.29 / 7.04 / 6.52 / 6.92 seconds.

### Supplementary controls while round 2 trained

The [flat-tile check](../../scripts/analysis/rgba/flat.py) finds
634,927 entirely transparent 8×8 tiles and 104,380 opaque tiles with
a constant 16-pixel surround in the native views. Each phase is one
of 64 pixel positions in a tile. The units are 8-bit alpha levels.
An error of one is 1/255 opacity. Small values in the table need
magnification to see.

| Model | Empty mean error | Min / max phase | SD across 64 phases | Opaque mean error |
|---|---:|---:|---:|---:|
| Ming | 0 | 0 / 0 | 0 | .109 |
| 0000 | .592 | .516 / .677 | .038 | .556 |
| 0001 | .052 | .013 / .212 | .037 | <.001 |
| 0002 | .724 | .340 / .889 | .126 | 0 |
| 0003 | .529 | .437 / .593 | .035 | .304 |

On all truly empty pixels including boundaries, 37.44% of 0002
decodes were exactly one level high. On the [CPU precision test](../../scripts/analysis/rgba/alpha_precision.py)
for constant zero input, 0002's center mean before rounding was .522
levels in FP32, .996 in bf16, and .765 in bf16 with an FP32 last layer.
In FP32 the small phase variation is enough to put different pixels on
opposite sides of the rounding threshold. The same test on 0001 gave
.239, .000 and .196 respectively. CPU and CUDA bf16 kernels can differ.
The learned offset matters even in FP32. Test exact-preservation designs
and measure how much the phase effect contributes to the final score.

[Steppe layer transfer](steppe/README.md) passed two preliminary CPU
checks. For widths 16, 32, 33, 36 and 48 the imported AR03 trunk hash
starts `ee206eb6a6413f06`. A two-step 32-channel replay with a random
nonzero output head reproduced the original Euler loop exactly.
A torch implementation of associated-color 2× downsampling reproduced
80 training and 40 held-out cached low-resolution images byte-for-byte.
Also verified the pooled normalization against direct measurements.

On the same 320 / 128 calibration and native samples as the response
test, [affine prediction of 8×8 alpha blocks](../../scripts/analysis/rgba/code_structure.py)
from a 3×3 code neighborhood explained 98.19% / 98.89% of cell-mean
variance for 0001 / 0002, versus 30.96% / 64.02% of within-cell
detail. With one code location the corresponding detail fractions were
0.51% / 31.77%. These are CPU FP32 ridge fits with 1e−5 normalized
regularization on frozen independent side codes. The four-channel
participation ratio was 1.76 over all cells and 2.80 where the
within-cell range exceeded 8/255. The encoder carries measurable
high-frequency information even though cell means dominate the variance.

### Final results

All losses are on top of masked RGB L1 and VGG with Gram, direct
opacity L1, KL on every channel, and opaque alignment. Same evaluation
conditions as round 1. FID at update 8,192 is a full 8,192-render
replay, followed by the timed result. The seed 0 batch hash again begins
`838908d`, seed 1 begins `ade1e2f`. Each has 86,781,564 parameters.

| Run | Parent | Auxiliary | Steps | FID at 8,192 | Final FID | PSNR | LPIPS | Axis patch FID | Decoder ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ming | External | — | — | — | 2.7883 | 39.07 | .01169 | 3.5760 | 142.70 |
| 0002 | 0001 | RGA | 13,216 | 11.8472 | 9.9117 | 34.53 | .04763 | .3603 | 90.15 |
| 0004 | 0002 | None | 12,816 | 8.9064 | 6.7790 | 36.03 | .04140 | .3588 | 88.38 |
| 0005 | 0002 | AAA | 12,096 | 29.8518 | 20.8874 | 30.32 | .07596 | .3592 | 93.65 |
| 0006 | 0002 | Rendered | 13,072 | 8.9597 | 6.9125 | 35.69 | .03633 | .3719 | 84.67 |
| 0007 | 0002 | RGA seed 1 | 11,944 | 10.5047 | 9.5067 | 34.68 | .04540 | .3629 | 89.52 |

| Run | Native alpha MAE | Edge | Fringe | AIM transparent | 10% jitter Δα | Near | Boundary ratio | KL RGB / α |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0002 | .01279 | .10828 | .04924 | .02249 | .00604 | 85.3% | 1.030 | 2.89 / 6.02 |
| 0004 | .00983 | .08593 | .03964 | .02044 | .00596 | 89.6% | 1.021 | 2.83 / 5.85 |
| 0005 | .02032 | .15301 | .06913 | .03753 | .00497 | 93.8% | 1.116 | 2.82 / 6.84 |
| 0006 | .01045 | .08870 | .04091 | .02334 | .00495 | 88.8% | 1.026 | 2.88 / 5.87 |
| 0007 | .01236 | .10465 | .04776 | .02381 | .00716 | 80.3% | .936 | 2.88 / 8.45 |

Relative to 0002 the timed FID changes for 0004 and 0006 are −3.133
and −2.999 (delete-group SE .114 and .102). The gap between these two
is .133 (SE .070) compared to .405 between the RGA seeds. Treat FID
as a tie. Seed variation for other recipes still needs a direct test.
On the paired subjects, 0006 minus 0004 LPIPS was −.00507 (SE .00037)
and AIM transparent MAE +.00290 (SE .00052). On flat empty tiles the
error was .00059 / .7148 / .01538 / .60906 byte levels for 0004–0007.
RGA and AAA still carry a measurable haze. Each independent encoder
and decoder passed the cross-path checks. The photo alpha MAE for
all four was below 5e−7 with this quantization.

### Oracle substitutions and a Steppe smoke test

Replaying the recorded native bytes with the
[attribution script](../../scripts/analysis/rgba/attribution.py)
reproduced every saved feature vector exactly. Compare FID after
independent substitutions. Edges have 3×3 opacity range above 8/255.
Empty and edge masks overlap. The last column zeroes output alpha
bytes of one. No model was trained against these corrections.

| VAE | Original | True alpha | True RGB | 0133 RGB | Correct edges | Correct empty | Zero ones |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ming | 2.7883 | 2.3773 | 2.6647 | 3.0405 | 2.5593 | 2.6878 | 2.7872 |
| 0002 | 9.9117 | .9607 | 9.2539 | 9.3796 | 5.8468 | 4.3308 | 7.7071 |
| 0003 | 7.8524 | 3.5908 | 6.7241 | 6.9703 | 6.6099 | 5.1830 | 6.0651 |
| 0004 | 6.7790 | 1.0070 | 6.6820 | 6.8689 | 1.9581 | 4.0623 | 6.6957 |

For 0004 the simple one-level correction has little effect. Prioritize
edge reconstruction over color refinement. A frozen 0133 color control
looks viable once opacity is strong. The roughly threefold spread
between the shared and split scores with true opacity is also relevant
to choosing how much the branches should interact.

The first GPU smoke test of [2× layer transfer](steppe/README.md)
passed on bicubic, Ming, 0000 and 0002. Used 80 views, 32 updates,
28 evaluation views. This establishes that all widths train and decode
through Steppe. Wait for a full run before comparing their quality.

### Thin structures and partially transparent surfaces

[Fine-structure check](../../scripts/analysis/rgba/strokes.py) on the
same byte outputs. Binarize the matte at 128/255 on text or 26/255 on
fur. Remove all foreground that survives a 3×3 cross-shaped opening.
This selects thin structures including corners. The thin recall is the
fraction of these source pixels still covered by the reconstructed mask.
Thin Dice compares both sets after the same morphological operation.
A blur that fills in a narrow gap can buy recall and lose Dice.
Pool pixels over both views. There were 219,344 text and 23,702 fur
pixels in the two thin sets. The oracle reproduced each exactly.

| Model | Text recall | Text thin Dice | Text mask IoU | Fur recall | Fur thin Dice | Fur mask IoU |
|---|---:|---:|---:|---:|---:|---:|
| Ming | .899 | .842 | .978 | .707 | .447 | .9946 |
| 0000 | .747 | .579 | .952 | .466 | .104 | .9888 |
| 0001 | .153 | .036 | .793 | .307 | .008 | .9841 |
| 0002 | .446 | .298 | .918 | .388 | .049 | .9890 |
| 0003 | .768 | .621 | .949 | .446 | .184 | .9883 |
| 0004 | .501 | .384 | .936 | .315 | .051 | .9908 |
| 0005 | .316 | .121 | .860 | .200 | .008 | .9725 |
| 0006 | .608 | .398 | .929 | .463 | .083 | .9900 |
| 0007 | .451 | .323 | .918 | .370 | .078 | .9888 |

0003 still resolves hair and lettering better than either split leader.
The fine crops in `dev/ar10_rgba/images/round02-strokes.png` are 64²,
magnified 4×. Four subjects come from the normal comparison. The other
two are near the 95th percentile of the source-only thin pixel count
on the text and fur detail views. Choose the most thin content within
each crop using only the source.

[Translucency diagnostic](../../scripts/analysis/rgba/translucency.py)
reproduced the official per-view interior MAEs on all 3,372 views to
within 2e−6. Replicate the FP32 reciprocal multiplication exactly.
A byte of 229 normalizes just above the upper threshold on this build.
Interior means partial opacity at least four pixels inside the positive
support. Only 402 of 1,024 native subjects have such a pixel. Of 657
nonempty views 290 have fewer than 64 of these pixels. For example
the 77 text subjects with any interior have just 2,037 such pixels in
total. Also measure the subsets with at least 1,024 interior pixels per
view, then weight by pixel over all interiors. Smooth uses a 3×3 range
at or below 8/255. The primary metrics are unchanged.

| VAE | Native by subject | Broad by subject | Pooled | Smooth pooled | Detailed pooled | AIM transparent pooled |
|---|---:|---:|---:|---:|---:|---:|
| Ming | .11129 | .09291 | .09133 | .09032 | .09676 | .06220 |
| 0003 | .17244 | .06619 | .02858 | .01525 | .10020 | .06633 |
| 0004 | .18230 | .05943 | .02125 | .00831 | .09073 | .05200 |
| 0006 | .17652 | .05660 | .02098 | .00788 | .09136 | .06332 |

Of 3,674,038 interior pixels on native layers, 3,097,558 were smooth.
These regions are a strength of the independent path. Delicate details
and small partial areas account for much of the remaining gap.

### Reduced-compute check for a later frozen control

With independent branches and direct alpha supervision, the alpha
gradient of the RGB terms is zero. The RGB and alpha gradient caps
are separate. The frozen control can skip the constant RGB loss and
the first 32 KL terms, keeping the opacity loss over all four images
and the additional KL divided by 32. The CPU prototype loaded the
finished AR09 0133 RGB weights, set the same side seed as the initial
conversion and randomized the zero-initialized alpha output layer. On
the same mixed batch cropped to 64², stochastic inputs and output
tensors, the four- and eight-channel side paths each reproduced all 56
side gradients and predictions with zero maximum FP32 difference.
This shortcut applies only if the loss and both feature paths permit it.

### Matched generation

Same two 128² DiT protocols as round 1. In each FID pair, 15,136
updates precede 300 seconds. Clean refers to held-out reconstruction
at 128². KID, accuracy and mean generated photo leakage use 15,136
updates. Seed 910 matched the full trunk and data/noise draw signatures
for every candidate within each task.

| Run | Clean layer / mask | Layer FID | Mask FID | KID layer / mask | Photo FID | Class | Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 155.13 / 155.51 | 39.1% | .000628 |
| 0002 | 43.01 / 82.03 | 100.84 / 100.90 | 133.83 / 133.64 | .05330 / .07208 | 126.28 / 127.29 | 55.0% | .000060 |
| 0004 | 27.07 / 47.49 | 88.55 / 88.41 | 115.83 / 115.62 | .04126 / .05381 | 126.80 / 125.63 | 54.9% | .000005 |
| 0005 | 56.77 / 67.97 | 90.41 / 90.32 | 96.95 / 96.77 | .05250 / .04119 | 128.58 / 129.79 | 54.3% | .000017 |
| 0006 | 28.83 / 47.05 | 90.51 / 88.43 | 114.60 / 111.95 | .04420 / .05400 | 128.30 / 125.66 | 54.4% | .000030 |
| 0007 | 42.79 / 79.56 | 102.03 / 102.57 | 130.90 / 132.12 | .05348 / .06949 | 127.64 / 129.69 | 55.1% | .000004 |

0004 and 0006 finished the timed layer runs at 15,152 and 16,240
updates respectively. Their .02 FID gap at fixed time disappears into
the seed spread. 0005 reached a low generated mask FID despite
its poor native reconstruction. Only .416 of its generated pixels
were exactly empty (.608 on 0004 and .585 on 0006 versus .703 real).
Mask FID alone would miss this failure. All four means were between
.196 and .206 opacity versus .242 real.

## Round 3 · Auxiliary Gram, capacity and a smooth base · 2026-12-13

0008 and 0009 remove the Gram distance solely from the RGA and render
auxiliaries in 0002 and 0006. 0010 doubles the side width of 0004 to
eight codes, using a separate noise generator for coordinates beyond
36. 0011 tests the [constant-field prototype](#scratch-constant-field-control)
in place of 0004's ordinary side path. It learns residuals in all four
posterior means and keeps KL and posterior sampling active. Each CPU
preflight preserved RGB means, log variance and reconstruction exactly.
All four passed the independence checks. Check hidden color cues in
the previous shared models before selecting the coupling controls.

All four completed 48 updates and both smoke benchmarks. The training
clocks were 6.68, 6.93, 6.45 and 6.65 seconds in run order. The
first opaque hashes were unchanged. Timed runs began at 20:03 UTC.

### Color dependence of lettering

The [color intervention](../../scripts/analysis/rgba/cues.py) uses
all 384 fitted text views with the same opacity and four different
sources of RGB. The original cases reproduced the benchmark opacity
bytes exactly. Extend propagates the closest visible foreground color
into every empty pixel, preserving every visible value. Constant uses
neutral RGB everywhere. Photo uses an unrelated Axis crop everywhere.
Report alpha MAE followed by thin Dice. For the last column, input
the original RGB and set the input alpha to one. Measure mean leakage.

| Run | Original | Extend | Constant | Photo | Opaque leak |
|---|---:|---:|---:|---:|---:|
| Ming | .00331 / .837 | .00407 / .840 | .00294 / .843 | .00402 / .829 | .00015 |
| 0000 | .00776 / .574 | .03624 / .328 | .00932 / .494 | .03605 / .364 | .00261 |
| 0003 | .00766 / .608 | .03969 / .479 | .00824 / .578 | .03262 / .428 | .00129 |
| 0004 | .00733 / .374 | .00733 / .374 | .00733 / .374 | .00733 / .374 | <.00001 |

Extending 0003's lettering raises MAE by .03203 (paired SE .00080).
It can still recover strokes when all RGB is constant. Part of the
shared model's advantage survives removing every RGB location cue.
Test augmentation and the two directions of local feature exchange.

### Capacity diagnostic with the finished AR09 model

[Grayscale diagnostic](../../scripts/analysis/rgba/grayscale.py). Use
the 320 training and 224 evaluation samples of the response test.
Encode alpha repeated as RGB through frozen 0133. Compute a global
PCA basis once on the training codes and project each site's 32 means
onto the top K directions around the training center. Reconstruct
the codes, decode with 0133 and average the unclipped RGB channels
to obtain a matte. Use the same byte rounding and metrics as the
real RGBA models on this subset. This would require a second full
KVAE pass and up to 32 additional channels.

| Method | Variance kept | Native MAE | Edge MAE | Text thin Dice | AIM transparent MAE |
|---|---:|---:|---:|---:|---:|
| Ming | — | .01301 | .04965 | .842 | .02014 |
| 0003 | — | .01448 | .07971 | .646 | .02817 |
| 0004 | — | .01358 | .08689 | .419 | .02290 |
| 0006 | — | .01421 | .08905 | .415 | .02622 |
| 0133 PCA 4 | 64.1% | .04054 | .25469 | .056 | .05235 |
| 0133 PCA 8 | 77.8% | .03633 | .23719 | .080 | .04304 |
| 0133 PCA 12 | 85.6% | .02413 | .15541 | .271 | .03430 |
| 0133 PCA 16 | 91.1% | .01493 | .08349 | .471 | .02460 |
| 0133 PCA 24 | 97.5% | .00765 | .03715 | .785 | .01335 |
| 0133 full 32 | 100% | .00423 | .01826 | .923 | .00598 |

The pretrained RGB network can represent this structure well.
A linear truncation to four or eight codes destroys fine detail,
supporting a separately learned bottleneck. Channel count and
capacity to extract fine structure are distinct decisions.

### Checking initialization beyond the first RGB output

A [named weight audit](../../scripts/analysis/rgba/common_weights.py)
compares all tensors at the same seed. Account for the CPU draw used
by the PyTorch data loader to assign worker seeds. All 85,568,323 RGB
parameters match at initialization among the seed 0 split runs. The
auxiliary comparisons also start with every alpha parameter matched
across 0002, 0004–0006 and 0008–0009. At update 8,192 even the trained
RGB state of 0004 and 0005 matched exactly, as expected from the
factorization of the AAA loss. RGA and the render loss both changed
the RGB weights.

**Width comparison caveat.** Relative to 0004, both 0001 and 0010
resize three tensors and change five equal-shaped tensors with 166,176
entries. The decoder input projection consumed a different number
of random draws and changed the initialization of its bias and the
following residual block. Attribute these results to the tested
configurations as a whole. A CPU prototype now constructs a common
four-channel initialization first. Copy the means, log variances and
input projection in their correct order, add zero decoder weights for
additional channels and retain independent fresh encoder additions.
The eight-channel version matched all overlapping weights and biases
of all 56 side tensors exactly. Use it for confirmation.

[Decoder reuse checks](decoders/README.md) verified that the full,
fast, compact and preview AR09 variants have identical encoder tensors.
On a pair of 128×192 CPU images their FP32 means and log variances
matched exactly. A raw latent with a perturbation of scale .1 matched
each decoder's own RGB output after substitution with zero maximum
difference. The test rejected a swap between separately tuned 0002
and 0004 and refused to use 0004 as a frozen 0133 owner.

### Results

| Run | Parent | Change | Updates | FID at 8,192 | Final FID | PSNR | LPIPS | Axis patch FID | Decoder ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ming | External | 16 channels | — | — | 2.7883 | 39.07 | .01169 | 3.5760 | 142.70 |
| 0002 | 0001 | RGA | 13,216 | 11.8472 | 9.9117 | 34.53 | .04763 | .3603 | 90.15 |
| 0004 | 0002 | Direct L1 | 12,816 | 8.9064 | 6.7790 | 36.03 | .04140 | .3588 | 88.38 |
| 0006 | 0002 | Rendered | 13,072 | 8.9597 | 6.9125 | 35.69 | .03633 | .3719 | 84.67 |
| 0008 | 0002 | RGA, no aux Gram | 12,504 | 7.9215 | 5.5763 | 38.18 | .03067 | .3642 | 86.95 |
| 0009 | 0006 | Render, no aux Gram | 12,136 | 6.6490 | 5.7371 | 37.01 | .03455 | .3619 | 95.92 |
| 0010 | 0004 | 32 + 8 | 13,720 | 10.1498 | 5.3536 | 38.80 | .02733 | .3550 | 83.76 |
| 0011 | 0004 | Smooth base | 12,488 | 6.1412 | 6.0376 | 37.58 | .03303 | .3586 | 104.18 |

| Run | Alpha MAE | Edge | AIM transparent | Text recall | Text Dice | Fur Dice | 10% Δα | Near | Boundary | KL first / extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ming | .00797 | .04478 | .01943 | 89.9% | .842 | .447 | .00287 | 94.7% | .985 | .0046 |
| 0002 | .01279 | .10828 | .02249 | 44.6% | .298 | .049 | .00604 | 85.3% | 1.030 | 2.89 / 6.02 |
| 0004 | .00983 | .08593 | .02044 | 50.1% | .384 | .051 | .00596 | 89.6% | 1.021 | 2.83 / 5.85 |
| 0006 | .01045 | .08870 | .02334 | 60.8% | .398 | .083 | .00495 | 88.8% | 1.026 | 2.88 / 5.87 |
| 0008 | .00818 | .06714 | .01876 | 59.1% | .494 | .110 | .00637 | 87.1% | .955 | 2.86 / 8.32 |
| 0009 | .00917 | .07836 | .01925 | 62.3% | .471 | .114 | .00644 | 84.6% | 1.025 | 2.86 / 6.43 |
| 0010 | .00719 | .05929 | .01641 | 64.4% | .551 | .113 | .00523 | 89.8% | 1.017 | 2.84 / 4.64 |
| 0011 | .00875 | .07064 | .01970 | 58.4% | .448 | .080 | .01297 | 66.8% | 1.059 | 2.82 / 7.27 |

All four matched the seed 0 step-8,192 crop signature beginning
`838908d`. As an additional check, every trained 0004 RGB parameter
matched 0010 and 0011 at that exact update. Use the same raw means,
Axis v1 1k, native 8,192 renders and 1024² timings as in round 1.
Thin Dice and recall use the round 2 masks. KL is per channel.

Removing Gram from just the auxiliary reduced FID by 4.335 for RGA
(delete-group SE .115) and 1.175 for render (SE .066). Both effects
hold at 8,192 updates. Flat empty tile errors are under .00004 levels
on 0008 and 0009. Keep RGB Gram. The 0008 result warrants pursuing the
proposed RGA alignment and testing the two other choices of color pair.

0010 scored best at 30 minutes. Its .223 advantage over 0008 (SE .065)
is below the seed difference seen with full RGA. The pair also changes
the loss and the rate of training. Against 0004 it was worse by 1.243
at update 8,192 and better by 1.425 at 30 minutes. Its extra codes had
a participation ratio of 3.84 on varying cells and explained 70.7%
of within-cell variation in the 3×3 linear test, up from 2.53 and
62.8% with 0004. A common-weight retest is planned.

0011 led at 8,192 updates and kept **every** Axis alpha byte opaque.
Its pooled smooth interior error was .00168, compared to .00514 on
0008 and .00599 on 0010. Its response to noise is worse. At 10% jitter
the alpha change was .01297, including .00873 far from an edge. Just
67% of the change energy was near an edge. The fastest clean learning
does not ensure stable decode on generated codes. Keep this option
for a downstream comparison.

Next use 0008 as the common parent at 32 + 4. The smaller code and
performance on both RGB and alpha make it a useful controlled baseline.
Vary the encoder first and keep the decoder independent. Compare a frozen
0133 RGB control against 0004, using the gradient-equivalent cheaper step.

### Generation for round 3

| Run | Clean layer / mask | Layer FID | Mask FID | KID layer / mask | Photo FID | Class | Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 155.13 / 155.51 | 39.1% | .000628 |
| 0004 | 27.07 / 47.49 | 88.55 / 88.41 | 115.83 / 115.62 | .04126 / .05381 | 126.80 / 125.63 | 54.9% | .000005 |
| 0006 | 28.83 / 47.05 | 90.51 / 88.43 | 114.60 / 111.95 | .04420 / .05400 | 128.30 / 125.66 | 54.4% | .000030 |
| 0008 | 22.42 / 34.17 | 91.33 / 89.59 | 117.87 / 115.93 | .04362 / .05865 | 126.80 / 126.40 | 56.1% | .000001 |
| 0009 | 24.14 / 41.05 | 86.62 / 87.64 | 116.14 / 117.39 | .04031 / .05590 | 127.04 / 128.43 | 55.4% | .000003 |
| 0010 | 19.80 / 30.80 | 89.70 / 85.81 | 109.40 / 104.47 | .04163 / .05019 | 129.99 / 126.69 | 54.3% | .000007 |
| 0011 | 23.90 / 38.90 | 104.99 / 105.24 | 145.89 / 146.67 | .05789 / .08968 | 124.50 / 126.49 | 57.1% | .000007 |

Use the same settings and column conventions as round 2. At 15,136
updates 0009 leads the AR10 layer FID comparison, 0010 leads on clean
layer, clean mask and generated mask FID, and 0011 is poor at layer
generation even though it preserves every opaque byte on Axis.
The 0010 timed layer score uses 16,304 updates versus 14,896 for 0009.
Keep these ranks provisional until replicated. Generated empty alpha
fractions were .645 / .634 / .632 / .463 with .703 in the reference.
The wider DiT had 21,949,600 parameters compared with 21,937,296 for
the 36-channel models.

## Round 4 · Can the opacity branch use the original features? · 2026-12-13

Split this round into two controlled pairs after the question about
reading every layer of the original model. Preserve the completed
scripts and defer the already prepared bidirectional encoder 0014.

- 0012 and 0013 use 0008's trainable RGB weights and RGA VGG without
  auxiliary Gram. Read once before the residual stack at each encoder
  resolution. RGB feeds alpha on 0012, alpha feeds RGB on 0013. The four
  zero 1×1 projections add 71,680 parameters. Decoders are independent.
- 0015 freezes the trained 0133 RGB encoder and decoder in place of
  0004's RGB tuning. It retains 0004's direct L1, all opacity weights,
  posterior sampling, side KL and learning-rate schedule. The reduced
  step skips constant RGB work. The
  [gradient check](../../scripts/analysis/rgba/reduced.py)
  reproduced all 56 gradients with maximum FP32 difference zero.
- 0016 keeps 0015's full RGB path frozen and reads the
  [internal activations](instruction.md#one-way-features-at-every-residual-block)
  of both halves. Include the first convolution and the residual result
  of every block, plus stem, local attention, change of scale and
  pre-output features. No information flows back to the RGB path.
  Decoder RGB features come only from the transmitted RGB coordinates.
  This requires actual RGB inference when training alpha.

All common weights matched within each pair at initialization.
[Sixty projections](../../scripts/analysis/rgba/reads.py), 735,232
encoder and 903,168 decoder parameters, received nonzero gradients
when the read and output weights were randomized on CPU. RGB posterior
mean, log variance and reconstruction were bit-exact even when the
alpha inputs or codes were replaced. The independent initialization
guard and direction checks passed. Compare 0015 and 0016 both at
8,192 updates and at equal time. Keep their results separate from the
joint tuning experiments.

Smoke passed on all four cards including both benchmark subsets.
The 48 training updates took 6.46 / 6.68 / 0.14 / 1.68 seconds for
0012 / 0013 / 0015 / 0016. Timing excludes setup. A 48-update smoke
gives only a rough indication of sustained speed.

### One-step recovery on the earlier models

[Protocol](learnability/README.md#one-step-correction-with-the-trained-dit).
Replayed the seed 910 layer DiTs after 15,136 updates. All models
reproduced the recorded t = .2 and .5 validation MSEs. The first
two columns are the RMS residual code errors relative to observing
the clean standardized code plus 10% noise. First covers up to 32
coordinates and extra covers any remainder. The following columns
show changes relative to the clean decode of the same layer, before
and after one Euler correction with that layer's true class. Use
alpha MAE and RMS across black and white composites in [0,1] over
native crops in the common 1,024 held-out sample. Raw VAEs, no CFG or HFF.

| Run | 10% first | 10% extra | 10% opacity | 10% render | 25% opacity | 25% render |
|---|---:|---:|---:|---:|---:|---:|
| ming | .720 | — | .00347 / .00331 | .00968 / .00942 | .00979 / .00709 | .02355 / .02057 |
| 0003 | .685 | .454 | .00460 / .00397 | .01121 / .01069 | .01172 / .00796 | .02717 / .02279 |
| 0004 | .728 | .640 | .00582 / .00493 | .01256 / .01239 | .01719 / .00957 | .03211 / .02516 |
| 0006 | .727 | .645 | .00538 / .00474 | .01202 / .01224 | .01594 / .00953 | .03036 / .02551 |
| 0008 | .729 | .643 | .00665 / .00532 | .01511 / .01399 | .02124 / .00988 | .03849 / .02676 |
| 0010 | .734 | .615 | .00518 / .00414 | .01228 / .01144 | .01498 / .00771 | .03079 / .02273 |
| 0011 | .727 | .532 | .01336 / .00832 | .02092 / .01753 | .04108 / .01356 | .05379 / .03077 |

0011's extra coordinates were comparatively easy to correct in
standardized units. With 10% noise after correction it still changed
alpha twice as much as 0010. On 0006 the correction improved the
matte at 10% but slightly increased the change of the complete render.
A motion in code space and its visible effect can rank models
differently. These results concern a one-step estimate on real layers.
Free generation uses a different evaluation.

### First check after 8,192 updates

Applied [the CPU read diagnostic](../../scripts/analysis/rgba/read_rms.py)
to the raw matched checkpoints of 0015 and 0016. Within the 224-view
response slice each of the seven categories has 32 examples. The native
row pools lettering, art, cutouts and soft opacity. FP32 CPU means,
byte-rounded opacity in [0,1], no HFF. This small slice differs from
the principal benchmark in sample composition and precision.

| Run | Native MAE | Edge | Text MAE | Text thin Dice | Soft MAE | Fur MAE | AIM transparent MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0015 independent | .02329 | .10529 | .01692 | .321 | .03904 | .01056 | .03039 |
| 0016 every block | .02179 | .10474 | .00831 | .418 | .04868 | .00760 | .06035 |

Both encoder and decoder contribute spatially varying features.
Reading RGB halved the error on text and almost doubled it on the
external objects at this checkpoint. Check color extension on the
full evaluation and separate encoder reads from decoder reads.

On the fitted lettering views of assets 266 and 468, visualize
the source-selected thin-stroke region from the same
[matched models](../../scripts/analysis/rgba/conditioning.py).
Propagating the nearest visible foreground color through transparent
pixels keeps the source composites unchanged. For 0015 it also keeps
the entire matte unchanged. In these two 64² regions the mean absolute
change in 0016 opacity after hiding the color outline is .3014 and
.1857. These are illustrative crops, separate from the full
384-subject lettering test.

### Results

| Run | Parent | Change | Updates | FID at 8,192 | Final FID | PSNR | LPIPS | Axis patch FID | Decoder ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0008 | 0002 | Independent RGA | 12,504 | 7.9215 | 5.5763 | 38.18 | .03067 | .3642 | 86.95 |
| 0004 | 0002 | Independent L1 | 12,816 | 8.9064 | 6.7790 | 36.03 | .04140 | .3588 | 88.38 |
| 0012 | 0008 | Encoder RGB → α | 12,448 | 8.0113 | 6.1857 | 36.70 | .03637 | .3613 | 90.43 |
| 0013 | 0008 | Encoder α → RGB | 12,168 | 9.0705 | 5.9260 | 37.05 | .03569 | .3627 | 96.53 |
| 0015 | 0004 | Frozen 0133 | 634,312 | 9.0001 | 3.2069 | 43.77 | .01422 | .3076 | 97.15 |
| 0016 | 0015 | Read every block | 44,240 | 8.4735 | 4.1218 | 39.46 | .01680 | .3076 | 89.81 |

| Run | Alpha MAE | Edge | AIM transparent | Text recall | Text Dice | Fur Dice | 10% Δα | Near | Boundary | KL first / extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0008 | .00818 | .06714 | .01876 | 59.1% | .494 | .110 | .00637 | 87.1% | .955 | 2.86 / 8.32 |
| 0004 | .00983 | .08593 | .02044 | 50.1% | .384 | .051 | .00596 | 89.6% | 1.021 | 2.83 / 5.85 |
| 0012 | .00965 | .08164 | .02073 | 50.7% | .390 | .102 | .00459 | 92.7% | .958 | 2.96 / 13.69 |
| 0013 | .00907 | .07828 | .01959 | 53.0% | .417 | .088 | .00573 | 82.7% | .994 | 2.50 / 7.75 |
| 0015 | .00447 | .02779 | .01547 | 85.5% | .801 | .264 | .00539 | 94.2% | 1.005 | 3.48 / 4.83 |
| 0016 | .00680 | .05139 | .02388 | 76.2% | .672 | .101 | .00266 | 92.9% | .987 | 3.48 / 17.68 |

| Run | Enc α→RGB | Enc RGB→α | Dec α→RGB | Dec RGB→α | White Δα | Half | Worst leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0008 | .00000 | .00000 | .00000 | .00000 | .00000 | .00137 | .00392 |
| 0004 | .00000 | .00000 | .00000 | .00000 | .00000 | .00311 | .00392 |
| 0012 | .00000 | .06815 | .00000 | .00000 | .00608 | .01859 | .00784 |
| 0013 | .17346 | .00000 | .00000 | .00000 | .00000 | .00071 | .00392 |
| 0015 | .00000 | .00000 | .00000 | .00000 | .00000 | .00101 | .00000 |
| 0016 | .00000 | .22809 | .00000 | .00913 | .02369 | .17305 | .18431 |

Raw bf16 posterior means on the fixed 1,024-subject reconstruction
set and Axis v1 1k. Each GPU trained for 30 minutes. At 8,192
updates every arm had reached the same batch hash. Against 0008
the final changes for reading and writing at the encoder were
+.609 and +.350. The second difference is within the available
seed spread. The changes remained positive on every 1/16 deletion.

0015 and 0016 both kept all 85,568,323 RGB parameters identical
to 0133 after training. After 8,192 updates 0015 also had exactly
the same 1,213,241 alpha parameters as 0004. Its two matched
scores therefore isolate replacing the tuned color branch with
0133 for the same opacity model. With RGB bypassed in the optimizer,
0015 achieved 1,410 images/s. Getting the features from 0133 and
training 60 one-way projections in 0016 yielded 98 images/s. Training
time to the same snapshot was 22.83 and 331.89 seconds respectively.
The wall-clock result includes the larger number of repetitions.

At equal updates the fully connected model 0016 was ahead of 0015
by .527 FID. Its final FID was .915 worse, jackknife SE .078,
and removing any 64-subject group gave the same ordering. With 10%
jitter, 0016 opacity drift was half that of 0015. The side KL was
17.68 per coordinate against 4.83, and some flat half-opacity
planes had substantial errors. Standard decoder times in the table
were measured independently on different cards. Use the interleaved
measurement for choosing a decoder.

### What 0016 learned to read

All 60 projection matrices still received gradients after training.
On the response slice, removing encoder features from the trained
model changed native alpha by .0956. Removing decoder features
changed it by .7143. Removing just the final resolution's decoder
reads changed it by .7085. Zero changes both content and learned
offsets. A better control is to exchange real image contributions.

On the 384 fitted text views, extending the nearest visible RGB
through empty regions raised 0016 alpha MAE from .00460 to .04139,
paired SE .00067, and lowered thin Dice from .671 to .156. The
original and extended images give the same visible pixels. On
128 detail crops restoring the real source's hidden RGB increased
alpha MAE from .01083 to .02130. This is a credible shortcut for
deployment. 0015 ignores hidden color in its alpha path.

Per the request at 21:21 UTC, prioritize a full independent copy
of 0133 for grayscale opacity and then prune its codes and layers.
0017–0020 isolate the read directions and a matched eight-coordinate
initialization. Keep these for a follow-up. 0014 and 0021–0023
are deferred joint-tuning experiments. 0024–0027 are prepared small
independent controls. IDs follow creation order.

### Generation for round 4

| Run | Clean layer / mask | Layer FID | Mask FID | KID layer / mask | Photo FID | Class | Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 155.13 / 155.51 | 39.1% | .000628 |
| 0008 | 22.42 / 34.17 | 91.33 / 89.59 | 117.87 / 115.93 | .04362 / .05865 | 126.80 / 126.40 | 56.1% | .000001 |
| 0012 | 26.38 / 43.02 | 87.46 / 88.78 | 107.74 / 108.73 | .04130 / .04796 | 127.26 / 128.59 | 56.1% | .000001 |
| 0013 | 24.34 / 40.50 | 92.10 / 92.34 | 123.40 / 123.89 | .04357 / .06265 | 126.01 / 122.76 | 56.5% | .000005 |
| 0015 | 11.41 / 15.49 | 80.42 / 80.80 | 91.16 / 91.52 | .03581 / .03637 | 128.55 / 129.70 | 54.7% | .000000 |
| 0016 | 14.96 / 22.60 | 76.48 / 73.87 | 89.91 / 87.73 | .03229 / .03376 | 130.16 / 128.41 | 52.2% | .000000 |

Matched / timed EMA DiTs, 24 Euler steps, no CFG or HFF on 128²
layers and Imagenette. At 15,136 updates all trunk, example and
shared noise fingerprints were identical. 0016 led 0015 on generated
layer FID by 3.94 while trailing by 3.55 on the clean 128² layers.
This motivates both a second seed and a different transfer task.
The fixed-time ordering was the same. No selection on the generation
figures alone given the failure on hidden color.

On the deferred 0001 layer test, clean FID was 56.31 and clean mask
FID 121.48. The generated scores were 106.43 and 153.13 respectively,
at 15,136 updates. Compare to 0008 above. The single-channel result
includes both the full auxiliary Gram term and the early initialization
scheme. The independent small-code control should be retrained from
the same initial parameters as 0015.

## Full grayscale reference · 2026-12-13

[0028](runs/run_0028.py) follows the user's two-copy proposal.
Both copies of AR09 0133 remain frozen. Transmit the first 32 RGB
means and the 32 opacity means obtained from three copies of
the alpha input at the same 8× grid. At decode time average the
three predicted opacity planes in FP32 before clamping. The full
and grayscale paths together use 171.14M parameters. This experiment
charges zero AR10 fine-tuning time and inherits both hours of RGB
tuning. Identical parameters could be shared at deployment.

[Verification](../../scripts/analysis/rgba/dual.py) found the same
weights, means and log variances and bit-exact unperturbed and
perturbed CPU outputs as the separate 0133 calls. Changing batch
positions shifted FP32 encoder values by up to 6.8e-6 and decoded
values by up to 7.8e-7. Holding batch positions fixed, substituting
either branch has exactly zero effect on the other. The 64-channel
DiT has 22,023,424 parameters versus 21,924,992 for the 32-channel
baseline. Every tensor in the original DiT initialization matched
the previous implementation at widths 16, 32, 33, 36, 40, 44 and
48. All shared GPU draws matched over four successive batches up
to width 64. Smoke passed on GPU. The separate robustness probe had
a hard-coded 48-channel noise pool. Add a new 16-channel stream
preserving all earlier draws and rerun that diagnostic.

### Reconstruction and generation

| Run | Parent | Change | Updates | FID at 8,192 | Final FID | PSNR | LPIPS | Axis patch FID | Decoder ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ming | — | Ming | — | — | 2.7883 | 39.07 | .01169 | 3.5760 | 142.70 |
| 0015 | 0004 | 4 independent | 634,312 | 9.0001 | 3.2069 | 43.77 | .01422 | .3076 | 97.15 |
| 0016 | 0015 | 4 read RGB | 44,240 | 8.4735 | 4.1218 | 39.46 | .01680 | .3076 | 89.81 |
| 0028 | 0133 | 32 grayscale | 0 | — | 3.2687 | 45.80 | .00302 | .3076 | 214.38 |

| Run | Alpha MAE | Edge | AIM transparent | Text recall | Text Dice | Fur Dice | 10% Δα | Near | Boundary | KL first / extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ming | .00797 | .04478 | .01943 | 89.9% | .842 | .447 | .00287 | 94.7% | .985 | .0046 |
| 0015 | .00447 | .02779 | .01547 | 85.5% | .801 | .264 | .00539 | 94.2% | 1.005 | 3.48 / 4.83 |
| 0016 | .00680 | .05139 | .02388 | 76.2% | .672 | .101 | .00266 | 92.9% | .987 | 3.48 / 17.68 |
| 0028 | .00278 | .01591 | .00499 | 96.6% | .928 | .680 | .00437 | 96.7% | .951 | 3.48 / 3.32 |

| Run | Clean layer / mask | Layer FID | Mask FID | KID layer / mask | Photo FID | Class | Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 155.13 / 155.51 | 39.1% | .000628 |
| 0015 | 11.41 / 15.49 | 80.42 / 80.80 | 91.16 / 91.52 | .03581 / .03637 | 128.55 / 129.70 | 54.7% | .000000 |
| 0016 | 14.96 / 22.60 | 76.48 / 73.87 | 89.91 / 87.73 | .03229 / .03376 | 130.16 / 128.41 | 52.2% | .000000 |
| 0028 | 7.89 / 8.64 | 89.22 / 89.21 | 94.11 / 94.01 | .04755 / .04418 | 151.75 / 152.46 | 42.5% | .000142 |

Raw bf16 posterior means on native layers and Axis v1 1k. Separate
128² DiTs, 24 Euler steps, no CFG or HFF, EMA, seed 910. Compare
15,136 updates / 300 s. The two-copy model reached the matched
snapshot in 299.12 s for layers and 301.95 s for photographs.
All trunk and shared draw hashes matched. The generated scores were
worse at 64 coordinates on both tasks despite the stronger 128²
reconstruction. The RGB model itself and the labels were unchanged.
This compares two representations. It does not isolate a causal
effect of dimension. Repeat the layer result and include a photo
probe which only has to learn RGB. Full RGB-only 0133 gave 122.35.

On the main 256² test, the FID difference versus 0015 of +.062
(SE .112) changes sign in five of 16 group omissions. The two-copy
model improves LPIPS by .01120 and PSNR by 2.04 dB. It lowers AIM
transparent MAE by .01048 (SE .00134). It also improves thin text
and fur. All 128 real hidden-color changes leave the matte unchanged.
On the response sample, 10% noise concentrates 96.7% of the opacity
change energy near boundaries. The rerun of the noise test and
Steppe 2× smoke at 64 channels both passed.

### Why the FID of the grayscale reference is high

Far inside empty areas, 22.1% of opacity bytes in the decoded 0028
image are nonzero and the mean of all these bytes is .221. Thus nearly
all those errors are a single byte. For comparison its soft-interior
pooled MAE in smooth regions is only .00084. The discrepancy on a
constant, fully opaque Axis input averaged .00245 with a worst
pixel of .14510. The standardized grayscale codes had an effective
rank of 12.05 overall and 17.24 on variable cells. Together with
their eight neighbors they explained 66.6% of the within-cell
variation in a held-out linear readout.

Replay the [same Inception features](../../scripts/analysis/rgba/attribution.py)
on the recorded bytes with controlled changes, treating all four
backgrounds identically. Values labeled oracle require the input
alpha. Two simple adjustments require no source image but might
erase faint elements. Do not select solely on these diagnostics.

| 0028 condition | Composite FID | PSNR | Alpha MAE | Edge MAE |
|---|---:|---:|---:|---:|
| Original | 3.2687 | 45.80 | .002775 | .01591 |
| Oracle correct only true zero | 1.4026 | 46.51 | .001840 | .01393 |
| Oracle correct only edges | 2.9549 | 49.83 | .000769 | 0 |
| Change opacity byte 1 to 0 | 1.7358 | 46.05 | .002087 | .01569 |
| Stretch bytes 4–251 to 0–255 | 1.5769 | 45.85 | .002150 | .01468 |
| Oracle 0133 with true alpha | 1.3645 | 51.20 | 0 | 0 |

### Swapping contributions inside 0016

With the original CPU check extended to all 224 response cases
on GPU, [cache the additive features](../../scripts/analysis/rgba/read_swap.py)
and re-evaluate the opacity path. Exact bf16 replay of the original
codes and alpha predictions passed. On 64 native same-kind, same-view
pairs, swapping only encoder contributions increased MAE by .01864
(SE .00363). Swapping only decoder contributions increased it by
.08417 (SE .00611). Exchanging both together cost .01328 (SE .00088).
Full-resolution decoder reads alone accounted for a .03922 increase
and half-resolution reads for .01794 in separate tests. One-way
interventions can break the agreement between both paths. These
effects are nonadditive. The largest single adverse change came
from the last upsampling operation, decoder read index 26.

## Round 5 · How many coordinates does a grayscale copy need? · 2026-12-13

Retrain the opacity copy only. 0029 keeps its full 32 channels.
0030, 0031 and 0032 use the first 16, 8 and 4 orthonormal directions
of the uncentered training moment. See the [projection and training
recipe](instruction.md#full-grayscale-reference-and-channel-pruning).
Use exactly the same 0133 initialization for the original weights,
learning rate 5e−6 and signed alpha L1 plus KL.
Compare at 8,192 updates and 30 minutes. The small independent
branches provide controls for the compute spent adapting the large
grayscale network.

Calibration used 416 training views including 32 flat controls,
425,984 cells. The 4 / 8 / 16 uncentered directions retained
75.58 / 85.57 / 94.27 percent of mean squared magnitude.
[Initialization check](../../scripts/analysis/rgba/pruning.py)
confirmed all common weights, exact RGB, independent branches and
nonzero gradients in all 356 alpha parameter tensors. Against
explicit projection, maximum FP32 mean error was 1.53e-5 and maximum
signed alpha error 4.89e-6. Initial log variances approximate the
marginals with RMS errors of .378, .415 and .572 respectively in
decreasing width order. The diagonal variance approximation is
an initialization and is trainable.

All four smoke runs completed the warmup, 48 updates and both smoke
benchmark subsets. Timed part of smoke in 0029–0032 order took
5.63 / 5.44 / 5.12 / 5.31 s. Peak training allocation was at most
8.24 GB per card. Timed trials started at 21:59 UTC.

### Additional checks on the two-copy reference and round 4

Use the [one-step correction](learnability/README.md#one-step-correction-with-the-trained-dit)
on the 128² layer probe of each frozen representation (EMA at 15,136
updates, seed 910, no CFG or HFF). The first two entries are remaining
RMS errors in code units divided by the 10% input perturbation.
Other columns show drift from the clean rendering before / after the
correction on native examples.

| Run | 10% first | 10% extra | 10% opacity | 10% render | 25% opacity | 25% render |
|---|---:|---:|---:|---:|---:|---:|
| ming | .720 | — | .00347 / .00331 | .00968 / .00942 | .00979 / .00709 | .02355 / .02057 |
| 0015 | .721 | .781 | .00635 / .00580 | .01851 / .01728 | .01663 / .01110 | .04456 / .03291 |
| 0016 | .723 | .697 | .00348 / .00334 | .01052 / .01048 | .01077 / .00713 | .02601 / .02286 |
| 0028 | .748 | .706 | .00519 / .00477 | .01421 / .01345 | .01334 / .00913 | .03449 / .02677 |

On 0016, [moving fitted opacity codes](../../scripts/analysis/rgba/recombine.py)
onto the RGB codes of an unrelated Axis crop raised native opacity
MAE from .01044 to .25935. With 0015 it remained exactly .00772.
For 0016, encoding that photo together with its new matte reduced the
error to .04298. Also setting the hidden photo pixels to 128 before
encoding reduced it to .01236. These counterfactual changes differ
from a normal roundtrip or a prediction drawn by a DiT.

Interleaved [resident decoder timing](decoders/README.md) on 0015
permitted replacing the color decoder alone after the exact encoder
check passed. At 1024² the median pass means were 104.98 / 10.31 /
6.23 / 3.04 ms with RGB decoders 0133 / 0168 / 0154 / 0170.
Opacity alone took 2.49 ms. At 3840×2160 the same order gave
873.99 / 106.63 / 57.87 / 29.23 ms and 25.96 ms for opacity alone.
The current side decoder can dominate the RGB preview. 0016 was
measured on a different GPU at 99.03 and 856.51 ms respectively.
For 0028 the [CPU checks](decoders/legacy.py) also passed substitutions
of either the grayscale copy or both copies with 0168, 0154 or 0170.
Unrounded FP32 differences from standalone student calls were zero.
Accuracy on the grayscale codes still needs to be measured.

### Does the one-byte correction lose signal?

[Audit the stored reconstructions](../../scripts/analysis/rgba/endpoints.py)
without modifying the official benchmark. For 0028 there are 500,203
native pixels with true opacity 1–4. A stricter diagnostic requires
every pixel of the surrounding 9×9 patch, clipped at the border, to
also be in 1–4. That leaves 21,348 pixels across 14 assets. This is
a targeted stress test. It gives the large regions more weight.

| 0028 output | True zero MAE in bytes | Faint native erased | Faint interior erased | Faint interior error in bytes | AIM transparent faint erased |
|---|---:|---:|---:|---:|---:|
| Unchanged | .315 | 20.53% | 1.60% | .098 | 8.65% |
| Drop 1 | .083 | 35.57% | 32.45% | .406 | 37.66% |
| Stretch 4–251 | .044 | 70.83% | 99.88% | 2.097 | 93.47% |
| Drop 1 when 5×5 mean < .5 | .293 | 20.64% | 1.66% | .098 | 9.57% |

The local test keeps most tiny values and leaves much of the
background leakage. Use the raw model output for selection and
check faint areas in every pruning round. See the [fixed detail
crops](../../scripts/analysis/rgba/faint_grid.py) with 32× display
gain. For the unmodified small path 0015 the corresponding interior
error was .620 bytes and 14.64% of these pixels became zero.

```bash
.venv/bin/python -I scripts/analysis/rgba/endpoints.py 0028 0015 0016 ming
.venv/bin/python -I scripts/analysis/rgba/faint_grid.py 0028 --tag twin --adjust
.venv/bin/python -I scripts/analysis/rgba/faint_grid.py ming 0015 0016 0028 --tag branches
```

### Structural pruning pilot

Use 0030's first 16 opacity coordinates at initialization and
six 128² training crops. Report one pooled alpha MAE on these
crops, plus side-only parameters and convolution work per 1024².
This checks structural transformations before spending training time.
The 24 inner activations in scope are those just before the second
spatial convolution in a residual block.

| Setting | Parameters M | Encoder GMAC | Decoder GMAC | Initial MAE |
|---|---:|---:|---:|---:|
| No hidden pruning | 85.06 | 2179 | 5121 | .01180 |
| Keep 1/2 inside blocks | 48.63 | 1174 | 3380 | .01192 |
| Keep 1/4 | 30.41 | 672 | 2510 | .01386 |
| Keep 1/8 | 21.30 | 421 | 2075 | .01888 |
| Keep 1/2 in decoder alone | 63.53 | 2179 | 3380 | .01180 |
| Drop last block at each scale | 63.12 | 1174 | 4114 | .03738 |
| Keep 1/2 with no regression | 48.63 | 1174 | 3380 | .09611 |

The last row retains the same channels as the second. Regression
matters for keeping a useful starting point. All observed FP32
block outputs were within .00027 of explicitly expanding selected
activations with the fitted map. Even removing 7/8 of them leaves
over 2,000 decoder GMAC per megapixel. Test residual width next.

### Equal-step preview

Use the [first six examples in each of seven fixed response groups](../../scripts/analysis/rgba/early_alpha.py)
at 256² on CPU in FP32, rounded posterior-mean decoding, no HFF.
These 42 examples include 24 native designs. Compare the 8,192-step
checkpoints to the original 0028 and the 30-minute earlier controls.
No FID on this small check. Older 0004 exposes the same independent
alpha branch via its full wrapper, so replay that control through its
full forward.

| Run | Snapshot | Native MAE | Edge | Text Dice | AIM | Opaque |
|---|---|---:|---:|---:|---:|---:|
| 0004 | model | .01467 | .07620 | .46263 | .01828 | .00000 |
| 0015 | model | .00950 | .03736 | .80597 | .01290 | .00000 |
| 0028 | model | .00441 | .01909 | .93767 | .00457 | .00202 |
| 0029 | matched | .00346 | .01341 | .97238 | .00404 | .00003 |
| 0030 | matched | .00670 | .02609 | .86297 | .00813 | .00002 |
| 0031 | matched | .00968 | .04090 | .72615 | .01244 | .00000 |
| 0032 | matched | .01155 | .05219 | .61587 | .01585 | .00000 |

The full grayscale fine-tune looks promising and 16 codes preserve
much of the sharpness in this preview. Keep 8 and 4 for the full
comparison. The narrow copy has substantially fewer updates than
the small convolutional branch 0015 at the same clock time.

### Results

| Run | Parent | Change | Updates | FID at 8,192 | Final FID | PSNR | LPIPS | Axis patch FID | Decoder ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ming | — | Ming | — | — | 2.7883 | 39.07 | .01169 | 3.5760 | 142.70 |
| 0015 | 0004 | Small alpha, 4 | 634,312 | 9.0001 | 3.2069 | 43.77 | .01422 | .3076 | 97.15 |
| 0028 | 0133 | Two copies | 0 | — | 3.2687 | 45.80 | .00302 | .3076 | 214.38 |
| 0029 | 0028 | Tune full alpha | 15,256 | 4.2142 | 4.1645 | 48.05 | .00235 | .3076 | 191.16 |
| 0030 | 0029 | Keep 16 | 14,880 | 4.6164 | 4.3679 | 45.45 | .00563 | .3076 | 203.11 |
| 0031 | 0029 | Keep 8 | 16,128 | 4.4575 | 4.0485 | 42.72 | .01285 | .3076 | 201.72 |
| 0032 | 0029 | Keep 4 | 14,672 | 6.6977 | 5.2446 | 40.41 | .02257 | .3076 | 212.28 |

| Run | Alpha MAE | Edge | AIM transparent | Text recall | Text Dice | Fur Dice | 10% Δα | Near | Boundary | KL first / extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ming | .00797 | .04478 | .01943 | 89.9% | .842 | .447 | .00287 | 94.7% | .985 | .0046 |
| 0015 | .00447 | .02779 | .01547 | 85.5% | .801 | .264 | .00539 | 94.2% | 1.005 | 3.48 / 4.83 |
| 0028 | .00278 | .01591 | .00499 | 96.6% | .928 | .680 | .00437 | 96.7% | .951 | 3.48 / 3.32 |
| 0029 | .00173 | .00907 | .00426 | 98.0% | .956 | .726 | .00477 | 96.4% | .929 | 3.48 / 1.74 |
| 0030 | .00330 | .01874 | .00901 | 92.9% | .880 | .514 | .00400 | 97.3% | .940 | 3.48 / 2.46 |
| 0031 | .00478 | .03234 | .01372 | 83.0% | .757 | .339 | .00442 | 97.8% | .967 | 3.48 / 3.20 |
| 0032 | .00646 | .04658 | .01793 | 69.4% | .611 | .218 | .00546 | 98.1% | .999 | 3.48 / 4.82 |

| Run | Channels | Params M | Enc ms | Axis PSNR | Opaque MAE | Worst | Hidden white | Half | Interior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ming | 16 | 126.898 | 80.68 | 34.09 | 0.00121 | .9294 | .00413 | .12099 | .11129 |
| 0015 | 36 | 86.782 | 33.47 | 38.27 | 0.00 | .0000 | .00000 | .00101 | .09961 |
| 0028 | 64 | 171.137 | 64.18 | 38.27 | 0.00245 | .1451 | .00000 | .00095 | .02921 |
| 0029 | 64 | 171.137 | 65.89 | 38.27 | 0.00000347 | .0471 | .00000 | .00027 | .02132 |
| 0030 | 48 | 170.629 | 67.00 | 38.27 | 5.27e-7 | .0627 | .00000 | .00070 | .05071 |
| 0031 | 40 | 170.375 | 63.76 | 38.27 | 2.17e-7 | .0627 | .00000 | .00117 | .09225 |
| 0032 | 36 | 170.248 | 66.60 | 38.27 | 1.98e-7 | .0588 | .00000 | .00060 | .13215 |

The 30-minute trials processed 32.6–35.8 images/s. The four controls
shared initial RGB, opaque input, and the 8,192-update batch digests.
Each frozen RGB path remained exactly 0133 after the run. No measured
opacity response to changing hidden RGB in any of these four cases.

The complete fine-tuned copy 0029 substantially improves the sharpest
details of 0028 and achieves the lowest error on the transparent AIM
subset so far. The two FID readings disagree with these improvements.
The increase in composite FID was .896 with delete-group SE .050.
Relative to 0029, 0030 was +.203 (SE .062), 0031 −.116 (SE .111),
and 0032 +1.080 (SE .167). This estimates held-out asset sensitivity,
not training-seed uncertainty. Treat the raw 0031 and 0029 FIDs as
a tie. At four coordinates, 0032 trailed the small convolutional
network 0015 by 2.038 FID (SE .094). Training time bought 43× as
many updates for 0015.

Use the same [low-opacity diagnostics](#does-the-one-byte-correction-lose-signal)
on the new outputs. Errors are pooled MAE in byte units. Empty and
solid are all true native endpoints. Faint interiors require an
entire 9×9 patch in 1–4, AIM faint includes all true 1–4 pixels on
the 34 transparent objects. Erasure is the fraction predicted as 0.

| Run | Empty | Solid | Faint interior | Erased | AIM faint | Erased |
|---|---:|---:|---:|---:|---:|---:|
| ming | .3222 | 1.3628 | .8390 | 8.6% | 1.976 | 14.8% |
| 0015 | .1445 | .4888 | .6205 | 14.6% | 1.795 | 34.6% |
| 0028 | .3151 | .3504 | .0978 | 1.6% | 0.626 | 8.6% |
| 0029 | .1608 | .1752 | .0753 | 0.9% | 0.496 | 4.5% |
| 0030 | .2345 | .3529 | .1974 | 2.3% | 0.968 | 8.4% |
| 0031 | .2189 | .6148 | .5595 | 4.7% | 1.458 | 12.5% |
| 0032 | .3008 | .9361 | .4781 | 2.7% | 1.757 | 13.2% |

### Spatial distribution of false opacity

[Texture in empty regions](../../scripts/analysis/rgba/empty_texture.py)
uses 44,307,704 valid centers with a 16-pixel zero surround and no
overlap with the image border, from 1,016 native layers. Count errors
and neighborhoods with any error on the unchanged byte predictions.
The last column reports the average absolute first difference of
opacity in byte units, averaged over both axes.

| Run | Center nonzero | 17×17 touched | First difference |
|---|---:|---:|---:|
| Ming | < .001% | .10% | < .00001 |
| 0015 | .007% | .79% | .00011 |
| 0028 | 23.65% | 69.29% | .04554 |
| 0029 | 13.84% | 84.74% | .06206 |
| 0030 | 25.73% | 93.88% | .09005 |
| 0031 | 3.39% | 51.70% | .02168 |
| 0032 | 1.53% | 39.15% | .01179 |

0029 makes fewer one-byte errors than 0028, spread over a larger
area. This might help explain the worse FID. Test by changing only
true zeros at the output, and separately by using a single FP32
convolution for the final grayscale mean. Keep these out of the
official metrics. For the next round, compare the user's trainable
maps to the directly narrowed bottlenecks at K = 16 and K = 8.

### Generation for round 5

| Run | Clean layer / mask | Layer FID | Mask FID | KID layer / mask | Photo FID | Class | Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 155.13 / 155.51 | 39.1% | .000628 |
| 0015 | 11.41 / 15.49 | 80.42 / 80.80 | 91.16 / 91.52 | .03581 / .03637 | 128.55 / 129.70 | 54.7% | .000000 |
| 0016 | 14.96 / 22.60 | 76.48 / 73.87 | 89.91 / 87.73 | .03229 / .03376 | 130.16 / 128.41 | 52.2% | .000000 |
| 0028 | 7.89 / 8.64 | 89.22 / 89.21 | 94.11 / 94.01 | .04755 / .04418 | 151.75 / 152.46 | 42.5% | .000142 |
| 0029 | 9.61 / 11.36 | 99.61 / 99.57 | 104.32 / 104.55 | .05589 / .05183 | 154.82 / 155.31 | 41.1% | .000018 |
| 0030 | 9.20 / 9.70 | 77.90 / 78.44 | 83.07 / 83.68 | .03689 / .03435 | 138.63 / 139.71 | 49.9% | .000026 |
| 0031 | 12.46 / 16.40 | 73.41 / 72.26 | 79.05 / 78.27 | .03334 / .03138 | 131.44 / 127.64 | 52.9% | .000014 |
| 0032 | 18.25 / 28.10 | 79.94 / 78.40 | 91.98 / 91.82 | .03795 / .03932 | 128.71 / 131.09 | 54.3% | .000012 |

Use the frozen raw bf16 VAEs on the 128² downstream sets. Same
22M DiT, EMA, training seed 910 and 24 uniform Euler steps without
guidance or HFF. Each pair of generation FIDs is matched 15,136
updates / 300 s. KID, photo accuracy and opacity leakage use the
matched model. Training trunk and shared draw fingerprints agree
within each task.

Eight opacity coordinates (0031) led on layer FID and mask FID,
with a large improvement on photos relative to training on 64
coordinates. Its slight layer FID advantage over Ming is uncertain
and does not extend to composite KID. Sixteen coordinates (0030)
give a better reconstruction and weaker generation. The full tuned
alpha copy shows that the best pixel reconstruction can accompany
a considerable downstream cost. On fully opaque photos the generated
result is scored on straight RGB alone, so that regression cannot
come from alpha compositing. The model still learns to predict
the additional channels. Test a known opaque shortcut and controls
for width and scaling.

Mean opacity of generated layers was .2098 / .1918 / .2042 / .1974
in increasing run order versus .2419 in the reference. Fully empty
area was .578 / .675 / .670 / .677 versus .703. The 0031 denoising
MSE at half noise was .461 on color and .293 on opacity. For 0029
the corresponding values were .486 and .430. Measure a second
seed and a separate conditional downstream task before choosing
between nearby generation scores.

## Round 6 · Learn the two channel projections · 2026-12-13

The user prioritizes opacity bandwidth and learnability with a full
teacher. Use AR09-style decoder distillation later. Keep the 0033–0036
structural tests as CPU pilots for now. Training their smaller teachers
is lower priority. Test both 8 and 16 transmitted coordinates.
Compare 0037 and 0038 to 0030 and 0031 respectively. Compare 0039 to
0037 and 0040 to 0038. Hold the full grayscale weights trainable at
the original rate and use that same 5e−6 rate for the added maps in
this comparison.

[Projection recipe](instruction.md#trainable-projections-with-the-full-alpha-model).
CPU checks confirmed every tensor of the internal 32-channel
0133 encoder and decoder, and all frozen RGB weights. Before training,
FP32 maximum signed opacity error versus the corresponding direct
projection was .0000166 at 16 and .0000124 at 8. Mean and log-variance
differences were below .000016 and .000042. All 362 tensor gradients
were nonzero in the linear variants. Of 370 in the nonlinear versions,
366 were nonzero. The two hidden inputs and their biases are behind
zero-initialized output projections on the first update. Check that
they subsequently learn.

IDs 0017–0020 are reserved for the feature-read direction experiments
and 0024–0027 for the smaller scratch controls. The 0033–0036 CPU
tests used 16 transmitted channels. At equivalent initialization,
halving all alpha network widths had 21.18M parameters and .02031 MAE,
a quarter had 5.37M and .03343, an eighth had 1.38M and .05611 on
the six training crops. With first and last layers and residuals
left wide, quarter inner width alone had 30.41M and .01386. No
trained result can be inferred from those initialization checks.

### Smoke and preservation

48 timed steps took 5.55 / 5.59 / 5.37 / 5.63 s in run order
with at most 8.23 GB allocated. All four training and benchmark
smokes passed. The [parameter audit](../../scripts/analysis/rgba/projection_updates.py)
verified that all 112 original alpha encoder tensors and all 244
decoder tensors changed in each branch. Every projection tensor
also changed, including the four posterior and expansion tensors
which started with zero gradients. All 0133 color tensors remained
exact. Timed runs began at 22:58 UTC.

In separate controls, smoke tests passed for the AR09-style
distillation caches and final-layer precision replay on 0029–0032.
The first known-opaque width probe failed a numerical check on
0028. Opaque means with batch one did not match those at batch
64 within .01 raw units. Check each sample against an all-opaque
constant encoded at the same batch size before using that control.
The zero-padded and repeated 0015 encodings have exactly identical
clean reconstructions on 2,368 held-out layers. For the PCA rotation
at width 64, 531 of 38,797,312 opacity bytes differed by one through
the added roundtrip. No RGB byte changed.

### Opacity ablations on round 5

Use [the controlled byte replay](../../scripts/analysis/rgba/attribution.py)
on the same 8,192 native composites and verify all unmodified
Inception features first. Two columns substitute reference values.
Dropping byte 1 can erase genuine weak alpha and is a diagnostic.

| Model | Original | True zeros restored | Byte 1 dropped | True edges restored |
|---|---:|---:|---:|---:|
| 0028 | 3.269 | 1.403 | 1.736 | 2.955 |
| 0029 | 4.164 | 1.400 | 1.523 | 4.036 |
| 0030 | 4.368 | 1.644 | 2.065 | 3.686 |
| 0031 | 4.049 | 2.179 | 3.044 | 2.400 |
| 0032 | 5.245 | 3.004 | 4.192 | 2.404 |

The full-copy FID difference disappears on restoring only true
empty pixels. For 0031 both empty-region and edge quality matter.
0032 loses a large amount of edge detail.

For the [single correction by the DiT](learnability/README.md#one-step-correction-with-the-trained-dit),
use the same 128² matched EMA, seed 910, no guidance or HFF.
The first two columns are code RMS errors relative to 10% input
perturbations. Pairs are drift from clean output before and after
the correction, with the original code noise draw.

| Run | 10% first | 10% extra | 10% opacity | 10% render | 25% opacity | 25% render |
|---|---:|---:|---:|---:|---:|---:|
| ming | .720 | — | .00347 / .00331 | .00968 / .00942 | .00979 / .00709 | .02355 / .02057 |
| 0015 | .721 | .781 | .00635 / .00580 | .01851 / .01728 | .01663 / .01110 | .04456 / .03291 |
| 0028 | .748 | .706 | .00519 / .00477 | .01421 / .01345 | .01334 / .00913 | .03449 / .02677 |
| 0029 | .754 | .718 | .00555 / .00499 | .01519 / .01403 | .01432 / .00909 | .03663 / .02695 |
| 0030 | .736 | .703 | .00463 / .00421 | .01431 / .01311 | .01199 / .00786 | .03460 / .02534 |
| 0031 | .725 | .669 | .00541 / .00495 | .01667 / .01513 | .01386 / .00923 | .03960 / .02867 |
| 0032 | .720 | .652 | .00709 / .00632 | .02151 / .01906 | .01777 / .01147 | .04875 / .03431 |

0030 gives the smallest observed render change after correction among
the four large tuned grayscale branches. The 0031 side coordinates
had less remaining error in code units but more on the render.

### Which part of the signal is lost?

Fit [a linear prediction of the 64 pixels in a cell](../../scripts/analysis/rgba/code_structure.py)
using standardized opacity means and a small ridge. Fit on 320
training layers. Evaluate on the 128 native held-out graphics from
the response set. Each column pair gives R² for the mean and for
the deviation of each pixel from its cell mean. The effective rank
is the participation ratio of the correlation matrix on the training
set. The second rank uses only cells spanning more than 8 alpha bytes.
These are FP32 CPU models at the 30-minute checkpoint.

| Run | K | Rank all / varying | Own mean | Own detail | 3×3 mean | 3×3 detail |
|---|---:|---:|---:|---:|---:|---:|
| 0029 | 32 | 12.68 / 20.74 | .973 | .546 | .990 | .694 |
| 0030 | 16 | 10.91 / 12.51 | .969 | .447 | .987 | .586 |
| 0031 | 8 | 5.76 / 6.57 | .967 | .321 | .981 | .500 |
| 0032 | 4 | 2.98 / 3.81 | .966 | .188 | .977 | .430 |

Changing the width mostly changes how readily a linear decoder
can recover the shape inside an 8×8 cell. A nonlinear decoder can
recover additional information. This diagnostic gives no upper
bound on achievable reconstruction.

### Preserving small opacity differences

A CPU trial on 42 fixed images tested [reversible maps](../../scripts/analysis/rgba/companding.py)
with the existing networks. The narrow quadratic curve (join .03125)
retains .938 thin Dice in 0028 and changes AIM MAE .00457 → .00447,
with the solid-plane error falling from .00202 to .000008. The
wider curve and sine dropped thin Dice to .922 and .890. For 0031,
the narrow curve moved edge error .03776 → .03690 and thin Dice
.774 → .778. Use the complete byte benchmark and count erased
weak opacities before choosing. All of these trials transform the
opacity **before encoding** as well as after decoding.

### First matched opacity check for the projection models

| Run | Snapshot | Native MAE | Edge | Text Dice | AIM | Opaque |
|---|---|---:|---:|---:|---:|---:|
| 0030 | matched | .00670 | .02609 | .86297 | .00813 | .00002 |
| 0031 | matched | .00968 | .04090 | .72615 | .01244 | .00000 |
| 0037 | matched | .00665 | .02559 | .85465 | .00814 | .00002 |
| 0038 | matched | .00967 | .04156 | .70303 | .01241 | .00000 |
| 0039 | matched | .00645 | .02553 | .86377 | .00823 | .00001 |
| 0040 | matched | .00962 | .04061 | .68987 | .01232 | .00000 |

The same 42 FP32 CPU views at 8,192 updates give very similar
errors at a given width. Neither type of map has a convincing
lead. On the [smallest control](../../scripts/analysis/rgba/projection_effect.py)
of seven views, turning off both nonlinear terms in 0040 moved
the centered transmitted code by .34% RMS and the expanded code
by 1.53%. Test a higher rate on the maps separately.

The [decoder initialization check](../../scripts/analysis/rgba/decoder_initialization.py)
also passes for three CPU prototypes on the eight-code architecture
of 0040. The proposed side decoders have 134,532 parameters for
the convolutional preview, 1,142,660 for width 128 with four WiT
blocks, and 3,304,516 for width 192 with six blocks. These counts
exclude the RGB model. This checks connectivity and locality only.

### How much of the generation gap is stable across sampled layers?

Use [16 balanced omissions](learnability/README.md#sampling-uncertainty-for-the-small-dit)
of the matched 15,136-update results at 128², seed 910. Each entry
is the difference from Ming and the jackknife standard error.
Smaller is better. The DiT weight EMA, 24 Euler steps, no HFF
and the 810 sampling seed match the round 5 comparison.

| Model | Layer FID Δ ± SE | Layer KID Δ ± SE | Mask FID Δ ± SE | Mask KID Δ ± SE |
|---|---:|---:|---:|---:|
| 0028 | +14.29 ± 1.62 | +.01598 ± .00142 | +7.62 ± 1.60 | +.01055 ± .00141 |
| 0029 | +24.68 ± 1.39 | +.02432 ± .00126 | +17.83 ± 1.34 | +.01821 ± .00112 |
| 0030 | +2.97 ± 1.31 | +.00532 ± .00119 | −3.42 ± 1.56 | +.00073 ± .00144 |
| 0031 | −1.52 ± 1.25 | +.00177 ± .00104 | −7.44 ± 1.53 | −.00224 ± .00130 |
| 0032 | +5.01 ± 1.56 | +.00638 ± .00120 | +5.49 ± 1.53 | +.00569 ± .00105 |

Keep 0031 versus Ming open on generated layers. Both the size of
the sampling errors and the opposite direction of KID warrant
caution. 0031 shows more promise on the masks. The 64-coordinate
models trail Ming substantially on this probe. Repeat using a
second training seed and check width controls.

### Results

| Run | Parent | Change | Updates | FID at 8,192 | Final FID | PSNR | LPIPS | Axis patch FID | Decoder ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0029 | 0028 | Full 32 | 15,256 | 4.2142 | 4.1645 | 48.05 | .00235 | .3076 | 191.16 |
| 0030 | 0029 | Direct 16 | 14,880 | 4.6164 | 4.3679 | 45.45 | .00563 | .3076 | 203.11 |
| 0031 | 0029 | Direct 8 | 16,128 | 4.4575 | 4.0485 | 42.72 | .01285 | .3076 | 201.72 |
| 0037 | 0030 | Linear 16 | 15,072 | 2.4599 | 2.6083 | 45.75 | .00536 | .3076 | 201.88 |
| 0038 | 0031 | Linear 8 | 14,856 | 3.6234 | 3.4086 | 42.78 | .01265 | .3076 | 208.54 |
| 0039 | 0037 | Nonlinear 16 | 16,144 | 2.8841 | 3.9595 | 45.65 | .00545 | .3076 | 206.29 |
| 0040 | 0038 | Nonlinear 8 | 14,584 | 3.5582 | 3.7657 | 42.74 | .01275 | .3076 | 228.59 |

| Run | Alpha MAE | Edge | AIM transparent | Text recall | Text Dice | Fur Dice | 10% Δα | Near | Boundary | KL first / extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0029 | .00173 | .00907 | .00426 | 98.0% | .956 | .726 | .00477 | 96.4% | .929 | 3.48 / 1.74 |
| 0030 | .00330 | .01874 | .00901 | 92.9% | .880 | .514 | .00400 | 97.3% | .940 | 3.48 / 2.46 |
| 0031 | .00478 | .03234 | .01372 | 83.0% | .757 | .339 | .00442 | 97.8% | .967 | 3.48 / 3.20 |
| 0037 | .00290 | .01810 | .00871 | 93.3% | .884 | .519 | .00363 | 97.7% | .940 | 3.48 / 2.43 |
| 0038 | .00471 | .03205 | .01361 | 83.2% | .758 | .340 | .00437 | 97.8% | .967 | 3.48 / 3.24 |
| 0039 | .00305 | .01835 | .00881 | 93.2% | .884 | .517 | .00396 | 97.5% | .939 | 3.48 / 2.48 |
| 0040 | .00475 | .03225 | .01364 | 83.0% | .756 | .340 | .00439 | 97.8% | .966 | 3.48 / 3.24 |

| Run | Channels | Params M | Enc ms | Axis PSNR | Opaque MAE | Worst | Hidden white | Half | Interior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0029 | 64 | 171.137 | 65.89 | 38.27 | 0.00000347 | .0471 | .00000 | .00027 | .02132 |
| 0030 | 48 | 170.629 | 67.00 | 38.27 | 5.27e-7 | .0627 | .00000 | .00070 | .05071 |
| 0031 | 40 | 170.375 | 63.76 | 38.27 | 2.17e-7 | .0627 | .00000 | .00117 | .09225 |
| 0037 | 48 | 171.138 | 67.56 | 38.27 | 1.65e-7 | .0510 | .00000 | .00102 | .04921 |
| 0038 | 40 | 171.137 | 65.87 | 38.27 | 4.75e-7 | .0667 | .00000 | .00139 | .09176 |
| 0039 | 48 | 171.145 | 65.39 | 38.27 | 0.00000114 | .0588 | .00000 | .00039 | .04941 |
| 0040 | 40 | 171.143 | 66.03 | 38.27 | 2.17e-7 | .0627 | .00000 | .00050 | .09239 |

Use the standard raw bf16, no-HFF reconstruction protocol for all
rows. All four models reached the same batch fingerprint at 8,192
steps. At 30 minutes throughput was 32.39–35.87 crops/s, peak
allocation 8.22–8.23 GB. The 112 original encoder tensors and
244 decoder tensors changed in each arm, along with all 6 linear
or 14 nonlinear projection tensors. All 85,568,323 RGB parameters
remain identical to 0133.

The linear projection improves FID by 1.760 (SE .038) at K = 16
and .640 (SE .018) at K = 8. 0037 at 2.6083 also improves on
Ming's 2.7883 by .1800 (SE .0773). The difference from Ming has
the same sign under all 16 balanced omissions. 0037 improves on
0030 by .00064 on edge MAE, .00027 on LPIPS and .00037 in 10%
noise response, and costs only 1,600 additional parameters over
the two original models. The estimates are for a single trained
model in each cell.

### What drove the gain?

| Run | Empty | Solid | Faint interior | Erased | AIM faint | Erased |
|---|---:|---:|---:|---:|---:|---:|
| 0028 | .3151 | .3504 | .0978 | 1.6% | 0.626 | 8.6% |
| 0029 | .1608 | .1752 | .0753 | 0.9% | 0.496 | 4.5% |
| 0030 | .2345 | .3529 | .1974 | 2.3% | 0.968 | 8.4% |
| 0031 | .2189 | .6148 | .5595 | 4.7% | 1.458 | 12.5% |
| 0037 | .1181 | .3323 | .3092 | 15.9% | 1.075 | 20.5% |
| 0038 | .2003 | .5979 | .5725 | 5.7% | 1.479 | 14.5% |
| 0039 | .1647 | .3486 | .2316 | 2.1% | 0.985 | 8.5% |
| 0040 | .2114 | .5996 | .3789 | 1.9% | 1.415 | 11.2% |

Errors in the table are in opacity bytes. With 16 codes the linear
and nonlinear maps have the same thin Dice after rounding, nearly
the same edge error and different composite FID. Only 1.34% of
deep empty pixels in 0037 carry one extra byte, against 9.08% in
0039. At least one such byte appears in 28.38% and 71.80% of 17×17
empty neighborhoods respectively. 0037 also erases 15.9% of the
21,348 faint interior pixels on 14 layers, versus 2.1% for 0039.
This is a reason to compare reversible input and output transforms
using **both** points on this tradeoff. An otherwise small output
bias can move many pixels across a quantization threshold.
Prioritize stable endpoints over ranking the two projections on
this score alone. Repeat 0037 with another training seed.

### Opacity coordinates after training

The [response-set regression](../../scripts/analysis/rgba/code_structure.py)
from a 3×3 code neighborhood yields detail R² of .588 and .588 for
0037 and 0039, against .586 for 0030. At K = 8, 0038 and 0040 have
.504 and .505, against .500 for 0031. The ranks on varying cells
are 12.49, 12.58, 6.60 and 6.60. Thus the large composite FID
gain has a small counterpart in the linear detail prediction.

### RGB-only learnability question

The user's question distinguishes the full joint probe on opaque
photos from a generator reusing the original 32-channel code.
Start [the independent controls](learnability/README.md#opaque-only-operation-of-the-independent-vaes).
In CPU FP32, compare all parameters and check real inputs and eight
generated RGB predictions from the 0028 photo probe. For 0015,
0028–0032 and 0037–0040 all 356 RGB tensors match 0133 exactly.
All eight pairs of opacity variations leave both RGB posterior
parameters exactly fixed. Substituting random side coordinates at
decode time also leaves RGB unchanged. Measure fresh 32-channel
probes on 0133, 0028 and 0037 and a 64-channel control on 0028.

### Generation for round 6

| Run | Clean layer / mask | Layer FID | Mask FID | KID layer / mask | Photo FID | Class | Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 155.13 / 155.51 | 39.1% | .000628 |
| 0029 | 9.61 / 11.36 | 99.61 / 99.57 | 104.32 / 104.55 | .05589 / .05183 | 154.82 / 155.31 | 41.1% | .000018 |
| 0030 | 9.20 / 9.70 | 77.90 / 78.44 | 83.07 / 83.68 | .03689 / .03435 | 138.63 / 139.71 | 49.9% | .000026 |
| 0031 | 12.46 / 16.40 | 73.41 / 72.26 | 79.05 / 78.27 | .03334 / .03138 | 131.44 / 127.64 | 52.9% | .000014 |
| 0037 | 7.54 / 6.64 | 76.19 / 75.73 | 78.41 / 77.93 | .03542 / .03072 | 136.97 / 139.22 | 50.0% | .000010 |
| 0038 | 11.37 / 14.23 | 72.62 / 73.37 | 77.07 / 77.80 | .03278 / .02928 | 132.12 / 132.99 | 52.8% | .000016 |
| 0039 | 9.65 / 10.56 | 78.41 / 77.62 | 83.41 / 82.31 | .03761 / .03504 | 137.31 / 133.93 | 49.6% | .000019 |
| 0040 | 12.23 / 15.75 | 72.24 / 72.70 | 77.84 / 78.76 | .03204 / .02970 | 131.28 / 134.28 | 52.5% | .000014 |

Both generation FID columns and photo FID show the matched update
and then the timed score. All use the same seed 910 trunk, training
example sequence and common noise, EMA at 15,136 updates and
300 seconds with 24 uniform Euler steps, no guidance or HFF.

For layers, linear 0037 improves on 0030 by 1.70 FID (sampling SE
.36) and by 4.66 on mask FID (SE .71). For 0038 versus 0031 the
gains are .79 (SE .38) and 1.98 (SE .51). The nonlinear eight-code
0040 has .38 lower layer FID than 0038 but higher mask FID. Compute
a second seed. 0040 versus Ming is −2.69 layer FID (SE 1.39) and
+.00047 KID (SE .00105). The RGB photo values measure training on
all coordinates, including the side codes. See the separate
RGB-only tests below.

### Independent opacity codes for fully opaque photos

The user chose the convention encode(1) = 0 and decode(0) = 1.
Keep the unchanged 32-channel RGB VAE separate. An RGB-only
dataset can append an all-zero tensor of K channels to its existing
RGB means. The independent [opacity codec](alpha/codec.py) represents
the mean as a difference from the local response to a constant
opaque image. Its output uses the analogous calibrated white response.
The KL-trained VAE itself remains unchanged. This coordinate change
applies to deterministic mean inference. Posterior samples and
diffusion states can be nonzero.

[The CPU FP32 check](alpha/check.py) passes for 0037 and 0038 on
64², 72×136, 128², 256² and 256×320 inputs and mixed batches.
Both directions are exact at the neutral point. The largest error
in reconstructing original means before decoding eight real layers
was 4.77e−7. CPU rounding on an incomplete window varied by batch
row. Compute the reference at the requested batch shape and retain
all rows when they differ. Share a row only after checking equality.

### RGB-only probes · 2026-12-14

Same [quick setup](learnability/README.md#opaque-only-operation-of-the-independent-vaes)
as earlier, 3,925 Imagenette test images at 128², DiT EMA at
15,136 updates, seed 910, 24 uniform Euler steps, no CFG or HFF.
Draws and initialization of the common trunk were identical.
The FID below scores just the generated RGB of opaque photos.
The five-minute column uses the independent time snapshot.

| VAE | DiT channels | Matched FID | KID | Class | 300 s FID |
|---|---:|---:|---:|---:|---:|
| 0133 from AR09 | 32 | 122.351715 | .07550 | 58.14% | — |
| 0133 fresh replay | 32 | 122.351715 | .07550 | 58.14% | 124.01 |
| 0028 RGB only | 32 | 122.351715 | .07550 | 58.14% | 122.64 |
| 0037 RGB only | 32 | 122.351715 | .07550 | 58.14% | 119.22 |
| 0037 entire code | 48 | 136.974396 | .08724 | 49.99% | 139.22 |
| 0028 entire code | 64 | 151.74582 | .09955 | 42.55% | 152.46 |
| 0028 zero targets | 64 | 141.30391 | .09048 | 48.51% | 143.47 |

The three fresh 32-channel runs have bitwise identical statistics,
EMA weights and 3,925 predicted latent maps at equal updates.
Differences at five minutes reflect how many updates each GPU
reached. On every generated RGB map from 0133, using random
additional coordinates in 0015, 0028, 0037 or 0038 reproduced
the exact same float RGB output. The 64-channel zero-target
control changes neither the initial DiT weights nor any clean
decoded validation byte relative to 0028. The 10.44 FID recovery
suggests that the position-dependent solid code matters. An
18.95 gap remains despite the fixed zero clean targets. Test
masking noise and loss for the new channels separately.

### Making the neutral point exact

Use [white calibration](alpha/README.md) with the split 0037
and 0038. The old code for full opacity varied across space by
as much as 2.83 and 3.25 raw units respectively in CPU FP32 at
256². One per-channel offset cannot generally make that map zero.
Cache the full response for each requested shape, batch size and
precision. For both models the CPU equalities also hold with
bf16 on GPU for 64², 72×136, 128², 256², 256×320, 512², 1024²
and 1080×1920, including 64 images per batch at 128². The maximum
error on either neutral identity is exactly zero. For 0037 one of
131,072 coordinates of the eight **nonconstant** control layers
differed after subtracting and adding the offset (1.19e−7) with
no pixel difference before the decoder correction. Keep strict
zero tolerance for the neutral identities. Record roundoff on
other inputs separately.

Reproduce the original raw opacity bytes and Inception features.
Then [evaluate changes](alpha/evaluate.py) on the same 8,192
native composites with recorded RGB and all external mattes.
The erased column uses the 21,348 native faint interior pixels.
Only the two replicate rows change the padding of the convolutions.

| Model | Operation | FID | Alpha MAE | Edge | AIM | Erased |
|---|---|---:|---:|---:|---:|---:|
| 0037 | Original | 2.608306 | .002896 | .018105 | .008710 | 15.9% |
| 0037 | White | 2.608561 | .002896 | .018104 | .008710 | 15.9% |
| 0037 | Near white only | 2.608308 | .002896 | .018104 | .008710 | 15.9% |
| 0037 | Both ends | 2.434220 | .002872 | .018093 | .008708 | 16.6% |
| 0037 | Replicate, white | 2.587352 | .003310 | .025232 | .009517 | 13.5% |
| 0038 | Original | 3.408586 | .004705 | .032051 | .013612 | 5.7% |
| 0038 | White | 3.411295 | .004702 | .032002 | .013613 | 5.7% |
| 0038 | Near white only | 3.408474 | .004702 | .032025 | .013614 | 5.7% |
| 0038 | Both ends | 3.255056 | .004674 | .031969 | .013630 | 11.0% |
| 0038 | Replicate, white | 3.766722 | .005186 | .039911 | .014355 | 4.7% |

Keep white calibration and the existing zero padding for the
next tests. Replicating edges makes nearly constant templates and
increases true edge error. Adding black calibration lowers FID
but erases more faint interiors. Require a separate storage test
before choosing the precision of the shifted opacity cache.

### RGB-only pretraining with zero padding · 2026-12-14

Use [a widened version of the same DiT](alpha/padded_training.py),
fixed 0133 photo means and exact zero extra inputs. The width 48
rows all have 21,974,208 parameters. Keep the 15,136 updates, seed
910, training draws, same initial trunk, EMA and 24 uniform Euler
steps from the RGB-only control. The tests score RGB on the same
3,925 Imagenette photos, 128², no HFF or CFG. The mask is known
from the requested RGB output mode. No alpha model was loaded.

| Channels | Training treatment | FID | KID | Class | RGB MSE at .5 |
|---|---|---:|---:|---:|---:|
| 32 | Original RGB | 122.352 | .07550 | 58.14% | .9585 |
| 32 + 8 | Full noise and loss | 127.817 | .08011 | 54.85% | .9647 |
| 32 + 16 | Full noise and loss | 131.622 | .08265 | 52.97% | .9692 |
| 32 + 16 | Mask absent side | 121.589 | .07495 | 57.76% | .9581 |
| 32 + 16 | Mask, preserve RGB input scale | 122.250 | .07539 | 58.39% | .9585 |

When no opacity is required, the mask keeps the extra inputs at
zero and computes the velocity loss on the RGB channels only.
Input columns and output rows for opacity stay zero. The first
masked run uses the ordinary wider fan-in adjustment on the RGB
columns. The second uses the original RGB input matrix exactly.
Both are close to the pure RGB control, consistent with no material
loss on this one-seed screen. Complete-code velocity MSE looks
artificially good in the unmasked case (.646 at K = 16) because
the zero targets are easy (.00105 on the extra channels). These
checks do not establish performance on mixed RGB and RGBA data.

### Generating transparent layers with opaque zero · 2026-12-14

Use the 15,136-update DiT comparison on the 2,368 held-out
128² RGBA layers, matched seed 910, no HFF, 24 uniform Euler steps.
[Repeat training](alpha/generation.py) after shifting opacity by
the encoder response to solid white and calibrating white on decode.
The first row per model uses the earlier population centering and
standard deviation. The two new rows preserve zero and divide by
the training standard deviation or the root mean square. All RGB
statistics, initial parameters, trunk hashes, final draw fingerprints,
weights and dataset hashes agree within each comparison. The
first numeric column uses decoded real layer codes on this set.

| VAE | Opacity | Recon FID | Layer FID | Mask FID | Layer KID | Mask KID |
|---|---|---:|---:|---:|---:|---:|
| 0037 | raw | 7.537 | 76.195 | 78.415 | 0.03542 | 0.03072 |
| 0037 | std | 7.538 | 83.462 | 81.167 | 0.04310 | 0.03484 |
| 0037 | rms | 7.538 | 78.207 | 76.973 | 0.03687 | 0.02903 |
| 0038 | raw | 11.367 | 72.616 | 77.068 | 0.03278 | 0.02928 |
| 0038 | std | 11.371 | 76.039 | 77.802 | 0.03652 | 0.03186 |
| 0038 | rms | 11.371 | 74.487 | 77.552 | 0.03461 | 0.02969 |

Use RMS for the next mixed-data run. Relative to the original
system the RMS version costs about two layer FID points on this
seed, with smaller, inconsistent changes to mask fidelity. Separately
test the cause of the RGB-only flow loss. On a zero clean channel,
the input is t times the Gaussian draw and the correct velocity is
the unscaled draw. Use an analytic update for this channel when
removing its prediction loss while retaining the noisy input.

### Storage precision and cropped codes · 2026-12-14

Round only the deterministic shifted opacity means before restoring
the white offset. Keep computation in the original bf16 VAE with
FP32 subtraction and addition. [Replay](alpha/evaluate.py) first
matches the existing bytes and render features of each 30-minute
weight. Use the same frozen 8,192 rendered views as in round 6,
no HFF. Changed values count differences in the final bf16 codes
presented to the original decoder on all 3,372 inputs. White calibration
is active for every row and zero remains exact in all formats.

| VAE | FP32 FID | FP16 FID | bf16 FID | FP16 changed | bf16 changed |
|---|---:|---:|---:|---:|---:|
| 0037 | 2.60856 | 2.61124 | 2.55290 | 3.37% | 26.05% |
| 0038 | 3.41130 | 3.41008 | 3.46622 | 1.61% | 22.15% |
| 0039 | 3.95998 | 3.95333 | 4.12107 | 2.71% | 25.59% |
| 0040 | 3.76624 | 3.75735 | 3.85016 | 1.06% | 21.43% |

Prefer FP16 for shifted opacity codes. The largest absolute FID
change was .0089 versus .1611 at the same storage size in bf16.
Small deltas to an already rounded response are most sensitive to
mantissa precision. RGB-only photos need zero extra stored values.

The [crop check](alpha/crops.py) uses 128 held-out native layers at
256² and compares the central 128². Border MAE below uses the outer
eight pixels of this crop. Here the original padding belongs to the
entire frame. Slicing an offset code and blindly using the smaller
frame's white offset introduces a second error near the crop edges.

| Model | Whole frame | Fresh crop | Slice | Parent offset | Slice + 4 cells | Aligned + 4 cells |
|---|---:|---:|---:|---:|---:|---:|
| 0037 | .00664 | .00862 | .04889 | .02718 | .00759 | .00664 |
| 0038 | .00993 | .01256 | .04365 | .02837 | .01075 | .00993 |

The last column expands to aligned 8×8 latent windows and therefore
uses the entire small image. Check genuinely smaller tiles on larger
frames before choosing a halo. Opaque-only tiles must still decode
to exactly one.

[Large tile checks](alpha/tiles.py) used fixed held-out layer
mosaics, 1024×1024 and 1016×1056, each with a center, top left
and bottom right tile. The [region decoder](alpha/codec.py)
uses parent offsets, an aligned window origin, a halo and its
own decoded white reference. On 0037 and 0038, 24 and 32 latent
cells of context reproduced the entire CPU FP32 output exactly
in all twelve cuts. In bf16 on GPU, using 32 cells, worst tile
MAE to the full-frame output was .000096 for 0037 and .000160
for 0038. Maximum byte differences were 1 and 2. Zero tiles still
gave exact one everywhere. Without origin or halo, the largest
difference was 254 and 255. Prefer a 32-cell halo for these
teachers and test each new model separately.

### Does the DiT pay for literal zeros? · 2026-12-14

All [padding controls](alpha/padding_study.py) below use 0133 photo
means, the same 3,925 Imagenette held-out photographs, matched
draws and trunk, seed 910, 22M DiT, EMA and 24 uniform Euler steps,
no guidance or HFF. Input is 32 + 16 except in the RGB control.
Use the same alpha-free decoder for all evaluations. Both MSE
columns measure velocity on held-out examples at t = .5. The side
prediction is omitted when unused. The label score uses nearest
class centers in Inception features. Details and commands are in
[the standalone codec guide](alpha/README.md#why-a-zero-target-can-take-work).

| Training | Sampling | Steps | FID | KID | Class | RGB MSE | Side MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| rgb | default | 15,136 | 122.352 | 0.07550 | 58.14% | 0.95852 | — |
| mask | default | 15,136 | 121.589 | 0.07495 | 57.76% | 0.95813 | — |
| inert | clamped | 15,136 | 121.513 | 0.07488 | 57.73% | 0.95806 | — |
| input | analytic | 15,136 | 121.688 | 0.07492 | 57.78% | 0.95891 | — |
| input | clamped | 15,136 | 121.779 | 0.07505 | 58.19% | 0.95890 | — |
| light | default | 15,136 | 124.862 | 0.07723 | 55.77% | 0.96263 | 0.18602 |
| medium | default | 15,136 | 128.691 | 0.08055 | 54.73% | 0.96578 | 0.01086 |
| full | default | 15,136 | 131.622 | 0.08265 | 52.97% | 0.96917 | 0.00105 |
| full | analytic | 15,136 | 131.699 | 0.08275 | 52.89% | 0.96917 | 0.00000 |
| full | clamped | 15,136 | 121.444 | 0.07487 | 58.14% | 0.96931 | — |

The clean side signal is zero in every case. The inert version
also supplies zero input and zero target and averages over all
48 channels. The input version retains the independent noise
but supervises only RGB, using the exact side velocity at inference
or clamping it away. Light and medium weight each side coordinate
.01 and .1 times a color coordinate. The full model gives them equal
weight. In the last three rows the same EMA weights are evaluated
with learned side dynamics, the exact side update and a fixed zero
input at every sampling step.

[Paired omissions](../../scripts/analysis/rgba/padding_paired.py) of
25 groups of 157 photos and matched sampling draws gave a FID
increase of 9.270 ± .686 sampling SE for full versus RGB, and
−.102 ± .070 for a mask with the original input scale. Supplying
zero at inference to the full model changed its FID by −10.177 ±
.358. The result against RGB is −.907 ± .585. Treat small differences
as ties pending a second training seed. The exact velocity update
changed FID by only +.077 ± .040. Accumulated side prediction error
does not explain the generation cost.

[Eight fresh noise draws](../../scripts/analysis/rgba/padding_variance.py)
per held-out example at t = .5 put the conditional variance in
the RGB prediction at .000600 for the full model. The total RGB
MSE excess over RGB-only is .010648. Most of the excess therefore
persists in the conditional mean. The full model learns side input
columns at 1.068× the RMS of RGB columns. With only RGB supervision,
the same ratio is .046. Clamping at inference restores generation
FID on this seed but leaves RGB MSE elevated, so the two measures
must be tracked separately. Repeat with longer and wider models.
Plot the controls with [padding_summary.py](../../scripts/analysis/rgba/padding_summary.py).

### Selection policy from 2026-12-14

The user ended the padding study and asked for separate RGB and
RGBA learnability benchmarks. The wider and longer scaling study
is cancelled. Its partial training checkpoints are excluded and
the mixed study was never started. There is no scaling conclusion.

From round 7 on, report the [real RGB benchmark](learnability/README.md)
with the RGB-only model. When the complete 0133 color branch
is unchanged, verify every FP32 tensor and use its measured RGB
reference. Keep Axis v1 1k reconstruction in every run. Compare
RGBA generators trained and sampled on real layers with the full
code. Keep the 15,136-update and 300-second scores separately. The
older full-code opaque photo columns are diagnostics only. Test
real-layer 2× upscaling after screening the teachers.

## Round 7 · Preserve levels near transparent and opaque · 2026-12-14

### Question and controls

The original 16-channel nonlinear model 0039 preserves more very
faint interior opacity than 0037, yet leaves positive values in
more fully transparent regions. Is this a calibration problem, or
are we discarding useful detail in the projection? Use the same
two full local VAEs, unmodified RGB weights, narrow diagonal
posterior and KL, 256² batches, AdamW and 30-minute schedule
as round 6. Run 8,192 matched updates and measure the final model.
Review the original composite patch FID and alpha error together
with exact endpoints, faint interior retention, strokes and noise.

| Run | Parent | Single change |
|---|---|---|
| 0041 | 0040 | Use a reversible grayscale curve with b = 1/32 at K = 8. |
| 0042 | 0039 | Use the same reversible curve at K = 16. |
| 0043 | 0040 | Give the two projection modules a separate 1e−4 learning rate. |
| 0044 | 0040 | Initialize the maps using the decoder sensitivity under uniform pixel weights. |

The [curve and initializations](instruction.md#delicate-transparency)
use training data only. The join keeps a linear central region
and increases separation between adjacent input levels near the
endpoints. Train the L1 objective in transformed grayscale space,
then invert the transform when decoding. All 256 byte levels
roundtrip through the two functions at bf16. CPU tests verified
every frozen layer, projected mean and log variance, lifted
decoder inputs and finite nonzero gradients on all 14 projection
tensors by the second backward pass. The original opacity
network retains all 85,568,323 parameters in each case.

### Fixed-weight controls

Before tuning, [change the opacity units](../../scripts/analysis/rgba/companding.py)
of **both** the encoder and decoder in completed runs. Use raw bf16
means, no HFF, the frozen 1,024-layer benchmark with 8,192
corresponding background renders, and 34 real transparent objects
in AIM. The plain replay recovered the saved alpha bytes and
Inception features exactly. The sine column uses an arcsine encoder
and sine decoder. For the other two curves the suffix gives b.
The last two columns compare the percentage of 21,348 faint interior
pixels rendered completely transparent before and after the b = 1/8
transform. This is a joint codec change requiring new alpha codes.

| Model | Plain FID | Sine | b = 1/8 | b = 1/32 | Edge plain → 1/8 | AIM plain → 1/8 | Erased plain | Erased 1/8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0028 | 3.269 | 1.421 | 1.423 | 1.564 | .01591 → .01338 | .00499 → .00472 | 1.60% | .19% |
| 0029 | 4.164 | 1.401 | 1.409 | 1.451 | .00907 → .00829 | .00426 → .00413 | .92% | .46% |
| 0030 | 4.368 | 1.802 | 1.840 | 1.976 | .01874 → .01793 | .00901 → .00907 | 2.26% | 1.14% |
| 0031 | 4.049 | 2.699 | 2.769 | 2.926 | .03234 → .03144 | .01372 → .01416 | 4.74% | .18% |

B = 1/8 improves FID, edges and faint retention together on all four
sets of fixed weights. AIM slightly worsens at 8 and 16 channels.
The oracle with 0133 RGB and exact opacity scored 1.365.
[Attributing the projection difference](../../scripts/analysis/rgba/attribution.py)
by replacing true empty pixels alone puts 0037 and 0039 at 1.6376
and 1.6378 FID. Removing byte one gives 2.0412 and 2.0424. Those
oracle changes are solely diagnostic. Prioritize a wider reversible
curve in future runs and test the resulting code in generation.

[Before any updates](../../scripts/analysis/rgba/projection.py), use
128 held-out native layers in the fixed 224-example response set.
At 8 channels the plain 1×1 projection starts at .2364 edge MAE
and .084 text Dice. Decoder sensitivity alone gives .0749 and
.452. A 3×3 lift alone gives .1914 and .114. Combining both gets
.0693 and .484. With 16 codes the corresponding edge MAEs are
.0837, .0339, .0720 and .0326. Verify whether optimization can
retain these gains. The 10% noise effect at 16 codes rises from
.00440 to .00496 for the combined initialization.

### Dependence on fitted maps and on the generator

On the response subset of 128 native layers, reset both projections
to their starting weights, keeping the rest of the trained opacity
network. Edge MAE changes from .02193 to .02222 for 0037, .03614 to
.03682 for 0038, .02212 to .02289 for 0039 and .03631 to .03973 for
0040. Most of the gain over the initial model survives. The sharper
degradation in 0040 motivates the projection learning rate test.

Use the [one-step DiT correction](learnability/README.md#one-step-correction-with-the-trained-dit)
on 1,024 sampled held-out views. Report opacity and composite
changes on the native subset. Use 128², 15,136 updates,
seed 910, EMA and no CFG or HFF. First and extra are remaining
RMS errors in code units as fractions of the original 10% noise.
Other columns give changes from the clean decoding before / after
correction. Lower is better.

| Run | 10% first | 10% extra | 10% opacity | 10% render | 25% opacity | 25% render |
|---|---:|---:|---:|---:|---:|---:|
| ming | .720 | — | .00347 / .00331 | .00968 / .00942 | .00979 / .00709 | .02355 / .02057 |
| 0037 | .735 | .701 | .00450 / .00412 | .01430 / .01309 | .01169 / .00778 | .03456 / .02532 |
| 0038 | .725 | .667 | .00535 / .00491 | .01669 / .01515 | .01379 / .00920 | .03962 / .02875 |
| 0039 | .735 | .702 | .00469 / .00427 | .01432 / .01309 | .01211 / .00793 | .03460 / .02530 |
| 0040 | .725 | .668 | .00541 / .00495 | .01664 / .01517 | .01393 / .00927 | .03951 / .02882 |

At a given width the difference between linear and nonlinear
projections is small here. One correction reduces render error at
25% noise by about 27% for either width. Absolute render changes
remain higher than Ming's. These are perturbations of real encoded
layers, a different test from generating a new image from noise.

[Alignment calibration](../../scripts/analysis/rgba/opacity_alignment.py)
uses FP32 on 16 real 256² training layers and 16 opaque controls,
8 fresh batches from seed 513. Compare fitted means with the
original grayscale means projected by the initial B. On layers,
a linear fit explains 90.5% and 81.8% of variance for 0037 and
0038. Weighting squared error at .02 gives a mean-gradient norm
9.2% and 19.6% as large as sampled L1 on these layers, versus
162% and 1,463% on the constant opaque examples. Test replacing
the constant examples with additional real layers before choosing
an alignment strength.

### Opacity fades, small FP32 check

[Full procedure](instruction.md#changing-a-frozen-models-opacity-units).
Keep 0037 or 0038 weights fixed. Use raw FP32 means on CPU, no HFF.
Average coverage Dice at six maximum byte levels over the first
five held subjects of each native group with signal at that level.
Lost core is the fraction of originally solid pixels decoded to
zero. Empty is average opacity in byte levels at target zero. The
suffix 125 stands for b = 1/8, and 03125 for b = 1/32.

| Run | 1 | 4 | 8 | 32 | 128 | 255 | Lost core at 4 | Empty at 4 | Recall at 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0037 | .1068 | .7769 | .9011 | .9627 | .9733 | .9767 | 0.00% | .0055 | .6727 |
| 0037+shoulder_125 | .9364 | .9465 | .9543 | .9648 | .9725 | .9766 | 0.00% | .0018 | .9168 |
| 0037+shoulder_03125 | .8856 | .8832 | .9239 | .9638 | .9734 | .9771 | 0.00% | .0022 | .8067 |
| 0037+sine | .9496 | .9532 | .9600 | .9670 | .9709 | .9751 | 0.00% | .0017 | .9290 |
| 0038 | .0891 | .7223 | .8688 | .9407 | .9531 | .9609 | 0.04% | .0074 | .6072 |
| 0038+shoulder_125 | .8918 | .9144 | .9279 | .9426 | .9525 | .9607 | 0.03% | .0044 | .8819 |
| 0038+shoulder_03125 | .7230 | .8274 | .8946 | .9429 | .9532 | .9612 | 0.05% | .0043 | .7405 |
| 0038+sine | .9077 | .9228 | .9336 | .9432 | .9502 | .9590 | 0.02% | .0044 | .8957 |

The two-sided transform can help dramatically on faded assets without
altering the weights. At 4/255, b = 1/8 also improves the ten external
subjects from .827 to .952 and .787 to .933 Dice respectively. These
are screening results only. Use the full 192 held subjects in bf16
for selection. PNG in `dev/ar10_rgba/images/precurve-fade-4.png`.

### Results

| Run | Parent | Change | Updates | FID at 8,192 | Final FID | PSNR | LPIPS | Axis patch FID | Decoder ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0040 | 0038 | Nonlinear, 8 | 14,584 | 3.5582 | 3.7657 | 42.74 | .01275 | .3076 | 228.59 |
| 0039 | 0037 | Nonlinear, 16 | 16,144 | 2.8841 | 3.9595 | 45.65 | .00545 | .3076 | 206.29 |
| 0041 | 0040 | Curve, 8 | 14,672 | 3.2258 | 2.9052 | 42.86 | .01241 | .3076 | 201.15 |
| 0042 | 0039 | Curve, 16 | 14,960 | 2.0392 | 1.9603 | 45.82 | .00520 | .3076 | 182.77 |
| 0043 | 0040 | Faster maps, 8 | 16,200 | 3.1264 | 3.0345 | 43.47 | .01152 | .3076 | 197.96 |
| 0044 | 0040 | Decoder sensitivity, 8 | 14,504 | 2.8977 | 3.3961 | 43.79 | .01119 | .3076 | 212.10 |

| Run | Alpha MAE | Edge | AIM transparent | Text recall | Text Dice | Fur Dice | 10% Δα | Near | Boundary | KL first / extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0040 | .00475 | .03225 | .01364 | 83.0% | .756 | .340 | .00439 | 97.8% | .966 | 3.48 / 3.24 |
| 0039 | .00305 | .01835 | .00881 | 93.2% | .884 | .517 | .00396 | 97.5% | .939 | 3.48 / 2.48 |
| 0041 | .00453 | .03094 | .01363 | 83.0% | .757 | .327 | .00389 | 98.1% | .965 | 3.48 / 3.23 |
| 0042 | .00276 | .01730 | .00871 | 93.1% | .882 | .509 | .00344 | 97.9% | .937 | 3.48 / 2.47 |
| 0043 | .00433 | .02883 | .01275 | 85.4% | .788 | .357 | .00437 | 97.7% | .958 | 3.48 / 3.08 |
| 0044 | .00421 | .02750 | .01238 | 85.4% | .789 | .379 | .00552 | 97.5% | .945 | 3.48 / 2.90 |

| Run | Channels | Params M | Enc ms | Axis PSNR | Opaque MAE | Worst | Hidden white | Half | Interior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0040 | 40 | 171.143 | 66.03 | 38.27 | 2.17e-7 | .0627 | .00000 | .00050 | .09239 |
| 0039 | 48 | 171.145 | 65.39 | 38.27 | 0.00000114 | .0588 | .00000 | .00039 | .04941 |
| 0041 | 40 | 171.143 | 65.60 | 38.27 | 1.46e-7 | .0549 | .00000 | .00069 | .09227 |
| 0042 | 48 | 171.145 | 72.44 | 38.27 | 1.20e-7 | .0471 | .00000 | .00091 | .04987 |
| 0043 | 40 | 171.143 | 64.36 | 38.27 | 2.02e-7 | .0627 | .00000 | .00045 | .07991 |
| 0044 | 40 | 171.143 | 69.16 | 38.27 | 7.22e-7 | .0667 | .00000 | .00040 | .07829 |

30 minutes per arm, raw bf16 posterior means, no HFF. Native
composite FID uses the same 8,192 rendered 256² patches at the
matched and final checkpoints. Axis uses 1,000 opaque 1024² images.
Times are milliseconds for one 1024² image on an RTX 5090. The
first two rows are the round 6 parents. All four runs used the
same initial batch and the same 8,192nd batch as the parents.
All 85,568,323 RGB parameters in every model match 0133 byte for
byte. Peak training allocation was 8.23 GB per model.

The b = 1/32 curve reduces composite FID by 1.999 (paired
delete-group SE .036) at 16 channels and .861 (SE .033) at eight.
Both improvements held through all 16 balanced omissions. The
0042 advantage over 0037 is .648 (SE .018) and over Ming .828
(SE .085). In contrast, 0041 is .117 worse than Ming (SE .097).
These errors estimate evaluation sampling only.

The 8-channel decoder-sensitive initialization in 0044 gives the
lowest eight-channel edge MAE and best LPIPS in this round. A
projection rate of 10⁻⁴ in 0043 also helps both metrics. At 8,192
steps 0044 leads on FID among the 8-channel models, but FID
subsequently increases. At the end 0041 has the best eight-code
FID and smallest noise response. No single eight-code arm leads
on all metrics. In the fixed [stroke crops](../../scripts/analysis/rgba/strokes.py),
0042 resolves more of the letters and glass contours. All four
smooth some of the fine hair and fur.

Near means the share of change energy within four pixels of an
edge under 10% noise. Boundary compares RMS change across 8-pixel
seams with other phases of a flat field. Half is worst mean error
at 50% opacity and Interior is the per-subject soft-interior mean.
AIM is a separate set of 34 transparent objects. The locality
test changes the exterior at fixed shape, keeping 256 pixels of
context. For all four models both encoder and decoder have zero
maximum difference at the center. Cropping changes numerical
kernels, so crops can still have small differences. Hidden colors
had zero effect on opacity at every tested setting.

### Noise response and local detail

Mean absolute change in unrounded alpha on 128 held-out native
examples with independent Gaussian noise at the indicated percentages
of each channel's training standard deviation. Same weight and
sampler settings as the previous table. Reference is Ming.

| Run | 2% | 10% | 20% | 50% |
|---|---:|---:|---:|---:|
| Ming | .00073 | .00287 | .00597 | .02385 |
| 0037 | .00088 | .00363 | .00727 | .02101 |
| 0040 | .00117 | .00439 | .00858 | .02379 |
| 0041 | .00081 | .00389 | .00794 | .02195 |
| 0042 | .00071 | .00344 | .00702 | .01949 |
| 0043 | .00121 | .00437 | .00854 | .02380 |
| 0044 | .00138 | .00552 | .01103 | .03402 |

[Linear readout](../../scripts/analysis/rgba/code_structure.py) on
FP32 means in 3×3 neighborhoods explains .586 of the within-cell
opacity variation in 0042 compared with .588 in 0037. For 0041,
0043 and 0044 these R² values are .505, .516 and .520, compared
with .505 in 0040. The more legible detail in 0044 comes with
greater sensitivity to jitter. On the [16 training layers](../../scripts/analysis/rgba/opacity_alignment.py),
a linear fit of each adapted code from its own projected initial
means explains .816 / .902 / .794 / .924 of the variance in
0041–0044 order. These descriptive fits do not establish which
latent space a generator will prefer.

### Near-transparent details

Error in byte levels at true empty or solid pixels, in 21,348
native faint interior pixels on 14 layers, and on all external
transparent AIM pixels with true opacity 1–4. Erased is the
corresponding fraction decoded as fully transparent.

| Run | Empty | Solid | Faint interior | Erased | AIM faint | Erased |
|---|---:|---:|---:|---:|---:|---:|
| ming | .3222 | 1.3628 | .8390 | 8.6% | 1.976 | 14.8% |
| 0037 | .1181 | .3323 | .3092 | 15.9% | 1.075 | 20.5% |
| 0038 | .2003 | .5979 | .5725 | 5.7% | 1.479 | 14.5% |
| 0039 | .1647 | .3486 | .2316 | 2.1% | 0.985 | 8.5% |
| 0040 | .2114 | .5996 | .3789 | 1.9% | 1.415 | 11.2% |
| 0041 | .1455 | .5068 | .3152 | 2.2% | 1.517 | 19.4% |
| 0042 | .0739 | .2657 | .1141 | 1.4% | 0.966 | 13.2% |
| 0043 | .1824 | .5525 | .3832 | 3.3% | 1.387 | 13.3% |
| 0044 | .1862 | .5357 | .1985 | 2.6% | 1.254 | 10.6% |

0042 improves empty coverage and native faint retention together.
It loses more faint AIM pixels than 0039, despite a small improvement
in the aggregate AIM alpha MAE. 0041 has a similar cost relative
to 0040. Avoid clipping the bottom few levels to zero.

### RGBA generation for round 7

| Run | Clean layer / mask | Layer FID | Mask FID | KID layer / mask | Updates in 5 min |
|---|---:|---:|---:|---:|---:|
| ming | 9.19 / 10.95 | 74.93 / 74.96 | 86.49 / 86.63 | .03157 / .03362 | 14,976 |
| 0029 | 9.61 / 11.36 | 99.61 / 99.57 | 104.32 / 104.55 | .05589 / .05183 | 14,992 |
| 0037 | 7.54 / 6.64 | 76.19 / 75.73 | 78.41 / 77.93 | .03542 / .03072 | 14,848 |
| 0038 | 11.37 / 14.23 | 72.62 / 73.37 | 77.07 / 77.80 | .03278 / .02928 | 14,912 |
| 0039 | 9.65 / 10.56 | 78.41 / 77.62 | 83.41 / 82.31 | .03761 / .03504 | 16,256 |
| 0040 | 12.23 / 15.75 | 72.24 / 72.70 | 77.84 / 78.76 | .03204 / .02970 | 14,256 |
| 0041 | 9.96 / 12.25 | 69.84 / 69.57 | 72.61 / 72.37 | .03030 / .02542 | 14,656 |
| 0042 | 6.52 / 5.00 | 74.44 / 74.73 | 75.43 / 75.80 | .03414 / .02789 | 15,104 |
| 0043 | 10.52 / 12.77 | 71.61 / 70.57 | 76.46 / 75.26 | .03155 / .02874 | 16,336 |
| 0044 | 10.81 / 12.85 | 73.70 / 73.47 | 78.24 / 78.64 | .03287 / .03051 | 14,416 |

The clean columns compare held-out layers through the codec with
their targets at 128². Within each generated FID column use the
15,136-update EMA followed by the 300-second EMA. KID uses only
the first checkpoint. Same 22M DiT, seed 910 trunk and common
training draws. Use 24 uniform Euler steps, sampling seed 810,
class labels only, no guidance or HFF. Compare 4,096 renders of
native foregrounds for layer generation, and 2,368 total mattes
including fur for mask generation.

Relative to 0040, 0041 improves matched layer FID by 2.40 (paired
sampling SE .42) and mask FID by 5.23 (SE .41). Relative to 0039,
0042 improves layer FID by 3.98 (SE .61) and mask FID by 7.98
(SE .72). The curve improved generation as well as clean FID in
each pair. The comparison of 0041 with 0042 favors eight alpha
channels by 4.60 layer FID (SE .98) and 2.82 mask FID (SE .69).

Against Ming, 0041 improves layer FID by 5.09 (SE 1.42) and mask
FID by 13.88 (SE 1.46). The KID gap is much smaller on layers,
−.00127 (SE .00110). 0042 is effectively tied with Ming on layer
FID, −.49 (SE 1.23). Its KID is worse by .00257 (SE .00103).
Its mask FID improves by 11.06 (SE 1.48). There is one training
seed. Omission tests cannot estimate training-seed variation.

[Protocol and common-weight control](learnability/README.md#separate-rgb-and-rgba-scores-from-round-7).
The independent 32-channel RGB task uses the measured 0133 photo
FID 122.351715. Reviewed both matched layer sample sheets in
`dev/ar10_rgba/images/generation/layers/910/`. Both generators
produce regions with sharp opacity, gradients and text-like forms.
The five-minute samples still contain broken lettering and
incomplete object shapes. Treat them as a relative learning test.

### Final round 7 checks

[Opacity fades](instruction.md#changing-a-frozen-models-opacity-units)
on all 192 held-out subjects. The table shows native coverage Dice
for each maximum opacity in bytes, averaged over active layers out
of 128. Empty is average opacity error in byte levels at target
zero. Lost core and recall are as in the CPU check. Raw bf16
posterior means, no HFF. A plus sign indicates an inference-time
transform applied in both directions to the same frozen weights,
with b = 1/8 for 125 and b = 1/32 for 03125. The unadorned 0041
and 0042 already include b = 1/32 as part of training.

| Run | 1 | 4 | 8 | 32 | 128 | 255 | Lost core at 4 | Empty at 4 | Recall at 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ming | .2056 | .4288 | .7557 | .8276 | .9017 | .9532 | 30.83% | .0650 | .3672 |
| 0037 | .1487 | .8168 | .9158 | .9647 | .9749 | .9792 | 0.03% | .0173 | .7540 |
| 0037+shoulder_125 | .9391 | .9529 | .9550 | .9664 | .9755 | .9801 | 0.03% | .0023 | .9302 |
| 0038 | .5616 | .7669 | .8715 | .9387 | .9559 | .9653 | 0.26% | .0326 | .6817 |
| 0038+shoulder_125 | .8792 | .9169 | .9275 | .9426 | .9564 | .9663 | 0.26% | .0059 | .8887 |
| 0039 | .6255 | .7514 | .8657 | .9511 | .9716 | .9776 | 0.01% | .0946 | .7621 |
| 0039+shoulder_03125 | .9048 | .9212 | .9501 | .9691 | .9761 | .9803 | 0.06% | .0030 | .8739 |
| 0042 | .8979 | .9158 | .9496 | .9686 | .9762 | .9803 | 0.06% | .0029 | .8627 |
| 0040 | .7338 | .7827 | .8741 | .9366 | .9551 | .9648 | 0.16% | .0683 | .7448 |
| 0040+shoulder_03125 | .8362 | .8898 | .9176 | .9440 | .9571 | .9664 | 0.52% | .0068 | .8425 |
| 0041 | .7437 | .8352 | .9086 | .9443 | .9574 | .9666 | 0.60% | .0057 | .7457 |
| 0043 | .7348 | .7798 | .8811 | .9448 | .9604 | .9680 | 0.14% | .0549 | .7125 |
| 0044 | .6900 | .8054 | .8892 | .9446 | .9600 | .9685 | 0.14% | .0664 | .7800 |

On the 64 external subjects at 4/255, Dice was .225 for Ming,
.826 for 0037, .958 for 0037 with b = 1/8, .844 for 0041 and
.930 for 0042. At 255 the same rows gave .957, .973, .973,
.959 and .973. The strong frozen-weight results leave open
how much the transform needs to be present during training.
See `dev/ar10_rgba/images/ar10-fade-4.png`. A global reduction
to 4/255 tests a different situation from a faint interior next
to a highly opaque feature.

On the 128 native response cases, resetting the two learned maps
to their starting values while retaining the surrounding network
changes edge MAE from .03518 to .03856 for 0041, .02121 to
.02192 for 0042, .03319 to .13683 for 0043 and .03179 to .03212
for 0044. Disabling only the nonlinear paths in 0042 gives
.02142. With the larger projection learning rate in 0043 this
intervention gives .09050. The latter model depends more on the
learned maps. The reset measures dependence after training.

[One DiT correction](learnability/README.md#one-step-correction-with-the-trained-dit)
with each model's own matched 15,136-update EMA, seed 910,
no HFF or CFG. The same 1,024 selected 128² views are used for
the code errors. Report native opacity and composite changes
from the clean decoder before / after correction. The first
two columns are the remaining fractions of code RMS noise.

| Run | 10% first | 10% extra | 10% opacity | 10% render | 25% opacity | 25% render |
|---|---:|---:|---:|---:|---:|---:|
| ming | .720 | — | .00347 / .00331 | .00968 / .00942 | .00979 / .00709 | .02355 / .02057 |
| 0037 | .735 | .701 | .00450 / .00412 | .01430 / .01309 | .01169 / .00778 | .03456 / .02532 |
| 0039 | .735 | .702 | .00469 / .00427 | .01432 / .01309 | .01211 / .00793 | .03460 / .02530 |
| 0040 | .725 | .668 | .00541 / .00495 | .01664 / .01517 | .01393 / .00927 | .03951 / .02882 |
| 0041 | .725 | .668 | .00518 / .00477 | .01683 / .01528 | .01325 / .00904 | .03992 / .02893 |
| 0042 | .735 | .702 | .00437 / .00403 | .01447 / .01325 | .01128 / .00767 | .03494 / .02556 |
| 0043 | .726 | .670 | .00532 / .00484 | .01658 / .01506 | .01376 / .00908 | .03938 / .02859 |
| 0044 | .725 | .671 | .00671 / .00573 | .02036 / .01738 | .01771 / .01009 | .04705 / .03083 |

Of the four recent trials, 0042 retains the smallest absolute
opacity changes and composite drift after correction. Ming still
has smaller changes. The ordering is different for layer generation
where 0041 leads. Perturbation robustness alone cannot rank the
generators.

## AR10 summary after seven rounds

**Decision on 2026-12-14.** Keep AR09 0133 for RGB. Use a second,
independent, fully local grayscale KVAE for opacity. The strongest
teacher candidate with reconstruction and generation evaluated together
is 0042 with 16 extra codes per 8×8 cell. 0041 uses eight extra
codes and gave the strongest short-run DiT result. Both use a
reversible transform near empty and solid opacity. Each was trained
for 30 minutes. See the [phase comparison and recipe](../../reports/vaes/ar10_rgba.md#2026-12-14--ar10-summary-after-seven-rounds).

- On Axis v1 1k, raw bf16 posterior means and no HFF, both preserve
  0133 at .3076 patch FID and 38.27 dB. The unchanged RGB-only
  branch retains 122.35 FID on the 3,925-photo Imagenette probe.
- On 8,192 native 256² composites, 0042 scores 1.960 patch FID,
  0041 scores 2.905 and Ming scores 2.788. The supplied-alpha
  reference using 0133 RGB scores 1.365.
- On the 128² layer DiT with EMA at 15,136 updates, seed 910,
  24 uniform Euler steps, no guidance or HFF, layer / mask FIDs
  are 74.44 / 75.43 for 0042, 69.84 / 72.61 for 0041 and
  74.93 / 86.49 for Ming. At fixed 300 seconds the same ranking
  holds. Treat 0042 and Ming as tied on generated layer FID.
- For reconstruction alone, adding a fixed reversible transform
  to trained 0029 (32 + 32) gives 1.401 with the sine inverse and
  1.409 at b = 1/8. The 0030 direct projection (32 + 16) gives
  1.802 and 1.840. No fresh DiT was trained on those changed
  coordinates. The original 0029 DiT score applies only to
  the unmodified code.

### Reproducing the 16-channel teacher

1. Start with **two copies of the final local AR09 0133**. Keep the
   32-channel RGB encoder and decoder frozen. Feed the second copy
   opacity only. Neither encoder nor decoder reads the other
   branch. Both operate at stride eight with pointwise channel
   transforms and bounded 8×8 latent attention. Store the RGB and opacity
   codes separately.
2. Use straight color and opacity on [the fixed AR10 split](#data-freeze).
   The pool has 20,389 training assets with four 256² views each.
   The 0042 minibatch has two opaque crops and two real layers.
   Sample the latter as 25% text, 18% art, 12% cutouts, 15% soft
   interiors, 5% effects and 25% fur. For the independent opacity
   branch both photo examples become constant white planes.
3. Convert opacity a to x = 2a−1. Use the [reversible transform](instruction.md#delicate-transparency)
   with b = 1/32, then repeat the transformed plane across the
   three grayscale input channels. Average the three decoded
   planes, clamp that average to [−1, 1], apply the inverse curve
   and rescale to [0, 1]. Keep continuous values through the codec.
   The benchmark rounds to bytes.
4. Retain the full 32-channel opacity network. Add learned 1×1
   projections for 32 → 16 means, 32 → 16 log variances and
   16 → 32 decoder input. Initialize the first map from the leading
   eigenvectors of the [uncentered grayscale second moment](../../scripts/data/calibrate_ar10_gray.py)
   of 384 training crops and 32 constant planes. Initialize the
   expansion with its transpose and log variance with squared
   coefficients plus fitted offsets. Add parallel 1×1 → SiLU → 1×1
   residuals of width 64 on the mean and expansion only. Zero the
   final layer of each residual. The nonlinear component in 0042
   is part of the tested package. Its benefit with a curve has
   yet to be isolated.
5. Train **all opacity parameters**. Sample the 16-dimensional
   diagonal Gaussian. Minimize L1 on the unclamped grayscale
   average versus transformed signed opacity plus 10⁻⁴ times KL
   to a unit Gaussian. Sum KL over the transmitted coordinates,
   divide by 32 and average over batch and cells. No perceptual,
   adversarial or teacher alignment terms in this opacity stage.
   Use [0042](runs/run_0042.py) for exact arithmetic.
6. Use seed 0, bf16 autocast, AdamW (β₁ .9, β₂ .99), weight decay
   .01, gradient norm cap 1 and peak rate 5×10⁻⁶ including the
   projections. Warm up over 160 updates, hold through 4,096,
   decay to 60% at 8,192 and linearly to 1% at 1,800 seconds.
   Exclude warmup for CUDA graph capture from the training budget.
   At inference use posterior means. [0041](runs/run_0041.py)
   repeats the recipe with eight transmitted coordinates.

### Limits of the evidence

- The small DiT comparison used one training seed. Larger or
  longer generators may value a different width. There is no
  timed RGBA 2× Steppe comparison. Opaque-only operation uses
  the separate RGB branch, and the padding study has ended.
- The width of the curve and the need for nonlinear projections
  with that curve remain open. Training on all real layers,
  increasing the projection rate with a curve, and aligning the
  narrow means to the initial grayscale encoder are untested
  combinations. The full model still smooths some fine strands.
- 0041 and 0042 use two full decoders. The measured 1024² batch-one
  mean times, 201 and 183 ms respectively, are both much higher
  than the 90 ms 0133 RGB decoder. These parallel timings include
  hardware variation. Distilling the opacity decoder, fast and
  preview variants and validating their output on the same
  generated codes remain separate work.
- Data here is a research pool. Check permitted uses and increase
  the variety of real transparent objects with trustworthy foreground
  color before using a production corpus. The 34 AIM transparent
  objects are an external matte test only.
- Only the runs in the [results table](../../reports/vaes/ar10_rgba.csv)
  have full measurements. The gaps in the numbering are intentional.
  IDs 0045–0056 reached CPU preparation only. No round 8 training
  was launched.

**Closed on 2026-12-14.** All round 7 jobs exited successfully.
No research checkpoints were uploaded. The [production handoff](handoff.md)
covers the RGB checkpoint dependency, the calibration, and how to
evaluate a new pair. The [report](../../reports/vaes/ar10_rgba.md)
links the local images and the cross-round evidence.
