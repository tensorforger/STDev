# Taiga v1 · Decoders for MiniMax-H3-Image and FLUX.2

2026-12-24 · AR12 · Eight GeForce RTX 5090 cards · Private checkpoints

**Start with Medium.** It improves patch FID and PSNR over both
native decoders and saves 49.5% of decode time on H3 and 34.5%
on FLUX.2. Use High for the lowest measured patch FID in each
family. Low gives previews under 0.25 ms and under 5 patch FID
on this hardware. Check grain on generated H3 images and use
the runtime with masking for incomplete attention windows.

[How to load the weights](../../docs/pipelines/taiga.md) ·
[Training recipe](taiga_recipe.md) ·
[All experiments](../../research/ar12_taiga/log.md) ·
[Reference inventory](../../research/ar12_taiga/references.md)

## Selection and independent confirmation

Axis v1 1k, 1,000 clean native posterior means, 1024 × 1024 RGB.
Patch FID uses the 16,000 nonoverlapping 256² patches. Lower is
better. Quality on Axis and median latency use captured BF16
decoders, seed 917, no HFF. The 155 synchronized batch-one calls
per decoder include input copy, sampling, packing, stitching and
output on the GPU. They exclude encoding, model loading, graph
capture, host transfers and writing images. Use the same GPU for
all compared methods in one family. Each Low uses its own fused
context and RGB output kernels.

| Source | Decoder | Axis patch FID ↓ | ms ↓ | Whole FID ↓ | PSNR ↑ | Reserved patch FID ↓ |
|---|---|---:|---:|---:|---:|---:|
| H3 | Stock | 2.4689 | 45.870 | 4.3671 | 29.785 | 2.2168 |
| H3 | madebyollin TAEH3 | 14.8231 | 5.698 | 11.5203 | 28.010 | — |
| H3 | **High** | **1.0694** | 95.479 | 2.5842 | 30.969 | 0.9677 |
| H3 | **Medium** | **1.1572** | **23.163** | 2.5319 | 31.002 | 1.0499 |
| H3 | **Low** | 4.5290 | **0.230** | 6.6692 | 28.569 | 3.1144 |
| FLUX.2 | Stock | 0.7128 | 173.186 | 0.7159 | 36.566 | 0.7659 |
| FLUX.2 | BFL Small | 0.6802 | 120.177 | 0.7813 | 36.534 | — |
| FLUX.2 | madebyollin TAEF2 | 2.2523 | 7.161 | 3.6215 | 32.872 | — |
| FLUX.2 | **High** | **0.3444** | 316.209 | 0.6475 | 36.974 | 0.3612 |
| FLUX.2 | **Medium** | **0.3675** | **113.397** | 0.7993 | 36.763 | 0.3799 |
| FLUX.2 | **Low** | 4.0099 | **0.146** | 7.2354 | 30.195 | 3.2159 |

The [archive of measurements](../../research/ar12_taiga/results.json)
includes 57 reference configurations and 10 graph replays, including
Steppe translators. The strongest earlier reference by patch FID
on each source was a Steppe flow followed by Ay High, at 1.5839
for H3 and 0.5120 for FLUX.2. Both used four corrected calls
with unit noise. The paired follow-up uses the eager stock
reference, which scores 0.7140 on FLUX.2. The small difference
from the table comes from the numerical path.

The three presets per source were fixed at 11:25:47 UTC before
testing on 1,000 different 4KLSDB photos from shards 201 and
203. Absolute FIDs depend on the image population. Compare
within columns. The [second set](../../research/ar12_taiga/instruction.md#secondary-check-after-model-selection)
supports the same decisions on the primary metric. Axis served
as validation throughout. The worst range over decoder seeds
917, 6129 and 9337 was 0.0049 patch FID. This estimates sampling
variation with fixed model weights. It excludes training and
selection uncertainty.

## Which effort to use

| Source | Effort and weights | Total parameters | Calls | Shift | Correction | Noise | Training minutes |
|---|---|---:|---|---:|---:|---:|---:|
| H3 | High 0188 EMA | 152.75 M | 2 | 2/3 | 0.66 | 1 | 355 |
| H3 | Medium 0194 raw | 82.51 M | 1 fixed | — | — | 1 | 175 |
| H3 | Low 0192 EMA | 1.01 M | Direct | — | — | 0 | 323 |
| FLUX.2 | High 0189 raw | 553.22 M | 3 | 5/6 | 0.40 | 0.75 | 355 |
| FLUX.2 | Medium 0191 raw | 153.03 M | 3 | 5/6 | 0.55 | 0.30 | 355 |
| FLUX.2 | Low 0193 raw | 0.46 M | Direct | — | — | 0 | 328 |

- **H3.** High improves patch FID over Medium by 0.0878 ± 0.0094
  and has lower AlexNet LPIPS on 757 of 1,000 Axis images. Medium
  has slightly higher PSNR and lower whole-image FID. A slower
  two-call Medium, 0190 EMA, scores 1.1056 at about 41 ms.
  We chose the one-call model for its larger speed advantage
  and 0.214 dB gain over 0190 EMA.
- **FLUX.2.** High improves patch FID over Medium by 0.0231 ±
  0.0026 and has lower LPIPS on 962 images. Medium beats stock
  and BFL Small on speed and patch FID. It trails stock on
  whole-image FID on both sets and on Axis LPIPS, 0.0126 vs
  0.0125. A faster one-call model, 0195, lost PSNR to 0191
  on 989 Axis images at the training samplers.
- **Low.** Both meet the threshold, with visible costs in thin
  lines, edges and smooth gradients. TAEF2 beats FLUX.2 Low on
  patch FID and takes about 49 times as long. Low is best used
  for interactive previews.

The ± values are paired local standard errors with images as
units, conditional on the selected weights and seed. See
[paired comparisons](../../research/ar12_taiga/paired.json),
[repeat timings](../../research/ar12_taiga/timing.json)
and the [sampler study](taiga_context.md).

## Reusable training decisions

1. Keep the encoder, normalization and posterior mean fixed.
   Encode whole frames, then draw aligned training regions.
   Fit native-to-Ay inputs on training pairs if a pretrained
   translator is unavailable. The [transfer study](taiga_transfer.md)
   tests this in both directions.
2. Use a full-frame conditioning path and a stride-eight
   windowed predictor initialized from a Steppe translator.
   Feed its residual prediction over an aligned base into a
   pretrained Ay renderer. Train through the last predictor
   call and the renderer with RGB losses. Earlier predictions
   stay in the forward pass. Choose the number of calls and
   renderer separately for each decoder latency budget.
3. Initialize or train a separate direct preview with full-frame
   channel conditioning. Distilling Medium into Low improved
   PSNR but hurt patch FID on both encoders. Train against the
   real RGB directly. Narrow the preview and refit each following
   projection on training activations before the final tuning.
4. Combine RGB L1, VGG perceptual and Gram losses, distribution
   matching on frozen DINOv2 tokens, small VGG and DINOv2
   discriminators, and a periodic bias penalty on compact models.
   The [objective study](taiga_objectives.md) separates their
   contributions. Keep real context around training crops when
   tuning the two iterative FLUX.2 models.

The [data audit](../../research/ar12_taiga/input_audit.json)
covers 64,904 distinct training images, including mixed sizes
and aspect ratios from 4KLSDB, ReLAION, Danbooru and Prism.
No exact RGB overlap with either benchmark was found. The
[screening log](../../research/ar12_taiga/log.md#independent-split-check)
also describes the mirror and near-duplicate checks and their
limits. The table's training minutes include predecessors within
AR12. The six choices require 28 distinct stages and 1,891
scheduled GPU minutes, excluding earlier pretraining, fits,
preflight, evaluation and discarded trials. Recover the exact
commands with the [training path tool](../../scripts/analysis/ar12_taiga/training_path.py).

## Large frames and generated images

Use one noise field and one global context per frame. Process
overlapping regions with the same window origins and write each
tile center once. Mask incomplete windows at the real boundary.
At a 512-pixel center size, keeping state in CPU RAM held
measured peak GPU allocation on a landscape 4K photograph and
an 8K mosaic to the same values within rounding. H3 High /
Medium / Low used 674 / 358 / 43 MiB and FLUX.2 used
1,441 / 674 / 41 MiB including weights. This excludes CPU RAM,
the CUDA context and unused allocator reservations. The 8K
test measures memory and speed on four joined latent grids.
Read the [inference study](taiga_inference.md) for error checks.

The [generator study](taiga_generated.md) covers 40 outputs
per source, including partial windows. Klein High and Medium
kept small text and facial structure in inspected samples,
with slightly softer grain. Direct H3 codes can produce extra
fine texture on fabric, smooth backgrounds and fog. It persists
across decoder seeds. There is no target RGB for these prompts.
Check the native rendering as well as Taiga when evaluating
generated images. Two encoders, one GPU family and these
prompts cannot establish performance for every new model.

## Recovery

Use private R2 prefixes `taiga_h3_v1_{high,medium,low}` and
`taiga_flux_v1_{high,medium,low}`. Each holds the BF16 inference
file, the matching research checkpoint, the training plan
and its run summary. The [manifest](../../research/ar12_taiga/artifacts.json)
contains all 24 hashes, verified after downloading each file.
The [pipeline guide](../../docs/pipelines/taiga.md) covers
restore, loading and packaging. Use the bundled input vectors
to check a new runtime before integrating it. No public
release was made.

## Reliability on individual images

The [per-image tables](taiga_context.md#2026-12-24-update--image-level-outcomes-after-locking-the-weights)
show that both High and Medium improve mean PSNR in all eight
Axis categories. H3 Medium beats stock on both PSNR and AlexNet
LPIPS on 991 of 1,000 Axis images and 1,000 of 1,000 reserved
photos. For FLUX.2 Medium the corresponding counts are 387
and 593. For FLUX.2 High they are 619 and 759. Seven Axis
images lose over 1 dB on all three FLUX.2 Medium seeds.
The size and consistency of the gains on H3 are stronger.

## Verification and deployment details

- [Scores, uncertainty, repeat timings and hashes](taiga_verification.md)
  cover the six frozen choices and both 1,000-image sets.
- [Large frames and edge correction](taiga_inference.md#2026-12-24-update--partial-windows-and-deployed-models-at-4k-and-8k)
  show the 16 real 4K photographs and the 8K memory tests.
- [Direct generator tile comparisons](taiga_generated.md#2026-12-24-update--where-full-and-tiled-generated-samples-differ)
  show why it is worth inspecting peak changes on H3 fabric.
- [Difficult cases](taiga_context.md#2026-12-24-update--what-changed-in-the-difficult-cases)
  separate broad changes in color from losses in local detail.

## 2026-12-24 update · Full search and transfer

The [complete log](../../research/ar12_taiga/log.md#final-recipe) covers
216 training trials and 698 full Axis measurements. Separate tables
give 747 paired Axis comparisons and 18 reserved comparisons.
The [ledger check](../../scripts/analysis/ar12_taiga/check_ledger.py)
checks the scores against the stored differences and verifies that
every reserved pair uses only stock and the frozen deployments.

With a compatible Steppe donor from another encoder, fit the
base and context on 512 paired means. For a first one-hour
trial, begin with 30 minutes of velocity training at peak
8e−5, then train the final prediction and the Ay High renderer
on RGB for 30 minutes at peak 2e−5. Use the minute-30 weights
from the hour-long velocity schedule. On Axis v1 1k, 1024²,
raw optimized BF16, four calls at shift 1.25, correction 0.55,
unit noise, seed 917 and no HFF, switching halfway gave
1.5397 vs 2.0840 patch FID on H3 and 0.5312 vs 0.6358 on
FLUX.2 compared with continuing velocity to minute 60.
This is a starting schedule. The best point to switch remains
open. Keep each predictor with its own RGB renderer. Swapping
the renderers between training routes raised LPIPS in all
eight comparisons on the same 37 training crops.

Two diagnostics affect deployment. In the same seed-917
reconstructions used for the paired checks, FLUX.2 Medium
reduces total squared error but increases squared error of
32 × 32 pixel block means on average. It improves those block
means on only 356 Axis and 387 reserved images. H3 Medium
improves on 982 and 997. Use FLUX.2 High or compare to stock
when local color accuracy is important.

For the generated H3 textile, the maximum difference between
High with 512-pixel tile centers and the corresponding full frame
was 70.78 RGB levels under optimized BF16. With the same stored
weights and noise, standard FP16 reduced this to 4.72 and
FP32 to 0.011. These higher-precision trials also change the
full frame. Use them to diagnose isolated differences. The
published speed and quality measurements use BF16.

[Matched transfer times](taiga_transfer.md#2026-12-24-update--transfer-with-equal-training-budgets) ·
[RGB readout swaps](taiga_transfer.md#2026-12-24-update--how-the-rgb-renderer-changes-during-transfer) ·
[Spatial error contributions](taiga_context.md#2026-12-24-update--color-and-detail-on-all-images) ·
[Precision near tile joins](taiga_generated.md#2026-12-24-update--precision-at-a-sensitive-pixel-in-a-tile)
