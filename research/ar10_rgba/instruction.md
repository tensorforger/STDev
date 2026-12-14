# Autoresearch 10 — a local KVAE for RGB and transparency

**Approved 2026-12-13 · Finished 2026-12-14** · [Final recipe](log.md#ar10-summary-after-seven-rounds) · [Production handoff](handoff.md)

This is the original research protocol and the reproduction guide.
The seven completed rounds cover teacher training and evaluation.
The [measured runs](../../reports/vaes/ar10_rgba.csv) distinguish
actual results from proposed comparisons, diagnostic scripts and
CPU-only preparations. RGBA Steppe training and alpha decoder
distillation have no timed results. AR09 remains the RGB reference.
Research weights stayed local.

## Decision to make

Choose a representation for transparent images that keeps RGB
reconstruction and downstream learning strong. Test both a shared
32-channel posterior and a separate opacity posterior. Count any
extra channels, inference cost and diffusion work. Include real
transparent assets and ordinary opaque photographs in both evaluation
and training.

Introduce alpha into the **full KVAE during fine-tuning**. Start from
the same KVAE-2D-3.0 source and the deterministic local conversion in
[0133](../ar09_vae/runs/run_0133.py). Keep the 8× grid, bounded support,
mean and log-variance outputs, nonzero KL on every branch and local
window alignment. Keep existing RGB weights wherever shapes permit.
Zero new connections into a pretrained RGB path and report whether
the first forward on opaque input preserves the original prediction.
Hold [the finished 0133](../../reports/vaes/ar09_vae.md) aside as a
reference and as a separate initialization control if needed.

Once a full RGBA teacher passes RGB, opacity and generation checks,
freeze its encoder and distill the fast and preview decoders using
[the AR09 method](../../reports/vaes/ar09_distillation.md#decoder-distillation-recipe).
Evaluate those two swaps on identical predicted codes.

## First comparisons

Use four RTX 5090s and 30 minutes per arm for screening. Warm up before
the clock and reset weights, optimizer state and RNG. Match initialization
of every common layer, example order and updates for causal comparisons.
Also measure throughput and quality per minute. Repeat close decisions
with another seed. Reserve longer runs for confirmation. Save research
weights locally only.

| Full teacher | Latents | Change | Main comparison |
|---|---|---|---|
| Shared | 32 | Add an input channel and an opacity head to the main path | Does opacity fit in the original budget? |
| Split, small | 32 RGB + 1 alpha | Separate local opacity encoder and decoder | What does a single extra channel buy? |
| Split, wider | 32 RGB + 4 alpha | Same branch widths with four latent channels | Is the bottleneck in the opacity code? |
| Shared, wider | 36 | Joint posterior at the same total width as 32 + 4 | How much of the gain comes from extra capacity? |

The first two split arms exchange no intermediate features. Use the
same trainability policy for the pretrained RGB parameters across
the primary comparison. Keep a frozen RGB control for exact legacy
compatibility. The extra widths of 1 and 4 are proposed starting
points. If total width must stay 32, include 28 + 4 as a separate
experiment and measure the cost of replacing pretrained channels.
Report parameter counts and per-channel KL alongside aggregate KL.

### Which path can see which features?

Choose a split width, then measure the four options **separately
for the encoder and the decoder**. First vary the encoder with
the decoder independent. Then vary the decoder with the encoder
independent. Confirm promising combinations together and cross the
remaining directions if there are interactions.

| Feature flow | RGB path reads | Alpha path reads |
|---|---|---|
| Independent | RGB | Alpha |
| RGB → alpha | RGB | RGB and alpha |
| Alpha → RGB | RGB and alpha | Alpha |
| Bidirectional | Both | Both |

Use local 1×1 projections of the previous stage at matched resolutions,
initialized to zero. A decoder can read only the transmitted latents
and features derived from them. Never pass an input mask or a teacher
activation directly to inference. Verify independence by holding RGB
fixed and varying alpha, then vice versa, at both ends. Test gradient
isolation separately. A common loss can change both branches even
when neither sees the other's features.

Use straight RGB for the independence control. Premultiplying the
encoder input makes the RGB path depend on alpha implicitly. Record the
policy for hidden colors and test sensitivity by changing RGB only
where alpha is zero. For resizing and compositing use premultiplied
color and the same filter on alpha, then recover straight RGB only
where alpha is well defined.

## Supervision

Let `F` denote foreground color, `a` coverage or opacity in [0,1] and
`B` a background. A render is `a F + (1 − a) B`. Specify the color
space for each source and evaluate every model with identical
compositing. Never reward arbitrary hidden RGB in fully transparent
regions. Include an explicit pixel loss on opacity and a color loss
on visible or premultiplied RGB where true foreground color exists.
Keep KL, the RGB loss stack and the opaque-photo mix fixed.

Compare four perceptual targets at matched weight. Keep the existing
RGB VGG LPIPS and Gram terms in every case.

1. RGB with pixel supervision for alpha as the control.
2. Add the same perceptual stack on `[R, G, a]` as proposed, mapping
   all inputs to the same range. Use valid foreground colors and
   specify the transparent fill. Check channel bias by rotating RGB
   pairs if this works.
3. Use `[a, a, a]` to isolate the effect of perceptual alpha
   supervision without color coupling.
4. Apply the perceptual stack on composites using identical backgrounds
   for the target and prediction. Include black, white, color and
   held-out photo backgrounds. Black tests premultiplied color.
   Subtracting the black render from the white render isolates
   transmittance in the chosen compositing space.

If a matte is reliable but foreground color is unknown, supervise the
matte. Use that photograph for ordinary opaque RGB training or mask out
uncertain foreground colors. Adding a matte to a photo that still
contains its old background can cause colored fringes on a new one.

## Data and benchmark before training

Freeze the manifests after a [source audit](log.md). Require real
animal fur or hair, designed lettering and thin strokes, soft partial
opacity within objects and ordinary opaque controls. Report categories
separately. Avoid treating binary segmentation masks as soft opacity.
Use the
[interior opacity check](log.md#distinguishing-soft-edges-from-transparent-interiors)
to distinguish broad variable opacity from antialiasing and uniform
fades. Include actual object examples in addition to the two artist
controls. Keep synthetic composites as additional controls. Split by original
subject, photo, template and repeated asset before making crops or
composites. Preserve separate foreground-confidence and alpha labels.

- **Opaque regression.** Use the unchanged Axis v1 1k 1024² RGB test
  with input alpha one. Report the usual reconstruction metrics, mean
  opacity error, worst false transparency and latency. Also composite
  outputs to expose color changes hidden by opacity.
- **Transparent reconstruction.** Hold out real layers. Score mean
  absolute alpha error and gradient error on all visible transitions,
  on semi-transparent interiors and on thin strokes. Measure composite
  patch FID, LPIPS and PSNR by background and category. Report
  premultiplied color error and edge fringing. Fix the foregrounds,
  background list, random draws, native patch coverage and image
  quantization before comparing models. Resample by foreground when
  estimating uncertainty. Multiple backgrounds reuse the same subject.
- **Learnability.** Retrain matched small five-minute DiTs for each
  changed representation on the same RGB and RGBA splits. Report
  fixed-time and equal-update results including the extra latent
  channels. Track generated alpha coverage, interior opacity and edge
  distributions, composite FID and KID. Confirm finalists over a longer
  run and on 2× Steppe. Only use cached RGB predictions as a direct
  swap test if the actual encoder and coordinates are identical.
- **Robustness.** Measure jitter per branch and together, posterior
  sampling, cross-branch leakage, 8-pixel seams and aligned tiles.
  Test a constant alpha plane and truly empty tiles.

Choose on the joint quality, compatibility and latency trade-off.
A single RGB score cannot select a representation for transparency.
The user approved the phase after reviewing the proposed first comparisons.

## Fixed datasets and commands

Run these commands from the repository root. Every Parquet file is
pinned by source revision and checked against its LFS SHA-256.
The graphics packs and standalone PNGs have independent fixed hashes.

See [reproduction on a fresh machine](#reproduction-on-a-fresh-machine)
for preparation, preflight and round commands.

The [AR09 instructions](../ar09_vae/instruction.md) cover the opaque
sources, 52 frozen population moment estimates for the initial KVAE
conversion, and Axis reference files. Draw opaque samples from 49,691
4KLSDB rows after excluding the seven known matches with Axis. Do
not use any generated or decoded training pairs from the RGB search.

Select layers from [Crello](https://huggingface.co/datasets/cyberagent/crello),
[AM-2k](https://github.com/JizhiziLi/GFM#am-2k), [Kenney particles](https://opengameart.org/content/particle-pack-80-sprites)
and [Kenney smoke](https://opengameart.org/node/28000). Use existing
Crello layer bytes, irrespective of optional layout opacity. Screen the
alpha shape before cropping. The [source log](log.md) documents controls
and rejected examples. Keep [AIM-500](https://github.com/JizhiziLi/AIM)
entirely for external matte evaluation.

Use the 256² crop cache `rgba_layers_v1`. The two test views are a
fitted subject up to 236 pixels on its long side and a native detail crop
centered on an opacity change where possible. Training has two additional
scale draws, random offsets and fitted bounds. Never enlarge an asset.
The smallest layers can give the same view twice. Compute area averages
in associated color and recover straight RGB after resizing. Set zero-alpha
pixels to RGB 128 in the cache. Use the supplied RGB samples in their
stored nonlinear code space throughout. A photo matte gets explicit color
supervision only at fully opaque pixels. Only native design layers enter
the main compositing score.

## Measures used for selection

Use raw bf16 weights, deterministic posterior means and no HFF. First
round the four planes independently to clamped bytes as for an RGBA PNG,
then render over black, white, one of four high-chroma colors, and
a deterministic 256² patch from a held-out Axis image. Round each render
to bytes. The main RGBA score is 2,048-feature Inception FID over the
8,192 resulting native 256² patches. Evaluate separately by background and
category. Report AlexNet LPIPS and PSNR, opacity MAE, gradient error,
mean absolute premultiplied color error and fringing on the same foregrounds.
Opaque Axis patch FID remains an independent constraint. Its RGB numbers
use the exact AR09 evaluation code. Record alpha leakage and black and
white composites separately.

Use a 3×3 opacity range greater than eight byte levels for transitions,
nonzero alpha eroded by four pixels with values 26–229 for interior opacity,
and 1–254 for all partially covered pixels. Compute absolute horizontal
and vertical differences of the opacity error, averaged per site. Fringing
is mean absolute composite error near transitions. Compute each scalar
per view, average available views per foreground, then average subjects.
No pixel in a region implies a missing value for that region. Filter out
empty regions only from their own average. FID always uses all selected
patches. The two bubble references stay outside the primary scores.

```bash
for reference in conversion 0133 oracle ming; do
    OMP_NUM_THREADS=4 .venv/bin/python -I research/ar10_rgba/benchmark.py --reference "$reference"
done
.venv/bin/python -I scripts/analysis/rgba/compare.py ming oracle
```

`oracle` is AR09 0133 with the exact source opacity restored externally.
It is a diagnostic of color reconstruction. `0133` alone yields an
opaque image. The `conversion` row precedes all AR09 tuning. The Ming
baseline uses the [existing 16-channel wrapper](../../src/stdev/vaes/ming_image_vae.py).
Its model also serves as the Qwen-Image-Layered reference.

## Training controls for the first comparisons

`0000` to `0003` initialize from the original KVAE conversion, with 52
channel-affine replacements from AR09 and bounded 8×8 latent windows.
All use the same raw coordinates in the first 32 channels. The shared
encoder adds a zero-initialized 3×3 opacity projection to the RGB stem.
It receives signed opacity minus one. Its new output head predicts a
signed residual from full opacity. The 36-channel arm extends the
posterior and adds zero projections of the extra channels to each
decoder code input, including its spatial modulation. The split arms
use a 16/32/64/96-channel residual CNN with 2× pixel unshuffle/shuffle
per stage and their own Gaussian posterior. No fixed DCT bypass.

Batch four, crop 256². Two opaque views are randomly cropped from
49,691 cached 4KLSDB images excluding the seven AR09 overlap rows.
Two transparent views are sampled with replacement, with probabilities
25/18/12/15/5/25 percent for text, art, cutouts, soft interiors,
effects and fur. Draw one of the four cached views uniformly. Color and
opacity tensors are in signed units. Multiply target and prediction RGB
by source opacity, setting the multiplier to zero for photo mattes
outside fully opaque regions. This gives neutral gray in masked areas.

Minimize color L1 + opacity L1 + 0.25 color perceptual + 0.25 auxiliary
perceptual + 0.0001 KL + 0.02 alignment. The perceptual stack uses VGG
LPIPS with a Gram distance on its first three normalized feature maps
weighted by 2.4. The auxiliary uses only the two transparent inputs.
The first round uses the masked R and G planes with signed opacity.
KL sums over all coordinates in a cell and divides by 32 in every arm.
Alignment is the MSE between the first 32 posterior means and the
original KVAE encoder on the two opaque examples. This global teacher
is used only while training. Train the decoder on posterior samples.

Use fused AdamW with β = (0.9, 0.99), weight decay 0.01 and separate
gradient norm caps of 1 for the original weights and additions.
Learning rates 5e-6 and 3e-4 respectively. Warm up for 160 updates,
hold through update 4,096 and decay linearly to 60% at update 8,192.
Save the matched snapshot, then decay linearly to 1% at 1,800 seconds.
Train with bf16 autocast on one GPU per arm. Restore all parameters and
clear optimizer moments after CUDA graph capture. The first comparison
draws 36 channels of Gaussian noise in every arm, taking the common
prefix. Seed 0 unless stated. Save the matched batch hash.

At the matched snapshot compare scalar errors on 64 held-out examples
each of text, art, cutouts, soft interiors, fur and portraits, plus
all 34 AIM transparent objects. The final benchmark uses all subjects.
For [paired differences](../../scripts/analysis/rgba/paired.py) bootstrap
whole subjects, preserving category sizes. Report sensitivity of the
pooled composite FID to deleting each of 16 balanced groups of 64
foregrounds. All eight renders travel together. These estimates concern
the evaluation sample. Use independent training replications for seed noise.

See [the learnability protocol](learnability/README.md) for conditional
generation, hidden RGB and perturbation tests.

## Reproduction on a fresh machine

First follow [AR09 machine setup](../ar09_vae/instruction.md#reproduction-on-a-fresh-machine)
for Steppe, 4KLSDB, Axis and the patch feature reference. Use the same
source ordering and split. Add the weights for the reference model,
the AR09 KVAE calibration and the AR10 inputs as follows.

```bash
export TORCH_HOME="$PWD/models/torch" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
.venv/bin/python -I scripts/setup/download_models.py --group ar09 --group ming_image
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar09_flux2.py --kvae
.venv/bin/python -I scripts/data/cache_ar09_imagenette.py
.venv/bin/python -I scripts/data/download_ar10.py
.venv/bin/python -I scripts/data/index_ar10.py
OPENBLAS_NUM_THREADS=8 .venv/bin/python -I scripts/data/split_ar10.py
.venv/bin/python -I scripts/data/cache_ar10.py
.venv/bin/python -I scripts/data/cache_ar10_generation.py
.venv/bin/python -I scripts/setup/preflight.py --group ar09 --group ming_image \
  --data data/training/{rgb_4klsdb_49k,ar09_kvae_calibration,rgba_layers_v1,rgba_generation_v1,ar09_imagenette_128} \
  data/benchmarks/{axis_v1_1k_flux2_2x,rgba_layers_v1,rgba_generation_v1,ar09_imagenette_128}
```

Compare cache digests to the [data freeze](log.md#data-freeze) before
running an arm. The original host used Python 3.12, torch 2.14.1+cu130,
torchmetrics 1.9.0, PyArrow 26.0.1, OpenCV 4.12.0 and NumPy 2.2.6. Source
archives live under `data/sources/ar10_rgba`. Allow roughly 60 GiB
for these archives and their cached views in addition to the AR09
inputs. Rebuilding the source views is unnecessary on a prepared host.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I research/ar10_rgba/transparent.py
.venv/bin/python -I scripts/analysis/rgba/initialization.py 0000 0001 0002 0003
research/infra/start_round.sh ar10_rgba 0000 0001 0002 0003 --smoke
research/infra/start_round.sh ar10_rgba 0000 0001 0002 0003
.venv/bin/python -I scripts/analysis/rgba/compare.py ming 0000 0001 0002 0003 --tag round01
.venv/bin/python -I scripts/analysis/rgba/composition.py ming oracle 0000 0001 0002 0003
.venv/bin/python -I scripts/analysis/rgba/paired.py ming 0000 0001 0002 0003 --fid
.venv/bin/python -I scripts/analysis/rgba/summary.py --save
```

The first four candidates depend only on the original KVAE weights
and calibration. The finished RGB and oracle controls and later
continuations that explicitly load 0133 require its local checkpoint.
See [how it was trained](../ar09_vae/log.md#reference-training-recipe).
Run these commands on a new set of output directories. Reusing an
existing run ID can overwrite locally retained research weights.

### Comparing different training speeds

Use the [matched-update replay](../../scripts/analysis/rgba/at_updates.py)
to get the pooled native composite score at the same update count over
all 1,024 held-out native foregrounds. It calls the fixed render and
feature functions and omits the opaque Axis pass. Validate final-weight
replay first. It requires identical individual Inception features as
well as the same pooled score. Matched scalar summaries in the round
log use the smaller, category-balanced slice unless stated otherwise.

```bash
bash research/ar10_rgba/learnability/run.sh replay 0000
bash research/ar10_rgba/learnability/run.sh updates 0000 0001 0002 0003
.venv/bin/python -I scripts/analysis/rgba/summary.py --matched 0000 0001 0002 0003
```

## Additional transfer and diagnostics

The [2× test on native layers](steppe/README.md) uses all channels
and the actual AR03 Steppe blocks. Keep that test separate from the
[AR09 Axis photo protocol](../ar09_vae/steppe/README.md).

The [flat-tile test](../../scripts/analysis/rgba/flat.py) and
[continuous black and white decomposition](../../scripts/analysis/rgba/composition.py)
operate on the saved roundtrip bytes. They do not affect the official
metrics. For forensic tests, [replay the render features](../../scripts/analysis/rgba/attribution.py)
after replacing only specified parts of the output. Corrections based
on a reference image are unavailable at inference. Keep such results
separate from model rankings.

## Checking lettering and soft surfaces

Use the recorded deterministic images to compare
[thin structures](../../scripts/analysis/rgba/strokes.py) and
[interior opacity](../../scripts/analysis/rgba/translucency.py).
Use a new forward pass to test whether [color cues](../../scripts/analysis/rgba/cues.py)
are essential to recovering the alpha plane. The probes supplement the
frozen evaluation. All selection metrics keep their original definitions.

```bash
.venv/bin/python -I scripts/analysis/rgba/strokes.py oracle ming 0002 0003 0004 0006 --tag round02
.venv/bin/python -I scripts/analysis/rgba/translucency.py oracle ming 0002 0003 0004 0006
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/cues.py ming 0000 0003 0004
```

For the grayscale capacity diagnostic, pass `full` to fit a 0133
code basis on the response calibration pool. The other names use
ordinary RGBA roundtrips on the same held-out cases.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/grayscale.py full ming 0003 0004 0006
```

## Training controls for different channel counts

Audit [common parameter values](../../scripts/analysis/rgba/common_weights.py)
including every same-shaped layer. Confirm the whole RGB branch after
training a frozen run against the saved AR09 checkpoint. For deployment
and predicted-code reuse follow the [decoder checks](decoders/README.md).

```bash
.venv/bin/python -I scripts/analysis/rgba/common_weights.py 0004 0002 0005 0006 0008 0009 --require common
.venv/bin/python -I scripts/analysis/rgba/common_weights.py 0004 0005 --step matched --require rgb
```

## Local result sheets

[Build the overview](../../scripts/analysis/rgba/overview.py) after the
main benchmark and the additional diagnostics. The table highlights
one column at a time. Include the matched generation check and
keep the external reference separate.

```bash
.venv/bin/python -I scripts/analysis/rgba/summary.py --save
.venv/bin/python -I scripts/analysis/rgba/overview.py
```

With a long experiment list, pass selected run IDs and `--tag` to
create a shorter PNG. Use repeated `--label 0004=description` when
the representation name alone would be ambiguous.

With the independent RGB path frozen, check the exact side gradients
including the KL term on stochastic posterior samples. For expanded
models use `--prefix 4` with `common_weights.py` to compare the correct
overlap of the mean and log variance heads separately and require
zero new decoder coefficients.

```bash
.venv/bin/python -I scripts/analysis/rgba/reduced.py 0004 0015
.venv/bin/python -I scripts/analysis/rgba/common_weights.py 0004 0015 --prefix 4 --require alpha
```

## One-way features at every residual block

The dense [read-only experiment](runs/run_0016.py) starts from
[the independent frozen control](runs/run_0015.py). Retain the
encoder, the decoder, all 32 RGB codes, their sampling distribution
and the 4-channel Gaussian side architecture. Wherever a color
activation is read, map it through a zero-initialized pointwise
projection with no bias. Sum each update into the alpha state at the
same resolution with scale 1 / √N for N reads there. The RGB computation
stays exactly as trained. The decoder sees the generated or encoded
codes and its own features. It has no direct route to the input.

At each resolution read both the first convolution and the output
after the residual addition in every block. Also read the input
projection, the three resolution changes, local middle attention and
the feature just before each output projection. In the encoder this
gives 5, 5, 5 and 11 reads from high to low resolution. In the decoder
it gives 12, 7, 7 and 8 from low to high. Check that gradients reach
each read. The [inference ablation](../../scripts/analysis/rgba/read_effect.py)
zeroes one group at a time in memory and verifies exact recovery
after restoring all weights. Such interventions show sensitivity
of a fitted model. Use separately trained models to estimate the
benefit of learning with the connections.

```bash
.venv/bin/python -I scripts/analysis/rgba/reads.py 0016 --initial
.venv/bin/python -I scripts/analysis/rgba/reads.py 0016
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/read_effect.py 0016
```

For the read-only models, track contribution magnitude and test
whether the features from the **matching** image matter. Keep these
tests separate from the benchmark.

- [Magnitude](../../scripts/analysis/rgba/read_rms.py) measures
  the RMS of each projected contribution on the 224-view response
  slice. It also removes the per-channel spatial mean of the update
  to estimate spatial variation. The other measurements compare
  opacity after byte rounding. Use CPU FP32 for an early diagnostic
  and GPU bf16 for deployment.
- [Swaps](../../scripts/analysis/rgba/read_swap.py) cache the actual
  additive signals, then reproduce all the opacity codes and outputs
  exactly using only the side branch. Exchange one, several, or all
  projections between same-category, same-view pairs, keeping the
  remaining contributions fixed. For an encoder change, run the
  decoder again on the resulting side codes. The RGB path cannot
  change. Report change in continuous opacity MAE over 64 pairs of
  native graphics, keeping each pair together for the standard error.
  A change under a swap is a dependency measure. To estimate the
  value of training with a connection, compare separate trained arms.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=14 .venv/bin/python -I scripts/analysis/rgba/read_rms.py 0015 0016 --step matched --device cpu
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/read_swap.py 0016
```

Use the [side-by-side opacity views](../../scripts/analysis/rgba/conditioning.py)
on the same 64² crops as the thin-structure check. For independently
trained opacity, [replay intermediate side checkpoints](../../scripts/analysis/rgba/width.py)
only after verifying the frozen 0133 byte colors and reproducing every
final opacity byte and Inception feature.

```bash
OMP_NUM_THREADS=12 .venv/bin/python -I scripts/analysis/rgba/conditioning.py 0015 0016 --checkpoint matched --tag read-matched
OMP_NUM_THREADS=12 .venv/bin/python -I scripts/analysis/rgba/conditioning.py 0015 0016 --tag read-final
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/width.py 0015
```

## Full grayscale reference and channel pruning

The [two-copy baseline](runs/run_0028.py) is a zero-update reference
requested on 2026-12-13. Every pixel is straight RGBA. The first
copy of 0133 processes RGB, and the second processes three identical
copies of alpha mapped to the same signed range. Retain all 32 means
and log variances from each. The 64 transmitted coordinates have the
same 8× grid. At decode time average the second RGB prediction in
FP32 before the ordinary clamp. The implementations use disjoint
parameter storage so that one can later be modified in isolation.
The reference can also share weights if both remain frozen.

Run the reference once per destination, including the initial smoke.
The two [identity checks](../../scripts/analysis/rgba/dual.py)
compare the copy weights, both posterior parameters, actual decoded
pixels and perturbed decodes, then change only one branch. The
64-channel DiT retains the complete 32-channel prefix and the 16
additional channels drawn for earlier runs. Coordinates 49–64 have a
new independent stream. Scores, EMA, clock, draws for all earlier
widths and benchmark views are unchanged.

```bash
ref=research/ar10_rgba/runs/run_0028.py
.venv/bin/python -I research/infra/train_run.py "$ref" --smoke
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/dual.py --smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/dual.py --cuda
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I research/ar10_rgba/benchmark.py "$ref" --smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I research/ar10_rgba/learnability/probe.py 0028 layers --smoke --smoke-weights
research/infra/start_round.sh ar10_rgba 0028
bash research/ar10_rgba/learnability/run.sh response 0028
bash research/ar10_rgba/learnability/run.sh both 0028
```

[Calibrate the opacity basis](../../scripts/data/calibrate_ar10_gray.py)
from the frozen training set alone. Choose one training view from
each of 64 subjects per category, plus 16 blank and 16 solid planes.
Use the CPU FP32 encoder with deterministic posterior means. Retain
both centered PCA for diagnosis and eigenvectors of the uncentered
second moment. Uncentered projection allows direct composition with
the decoder's zero-padded input convolution without introducing an
offset at the image boundary.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar10_gray.py
```

Use 0029 as the control which tunes the full alpha copy. For 0030,
0031 and 0032 retain the leading 16, 8 and 4 rows of the **same**
uncentered orthogonal basis respectively. Fold this matrix into the
encoder mean head and its transpose into the initial convolution
and all 50 spatial modulation projections of the decoder. Only the
retained channels are transmitted. No dense 32-channel copy travels
around this bottleneck. Initialize the K log variances by projecting
with the squared entries of the matrix plus the training-set average
difference between the exact log marginal variance and this linear
approximation. Fit those outputs during tuning as usual.

Keep the RGB copy unchanged, and tune all retained alpha parameters
using direct signed alpha L1 and KL on the posterior sample path,
with learning rate 5e-6 and the standard 30-minute schedule. As in
0015, exclude the constant color loss and fixed color network from
the update. The 4, 12 and 16 common additional noise coordinates
each use a fixed generator stream. [Audit](../../scripts/analysis/rgba/pruning.py)
the folded layers against an explicit unpruned network with the
projection inserted, and check all trainable gradients and direction
constraints. The reference 0028 and these models use the grayscale
average before clamping. The first 32 RGB codes remain reusable.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/pruning.py 0029 0030 0031 0032
.venv/bin/python -I scripts/analysis/rgba/common_weights.py 0028 0029 0030 0031 0032 --require common
research/infra/start_round.sh ar10_rgba 0029 0030 0031 0032 --smoke
research/infra/start_round.sh ar10_rgba 0029 0030 0031 0032
```

## Pruning hidden activations of the grayscale copy

Use the same 416 training views and frozen 0133 weights as in the
latent calibration. Start with [inner channel moments](../../scripts/data/calibrate_ar10_hidden.py).
Record the SiLU output feeding each residual block's second convolution
at 256 positions per view. This covers ten encoder and fourteen decoder
blocks. Compute the uncentered second moment C plus a diagonal ridge
of 1e−6 times its mean diagonal. For convolution W use the channel
Gram matrix G of its weights flattened over output channel and kernel
offset. The approximation counts each spatial offset independently.

Greedily retain the next channel j maximizing (C G C)jj / Cjj, with
C replaced after each selection by the remaining Schur complement.
For K retained coordinates solve the linear least squares prediction
of all coordinates from K. Preserve the observed coordinates exactly.
Select rows of the first convolution, its following affine and any
corresponding latent modulation. Multiply the second convolution by
the fitted expansion on its input dimension. The resulting network
uses ordinary smaller convolutions. No expansion or calibration lookup
occurs in the forward pass. Check FP32 per-block equivalence, strict
state loading and gradients [on CPU](../../scripts/analysis/rgba/structure.py).
The subspace only initializes a new trainable model.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar10_hidden.py
```

### Shared residual channels

[Calibrate the trunk](../../scripts/data/calibrate_ar10_trunk.py)
using the same inputs. Group equal-width residual streams separately
in the encoder and decoder. Tied selection lets a skip connection
remain an identity. For every first convolution, learned shortcut,
resampling operation and output head, fit a moment matrix appropriate
to that consumer. Select channels greedily as above, summing relative
reductions in predicted error across all consumers in the group. Fit
individual lifts for the different inputs. Combine the two convolutions
of a resampler into one, including the nearest skip in the center
tap or the aligned 2×2 average in the strided kernel. Select output
rows and fold the fitted lift on input. Keep the three resampling
stages and the original receptive field.

[Calibrate each of the two mid-block attention inputs](../../scripts/data/calibrate_ar10_attention.py)
with those same indices. The affine query and key operate on the
lifted input. Fold both into their bilinear product, retaining the
query bias row. The key bias is constant across the keys in a window
and cancels under softmax. Rescale for the change in head width and
factor by SVD. Likewise factor the output projection times the value
projection. Keep the value offset in the output bias. Compare the
result to the full-width 8×8 local attention applied to explicitly
lifted activations, including an incomplete window. Verify projections,
strict loading, finite gradients and cost with the
[trunk audit](../../scripts/analysis/rgba/trunk.py).

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar10_trunk.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar10_attention.py
```

## Trainable projections with the full alpha model

Keep both 32-channel KVAE copies intact, including all 51 decoder
convolutions consuming the opacity copy's internal coordinates.
For 0037 and 0038 add learned pointwise maps after the original
encoder head and before the original decoder. Start the new mean
map with B, the same K×32 initial orthonormal projection as in 0030
and 0031. Use squared B and the same fitted offsets on raw log
variances, applying the existing log variance clamp afterwards.
Compute KL and draw the posterior sample in K dimensions. Initialize
the decoder expansion with Bᵀ. The maps are independently trainable.
At inference exchange only K opacity means. Take K = 16 or 8.

In 0039 and 0040 put a residual two-layer MLP, hidden width 64 and
SiLU, next to each of the mean and decoder maps. Set each MLP's final
projection to zero. Log variance remains a separate linear projection.
Both new paths preserve the local receptive field. Use the same
learning rate for every trainable layer in this test. The complete
0133 color branch remains frozen.

The direct and factorized linear versions perform nearly identical
initial computations in FP32. Training changes the parameterization.
In the factorized decoder all spatial modulation inputs share a
learned expansion. In the direct version they can move independently
in the smaller input space. Reuse the [pruning check](../../scripts/analysis/rgba/pruning.py)
for equality at initialization, original weight coverage, gradients
and the separate RGB and opacity controls.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/pruning.py 0037 0038 0039 0040
```

### Checking the two maps independently

[Measure updates](../../scripts/analysis/rgba/projection_updates.py)
to the 32-channel network and the projections separately, including
the standard equal-update snapshot. Check the parameter count in
the original network and compare every RGB tensor with 0133. At
inference run [a second control](../../scripts/analysis/rgba/projection_effect.py)
which resets one or both learned maps to their initial values and
then disables just the nonlinear terms where present. Retain the
trained encoder and decoder in these tests. First reproduce the
original posterior mean and output exactly, then measure changes
on the response set. Holding the surrounding network fixed tests
the fitted model's dependence on these weights. The separately
trained linear and nonlinear models answer the architecture question.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/projection_check.py 0037 0038 0039 0040
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/projection_updates.py 0037 0038 0039 0040
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/projection_effect.py 0037 0038 0039 0040
```

### Delicate transparency

The [reversible transform comparison](../../scripts/analysis/rgba/companding.py)
uses signed alpha x from −1 to 1. For a join parameter b use the line
y = (1−b)x through the center. For |y| above 1−2b, set
|y| = 1−2√(b(1−b)(1−|x|)) and keep the sign. Recover opacity after
the grayscale decoder with the matching inverse, clamping the raw
grayscale output to [−1, 1] before the inverse. The quadratic inverse
has zero slope at each endpoint. The join is continuous in value
and slope. Also test y = 2 asin(x) / π. Each transform and inverse
pair must preserve all 256 byte levels through bf16. Check the
unmodified reconstruction and all Inception features first. Report
weak interior coverage together with the standard held-out score.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/companding.py 0028 0029 0030 0031 --gpu
```

## Training-only initialization of the projection

Use the same 416 training views and the unmodified opacity copy of
0133 for the following checks, with posterior means and no HFF.

- [Channel weighting](../../scripts/data/calibrate_ar10_sensitivity.py)
  estimates local sensitivities by backpropagating random ±1 pixel
  weights through the grayscale decoder. With C the uncentered
  second moment of encoder means and G the average decoder gradient
  outer product, take the leading eigenvectors of C½ G C½. Apply
  C⁻½ and an orthogonalization for a nested set of filters B.
  Fit the expansion C Bᵀ (B C Bᵀ)⁻¹. Use the same treatment of
  posterior variance as the ordinary model. This minimizes a local
  quadratic approximation averaged over the training distribution.
- [Spatial expansion](../../scripts/data/calibrate_ar10_spatial.py)
  keeps those encoder filters, or the plain uncentered PCA filters.
  Fit a 3×3 convolution predicting the original 32 means from
  neighboring narrow means. Use the second moment of all replicate-
  padded 3×3 neighborhoods. Regularize the difference from the 1×1
  solution with ridge coefficient .001 times the average diagonal
  of the narrow moment matrix. Project that difference into the
  null space of B to preserve the K transmitted values at the
  center. Verify at corners too. The retained local model can train
  all the convolutional parameters subsequently.
- [Initial reconstruction and jitter](../../scripts/analysis/rgba/projection.py)
  use 224 held-out layers, including 128 native graphics. Use the
  same 320 training cases as the response test to set per-channel
  noise scales. Compare clean edges, thin strokes, real transparency
  and opacity change under 10% noise. All calculations up to the
  original bf16 decoder input use the model's FP32 means.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar10_sensitivity.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar10_spatial.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/projection.py --spatial
```

### Changing a frozen model's opacity units

For an inference-only control, [create a paired run](../../scripts/analysis/rgba/fixed_curve.py)
with the source weights, their digest and both directions of the
transform fixed. Reuse the original RGB model. Regenerate all opacity
means and train a fresh layer DiT for this codec. A stored unmodified
alpha code is incompatible with the new units. Verify equivalence to
the direct transform on calibration images before the benchmark.

A [fade test](../../scripts/analysis/rgba/fades.py) scales the true
opacity of 192 held-out images. Take the first 32 subjects per group
of the response set, in order, from text, artwork, cutout, soft,
fur and AIM. Hold the straight RGB fixed. Set the maximum opacity
to 1, 4, 8, 32, 128 and 255 byte levels in turn and round the edited
mask before encoding. Use posterior means, bf16 on GPU, and decode
to bytes. Check agreement against the full codec at level 255.
Use the same image identities for every model. Score the 128 native
and 64 external layers separately.

For reference a and prediction p, report per-image coverage Dice
2 sum(min(a,p)) / sum(a+p) and recall sum(min(a,p)) / sum(a).
Omit images with zero target mass from both and record the count.
Also measure the fraction of originally solid pixels (≥250) which
become completely transparent, and the mean byte error on true
zeros. Inspect a [PNG](../../scripts/analysis/rgba/fade_grid.py)
with the same display gain on each predicted mask. These are
additional diagnostics. The main benchmark stays fixed.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/fades.py ming 0037 0038
.venv/bin/python -I scripts/analysis/rgba/fade_grid.py ming 0037 0038 --tag baseline
```
