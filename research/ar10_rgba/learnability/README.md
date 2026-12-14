# AR10 downstream evaluation

**Final evaluation, 2026-12-14.** Use [separate RGB and RGBA scores](#separate-rgb-and-rgba-scores-from-round-7)
for [the finalists](../handoff.md). The early `both` commands below reproduce
the historical full-code controls.

The [reconstruction benchmark](../instruction.md#measures-used-for-selection)
and these tests ask different questions. Evaluate how well a fresh
small class-conditional model can learn the code distribution, how
stable decoding is on imperfect codes, and how much the RGB and alpha
coordinates depend on one another. Keep the two downstream tasks
separate. Neither five-minute score is a universal measure of learnability.

## Commands

From the repository root, with the frozen benchmark and training
views in place, prepare the smaller views once.

```bash
.venv/bin/python -I scripts/data/cache_ar10_generation.py
bash research/ar10_rgba/learnability/run.sh response 0000 0001 0002 0003
bash research/ar10_rgba/learnability/run.sh both --smoke 0000 0001 0002 0003
bash research/ar10_rgba/learnability/run.sh both 0000 0001 0002 0003
```

Choose one to four runs. The first runs on GPU 0. Use `photo` or
`layers` to select one task, `--seed` for another training draw.
`ming` loads the 16-channel RGBA reference for the DiT trials.
`full` loads AR09 0133 for the opaque benchmark. `photo --color-only`
trains on the first 32 channels of a split model and supplies the
extra planes of a solid opaque white image at decode time. This is
a deployment option only when changing foreground RGB cannot change
the side codes at full opacity.

## Training and sampling

Freeze bf16 VAEs and encode the posterior mean. Fit one center and
standard deviation per channel across the training set and spatial
positions. Set scales below 1e-6 to one. Train a fresh
[AR09 DiT](../../ar09_vae/learnability/dit.py) per VAE and task,
8 blocks, width 384, six heads, 2×2 latent patches and 64 tokens.
Only the input and output projections change dimension. The input
weights share their overlapping columns before a fan-in correction.
The output projection starts at zero.

Train rectified flow on standardized maps using logit-normal times
with AdamW, β = (0.9, 0.95), weight decay 0.01, gradient norm cap 1,
batch 192, LR 3e-4 and 1,000 warm-up updates. EMA 0.999. The seed
defaults to 910. Model capture runs at zero LR and optimizer moments
are cleared. A separate generator supplies noise above 32 channels,
preserving the shared draws in each task. Compare the logged trunk,
example and noise fingerprints. The matched checkpoint uses 15,136
updates, the AR09 short-run budget. Also snapshot the first group of
16 updates reaching 300 s. Training continues until both snapshots
exist. Exclude preparation, saves and scoring from this clock.

Decode EMA samples using 24 uniform Euler steps, no CFG or HFF,
class permutation seed 710 and sampling noise seed 810. Save the
actual predicted raw codes for later decoder swaps. Estimate validation
velocity MSE at 0.2, 0.5 and 0.8 noise fractions on up to 1,024 held-out
examples. A low MSE on constant channels can be misleading. Use the
first-32 measurement and the rendered outputs as controls.

- **Photos.** Use the exact AR09 Imagenette 128 views, 9,469 training
  images with four crops each, 3,925 held out. Supply full opacity and
  score generated straight RGB with the AR09 Inception, KID, class,
  nearest-neighbor and grid diagnostics. Measure predicted transparency
  separately. [AR09 quick results](../../../reports/vaes/ar09_generation.md)
  supply the RGB reference.
- **Layers.** Use 9,472 training assets with four views and 1,184
  held-out assets with two views from the original split. Average
  each 2×2 pixel block in associated color, then recover straight RGB.
  Condition on text, art, cutout, soft or fur. Compare 2,048 generated
  native foregrounds with the held-out view distribution on black and
  white. Report pooled FID over 4,096 renders and mean KID across
  backgrounds. Also score opacity replicated to grayscale RGB for all
  2,368 generated examples including fur. Compare coverage, interior
  opacity, total variation and saturation by class. This mask FID
  measures appearance of the matte distribution and has different units
  from the composite FID. Inspect the paired color and matte PNGs.

Results go under `outputs/research/ar10_rgba/learnability/<task>/<seed>/`
with PNGs under `dev/ar10_rgba/images/generation/<task>/<seed>/`.
Keep the training seed fixed when comparing two representations. Repeat
close comparisons before making an architectural choice.

## Perturbations

[Response tests](../../../scripts/analysis/rgba/robustness.py) use
320 training foregrounds for per-channel scale and 32 held-out examples
each of lettering, art, cutouts, soft interiors, animal fur, transparent
AIM objects and Axis photographs for measurement. Test posterior draws
and independent Gaussian perturbations at 2%, 10%, 20% and 50% of each
channel's empirical standard deviation. At 10% perturb the first 32 and
the extra coordinates separately. Compute 8-pixel phase statistics on
the change in alpha, premultiplied color and opaque RGB.

Compare hidden black, white and random colors at exactly zero source
opacity. Flip RGB with opacity fixed and change opacity with RGB fixed.
Swap the respective groups of codes to check decoder dependence.
Include eight constant opacity planes on four color fields. Check
local support by changing the exterior of a 768² context in an 896×960
input and testing the central 256² region. Test aligned crops separately
for shape-dependent floating-point differences.

Use unquantized clipped outputs in these perturbation diagnostics.
The official reconstruction metric uses independently rounded bytes.
Keep the full results under `outputs/analysis/rgba/response/full/`.

For the external Ming reference the response test uses the raw
diffusers posterior before the wrapper's affine normalization. The same
standardized perturbation has the same effect with or without that
affine transform. Treat posterior sampling as a separate stress test.
Some external models are distributed for use with deterministic modes.
The test records the locality residual on this reference without
requiring a zero result.

```bash
bash research/ar10_rgba/learnability/run.sh response ming full
.venv/bin/python -I scripts/analysis/rgba/perturbations.py ming 0000 0002 --tag round01
```

[Response sheets](../../../scripts/analysis/rgba/perturbations.py) show
the highest density of alpha transitions in the selected sample per
category. Selection uses source masks only. Below each result is eight
times the absolute change from the clean output. The group number uses
all selected examples, averaging black and white for composite changes.
The display itself uses blue to make both light and dark lettering
visible. Report the mean alpha changes within and beyond four pixels of
the source edge and the fraction of squared change in that band when
the decoder actually changes.

For the layer benchmark, create two reference draws with seed 6142.
The first contains both fitted and detail views of 1,184 training
subjects. The second selects 2,368 different training subjects with
one random training view each. Both match the class histogram of the
test set. Compare these with the held-out originals. Also evaluate
each candidate's deterministic 128² reconstruction of all test views
against those originals before training the generator. The controls
identify sample and view effects in absolute FID. They cannot correct
a generated distribution by subtracting a constant.

[Native-file stress test](../../../scripts/analysis/rgba/native_hidden.py)
restores original hidden RGB where the detail crop overlaps an actual
source file, leaving all visible pixels and the alpha plane unchanged.
Use 32 subjects per held-out group with seed 7633. This diagnostic
depends on the pinned original bytes and uses the frozen native detail
geometry. It does not modify any benchmark input.

```bash
.venv/bin/python -I scripts/analysis/rgba/native_hidden.py ming 0000 0002 0003
```

## One-step correction with the trained DiT

The [recovery test](../../../scripts/analysis/rgba/recover.py) uses the
exact 1,024 held-out layer indices, standardized bf16 inputs, classes
and two Gaussian streams from the velocity check. Work in standardized
coordinates with clean code x and normal noise e. For noise ratio r
compare decoding the original x, the observation x + r e, and the
estimated clean code. The generator sees the flow interpolation
y = (1 − t) x + t e, with t = r / (1 + r). Its estimate is y − t v(y,t),
where v is its class-conditioned velocity. Use r = 0.1, 0.25 and 1.
Reproduce the existing velocity MSE at t = 0.2 and 0.5 to within
2e−6 before reporting a model.

For each branch measure the RMS estimation error relative to the
initial observation error in code space. Separately measure the mean
alpha change, edge and empty-area error, and RMS composite change on
black and white, all in [0,1] after rounding. Measure both displacement
from the clean decode and error against the original. Limit composites
to the four native categories. A single conditional prediction on
partially corrupted real codes complements the 24-step sample FID.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/rgba/recover.py ming 0003 0004 0006
```

Use the same `--seed`, `--seconds` and `--updates` as the probe and
choose `--point matched` or `--point timed`. Saved measurements are in
`outputs/analysis/rgba/recovery` and grids are under
`dev/ar10_rgba/images/recovery`. Fur shows the provided photo and matte.

## Additional channels in the two-copy baseline

The [64-channel reference](../runs/run_0028.py) concatenates the
raw RGB and grayscale posteriors. Include all coordinates in
training and scoring. Keep the existing random tensors intact for
the first 48 channels. For the rest, draw another 64-wide projection
at the original bound, and use a separate noise generator with
training and sampling seed offset 73. Validation uses seed 485.
Register that generator with the training CUDA graph. The optional
32-channel photo control still supplies the appropriate fixed
opaque side code. For robustness, extend the CPU seed-765 draw of
48 channels with a separate seed-798 draw for coordinates 49–64.
Hidden replacement colors continue to use the original RNG state.

## Controls for a wider opacity code

For the unmodified [0028](../runs/run_0028.py) use
[width controls](../../../scripts/analysis/rgba/width_probe.py)
with the same 64-channel DiT and generator seeds. The encoder and
decoder are fixed for the duration of a probe.

- Embed [0015](../runs/run_0015.py) in a 64-channel input by appending
  28 zero planes. Ignore those planes at decode. In a separate probe
  repeat the four opacity channels eight times and average their
  generated codes at decode. Both controls keep 0015's clean
  reconstruction exactly, change the input and output width and
  use independent flow noise on all 64 coordinates.
- Rotate only 0028's alpha channels by the centered PCA basis fitted
  to the 416 calibration views before per-coordinate standardization.
  Undo the rotation after restoring channel scales. Measure actual
  rounding differences on held-out reconstructions.
- For fully opaque photos use 0028 with 32 zero opacity planes in
  the clean DiT target and restore the known opaque side codes at
  decode. A second control trains the DiT with 32 RGB coordinates
  alone. Use the latter only if full opacity is known in advance.

```bash
.venv/bin/python -I scripts/analysis/rgba/width_probe.py 0015 layers pad
.venv/bin/python -I scripts/analysis/rgba/width_probe.py 0015 layers repeat
.venv/bin/python -I scripts/analysis/rgba/width_probe.py 0028 layers pca
.venv/bin/python -I scripts/analysis/rgba/width_probe.py 0028 photo solid
.venv/bin/python -I research/ar10_rgba/learnability/probe.py 0028 photo --color-only
.venv/bin/python -I scripts/analysis/rgba/generated_endpoints.py 0015 0016 0028
```

The [last command](../../../scripts/analysis/rgba/generated_endpoints.py)
keeps the matched DiT predictions exactly fixed and changes only the
rendered opacity bytes. It checks the unmodified FID and KID against
the original probe first. Keep its diagnostics separate from the
unaltered results.

## Longer comparisons

Use the [curve experiment](curves.py) after the standard short
trial has completed. Keep training uninterrupted at the same
learning rate on the same captured DiT and training codes. Save
EMA at 5, 10, 15, 20, 25 and 30 minutes as well as at 15,136 and
75,680 updates. The training clock excludes checkpoint writes.
Score all snapshots after training with identical classes, initial
noise and 24 uniform Euler steps. Check initialization and the shared
matched-update draw against the original short experiment. Treat
the first sample as a rerun of the first five minutes. It shares a
seed with that experiment.

```bash
.venv/bin/python -I research/ar10_rgba/learnability/curves.py 0031 layers --smoke
.venv/bin/python -I research/ar10_rgba/learnability/curves.py 0031 layers
```

## Sampling uncertainty for the small DiT

[Paired comparisons](../../../scripts/analysis/rgba/paired_generation.py)
use the stored Inception features for the held-out layers and
the matched EMA samples. Check the original full FID and KID
first. Group both views of each real foreground, including all
its backgrounds, in the same one of 16 equal, class-balanced
folds. The known sampling permutation assigns generated images
to folds and keeps the same generated indices in each comparison.
It does not pair a generated foreground with a particular real
target. Delete one fold at a time from both distributions and
record paired differences, the jackknife standard error, and
the number of omissions preserving the sign. Use a separate
seed to check variation due to training. A low sampling standard
error alone cannot resolve a noisy training difference.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/paired_generation.py ming 0028 0029 0030 0031 0032
```

## Opaque-only operation of the independent VAEs

[Compare the prefix with 0133](../../../scripts/analysis/rgba/opaque_prefix.py)
using all stored color parameters. Require exact equality of RGB
means, log variances and decoded color, including under changes to
the input alpha and the predicted side channels. Run the independent
32-channel DiT again on the first 32 means of each split model. The
decoder gets the side codes of an all-opaque image at the required
resolution. In an RGB-only application, calling just the color
decoder and using alpha one also suffices.

The [width control](../../../scripts/analysis/rgba/width_probe.py)
with mode `solid` keeps all 64 inputs and outputs on 0028 but uses
constant zeros for all clean extra coordinates. Training still adds
Gaussian noise to these coordinates and trains the velocity against
that noise. At decode time insert the correct opaque code at the same
batch size as the reference. Require identical clean RGBA bytes across
the 3,925 held-out photos. This compares the cost of the wider noisy
model with learning the positional variation in the all-opaque code.

```bash
folder=scripts/analysis/rgba
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/opaque_prefix.py" 0015 0028 0029 0030 0031 0032 0037 0038 0039 0040
bash research/ar10_rgba/learnability/run.sh photo full
bash research/ar10_rgba/learnability/run.sh photo --color-only 0028 0037
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/width_probe.py" 0028 photo solid
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/opaque_prefix.py" 0028 0037 --device cuda --all-generated
.venv/bin/python -I "$folder/photo_controls.py"
```

[The summary](../../../scripts/analysis/rgba/photo_controls.py)
checks the same classes and sample order, initialization, training
draws and data. For 32-channel runs compare actual EMA tensors and
raw predictions. A difference in learned weights on separate GPUs
can arise from training arithmetic even for the same representation.
The exact color-path equivalence is a separate check on the frozen
VAEs themselves.

## Separate RGB and RGBA scores from round 7

Use the full RGB-only Imagenette benchmark on the 32-channel
branch and the layer benchmark on the complete RGBA model. For
independent VAEs with 0133 as the color branch, compare the
complete color state to the original before reusing its measured
`photo full` result. The first independent examples were also
trained from scratch with `photo --color-only`, giving the same
EMA and samples. Report the full-code photo controls for earlier
rounds as diagnostics only. The user ended padding and mixed-data
investigations on 2026-12-14. Under the fixed generation protocol
the separate scores answer different questions.

```bash
folder=research/ar10_rgba/learnability
.venv/bin/python -I scripts/analysis/rgba/common_weights.py ar09 0041 0042 --step model --require rgb
bash "$folder/run.sh" photo full
bash "$folder/run.sh" layers 0041 0042
```
