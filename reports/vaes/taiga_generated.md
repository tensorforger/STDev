# Taiga on generated latents

## 2026-12-24 · Direct generator check

A good score on re-encoded images can miss artifacts in actual
generations. In particular, the [H3 translator study](../h3_translator/resolution_glitches.md)
found isolated color shifts on skin and walls at large resolutions.
The generator can leave a component in its latent that changes
little in the native decode and becomes visible in a different
decoder. Check this case separately from the Axis validation set.

### Procedure

* Use the released [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
  with four steps and guidance 1. Save the normalized final 128-channel
  image tokens before the VAE. Verify the unpacking and normalization
  against the exact raw tensor from the same Diffusers call.
* Use the released [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
  [six-step pipeline](https://huggingface.co/docs/diffusers/api/pipelines/minimax_h3_image).
  Save the final normalized 24-channel spatial code. Generate at the
  specified canvas size, overriding the default minimum area so there
  is no final resizing.
* Feed the same code to stock and all three Taiga efforts. For a
  control, clip the stock image to the unit interval and take the
  mean of its native posterior without byte rounding. Decode that
  mean through all four paths. Use the same decoder noise in the
  two rows. A difference that disappears on the second pass merits
  attention. Re-encoding can also attenuate genuine high frequencies.
* Use original captions with fixed seeds, including faces, tiny letters,
  fabric, foliage, thin line work, metal reflections, gradients, fog,
  deep shadows and near-white snow. The [prompt list and seeds](../../scripts/analysis/ar12_taiga/generated_inputs.py)
  precede the comparisons. No generated sample enters training,
  fitting or the selection score. Prompted images have no true target
  RGB. Treat stock as a visual reference. Do not read a smaller difference
  as evidence of higher perceptual quality.

Report differences on clipped floating RGB in 0–255 levels. Bias is
the mean of the absolute channel-mean shifts. For a local check,
take overlapping 16 × 16 RGB mean differences every eight pixels.
Subtract the average in a 9 × 9 neighborhood of these cells, then
take the channel range. Check the largest values in all cells and
in smooth stock regions with a pooled within-channel standard
deviation below six levels. This finds isolated color changes.
A thin high-contrast line can also give a high value. Inspect the
original PNGs at native scale and in matched crops before drawing
a conclusion. See the [measurement code](../../scripts/analysis/ar12_taiga/generated_check.py)
and [replay instructions](../../research/ar12_taiga/instruction.md#generated-image-check).

### Pilot with the preceding FLUX.2 weights

Klein 4B prompt `portrait`, generator seed 404, 1024². CPU BF16,
stock Klein VAE, no HFF. Taiga seed 917 with unit noise for High
and Medium, deterministic Low. The High decoder uses four calls,
shift 1.25 and correction 0.55. Medium uses three, shift 5/6 and
correction 0.55. All three are raw weights after LR decay.
The sampler code differs by 0.280 RMS from the normalized native
mean of the re-encoded stock image. Rounding in the pipeline's BF16
latent affine accounts for only 0.0027 RMS at the input. Decoding
the raw pipeline tensor changes the stock pixels by 0.129 MAE.

| Decoder | Bias vs stock | MAE vs stock | MAE vs stock on control | Peak smooth color | Edge RMS / stock |
|---|---:|---:|---:|---:|---:|
| Stock | 0 | 0 | 0 | 0 | 1.000 |
| 0115 High | 0.415 | 2.505 | 2.564 | 2.97 | 0.930 |
| 0105 Medium | 0.572 | 2.520 | 2.594 | 3.43 | 0.906 |
| 0179 Low | 1.176 | 4.038 | 4.088 | 7.98 | 0.876 |

At 1× and 2× the eyes, loose hair and cheek highlights remain
recognizable with both iterative decoders. The curved pattern
under the eye is already in stock. The preview loses some precision
around the eyelashes and adds a rougher skin texture. No obvious
new colored blotch was visible on this frame. This is a single
pilot image with earlier weights.

### Pilot with the preceding H3 weights

H3 prompt `portrait`, generator seed 404, 1024². CPU BF16,
stock H3 with native 256-pixel tiling, no HFF. Both iterative
decoders use two calls, shift 2/3, correction 0.77, unit noise
at seed 917 and raw weights. Low is deterministic. The RMS
difference between the normalized generator output and its
clean re-encoding is 0.187. Use the same units and reference as
the Klein pilot. Edge ratios use horizontal first differences.

| Decoder | Bias vs stock | MAE vs stock | MAE vs stock on control | Peak smooth color | Edge RMS / stock | Same on control |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 0 | 0 | 0 | 0 | 1.000 | 1.000 |
| 0106 High | 0.328 | 5.666 | 4.472 | 5.82 | 1.230 | 1.002 |
| 0112 Medium | 0.439 | 5.786 | 4.566 | 5.93 | 1.243 | 1.013 |
| 0172 Low | 0.443 | 5.860 | 5.202 | 9.83 | 0.928 | 0.794 |

In the first portrait the face, jewelry, iris and shirt edges are
intact. There is visible extra high-frequency texture, including
a fine regular pattern in parts of the flat wall beside the
green shirt at (704, 880). It is less pronounced with the mean
control. The cloth near the lower edge gains a distinct woven
appearance. I saw no large localized color spot. Low softens
eyelashes and adds some speckle. The smooth-wall finding merits
a check on other subjects and a comparison across decoder seeds.

### When texture follows the latent

Use the first four scenes from each generator, in order,
seeds 404, 7583, 511 and 99281. Each has approximately one
megapixel. Use the same frozen native VAEs and High trial
weights as in the portrait pilots. CPU BF16, H3 0106 at
two calls with shift 2/3 and correction 0.77, Klein 0115 at
four calls with shift 1.25 and correction 0.55. Both use
unit noise unless specified and no HFF. High uses the same
draw as stock's mean control, starting at seed 917 plus
the scene index. The repeat uses seed 6129 plus the same
index.

Take the RGB of each view, rounded to bytes. Measure RMS
gradients pooled over both axes in exactly the same set
of 16 × 16 smooth cells on each frame. Require the two
stock images to have a per-cell pooled standard deviation
below six. The two stock columns use the original latent
and clean posterior mean respectively. Halfway means
an equal mixture of these normalized inputs. Only the
zero-noise column turns off decoder noise.

| Model | Scene | Stock | High | Repeat | Zero noise | Halfway | Mean | Stock mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| H3 | portrait | 3.84 | 6.93 | 6.95 | 6.91 | 5.38 | 4.22 | 3.00 |
| H3 | type | 1.03 | 1.19 | 1.18 | 1.17 | 1.08 | 1.01 | 1.02 |
| H3 | neon | 1.53 | 1.73 | 1.74 | 1.69 | 1.56 | 1.46 | 1.49 |
| H3 | fog | 1.01 | 1.17 | 1.17 | 1.14 | 1.05 | 0.99 | 0.99 |
| Klein | portrait | 4.26 | 3.61 | 3.62 | 3.56 | 3.70 | 3.94 | 4.54 |
| Klein | type | 0.98 | 0.97 | 0.97 | 0.96 | 0.90 | 0.88 | 0.95 |
| Klein | neon | 3.40 | 2.74 | 2.76 | 2.72 | 2.77 | 2.93 | 3.63 |
| Klein | fog | 1.41 | 1.24 | 1.24 | 1.24 | 1.09 | 1.05 | 1.48 |

On H3, turning noise off changes the portrait's gradient
amplitude by less than 0.04 levels. Re-encoding changes
it by 2.71 levels. The fine pattern by the shirt persists
across seeds and at zero noise. Halfway to the stock
re-encoding, it becomes less visible. This intervention
also changes what stock decodes. Some difference is
expected even in a well-behaved decoder. Klein High has
equal or weaker smooth-region gradients than stock on
all four direct samples. No corresponding strong
amplification appeared in these Klein pilots.

In a full-frame view, the tea label, overhead wires,
colored reflections and long fog gradient remain intact
on High and Medium. At 2×, Low loses tiny letters, some
pine needles and individual reflections. Its largest
smooth color shift in these four Klein frames, 16.32
levels, occurs next to the edge of a blue reflection
on wet ground. The output there looks softer. I found
no isolated patch of unrelated color on that crop.

These are the earlier weights. Keep normalized sample
inputs for deployment checks. The extra encoding pass,
partial projection and zero noise are diagnostic controls.

### Texture on the larger H3 pilot

Four additional H3 images cover 2.06–4.19 MP, same CPU
models as the portrait pilot, no HFF, decoder seeds
929–932. At 2048² the eyebrow, eyelashes, highlights
and iris are distinct on High and Medium. The extra texture
is visible on the gray wall and green shirt. Horizontal
gradients over the whole frame reach 1.321 and 1.341 times
stock. On the re-encoding they reach 1.109 and 1.127.
The large textile sample shows a different weave, with
more regular individual threads on High. Low loses more
of the pattern. No clear new patch of unrelated color was
visible on the inspected crops. Over these four scenes
the largest smooth color differences are 5.40, 5.64
and 8.44 levels for High, Medium and Low.

The original portrait pilots used 12 CPU threads, the other
CPU checks used ten. The repeated High decode at ten threads
had 0.227 MAE against the 12-thread H3 pilot and 0.096 for
Klein, with the same inputs, weights and seeds. The other
three shared scenes had identical High PNGs. Use only
within-experiment contrasts for small pixel differences.

### Suppressing extra grain

Three fixed diagnostic operations test what kind of
texture is present. All work on decoded RGB. They do
not change any model, native input or reported Axis score.

* **Fixed** subtracts a diagonal high-pass. Apply the
  three coefficients (−1, 2, −1)/4 on each axis. A strict
  alternating checker vanishes. Pure horizontal and vertical
  lines survive.
* **Adaptive** uses the same operation only for excess energy
  above a white noise reference. For white noise the ratio
  of diagonal energy to residual energy after a separable
  (1, 2, 1)/4 blur is 9/41. Use 7 × 7 local second moments.
  This has almost no effect on the H3 portrait. In a
  synthetic alternating pattern of zeros and ones, the
  response at interior pixels is a constant 0.5.
* **Limited** blends in at most half of the same blur in
  areas with more energy in the fine component than in
  the next coarser band. Compare the residual with the
  difference of the blurred image and its five-pixel box
  mean. Pool squared amplitudes on a 7 × 7 window across
  all channels. Use one squared byte level for stability.
  Both adaptive operations matched full rendering exactly
  in a CPU tile test with four and six pixels of context,
  respectively.

The table uses the saved 1024² pilot PNGs and the smooth
cells defined above. The last column is mean-subtracted
grayscale energy in the radial band [0.375, 0.5) cycles per
pixel. Use a separable 16 × 16 Hann window and normalize
by its squared energy. The component near two to three
pixels rises much more than a strict two-pixel checker.
See [measurement code](../../scripts/analysis/ar12_taiga/diagonal_energy.py).

| Portrait | Output | Original RMS | Adaptive | Fixed | Limited | Band energy before → limited |
|---|---|---:|---:|---:|---:|---:|
| H3 | Stock | 3.843 | 3.842 | 3.421 | 3.439 | 1.477 → 1.029 |
| H3 | 0106 | 6.936 | 6.934 | 5.588 | 4.849 | 10.061 → 4.376 |
| H3 | 0106 on mean | 4.221 | 4.221 | 3.774 | 3.723 | 2.362 → 1.610 |
| Klein | Stock | 4.261 | 4.177 | 3.103 | 3.186 | 2.740 → 1.382 |
| Klein | 0115 | 3.614 | 3.614 | 2.963 | 2.912 | 2.509 → 1.434 |
| Klein | 0115 on mean | 3.939 | 3.938 | 3.172 | 3.066 | 3.078 → 1.637 |

Check the cost on 37 screened 4KLSDB training crops with
known RGB targets. Use H3 0106 and FLUX.2 0115 as in the
pilots, BF16 raw weights and unit noise with seed 2981.
Both use High readouts, no HFF. H3 has two calls at shift
2/3 and correction 0.77. FLUX.2 uses four calls at shift
1.25 and correction 0.55. Keep full 1024² context, predict
the center 512² and score 384² after byte rounding.
Differences are relative to the original decoder on the
same draws. Uncertainty is one paired standard error.
[Training crop check](../../scripts/analysis/ar12_taiga/detail_validation.py).

| Run | RGB operation | PSNR | Δ dB | Edge ratio | LPIPS | Δ LPIPS | Higher LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|
| 0106 | Original | 31.667 | +0.000 ± 0.000 | 0.935 | 0.03724 | +0.00000 ± 0.00000 | 0/37 |
| 0106 | Adaptive | 31.668 | +0.000 ± 0.000 | 0.935 | 0.03724 | +0.00000 ± 0.00000 | 14/37 |
| 0106 | Fixed | 31.919 | +0.252 ± 0.014 | 0.879 | 0.03931 | +0.00206 ± 0.00047 | 37/37 |
| 0106 | Limited | 31.844 | +0.177 ± 0.026 | 0.906 | 0.04015 | +0.00291 ± 0.00054 | 36/37 |
| 0115 | Original | 37.026 | +0.000 ± 0.000 | 0.965 | 0.01079 | +0.00000 ± 0.00000 | 0/37 |
| 0115 | Adaptive | 37.027 | +0.000 ± 0.000 | 0.965 | 0.01079 | -0.00000 ± 0.00000 | 18/37 |
| 0115 | Fixed | 37.311 | +0.285 ± 0.017 | 0.903 | 0.01290 | +0.00211 ± 0.00037 | 37/37 |
| 0115 | Limited | 37.163 | +0.137 ± 0.022 | 0.930 | 0.01443 | +0.00364 ± 0.00069 | 37/37 |

The two operations that reduce extra grain on H3 also
remove detail on real images. The limited version worsens
AlexNet LPIPS on 73 of 74 image–decoder pairs despite
improving PSNR on the same number of pairs. The stricter
adaptive version leaves the visible grain in place.
Keep the unfiltered deployment. A generated-image user
may prefer less grain on a specific frame. These checks
do not establish that filtering generally improves quality.

### Seed dependence of the input

Test different prompts with matching generator seeds. Use the
same 3 × 3 design with portraits, lettering and fog on a lake
for each generator and size. All 36 input digests are distinct.
Use seeds 404, 7583 and 99281 with the four-step Klein 4B and
six-step H3 sampler in BF16 on CPU. No decoder is involved here.
Subtract a 3 × 3 local average of each normalized native latent
and center each channel across spatial positions. On FLUX.2,
pack each 2 × 2 region into 128 channels before centering.
Compare the resulting fields by cosine. The first column
averages the nine same-seed pairs of different prompts and
the next averages the 18 other different-prompt pairs.

| Generator | Size | Same seed | Other seeds | Difference | Rank |
|---|---:|---:|---:|---:|---:|
| MiniMax-H3-Image | 1024² | 0.6437 | 0.0050 | 0.6387 | 1/36 |
| MiniMax-H3-Image | 2048² | 0.7097 | 0.0022 | 0.7075 | 1/36 |
| FLUX.2 Klein 4B | 1024² | 0.5648 | 0.0014 | 0.5633 | 1/36 |
| FLUX.2 Klein 4B | 2048² | 0.7065 | 0.0022 | 0.7043 | 1/36 |

Both samplers leave substantial common spatial structure at a
given seed. On both sizes and generators, matching the actual
seeds maximizes the difference over 36 possible relative seed
permutations. These are descriptive ranks on three seeds. The
effect is larger at 2048² for these scenes. A decoder can
discard this structure, so this test alone says nothing about
visible errors. The next check compares local color and texture
against stock in matching smooth areas and uses an independent
Taiga noise draw on each image. Inspect the strongest shared
changes, including a second decoder seed and the native mean
control, at the same coordinates.

[Matched design](../../scripts/analysis/ar12_taiga/generated_cross.py) ·
[Spatial measures](../../scripts/analysis/ar12_taiga/seed_imprint.py)

### Larger Klein pilot

Use the same sampler and interim weights as in the first
Klein check, on the four larger canvases. Use no HFF and
decoder seeds 929–932 for High and Medium. Low is direct.
The generator calls are portrait_large (2048 × 2048, seed 404), fog_large (2048 × 1536, seed 99281), textile_large (1152 × 1792, seed 6119), neon_large (1792 × 1152, seed 511).

| Effort | MAE vs stock | MAE on control | Bias | Horizontal edge ratio | Smooth edges | Smooth on control | Peak smooth color |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 0 | 0 | 0 | 1 | 2.73 | 3.08 | 0 |
| 0115 High | 2.59 | 2.59 | 0.90 | 0.917 | 2.26 | 2.37 | 6.26 |
| 0105 Medium | 2.58 | 2.60 | 0.97 | 0.907 | 2.25 | 2.38 | 5.47 |
| 0179 Low | 4.80 | 4.87 | 1.48 | 0.816 | 2.43 | 2.50 | 14.16 |

At 1×, the catchlight, individual lashes, freckles and eyebrow
hairs stay visible on both iterative efforts. Grain is slightly
lower. Their highest smooth-region color deviations in the night
scene are at the roof and small illuminated sign. The fog image
triggers at the sun. Neither location looks like an isolated
new color spot. Low blurs the letters and wet pavement, adds
a rim to the sun and mottles the plain blue wall behind the
man in the check jacket. Part of the cloth pattern is lost.
The second boat on the lake is already in stock.

### Two original photographs from the earlier H3 study

Use the named high-resolution Axis originals for evaluation
only. These aspect-preserving images differ from the 1024²
centered benchmark. Resize to the nearest multiple of 16
per axis with Pillow Lanczos. Use the released tiled H3
posterior mean. Compare the original RGB to the clipped
floating reconstruction without rounding. The earlier
Steppe one-step H3-to-FLUX.2 translator uses HFF 0.9, guidance
1, seed 4 and the Small decoder. The H3 Taiga trials use the
portrait pilot weights and sampler settings with seed 917 and
no HFF. This CPU BF16 check uses the STDev implementations.
It does not reproduce the original ComfyUI environment.
Report PSNR in dB.

| Photo | Width × height | Stock | Steppe | 0106 High | 0112 Medium | 0172 Low |
|---|---|---:|---:|---:|---:|---:|
| human_014 | 816 × 1232 | 37.520 | 34.726 | 38.507 | 38.025 | 36.417 |
| human_014 | 1632 × 2448 | 38.671 | 35.701 | 39.709 | 39.303 | 38.162 |
| human_073 | 896 × 1120 | 27.936 | 28.198 | 28.761 | 28.663 | 27.687 |
| human_073 | 1792 × 2240 | 27.359 | 27.743 | 28.296 | 28.112 | 26.193 |

At the inspected forehead, cheek and buckle I did not see a
large new colored patch on High or Medium. At the smaller
scale, both slightly alter the color and shape of the eye
reflection on human_073. Low introduces conspicuous yellow
edges inside the eye and more distortion of the buckle.
The historic spots are less conspicuous on this rerun of
the original translator. The check covers sensitive subjects
and does not establish a specific bug fix.
The largest smooth color deviation for these High views was
6.53 RGB levels. The corresponding maximum for stock was
5.00. These whole-image peaks include borders and natural
boundaries. Check the original photos directly.

[Photo check](../../scripts/analysis/ar12_taiga/photo_spots.py) ·
[Gallery builder](../../scripts/analysis/ar12_taiga/photo_view.py)


## 2026-12-24 update · Starting noise and texture in the CPU pilot

H3 0106 and Klein 0115 High use the pilot settings above.
Use raw BF16 models on CPU at 1024², no HFF, and the original
generators. Their decoder seeds are 917 plus the scene index.
Use a second decoder draw at 6129 plus the scene index and an
independent generator field at the original seed plus 100003.
See [the tests](../../scripts/analysis/ar12_taiga/generator_noise.py)
and [digest checks](../../scripts/analysis/ar12_taiga/noise_summary.py).

Each row uses the final sampled code, the clipped stock image, and its
clean posterior mean. Project the change from the mean to the sampled
code onto the original initial noise field. Compare the projection
with an independent noise field scaled to the same length. The
last two controls keep just the projected component or neither
component of the change. All altered inputs are diagnostics only.

The correlations use the final code and a noise field after removing a
local 3×3 mean from each. Share is the fraction of the squared
round-trip change explained by the projection, without filtering.
The two coefficients multiply the starting noise in the sampled code
and in the change, respectively.

| Source | Scene | Correlation | Independent | Sample coefficient | Change coefficient | Share |
|---|---|---:|---:|---:|---:|---:|
| H3 | portrait | 0.623 | -0.002 | 0.235 | 0.025 | 1.77% |
| H3 | type | 0.537 | -0.003 | 0.174 | 0.042 | 9.33% |
| H3 | neon | 0.566 | -0.008 | 0.245 | 0.028 | 3.10% |
| H3 | fog | 0.646 | -0.004 | 0.191 | 0.047 | 10.81% |
| Klein | portrait | 0.713 | 0.001 | 0.451 | 0.048 | 2.88% |
| Klein | type | 0.531 | 0.001 | 0.285 | 0.094 | 11.94% |
| Klein | neon | 0.636 | -0.001 | 0.428 | 0.041 | 2.30% |
| Klein | fog | 0.754 | 0.002 | 0.420 | 0.114 | 14.30% |

Texture is the RMS of neighbor differences in the same smooth cells
of each image. The last two columns compare each decode with the
original stock output across all pixels. Use RGB byte levels and
equal image weights. Decoder noise is fixed per scene. The direct
and clean-mean PNGs match the independent decoder noise study by SHA-256.

| High run | Variant | Stock texture | High texture | Stock MAE | High MAE |
|---|---|---:|---:|---:|---:|
| H3 0106 | Original | 1.855 | 2.757 | 0.000 | 5.801 |
| H3 0106 | Remove projection | 1.860 | 2.590 | 3.112 | 6.152 |
| H3 0106 | Remove independent noise | 1.920 | 2.937 | 3.171 | 6.641 |
| H3 0106 | Keep projection only | 1.750 | 2.323 | 4.488 | 5.905 |
| H3 0106 | Clean mean | 1.623 | 1.919 | 3.419 | 4.693 |
| Klein 0115 | Original | 2.512 | 2.142 | 0.000 | 1.952 |
| Klein 0115 | Remove projection | 2.464 | 1.921 | 0.719 | 2.028 |
| Klein 0115 | Remove independent noise | 2.523 | 2.188 | 0.648 | 2.082 |
| Klein 0115 | Keep projection only | 2.712 | 2.463 | 1.527 | 2.172 |
| Klein 0115 | Clean mean | 2.650 | 2.200 | 1.384 | 1.956 |

### Changing decoder noise alone

Keep the generator code fixed. Use the same cells as above.

| Source | First seed | Second seed | Half noise | Zero noise | Halfway to mean with full noise |
|---|---:|---:|---:|---:|---:|
| H3 | 2.757 | 2.761 | 2.734 | 2.727 | 2.267 |
| Klein | 2.142 | 2.147 | 2.126 | 2.120 | 2.117 |

The high-frequency code correlates with the generator's
starting noise across all eight scenes. The part of the
round-trip change in this direction accounts for 1.77% to
14.30% of its energy. Removing this component reduces High
texture in smooth areas on all eight scenes. It also increases
the absolute pixel difference from the original stock decode
on every image. The matching stock decode itself changes.

On H3, the gray background beside the shirt keeps a fine
grain after subtracting the projection. The High texture
on the original portrait is 6.93, versus 6.47 with the
projection removed, 7.19 with an independent perturbation
and 4.22 on the re-encoded mean. In Klein the original High
texture is already lower than stock and the operation further
reduces it. Keep the original generator sample. These small
checks do not identify nonlinear effects of the starting noise.

## 2026-12-24 update · Visual review with the selected decoders

**Klein High and Medium are usable on direct generated codes in
the tested prompts.** I saw no broad color break, broken layout
or new missing strokes in the lettering comparisons. Check for
slightly softer grain in portraits. On H3, allow for more visible
texture, especially in out-of-focus regions and fabric. Use Low
as a preview. In the fog and neon examples it softened thin lines
and introduced slight mottling.

### Inputs and controls

The gallery uses [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
and [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
at their pinned revisions. Both generators ran their own text
encoders and samplers. The four-step Klein path used guidance 1.
The six-step H3 path used its single-image geometry. Keep the
actual normalized sample and, on Klein, the raw BF16 VAE input
from that call. The [input script](../../scripts/analysis/ar12_taiga/generated_inputs.py)
records prompt, seed, software versions and model revision.
These tests used no training updates or checkpoint selection.

| Source | Selected weights | Sampler |
|---|---|---|
| H3 stock | Native Image | Released tiles |
| H3 High | 0188 EMA | Two corrected calls, shift 2/3, correction 0.66, noise 1 |
| H3 Medium | 0194 raw | Single fixed call, noise 1 |
| H3 Low | 0192 EMA | Direct |
| Klein stock | Full FLUX.2 | Native KL decoder |
| FLUX.2 High | 0189 raw | Three corrected calls, shift 5/6, correction 0.4, noise 0.75 |
| FLUX.2 Medium | 0191 raw | Three corrected calls, shift 5/6, correction 0.55, noise 0.3 |
| FLUX.2 Low | 0193 raw | Direct |

The [main comparison](../../scripts/analysis/ar12_taiga/generated_check.py)
has 16 prompts and sizes per source. Crossing three generator
seeds with three prompts at two sizes adds 14 outputs per source
because four were already present. Removing the grain request
adds six more. The [edge study](taiga_inference.md) contributes
four additional 1056² draws per source. This gives 80 distinct
samples across two generators. Re-encoding stock, redrawing
decoder noise and changing tiling reuse these inputs.

### What was visible

- **Klein.** The same strokes on the tea tin, catchlight, fine
  hair and thin wires remained visible in both larger decoders.
  A second boat in fog is already visible in the stock image.
  The smoothed neon and mottled gradients are most noticeable
  in Low. In the 16 main comparisons, using the exact raw VAE
  input changes the High and Medium results by 0.136 and 0.155
  RGB levels MAE. Their differences from stock are about 2.45
  levels on both input paths.
- **H3.** The eye and lettering stay recognizable, while the
  green shirt shows a fine repeating pattern that is weaker
  in stock. High increases the smooth-cell gradient RMS from
  2.03 to 2.90 on the twelve smaller samples and from 2.70 to
  3.97 on the four larger ones. On the six samples used for
  noise interventions the value only falls from 3.215 to
  3.195 at zero decoder noise. It falls to 2.223 when decoding
  a clean native mean of the stock output. A round trip also
  changes the image. It is a diagnostic control.
- **Same generator seed, different prompts.** Inspect the
  strongest same-direction changes in 16² cells. At 2048² the
  H3 color pair centers on (1240, 1608) in the tea tin and
  fog images. At 2× zoom there is no clear common color spot.
  The texture pair at (1816, 1032) shows a fine pattern in
  both the portrait background and fog. The matching clean
  means reduce it. In Klein the strongest shared color pair
  at (984, 1752) and texture pair at (1048, 1464) show little
  change in High. The same-seed statistics can detect a common
  spatial signal even when the effect is hard to see.
- **Prompt change.** Removing the request for soft film grain
  in the H3 portraits reduces the increase over stock at both
  resolutions. At 2048² the mean excess falls from 2.81 to
  1.19 gradient levels. An independent decoder seed gives
  2.81 and 1.18. On Klein, High is smoother than stock under
  both captions. A changed prompt can also change the scene.

Treat these as stress tests. Agreement with stock is a check
for large deviations. A lower difference is not proof of better
quality without a known reference. The main generator suite
does not cover alternate denoisers, adapters or unusual guidance
and scheduler choices.

The tables below come from the [summary tool](../../scripts/analysis/ar12_taiga/generated_summary.py).
The active [reproduction guide](../../docs/pipelines/taiga.md#inspect-native-text-to-image-outputs)
includes archive verification and the controls. Keep the original
record of the pilot above for comparison.

Selected CUDA graphs in BF16. These are observations against a reference decode. There is no RGB target or patch FID for a text prompt.

Compare each direct output with stock from the same sampled latent. The control uses a fresh native posterior mean of the clipped stock image. Reuse decoder seed 917 plus scene index. High and Medium use their packaged noise scales. Low is deterministic. HFF is off.

Average across images in 0–255 levels. Bias averages the absolute channel-mean shifts. Edges × is the horizontal gradient RMS ratio to the matching stock decode. Smooth edges pool both axes within the same flat 16 × 16 cells in the two stock images, on saved PNGs. Peak smooth color is the largest local chromatic shift in a smooth region over all images. Check its location in the gallery. Each block uses its own stock reference.

### FLUX.2 Klein 4B

Noise scales are 0.75 for High and 0.3 for Medium.

16 images at 4 steps each. Mean RMS difference between the normalized sampler output and its re-encoding is 0.285. Stock re-encoding changes RGB by 1.56 MAE.

Using the BF16 raw Klein VAE input instead of the normalized sampler path changes stock RGB by 0.134 MAE.

For Taiga, normalize the raw Klein output with each exported decoder and draw from the same noise. The first column measures the effect of the pipeline's BF16 latent transform. The other columns compare with stock on the corresponding input.

| Effort | Raw vs normalized MAE | Raw vs raw stock MAE | Normalized vs normalized stock MAE |
|---|---:|---:|---:|
| High | 0.136 | 2.453 | 2.452 |
| Medium | 0.155 | 2.452 | 2.452 |
| Low | 0.120 | 5.000 | 5.003 |

#### Near 1 MP · 12 images

| Decoder | MAE | MAE on control | Bias | Edges × | Control × | Smooth edges | Control | Peak smooth color | Scene |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stock | 0 | 0 | 0 | 1 | 1 | 1.86 | 1.95 | 0 | — |
| 0189 High | 2.42 | 2.32 | 0.76 | 0.960 | 0.949 | 1.65 | 1.61 | 6.50 | canopy |
| 0191 Medium | 2.42 | 2.39 | 0.75 | 0.951 | 0.950 | 1.65 | 1.65 | 9.33 | linework |
| 0193 Low | 5.07 | 5.15 | 0.82 | 0.794 | 0.765 | 1.84 | 1.83 | 18.01 | linework |

#### Larger frames · 4 images

| Decoder | MAE | MAE on control | Bias | Edges × | Control × | Smooth edges | Control | Peak smooth color | Scene |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stock | 0 | 0 | 0 | 1 | 1 | 2.74 | 3.08 | 0 | — |
| 0189 High | 2.54 | 2.53 | 0.75 | 0.914 | 0.888 | 2.26 | 2.36 | 6.25 | neon_large |
| 0191 Medium | 2.54 | 2.55 | 0.86 | 0.909 | 0.892 | 2.27 | 2.39 | 5.63 | neon_large |
| 0193 Low | 4.80 | 4.93 | 0.86 | 0.848 | 0.805 | 2.53 | 2.59 | 16.87 | fog_large |

#### Same generator draw with a second decoder seed and with tiling

Change the decoder seed to 6129 plus index on every image. Test 512-pixel cores on the first portrait and the four large images. Graph MAE compares captured and uncaptured optimized output. Tile MAE and max compare tiled and full uncaptured optimized output with matched noise.

| Decoder | Seed MAE | Peak seed MAE | Graph MAE | Tile MAE | Tile max |
|---|---:|---:|---:|---:|---:|
| High | 0.280 | 0.478 | 0.0000 | 0.0809 | 11.704 |
| Medium | 0.174 | 0.323 | 0.0000 | 0.1022 | 15.735 |
| Low | 0.000 | 0.000 | 0.0000 | 0.0001 | 0.996 |

### MiniMax-H3-Image

Noise scales are 1 for High and 1 for Medium.

16 images at 6 steps each. Mean RMS difference between the normalized sampler output and its re-encoding is 0.182. Stock re-encoding changes RGB by 4.24 MAE.

#### Near 1 MP · 12 images

| Decoder | MAE | MAE on control | Bias | Edges × | Control × | Smooth edges | Control | Peak smooth color | Scene |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stock | 0 | 0 | 0 | 1 | 1 | 2.03 | 1.82 | 0 | — |
| 0188 High | 7.75 | 6.55 | 0.84 | 1.051 | 0.959 | 2.90 | 2.07 | 9.44 | masonry |
| 0194 Medium | 7.48 | 6.44 | 0.81 | 0.984 | 0.919 | 2.78 | 2.06 | 9.88 | linework |
| 0192 Low | 9.18 | 8.90 | 0.84 | 0.678 | 0.647 | 2.52 | 1.97 | 21.35 | linework |

#### Larger frames · 4 images

| Decoder | MAE | MAE on control | Bias | Edges × | Control × | Smooth edges | Control | Peak smooth color | Scene |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stock | 0 | 0 | 0 | 1 | 1 | 2.70 | 2.33 | 0 | — |
| 0188 High | 7.07 | 5.98 | 0.65 | 1.076 | 0.944 | 3.97 | 2.77 | 5.69 | neon_large |
| 0194 Medium | 6.87 | 5.93 | 0.78 | 1.007 | 0.910 | 3.78 | 2.78 | 5.53 | neon_large |
| 0192 Low | 8.04 | 7.84 | 0.55 | 0.712 | 0.657 | 3.54 | 2.61 | 7.82 | neon_large |

#### Same generator draw with a second decoder seed and with tiling

Change the decoder seed to 6129 plus index on every image. Test 512-pixel cores on the first portrait and the four large images. Graph MAE compares captured and uncaptured optimized output. Tile MAE and max compare tiled and full uncaptured optimized output with matched noise.

| Decoder | Seed MAE | Peak seed MAE | Graph MAE | Tile MAE | Tile max |
|---|---:|---:|---:|---:|---:|
| High | 3.548 | 6.285 | 0.0000 | 0.2197 | 70.785 |
| Medium | 2.966 | 5.122 | 0.0000 | 0.1838 | 16.996 |
| Low | 0.000 | 0.000 | 0.0000 | 0.0075 | 1.121 |

### Generator seed check

At each size three prompts share the same three generator seeds. Each generator contributes 18 draws, four reused from the first study and 14 additional draws. The decoder uses a different seed on every draw. Compare corresponding spatial locations across different prompts. Subtract the mean similarity over 18 different-seed pairs from the mean over nine matched pairs.

The latent column measures this difference in cosine similarity for high-pass normalized codes. The other columns restrict both prompts to smooth stock regions. Color uses the local RGB deviation from stock after removing its gray and neighborhood means. Texture uses the difference in cell gradient strength. The control repeats each comparison after stock re-encoding. These are spatial associations. Inspect the original images to judge visibility.

| Generator | Side | Effort | Latent | Color | Control color | Texture | Control texture | Peak smooth color | Scene |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| FLUX.2 Klein 4B | 1024 | High | +0.563 | +0.020 | +0.002 | +0.008 | -0.016 | 4.93 | fog |
| FLUX.2 Klein 4B | 1024 | Medium | +0.563 | +0.017 | -0.005 | +0.022 | -0.005 | 5.48 | cross_1024_fog_7583 |
| FLUX.2 Klein 4B | 1024 | Low | +0.563 | +0.150 | +0.119 | +0.064 | -0.005 | 11.17 | fog |
| FLUX.2 Klein 4B | 2048 | High | +0.704 | +0.083 | +0.046 | -0.002 | +0.004 | 6.35 | cross_2048_fog_7583 |
| FLUX.2 Klein 4B | 2048 | Medium | +0.704 | +0.095 | +0.055 | -0.003 | -0.006 | 5.74 | cross_2048_fog_7583 |
| FLUX.2 Klein 4B | 2048 | Low | +0.704 | +0.220 | +0.190 | +0.107 | +0.045 | 14.23 | cross_2048_fog_7583 |
| MiniMax-H3-Image | 1024 | High | +0.639 | +0.165 | +0.086 | +0.099 | +0.069 | 6.37 | cross_1024_portrait_7583 |
| MiniMax-H3-Image | 1024 | Medium | +0.639 | +0.178 | +0.093 | +0.092 | +0.055 | 5.92 | cross_1024_portrait_7583 |
| MiniMax-H3-Image | 1024 | Low | +0.639 | +0.188 | +0.108 | +0.055 | +0.049 | 10.13 | cross_1024_portrait_7583 |
| MiniMax-H3-Image | 2048 | High | +0.708 | +0.225 | +0.112 | +0.096 | +0.049 | 6.90 | cross_2048_portrait_7583 |
| MiniMax-H3-Image | 2048 | Medium | +0.708 | +0.242 | +0.116 | +0.092 | +0.052 | 6.57 | cross_2048_portrait_7583 |
| MiniMax-H3-Image | 2048 | Low | +0.708 | +0.191 | +0.125 | +0.092 | +0.079 | 9.92 | cross_2048_portrait_7583 |

### Strongest changes shared by two prompts

Split each image into 16 × 16 cells. Keep cells smooth in both stock versions for both prompts. For color, maximize the smaller of two signed channel differences in local color error, in the same direction. For texture, use the smaller increase in edge RMS. Maximize over positions, then average the peaks over nine pairs with matching seeds and 18 with different seeds. Values are in RGB levels. Rank compares the difference of means with 36 relative seed relabelings.

The last columns follow the single strongest same-seed pair and the same coordinates under each intervention. Report the smaller of the two changes in the original direction. Low has no second noise draw. The gallery links the two prompts and preserves their pixel positions.

| Generator | Size | Effort | Change | Same | Other | Rank | Strongest | Re-encode | Redraw | Seed | Center x, y |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| FLUX.2 Klein 4B | 1024 | High | Chroma | 1.16 | 1.12 | 10/36 | 1.76 | 1.81 | 1.79 | 99281 | 1016, 760 |
| FLUX.2 Klein 4B | 1024 | High | Texture | 0.06 | 0.06 | 16/36 | 0.13 | 0.08 | 0.15 | 7583 | 1016, 8 |
| FLUX.2 Klein 4B | 1024 | Medium | Chroma | 1.22 | 1.13 | 5/36 | 1.72 | 1.23 | 1.51 | 99281 | 216, 552 |
| FLUX.2 Klein 4B | 1024 | Medium | Texture | 0.05 | 0.06 | 25/36 | 0.17 | 0.09 | 0.14 | 7583 | 1016, 8 |
| FLUX.2 Klein 4B | 1024 | Low | Chroma | 3.80 | 3.17 | 1/36 | 5.55 | 7.47 | — | 99281 | 1016, 1016 |
| FLUX.2 Klein 4B | 1024 | Low | Texture | 0.35 | 0.34 | 10/36 | 0.56 | 0.56 | — | 99281 | 24, 904 |
| FLUX.2 Klein 4B | 2048 | High | Chroma | 1.02 | 1.06 | 25/36 | 1.20 | 0.94 | 1.16 | 404 | 984, 1752 |
| FLUX.2 Klein 4B | 2048 | High | Texture | 0.01 | 0.01 | 6/36 | 0.08 | -0.14 | 0.07 | 7583 | 1048, 1464 |
| FLUX.2 Klein 4B | 2048 | Medium | Chroma | 1.14 | 1.18 | 22/36 | 1.35 | 1.09 | 1.33 | 404 | 8, 1160 |
| FLUX.2 Klein 4B | 2048 | Medium | Texture | 0.02 | 0.01 | 4/36 | 0.08 | -0.03 | 0.07 | 7583 | 1048, 1464 |
| FLUX.2 Klein 4B | 2048 | Low | Chroma | 3.61 | 3.21 | 4/36 | 5.61 | 4.70 | — | 404 | 8, 1704 |
| FLUX.2 Klein 4B | 2048 | Low | Texture | 0.47 | 0.43 | 6/36 | 0.65 | 0.82 | — | 7583 | 1032, 984 |
| MiniMax-H3-Image | 1024 | High | Chroma | 1.94 | 1.70 | 1/36 | 2.52 | 1.77 | 2.48 | 99281 | 104, 776 |
| MiniMax-H3-Image | 1024 | High | Texture | 2.18 | 2.20 | 19/36 | 4.18 | 2.00 | 4.15 | 404 | 744, 968 |
| MiniMax-H3-Image | 1024 | Medium | Chroma | 2.04 | 1.70 | 1/36 | 2.46 | 1.54 | 2.29 | 7583 | 392, 584 |
| MiniMax-H3-Image | 1024 | Medium | Texture | 1.83 | 1.89 | 22/36 | 2.86 | 0.87 | 2.60 | 404 | 968, 968 |
| MiniMax-H3-Image | 1024 | Low | Chroma | 2.92 | 2.62 | 5/36 | 4.07 | 2.59 | — | 99281 | 392, 584 |
| MiniMax-H3-Image | 1024 | Low | Texture | 1.23 | 1.27 | 22/36 | 1.81 | 0.45 | — | 404 | 968, 968 |
| MiniMax-H3-Image | 2048 | High | Chroma | 2.16 | 2.05 | 7/36 | 2.98 | 1.94 | 3.46 | 7583 | 1240, 1608 |
| MiniMax-H3-Image | 2048 | High | Texture | 2.70 | 2.79 | 26/36 | 4.80 | 1.57 | 4.56 | 404 | 1816, 1032 |
| MiniMax-H3-Image | 2048 | Medium | Chroma | 2.19 | 2.00 | 2/36 | 3.14 | 2.30 | 3.30 | 7583 | 1240, 1608 |
| MiniMax-H3-Image | 2048 | Medium | Texture | 2.16 | 2.44 | 35/36 | 3.76 | 1.42 | 3.89 | 404 | 1816, 1032 |
| MiniMax-H3-Image | 2048 | Low | Chroma | 2.76 | 2.60 | 7/36 | 3.06 | 2.58 | — | 404 | 1624, 1480 |
| MiniMax-H3-Image | 2048 | Low | Texture | 1.71 | 2.00 | 35/36 | 2.85 | 0.99 | — | 404 | 1848, 1544 |

### Does the request for grain matter?

Repeat the portrait after removing only the words “soft film grain” from the final sentence. Use the same three generator seeds and the same Taiga seeds within each pair. A different caption can change pose or lighting. Compare each reconstruction against its own stock frame. Do not subtract pixels across prompts.

Average within each size over three scenes. Measure the RMS of RGB first differences along both axes inside 16 × 16 cells that are smooth for both native views of the same image. Each Δ is Taiga minus the corresponding stock value in 0–255 levels. The next Δ uses independent decoder noise on the original generated code. The last Δ uses the native mean of the re-encoded stock image with the first decoder seed.

| Generator | Side | Grain requested | Effort | Stock | Taiga | Δ | Redraw Δ | Control Δ |
|---|---:|---|---|---:|---:|---:|---:|---:|
| FLUX.2 Klein 4B | 1024 | Yes | High | 4.37 | 3.72 | -0.65 | -0.65 | -0.59 |
| FLUX.2 Klein 4B | 1024 | Yes | Medium | 4.37 | 3.64 | -0.74 | -0.73 | -0.66 |
| FLUX.2 Klein 4B | 1024 | Yes | Low | 4.37 | 4.06 | -0.32 | — | -0.40 |
| FLUX.2 Klein 4B | 1024 | No | High | 2.59 | 2.08 | -0.50 | -0.50 | -1.17 |
| FLUX.2 Klein 4B | 1024 | No | Medium | 2.59 | 2.04 | -0.54 | -0.54 | -1.13 |
| FLUX.2 Klein 4B | 1024 | No | Low | 2.59 | 2.29 | -0.30 | — | -0.90 |
| FLUX.2 Klein 4B | 2048 | Yes | High | 5.96 | 4.60 | -1.36 | -1.35 | -0.80 |
| FLUX.2 Klein 4B | 2048 | Yes | Medium | 5.96 | 4.75 | -1.21 | -1.21 | -0.89 |
| FLUX.2 Klein 4B | 2048 | Yes | Low | 5.96 | 5.75 | -0.21 | — | -0.28 |
| FLUX.2 Klein 4B | 2048 | No | High | 3.09 | 2.09 | -1.00 | -1.01 | -1.58 |
| FLUX.2 Klein 4B | 2048 | No | Medium | 3.09 | 2.11 | -0.98 | -0.98 | -1.53 |
| FLUX.2 Klein 4B | 2048 | No | Low | 3.09 | 2.37 | -0.73 | — | -1.37 |
| MiniMax-H3-Image | 1024 | Yes | High | 3.05 | 5.16 | +2.11 | +2.11 | +0.78 |
| MiniMax-H3-Image | 1024 | Yes | Medium | 3.05 | 4.95 | +1.89 | +1.90 | +0.77 |
| MiniMax-H3-Image | 1024 | Yes | Low | 3.05 | 4.53 | +1.48 | — | +0.54 |
| MiniMax-H3-Image | 1024 | No | High | 2.04 | 2.69 | +0.64 | +0.64 | +0.16 |
| MiniMax-H3-Image | 1024 | No | Medium | 2.04 | 2.61 | +0.56 | +0.57 | +0.16 |
| MiniMax-H3-Image | 1024 | No | Low | 2.04 | 2.41 | +0.36 | — | +0.03 |
| MiniMax-H3-Image | 2048 | Yes | High | 4.31 | 7.12 | +2.81 | +2.81 | +1.24 |
| MiniMax-H3-Image | 2048 | Yes | Medium | 4.31 | 6.74 | +2.42 | +2.43 | +1.16 |
| MiniMax-H3-Image | 2048 | Yes | Low | 4.31 | 6.37 | +2.06 | — | +0.88 |
| MiniMax-H3-Image | 2048 | No | High | 2.57 | 3.76 | +1.19 | +1.18 | +0.41 |
| MiniMax-H3-Image | 2048 | No | Medium | 2.57 | 3.54 | +0.97 | +0.97 | +0.39 |
| MiniMax-H3-Image | 2048 | No | Low | 2.57 | 3.37 | +0.80 | — | +0.29 |

### How much texture comes from the generator's starting noise?

Each row uses the final sampled code, the clipped stock image, and its
clean posterior mean. Project the change from the mean to the sampled
code onto the original initial noise field. Compare the projection
with an independent noise field scaled to the same length. The
last two controls keep just the projected component or neither
component of the change. All altered inputs are diagnostics only.

The correlations use the final code and a noise field after removing a
local 3×3 mean from each. Share is the fraction of the squared
round-trip change explained by the projection, without filtering.
The two coefficients multiply the starting noise in the sampled code
and in the change, respectively.

| Source | Scene | Correlation | Independent | Sample coefficient | Change coefficient | Share |
|---|---|---:|---:|---:|---:|---:|
| H3 | portrait | 0.623 | -0.002 | 0.235 | 0.025 | 1.75% |
| H3 | type | 0.537 | -0.003 | 0.174 | 0.043 | 9.01% |
| H3 | neon | 0.566 | -0.008 | 0.245 | 0.029 | 3.16% |
| H3 | fog | 0.646 | -0.004 | 0.191 | 0.048 | 9.00% |
| H3 | portrait_large | 0.693 | -0.001 | 0.229 | 0.025 | 2.32% |
| H3 | fog_large | 0.662 | -0.001 | 0.194 | 0.055 | 8.20% |
| Klein | portrait | 0.713 | 0.001 | 0.451 | 0.048 | 2.90% |
| Klein | type | 0.531 | 0.001 | 0.285 | 0.094 | 12.02% |
| Klein | neon | 0.636 | -0.001 | 0.428 | 0.041 | 2.30% |
| Klein | fog | 0.754 | 0.002 | 0.420 | 0.114 | 14.24% |
| Klein | portrait_large | 0.757 | 0.001 | 0.438 | 0.004 | 0.02% |
| Klein | fog_large | 0.755 | -0.000 | 0.440 | 0.091 | 9.48% |

Texture is the RMS of neighbor differences in the same smooth cells
of each image. The last two columns compare each decode with the
original stock output across all pixels. Use RGB byte levels and
equal image weights. Decoder noise is fixed per scene. The direct
and clean-mean PNGs match the independent decoder noise study by SHA-256.

| High run | Variant | Stock texture | High texture | Stock MAE | High MAE |
|---|---|---:|---:|---:|---:|
| H3 0188 | Original | 2.150 | 3.215 | 0.000 | 5.246 |
| H3 0188 | Remove projection | 2.157 | 3.001 | 2.855 | 5.556 |
| H3 0188 | Remove independent noise | 2.211 | 3.438 | 2.900 | 6.073 |
| H3 0188 | Keep projection only | 1.995 | 2.720 | 4.013 | 5.359 |
| H3 0188 | Clean mean | 1.872 | 2.223 | 2.982 | 4.182 |
| Klein 0189 | Original | 2.778 | 2.298 | 0.000 | 1.965 |
| Klein 0189 | Remove projection | 2.736 | 2.118 | 0.595 | 1.993 |
| Klein 0189 | Remove independent noise | 2.786 | 2.337 | 0.520 | 2.075 |
| Klein 0189 | Keep projection only | 2.966 | 2.636 | 1.455 | 2.139 |
| Klein 0189 | Clean mean | 2.915 | 2.422 | 1.346 | 1.929 |

#### Changing decoder noise alone

Keep the generator code fixed. Use the same cells as above.

| Source | First seed | Second seed | Half noise | Zero noise | Halfway to mean with full noise |
|---|---:|---:|---:|---:|---:|
| H3 | 3.215 | 3.216 | 3.200 | 3.195 | 2.640 |
| Klein | 2.298 | 2.300 | 2.287 | 2.283 | 2.303 |

## 2026-12-24 update · Where full and tiled generated samples differ

**Klein.** Across the nine inputs, all three efforts and three
tile configurations, the largest single-channel difference is
15.735 levels on the textile. The largest 16² absolute mean
difference over all these comparisons is 0.959 levels.

**H3.** On High with 512-pixel centers, 590 of 16,977,920 pixels
change by more than 16 levels in any channel. At 384 pixels the
count rises to 675. The peak occurs at the same coordinate
(523, 1148) on a fine thread in both cases. The closest join is
11 pixels away at 512 and three pixels away at 384. In a close
visual inspection I could see an isolated change in the check
pattern, with no continuous line along the join. On the amplified
residual, scattered points follow the fine texture. With host
state, the largest change moves to fog, 148 pixels from a join.

The affected pixel rate is higher close to the join in some
H3 High tests. Join location is also associated with image
content. The mean error close to the join falls just below the
interior mean with 384-pixel cores. Neither aggregate proves that
the implementation is perfectly seam-free. Keep the peak checks
as well as the average. For H3 Medium the largest block error is
2.343 levels and the single-channel peak reaches 24.467.

[Reproduce the comparison](../../scripts/analysis/ar12_taiga/generated_tiles.py)
and open `tile_crops.html` alongside the dashboard. Select any
of the 162 comparisons, show the peak and check both internal
tile joins. The diagnostic residual is amplified eightfold.


Each of nine draws per generator supplies a fixed normalized latent. Compare optimized eager BF16 tiled output against the corresponding full-frame decode with identical decoder noise. Use one 1024² portrait, the four larger frames and the four 1056² draws with masked partial windows. Each decoder receives the same image codes. HFF is off. Clip RGB to the unit interval before differencing. All differences are in 8-bit levels before rounding.

Use the deployment samplers. H3 High is 0188 EMA, two calls, shift 2/3, correction 0.66, unit noise. Medium is 0194 raw, one call and unit noise. Low is 0192 EMA. FLUX.2 High is 0189 raw, Medium is 0191 raw, both three calls at shift 5/6 with correction 0.40 and 0.55 and noise 0.75 and 0.3. Low is 0193 raw. Both Low decoders are deterministic. Host state uses two blocks between pinned transfers on the stochastic models. Reuse the CUDA noise field for this test.

Join measures the mean absolute change in the signed residual across every internal join. All uses all neighboring pairs along both axes. Near covers eight pixels on each side of a join, counting intersections once. Away covers the rest. Average errors within each image, then average the nine images equally. Count a pixel once if any channel changes by more than 16. Rates use pooled pixel counts per million in the indicated region.

| Generator | Effort | State | Core | MAE | Join / all | Near / away MAE | Pixels >16 | Near / away per million |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image | High | device | 512 | 0.2016 | 0.3197 / 0.2737 | 0.2347 / 0.1996 | 590 / 16,977,920 | 45.72 / 34.17 |
| MiniMax-H3-Image | High | host | 512 | 0.2336 | 0.3578 / 0.3128 | 0.2665 / 0.2316 | 761 / 16,977,920 | 48.07 / 44.65 |
| MiniMax-H3-Image | High | device | 384 | 0.2244 | 0.2971 / 0.3020 | 0.2221 / 0.2245 | 675 / 16,977,920 | 70.96 / 37.54 |
| MiniMax-H3-Image | Medium | device | 512 | 0.1679 | 0.2688 / 0.2251 | 0.1966 / 0.1661 | 11 / 16,977,920 | 0.00 / 0.68 |
| MiniMax-H3-Image | Medium | host | 512 | 0.1967 | 0.3024 / 0.2579 | 0.2233 / 0.1951 | 15 / 16,977,920 | 1.17 / 0.87 |
| MiniMax-H3-Image | Medium | device | 384 | 0.1858 | 0.2557 / 0.2461 | 0.1858 / 0.1858 | 6 / 16,977,920 | 0.00 / 0.38 |
| MiniMax-H3-Image | Low | device | 512 | 0.0045 | 0.0098 / 0.0076 | 0.0052 / 0.0044 | 0 / 16,977,920 | 0.00 / 0.00 |
| MiniMax-H3-Image | Low | host | 512 | 0.0045 | 0.0098 / 0.0076 | 0.0052 / 0.0044 | 0 / 16,977,920 | 0.00 / 0.00 |
| MiniMax-H3-Image | Low | device | 384 | 0.0070 | 0.0120 / 0.0112 | 0.0069 / 0.0070 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | High | device | 512 | 0.0730 | 0.1086 / 0.1077 | 0.0743 / 0.0730 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | High | host | 512 | 0.0786 | 0.1163 / 0.1149 | 0.0798 / 0.0785 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | High | device | 384 | 0.0726 | 0.1165 / 0.1072 | 0.0780 / 0.0722 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | Medium | device | 512 | 0.0898 | 0.1266 / 0.1271 | 0.0900 / 0.0897 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | Medium | host | 512 | 0.0997 | 0.1387 / 0.1398 | 0.1001 / 0.0997 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | Medium | device | 384 | 0.0988 | 0.1497 / 0.1387 | 0.1058 / 0.0983 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | Low | device | 512 | 0.0001 | 0.0002 / 0.0002 | 0.0001 / 0.0001 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | Low | host | 512 | 0.0001 | 0.0002 / 0.0002 | 0.0001 / 0.0001 | 0 / 16,977,920 | 0.00 / 0.00 |
| FLUX.2 Klein 4B | Low | device | 384 | 0.0001 | 0.0003 / 0.0003 | 0.0002 / 0.0001 | 0 / 16,977,920 | 0.00 / 0.00 |

### Peak changes

Coordinates start at zero. A distance of zero means a pixel on either side of a join. The final column is the largest mean absolute error of a 16 × 16 RGB block across all nine images, with stride eight. It can occur in another image. Peaks help locate changes for inspection. They do not establish perceptual severity or a cause.

| Decoder | State | Core | Scene | Peak | x, y | Distance to join | Worst block MAE |
|---|---|---:|---|---:|---|---:|---:|
| MiniMax-H3-Image High | device | 512 | textile_large | 70.785 | 523, 1148 | 11 | 3.949 |
| MiniMax-H3-Image High | host | 512 | fog_large | 65.991 | 875, 1338 | 148 | 3.375 |
| MiniMax-H3-Image High | device | 384 | textile_large | 63.999 | 523, 1148 | 3 | 3.848 |
| MiniMax-H3-Image Medium | device | 512 | border_linework | 21.541 | 1036, 809 | 12 | 2.259 |
| MiniMax-H3-Image Medium | host | 512 | border_linework | 22.661 | 53, 835 | 188 | 2.343 |
| MiniMax-H3-Image Medium | device | 384 | border_linework | 24.467 | 495, 801 | 33 | 2.071 |
| MiniMax-H3-Image Low | device | 512 | border_linework | 1.992 | 613, 1043 | 19 | 0.290 |
| MiniMax-H3-Image Low | host | 512 | border_linework | 1.992 | 613, 1043 | 19 | 0.290 |
| MiniMax-H3-Image Low | device | 384 | border_linework | 2.490 | 610, 930 | 157 | 0.352 |
| FLUX.2 Klein 4B High | device | 512 | textile_large | 11.704 | 869, 535 | 23 | 0.659 |
| FLUX.2 Klein 4B High | host | 512 | textile_large | 10.459 | 869, 534 | 22 | 0.740 |
| FLUX.2 Klein 4B High | device | 384 | textile_large | 10.848 | 400, 1171 | 16 | 0.658 |
| FLUX.2 Klein 4B Medium | device | 512 | textile_large | 15.735 | 369, 551 | 39 | 0.925 |
| FLUX.2 Klein 4B Medium | host | 512 | textile_large | 14.568 | 417, 614 | 94 | 0.959 |
| FLUX.2 Klein 4B Medium | device | 384 | textile_large | 13.696 | 371, 1318 | 12 | 0.914 |
| FLUX.2 Klein 4B Low | device | 512 | portrait_large | 0.996 | 898, 101 | 125 | 0.087 |
| FLUX.2 Klein 4B Low | host | 512 | portrait_large | 0.996 | 898, 101 | 125 | 0.087 |
| FLUX.2 Klein 4B Low | device | 384 | portrait | 0.996 | 736, 75 | 31 | 0.087 |

## 2026-12-24 update · Precision at a sensitive pixel in a tile

Reuse two directly generated images per source from the tile study. Textile is 1152 × 1792 pixels and linework is 1056². Mask the partial attention windows. Each GPU test keeps the same deployed BF16 weight file and identical CUDA noise. Compare the optimized BF16 implementation with standard PyTorch at three precisions. FP16 and FP32 cast the same weights before computation. TF32 is disabled. These rows test arithmetic on RTX 5090. They do not measure throughput or fidelity to an original image.

Use H3 High 0188 EMA at two calls, shift 2/3, correction 0.66 and unit noise, and H3 Medium 0194 raw at one fixed call with unit noise. FLUX.2 High 0189 and Medium 0191 are raw at three calls, shift 5/6 with correction 0.4 and 0.55 and noise 0.75 and 0.3 respectively. No HFF. Keep the same seeds as in the generator gallery.

All differences use clipped RGB in 8-bit levels before rounding. Compare each tiled image to its own full frame. Peak takes the largest absolute channel change. The anchor is the original optimized BF16 peak pixel with 512-pixel cores. Reuse the same anchor for every configuration in a group. The last column compares the two full frames, using optimized BF16 as reference.

### H3 High

**Textile** uses seed 931. The anchor at (523, 1148) is 11 px from a join at 512 px and 244 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.295769 | 70.7849 | 70.7849 | 183 | 0.00000 |
| Optimized BF16 | 768 | 0.296182 | 60.5127 | 57.6489 | 221 | 0.00000 |
| BF16 | 512 | 0.304556 | 59.7656 | 6.7236 | 227 | 0.31276 |
| BF16 | 768 | 0.305198 | 49.3066 | 3.7354 | 269 | 0.31276 |
| FP16 | 512 | 0.038414 | 4.7159 | 1.1984 | 0 | 0.59714 |
| FP16 | 768 | 0.038570 | 8.0933 | 2.8171 | 0 | 0.59714 |
| FP32 | 512 | 0.000039 | 0.0107 | 0.0007 | 0 | 0.59195 |
| FP32 | 768 | 0.000034 | 0.0045 | 0.0007 | 0 | 0.59195 |

**Linework** uses seed 923. The anchor at (1010, 1049) is 13 px from a join at 512 px and 242 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.389716 | 37.7271 | 37.7271 | 256 | 0.00000 |
| Optimized BF16 | 768 | 0.313943 | 54.5361 | 17.4316 | 188 | 0.00000 |
| BF16 | 512 | 0.404897 | 87.6562 | 16.6534 | 329 | 0.42045 |
| BF16 | 768 | 0.323260 | 41.9604 | 10.0543 | 177 | 0.42045 |
| FP16 | 512 | 0.050327 | 6.0408 | 2.5525 | 0 | 0.80308 |
| FP16 | 768 | 0.040742 | 5.4785 | 1.5564 | 0 | 0.80308 |
| FP32 | 512 | 0.000038 | 0.0066 | 0.0012 | 0 | 0.79678 |
| FP32 | 768 | 0.000039 | 0.0041 | 0.0000 | 0 | 0.79678 |


### H3 Medium

**Textile** uses seed 931. The anchor at (779, 1132) is 108 px from a join at 512 px and 11 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.259503 | 16.9958 | 16.9958 | 2 | 0.00000 |
| Optimized BF16 | 768 | 0.260401 | 17.1204 | 14.8792 | 1 | 0.00000 |
| BF16 | 512 | 0.262998 | 15.1904 | 5.8521 | 0 | 0.25744 |
| BF16 | 768 | 0.263527 | 13.8831 | 5.3540 | 0 | 0.25744 |
| FP16 | 512 | 0.033155 | 2.3969 | 0.5603 | 0 | 0.46809 |
| FP16 | 768 | 0.033293 | 2.4280 | 0.3424 | 0 | 0.46809 |
| FP32 | 512 | 0.000032 | 0.0021 | 0.0001 | 0 | 0.46352 |
| FP32 | 768 | 0.000025 | 0.0015 | 0.0009 | 0 | 0.46352 |

**Linework** uses seed 923. The anchor at (1036, 809) is 12 px from a join at 512 px and 41 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.291788 | 21.5405 | 21.5405 | 9 | 0.00000 |
| Optimized BF16 | 768 | 0.176111 | 16.3110 | 2.8638 | 1 | 0.00000 |
| BF16 | 512 | 0.294107 | 24.5988 | 4.8560 | 5 | 0.32087 |
| BF16 | 768 | 0.177564 | 17.4316 | 8.0933 | 5 | 0.32087 |
| FP16 | 512 | 0.037755 | 2.2412 | 0.1245 | 0 | 0.63723 |
| FP16 | 768 | 0.023492 | 2.1167 | 0.9650 | 0 | 0.63723 |
| FP32 | 512 | 0.000030 | 0.0033 | 0.0006 | 0 | 0.62985 |
| FP32 | 768 | 0.000031 | 0.0026 | 0.0009 | 0 | 0.62985 |


### FLUX.2 High

**Textile** uses seed 931. The anchor at (869, 535) is 23 px from a join at 512 px and 101 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.124533 | 11.7041 | 11.7041 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.122814 | 10.9570 | 1.9922 | 0 | 0.00000 |
| BF16 | 512 | 0.128785 | 10.5368 | 3.2373 | 0 | 0.12957 |
| BF16 | 768 | 0.126437 | 19.6729 | 2.9883 | 1 | 0.12957 |
| FP16 | 512 | 0.016203 | 1.6809 | 0.0311 | 0 | 0.20839 |
| FP16 | 768 | 0.015922 | 1.1206 | 0.1245 | 0 | 0.20839 |
| FP32 | 512 | 0.000021 | 0.0036 | 0.0005 | 0 | 0.20972 |
| FP32 | 768 | 0.000012 | 0.0010 | 0.0000 | 0 | 0.20972 |

**Linework** uses seed 923. The anchor at (950, 83) is 73 px from a join at 512 px and 182 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.047638 | 4.5680 | 4.5680 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.047552 | 4.4980 | 4.4980 | 0 | 0.00000 |
| BF16 | 512 | 0.050813 | 5.1672 | 0.4358 | 0 | 0.05755 |
| BF16 | 768 | 0.050587 | 4.9805 | 1.3074 | 0 | 0.05755 |
| FP16 | 512 | 0.006075 | 0.6226 | 0.0642 | 0 | 0.13630 |
| FP16 | 768 | 0.006005 | 0.6469 | 0.2432 | 0 | 0.13630 |
| FP32 | 512 | 0.000006 | 0.0003 | 0.0001 | 0 | 0.14123 |
| FP32 | 768 | 0.000006 | 0.0003 | 0.0001 | 0 | 0.14123 |


### FLUX.2 Medium

**Textile** uses seed 931. The anchor at (369, 551) is 39 px from a join at 512 px and 216 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.163703 | 15.7352 | 15.7352 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.163877 | 11.8909 | 2.2879 | 0 | 0.00000 |
| BF16 | 512 | 0.168278 | 12.7625 | 6.9727 | 0 | 0.16869 |
| BF16 | 768 | 0.168636 | 19.1748 | 5.9766 | 2 | 0.16869 |
| FP16 | 512 | 0.021502 | 2.0544 | 0.5603 | 0 | 0.23547 |
| FP16 | 768 | 0.021570 | 1.6673 | 0.0389 | 0 | 0.23547 |
| FP32 | 512 | 0.000023 | 0.0022 | 0.0002 | 0 | 0.23490 |
| FP32 | 768 | 0.000021 | 0.0030 | 0.0010 | 0 | 0.23490 |

**Linework** uses seed 923. The anchor at (962, 253) is 61 px from a join at 512 px and 194 px away at 768 px.

| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |
|---|---:|---:|---:|---:|---:|---:|
| Optimized BF16 | 512 | 0.051223 | 6.7236 | 6.7236 | 0 | 0.00000 |
| Optimized BF16 | 768 | 0.048501 | 5.7275 | 4.9805 | 0 | 0.00000 |
| BF16 | 512 | 0.052964 | 6.4746 | 1.7432 | 0 | 0.05620 |
| BF16 | 768 | 0.050399 | 6.6614 | 4.7314 | 0 | 0.05620 |
| FP16 | 512 | 0.006452 | 0.7471 | 0.1556 | 0 | 0.12717 |
| FP16 | 768 | 0.006147 | 0.5603 | 0.1245 | 0 | 0.12717 |
| FP32 | 512 | 0.000007 | 0.0004 | 0.0001 | 0 | 0.13209 |
| FP32 | 768 | 0.000007 | 0.0004 | 0.0001 | 0 | 0.13209 |

Changing only the core from 512 to 768 pixels leaves a
57.65-level error at the same H3 High textile location.
Switching to standard BF16 changes which pixels have the
largest differences, with peaks of 59.77 and 49.31 levels.
Using the same stored weights in FP16 reduces those peaks
to 4.72 and 8.09. FP32 reduces them to 0.0107 and 0.0045.
This is consistent with numerical sensitivity of the
reconstruction. The magnitude at the original pixel does
not require a visible seam or missing spatial context.

For a suspicious difference, compare full and tiled
reconstructions again in FP32 with the same noise field.
All FP16 checks here stayed below 8.10 levels. They changed
the full frames too, so this comparison does not establish
a new quality or latency operating point. Keep the optimized
BF16 path for the published results. This measurement is
separate from the grain visible on some full-frame H3 outputs.
