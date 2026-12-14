# AR10 · A local 8× VAE for transparent layers and photographs

**2026-12-13 · [Experiment log](../../research/ar10_rgba/log.md) · [Evaluation protocol](../../research/ar10_rgba/instruction.md)**

**[Seven-round summary and training recipe](#2026-12-14--ar10-summary-after-seven-rounds)**
· **Finished 2026-12-14** · [Production handoff](../../research/ar10_rgba/handoff.md) · [All measured runs](ar10_rgba.csv)

Use RGB 0133 and an independent grayscale copy for alpha. 0042
preserves detail best among the two finalists. 0041 leads the
five-minute layer-generation screen.

## First comparison

An independent opacity branch protected opaque photos and made
the matte invariant to the color hidden under it. A shared path
learned lettering and thin strokes more quickly. Both designs have
room to improve the edges. At the end of the first comparison,
Ming still led on transparent reconstruction and generation.

Use [AR09 0133](ar09_vae.md#2026-12-13--choosing-a-reference-for-a-larger-pretrain)
as the finished local RGB reference and
[Ming / Qwen-Image-Layered](ming_image_vae_check.md) as the external
RGBA reference. The four candidates each started from the original
KVAE-2D-3.0 with the AR09 local conversion, before the two hours of
RGB tuning that produced 0133. Every trial kept both RGB halves
trainable and used KL on every latent channel. All additions were
local. The original nonlocal KVAE encoder supplied a training-only
alignment target on opaque examples.

### What changes when the channels are shared?

One 30-minute fine-tune per arm on an RTX 5090. The photo column
uses the unchanged 1024² Axis v1 1k patch FID. Composite FID uses
1,024 held-out native layers, each rendered in two 256² views over
four backgrounds for 8,192 patches. These are separate distributions.
Use raw bf16 weights, deterministic posterior means, rounded RGBA
bytes and no HFF. Smaller values are better in every quality column
below. The last column is mean batch-one 1024² decoder time.

| Model | Channels | Photo patch FID | Composite FID | Composite LPIPS | Alpha MAE | Edge MAE | Decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0133 with supplied source alpha | 32 + external | .3076 | 1.3645 | .00176 | 0 | 0 | 89.65 |
| Ming | 16 | 3.5760 | 2.7883 | .01169 | .00797 | .04478 | 142.70 |
| 0000 shared | 32 | .4830 | 8.9462 | .03063 | .01091 | .07780 | 82.86 |
| 0001 split | 32 + 1 | .3654 | 16.8569 | .09056 | .02134 | .18979 | 88.15 |
| 0002 split | 32 + 4 | .3603 | 9.9117 | .04763 | .01279 | .10828 | 90.15 |
| 0003 shared | 36 | .3951 | 7.8524 | .02848 | .01070 | .07821 | 97.27 |

In the equal-width comparison, 0003 lowered composite FID by 2.059
against 0002. Its lead survived omission of every balanced group
of 64 subjects. At 8,192 updates the same pair scored 7.485 and
11.847. On 34 AIM transparent objects, the split path had lower
matte MAE, .02249 versus .02533. These objects have a trusted
matte with uncertain foreground color. They do not enter the native
composite score. [Sample and uncertainty details](../../research/ar10_rgba/log.md#round-1--how-should-the-vae-carry-alpha--2026-12-13).

### Which errors are visible?

On 0002, transitions occupy **9.39% of native pixels and account for
94.4% of black/white composite MSE**. Perfect opacity would leave
2.7% of the current error on those edges. Inside nearly constant,
partially transparent regions away from edges, pixel-weighted alpha
MAE was .0115 for 0002 and .0806 for Ming. This last mask excludes
transitions, unlike the broader per-subject soft-interior benchmark.
See the [continuous error identity](../../research/ar10_rgba/log.md#color-versus-opacity)
for how color and opacity were separated.

Changing a fully transparent pixel's RGB leaves its render unchanged
but can change the encoded representation. The cache uses RGB 128
at zero opacity. Restore the actual invisible bytes from the original
files in 128 native detail crops, keeping every visible pixel fixed.
The resulting mean absolute opacity errors are as follows.

| Model | Gray hidden RGB | Original hidden RGB | Change |
|---|---:|---:|---:|
| Ming | .01283 | .01348 | +.00065 |
| 0000 shared | .01662 | .03158 | +.01496 |
| 0002 split | .01775 | .01775 | 0 |
| 0003 shared | .01640 | .02739 | +.01099 |

The split path still lets RGB neighbors influence color at a visible
edge. A canonical fill upstream can make this input case reproducible.
Generated latents can leave the training distribution, so also check
[response to imperfect codes](../../research/ar10_rgba/learnability/README.md#perturbations)
and actual generation.

### Does either space transfer to generation?

The [five-minute screen](../../research/ar10_rgba/learnability/README.md)
uses two separate fresh class-conditional DiTs per candidate. Compare
15,136 updates with the same trunk initialization and random draw
fingerprints, EMA weights, 24 uniform Euler steps, no CFG or HFF.
Both tasks use 128² outputs. Opaque Imagenette uses 3,925 generations.
The layer task scores 4,096 black/white renders from 2,048 generations
plus the mask distribution of 2,368 generations including fur.

| VAE | Photo FID | Layer FID | Mask FID | Reconstructed layer FID | Reconstructed mask FID |
|---|---:|---:|---:|---:|---:|
| Real training images, paired views | 11.69 | 17.95 | 22.42 | — | — |
| AR09 0133 | 122.35 | — | — | — | — |
| Ming | 155.13 | 74.93 | 86.49 | 9.19 | 10.95 |
| 0000 | 122.11 | 96.40 | 123.45 | 36.14 | 54.43 |
| 0002 | 126.28 | 100.84 | 133.83 | 43.01 | 82.03 |
| 0003 | 126.74 | 94.16 | 118.47 | 34.16 | 48.01 |

The photo reference uses the [AR09 class-matched real draw](ar09_generation.md).
The layer reference uses two views per sampled training subject.
Generated FID measures the generator and decoder together. The
reconstruction columns compare clean held-out views through the VAE
with their originals at the same size, which exposes substantial lost
detail before any generation. The difference between the two FIDs
does not measure generator error. Avoid selecting on latent MSE alone.

## Reproducing the comparisons

Follow [the setup and run instructions](../../research/ar10_rgba/instruction.md#reproduction-on-a-fresh-machine).
Use the [summary script](../../scripts/analysis/rgba/summary.py) for
full-precision scores joined by checkpoint hash, [fixed examples](../../scripts/analysis/rgba/compare.py)
and [paired noise response grids](../../scripts/analysis/rgba/perturbations.py)
for visual checks. Outputs are local. No AR10 weights have been published.

## 2026-12-13 · Where alpha supervision helped

The [second round](../../research/ar10_rgba/log.md#round-2--where-should-perceptual-supervision-act--2026-12-13)
compared four 30-minute trials against the 32 + 4 split model 0002.
Keep the visible RGB VGG and Gram terms, the alpha L1 term, opaque
alignment and KL. Use the same raw posterior means and grids as above.
The auxiliary perceptual stack, if enabled, has weight .25 on the two
transparent examples. RGA uses red, green and alpha. AAA repeats alpha
as grayscale. The render loss uses the prediction's own opacity and
identical random background colors on both sides.

| Run | Auxiliary | Native composite FID | LPIPS | Alpha MAE | Text thin Dice | Axis patch FID |
|---|---|---:|---:|---:|---:|---:|
| Ming | External | 2.788 | .0117 | .00797 | .842 | 3.5760 |
| 0003 | Shared 36, RGA | 7.852 | .0285 | .01070 | .621 | .3951 |
| 0002 | RGA | 9.912 | .0476 | .01279 | .298 | .3603 |
| 0007 | RGA, seed 1 | 9.507 | .0454 | .01236 | .323 | .3629 |
| 0004 | None | 6.779 | .0414 | .00983 | .384 | .3588 |
| 0005 | AAA | 20.887 | .0760 | .02032 | .121 | .3592 |
| 0006 | Rendered | 6.912 | .0363 | .01045 | .398 | .3719 |

0004 and 0006 are tied on FID at the scale of the RGA repeat. They
also scored 8.906 and 8.960 at update 8,192 versus 11.847 and 10.505
for the two RGA seeds. The render loss gave a better LPIPS and
reduced the mean alpha response to 10% standardized jitter from .00596
to .00495. AAA left a background haze. On a flat empty 8×8 tile with
16 empty pixels of margin, the mean decoded opacity was .715 byte
levels with AAA, .724 with RGA and .00059 with the alpha L1 control.

**What constrains the score?** [Re-rendering the stored predictions](../../scripts/analysis/rgba/attribution.py)
of 0004 with exact RGB gave FID 6.682. Restoring source alpha only
where its 3×3 range exceeded 8/255 yielded 1.958. Restoring all alpha
gave 1.007. These interventions require the original layer and do not
count as model results. Replacing the decoded RGB with unchanged AR09
0133 outputs gave 6.869, so keeping a frozen RGB path looks feasible.

**Look at small regions separately.** The
[stroke diagnostic](../../scripts/analysis/rgba/strokes.py) thresholds at
50% opacity on text, then removes foreground that survives a 3×3 cross
opening. Dice compares the thin portions of the original and prediction.
Shared 36 retained more lettering than the new split models. Conversely,
on smooth partially transparent interiors at least four pixels inside
the layer, pooled MAE was .00831 on 0004 and .09032 on Ming. If every
native foreground with any interior gets equal weight across the full
interior mask, Ming led .11129 to .18230. Almost half of the 657
nonempty views had fewer than 64 interior pixels. Keep the two
[weightings](../../scripts/analysis/rgba/translucency.py) separate.

For generation the same EMA DiT at 15,136 steps reached layer FID
88.55 on 0004 and 90.51 on 0006, compared with 100.84 on 0002.
Photo FIDs were 126.80 and 128.30. At five minutes the layer scores
were nearly tied at 88.41 and 88.43. The replicated-alpha model
0005 achieved mask FID 96.95 with only 42% of generated alpha values
exactly zero, compared to 70% in real images. A single measure of the
mask distribution can miss a meaningful leakage problem.

## 2026-12-13 · Retain the joint perceptual target and remove its texture term

[Round 3](../../research/ar10_rgba/log.md#round-3--auxiliary-gram-capacity-and-a-smooth-base--2026-12-13)
kept Gram in the RGB stack. Removing Gram on just the RGA auxiliary
moved composite FID from 9.912 to 5.576. The same change on random
composites moved it from 6.912 to 5.737. Both effects were present
at equal updates. Use the same raw means, 30-minute VAE budgets and
EMA layer DiT protocol as above.

| Method | Codes | Native FID | Thin text Dice | AIM transparent MAE | Axis patch FID | Layer DiT FID |
|---|---:|---:|---:|---:|---:|---:|
| Ming | 16 | 2.788 | .842 | .01943 | 3.5760 | 74.93 |
| 0004 direct L1 | 32 + 4 | 6.779 | .384 | .02044 | .3588 | 88.55 |
| 0008 RGA without auxiliary Gram | 32 + 4 | 5.576 | .494 | .01876 | .3642 | 91.33 |
| 0009 render without auxiliary Gram | 32 + 4 | 5.737 | .471 | .01925 | .3619 | 86.62 |
| 0010 direct L1 | 32 + 8 | 5.354 | .551 | .01641 | .3550 | 89.70 |
| 0011 smooth base | 32 + 4 | 6.038 | .448 | .01970 | .3586 | 104.99 |

0011 sends 4×4 opacity averages with learned residuals and uses
bilinear interpolation. This reproduced every Axis opacity byte.
With 10% standardized jitter on the 128² layer probe its opacity
changed by .01336. One correction by its DiT reduced this to .00832,
still double 0010's .00414. This is a reason to require the
[recovery check](../../research/ar10_rgba/learnability/README.md#one-step-correction-with-the-trained-dit)
on any high-fidelity skip path. The first eight-channel run changed
the random initialization of five shared tensors. Use a matched
initialization to confirm the effect of width before selecting it.

## 2026-12-13 · Does opacity benefit from seeing RGB at every layer?

[Round 4](../../research/ar10_rgba/log.md#round-4--can-the-opacity-branch-use-the-original-features--2026-12-13)
preserved every parameter in the finished local 0133. Run 0015 added
1.21M independently trained opacity parameters. Run 0016 also added
26 one-way reads in the encoder and 34 in the decoder. Both transmitted
32 RGB and four opacity coordinates. Compare these with the user's
two-copy baseline [0028](../../research/ar10_rgba/log.md#full-grayscale-reference--2026-12-13),
which passes three identical copies of opacity through another frozen
0133 and averages its decoded planes before rounding. It has no AR10
training cost.

On the fixed 256² native layer test, raw bf16 posterior means, no HFF,
and the two independent 128² five-minute DiTs at 15,136 matched
updates, EMA, 24 uniform Euler steps, no CFG or HFF, seed 910.

| VAE | Composite FID | Alpha MAE | AIM transparent | Thin text Dice ↑ | Axis patch FID | DiT layer FID | DiT photo FID |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ming | 2.788 | .00797 | .01943 | .842 | 3.576 | 74.93 | 155.13 |
| 0015 independent 32 + 4 | 3.207 | .00447 | .01547 | .801 | .308 | 80.42 | 128.55 |
| 0016 reads 32 + 4 | 4.122 | .00680 | .02388 | .672 | .308 | 76.48 | 130.16 |
| 0028 independent 32 + 32 | 3.269 | .00278 | .00499 | .928 | .308 | 89.22 | 151.75 |

With the same 8,192 VAE updates, the RGB reads improved FID to
8.47 from 9.00. The independent model could omit the frozen RGB
forward in training and made 634k updates in the same 30 minutes as
44k with reads. In 0016, extending the nearest visible foreground
color through empty pixels raised lettering alpha error from .00460
to .04139 on 384 fitted views. Swapping the matte codes onto an
unrelated photo was particularly destructive. The one-way model did
have a smaller change under 10% code jitter, .00266 versus .00539.

The full unmodified pair reconstructed the sharpest matte. Its
composite LPIPS was .00302, compared with .01422 for 0015. The
composite FID difference of .062 between these two models was
smaller than the .112 delete-group SE. In flat empty regions, 22%
of 0028 pixels were one opacity byte too high. Clearing only that
value in stored reconstructions lowered FID to 1.736. This test
does not measure the cost of clipping very faint elements.

The small DiT had 22.023M parameters at 64 coordinates and 21.925M
at 32. It ran the 64-channel matched trial in 299 seconds on layers.
The observed generation gap cannot be explained by update count.
This comparison changes both the representation and its width.
Use [the experiment log](../../research/ar10_rgba/log.md#reconstruction-and-generation)
for further controls.

### 2026-12-13 · Check very low opacity before choosing a cutoff

With the same 0028 predictions, removing opacity value 1 raises the
fraction of faint interior pixels rounded to zero from 1.6% to 32.5%.
Stretching 4–251 to 0–255 erases 99.9%. This diagnostic covers 21,348
pixels in 14 of the 1,024 held-out native layers. The whole surrounding
9×9 patch has true opacity from 1 to 4. On the external AIM transparent
objects, among all pixels in 1–4, the three measurements are 8.6%,
37.7%, 93.5%. Use [the unmodified benchmark and this separate check](../../research/ar10_rgba/log.md#does-the-one-byte-correction-lose-signal)
together. Raw 0028 preserves weak gradients well.

### 2026-12-13 · How much alpha to transmit

Keep the full 0133 color path fixed. Repeat alpha into grayscale
RGB, initialize from 0133 again, then retain K of its 32 latent
directions. Use a single train-only uncentered basis, folded into
the head and all 51 consuming convolutions. Train the whole grayscale
branch on 256² for 30 minutes at 5e−6 with signed opacity L1 and KL.
[Protocol and controls](../../research/ar10_rgba/log.md#round-5--how-many-coordinates-does-a-grayscale-copy-need--2026-12-13).

The numbers below use raw bf16 VAE means. Composite patch FID covers
1,024 held-out native layers, two views and four backgrounds. Axis v1
1k patch FID is .3076 in every 0133 row and 3.576 for Ming. Generation
uses the AR10 layer set and the AR09 Imagenette split at 128². Each
DiT has 15,136 updates with EMA, seed 910, 24 uniform Euler steps,
no guidance or HFF.

| VAE | Opacity codes | Composite FID | LPIPS | Edge MAE | Text Dice | Layer DiT FID | Photo DiT FID |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ming | shared 16 | 2.788 | .01169 | .04478 | .842 | 74.93 | 155.13 |
| 0015 small independent | 4 | 3.207 | .01422 | .02779 | .801 | 80.42 | 128.55 |
| 0028 two unmodified copies | 32 | 3.269 | .00302 | .01591 | .928 | 89.22 | 151.75 |
| 0029 full fine-tune | 32 | 4.164 | .00235 | .00907 | .956 | 99.61 | 154.82 |
| 0030 | 16 | 4.368 | .00563 | .01874 | .880 | 77.90 | 138.63 |
| 0031 | 8 | 4.049 | .01285 | .03234 | .757 | 73.41 | 131.44 |
| 0032 | 4 | 5.245 | .02257 | .04658 | .611 | 79.94 | 128.71 |

Eight extra channels gave the lowest layer generation FID in this
sweep. The gap to Ming is too small to select on one seed, and Ming
has a better layer KID (.03157 vs .03334). Sixteen retained more
detail. The full copy has the lowest LPIPS and edge error. Its
reconstruction FID regression coincides with one-byte false opacity
distributed over more of the empty background. Changes cover 84.7%
of 17×17 empty neighborhoods in 0029 versus 69.3% in 0028. Keep
the benchmark unchanged while testing remedies.

### 2026-12-13 · Keep the full opacity VAE and project the code

The [projection comparison](../../research/ar10_rgba/log.md#round-6--learn-the-two-channel-projections--2026-12-13)
retains the complete local 0133 opacity copy. Add an independent
learned 1×1 projection to the mean and log variance heads and a
learned 1×1 expansion before the decoder. Initialize from the same
training-only basis as the directly narrowed models. Draw the
Gaussian sample and compute KL at the transmitted width. For the
nonlinear variant, add a width-64 SiLU residual to each mean and
expansion map. Fit all opacity layers at 5e−6 for 30 minutes on
256² inputs. Leave RGB identical to 0133, at .3076 Axis v1 1k
patch FID. The two reference rows use their existing weights.

Raw bf16 means and 8,192 rendered patches in the frozen 1,024-layer
benchmark. DiT FID uses the independent 128² generation tests after
15,136 updates, seed 910, EMA and 24 uniform Euler steps, no CFG
or HFF. The photo column trains the generator on all VAE channels,
including opacity. The mask column evaluates generated opacity alone.

| Model | Codes | Composite FID | LPIPS | Edge MAE | 10% noise Δα | Layer DiT | Mask DiT | Photo DiT |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0133 using external alpha | 32 + external | 1.365 | .00176 | 0 | — | — | — | 122.35 |
| Ming | 16 shared | 2.788 | .01169 | .04478 | .00287 | 74.93 | 86.49 | 155.13 |
| 0030 direct | 32 + 16 | 4.368 | .00563 | .01874 | .00400 | 77.90 | 83.07 | 138.63 |
| 0037 linear | 32 + 16 | 2.608 | .00536 | .01810 | .00363 | 76.19 | 78.41 | 136.97 |
| 0039 nonlinear | 32 + 16 | 3.959 | .00545 | .01835 | .00396 | 78.41 | 83.41 | 137.31 |
| 0031 direct | 32 + 8 | 4.049 | .01285 | .03234 | .00442 | 73.41 | 79.05 | 131.44 |
| 0038 linear | 32 + 8 | 3.409 | .01265 | .03205 | .00437 | 72.62 | 77.07 | 132.12 |
| 0040 nonlinear | 32 + 8 | 3.766 | .01275 | .03225 | .00439 | 72.24 | 77.84 | 131.28 |

The 16-code linear model improved composite FID over Ming by
.180 (paired sampling SE .077) and preserved more edges. At the
darkest end of the range, 0037 erased 15.9% of 21,348 genuine
faint interior pixels from 14 layers, versus 2.1% for 0039.
Check that cost before preferring a low FID. The eight-code
models are more competitive on generation. Their advantages over
Ming in generated mask FID are larger than their advantages in
generated layer FID. [Paired DiT protocol](../../research/ar10_rgba/learnability/README.md#sampling-uncertainty-for-the-small-dit).

### 2026-12-14 · RGB-only pretraining and the zero opacity code

For the independent VAEs, **retain the original RGB cache**.
The [RGB-only control](../../research/ar10_rgba/log.md#rgb-only-probes--2026-12-14)
trains fresh DiTs for 15,136 updates on the 128² Imagenette split
from AR09. Use posterior means, seed 910, EMA, 24 uniform Euler
steps, no guidance or HFF. At this update count 0133, the RGB
part of 0028 and the RGB part of 0037 all gave **122.351715**
FID, .07550 KID and 58.14% classifier agreement. All EMA parameters
and all 3,925 predicted latent maps were bitwise identical across
the three runs. With arbitrary side codes, every prediction also
decoded to exactly the same RGB through 0015, 0028, 0037 and 0038.

Full-code photo training gave 136.97 for 0037 and 151.75 for
0028. With 0028 and zero clean targets for all 32 extra channels,
FID fell to 141.30. The DiT still received noise and loss on all
64 channels. This distinguishes unchanged RGB coordinates from
the extra work of predicting the complete code.

[Independent opacity adapter and example](../../research/ar10_rgba/alpha/README.md).
The user chose fully opaque at zero. Subtract the frozen response
to a white field from the opacity means, then restore it before
the decoder and calibrate the white endpoint per pixel. This keeps
the original KL training intact. Zero padding on RGB examples needs
no opacity encoder. Tests through 1080×1920, including mixed
batches, gave exact zero on encoding opaque planes and exact one on
decoding zeros with 0037 and 0038. On the full 1,024 held-out native
layer benchmark, composite FID was 2.6086 versus the original
2.6083 for 0037 and 3.4113 versus 3.4086 for 0038. Keep the
reference responses tied to model precision and shape. A separate
calibration of the black end erased more genuine faint opacity.

### 2026-12-14 · Preserving delicate alpha with a reversible curve

Use [a piecewise opacity transform](../../research/ar10_rgba/instruction.md#delicate-transparency)
on **both sides** of the alpha VAE. Expand grayscale differences
near transparent and opaque before encoding. Invert this expansion
after decoding. With b = 1/8 the middle 86% of the signed opacity
range remains linear. RGB stays frozen at 0133 (.3076 Axis v1
1k patch FID). Existing raw alpha codes must be re-encoded.

Fixed weights from the 30-minute trials and the untuned reference,
bf16 posterior means, no HFF, 1,024 held-out native layers, 8,192
corresponding 256² renders. Edge MAE is in unit alpha. Faint loss
is the fraction of 21,348 interior pixels on 14 layers which decode
to byte zero. The [checks](../../research/ar10_rgba/log.md#fixed-weight-controls)
also measure effects on external real transparent objects.

| Alpha model | Channels | Composite FID before → after | Edge MAE before → after | Faint loss before → after |
|---|---:|---:|---:|---:|
| Exact alpha supplied | external | 1.365 | 0 | 0 |
| 0028 frozen grayscale | 32 | 3.269 → 1.423 | .01591 → .01338 | 1.60% → .19% |
| 0029 tuned grayscale | 32 | 4.164 → 1.409 | .00907 → .00829 | .92% → .46% |
| 0030 direct | 16 | 4.368 → 1.840 | .01874 → .01793 | 2.26% → 1.14% |
| 0031 direct | 8 | 4.049 → 2.769 | .03234 → .03144 | 4.74% → .18% |

This control uses the same fitted parameters in each pair.
The curve greatly reduces low-level opacity in empty areas. On the
34 AIM transparent objects, mean alpha error changes from .00901
to .00907 at 16 channels and .01372 to .01416 at eight. Continue
to evaluate true fades, external imagery and layer generation
before choosing width or curve.

## 2026-12-14 · AR10 summary after seven rounds

**Use two independent local VAEs.** I would train the high-quality
teacher from [0042](../../research/ar10_rgba/runs/run_0042.py) and
keep [0041](../../research/ar10_rgba/runs/run_0041.py) as the
alternative for smaller generators. Both keep every weight of the
**32-channel RGB 0133** unchanged. Choose **16 opacity channels**
when text, hair, glass and reconstruction matter most. Choose
**eight** to reduce latent width and for the strongest result on
the short layer-generation test. Both still run the full opacity
decoder. Reducing latent width alone provides little inference
speedup.

### Results that decide the choice

Seven four-GPU rounds produced 28 timed models, each trained for
30 minutes on one RTX 5090. The independent all-frozen pair 0028
is an additional control. Raw bf16 posterior means, stride eight,
no HFF. **Reconstruction** uses 1,024 held-out native layers × two
256² views × four backgrounds. **Generation** uses a fresh 22M DiT
per representation at 128², 15,136 updates, EMA, seed 910, 24
uniform Euler steps, no CFG or HFF. Layer FID scores 4,096 renders
on black and white. Mask FID uses all 2,368 generated mattes.
Lower is better except for thin text Dice.

| VAE | RGB + alpha | Composite FID | LPIPS | Alpha MAE | Edge MAE | Text Dice ↑ | Layer DiT FID | Mask DiT FID |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0133 with supplied alpha | 32 + external | 1.365 | .00176 | 0 | 0 | 1 | — | — |
| Ming / Qwen-Image-Layered | 16 shared | 2.788 | .01169 | .00797 | .04478 | .842 | 74.93 | 86.49 |
| 0000 shared | 32 shared | 8.946 | .03063 | .01091 | .07780 | .579 | 96.40 | 123.45 |
| 0015 small independent | 32 + 4 | 3.207 | .01422 | .00447 | .02779 | .801 | 80.42 | 91.16 |
| 0029 full grayscale | 32 + 32 | 4.164 | .00235 | .00173 | .00907 | .956 | 99.61 | 104.32 |
| 0037 linear | 32 + 16 | 2.608 | .00536 | .00290 | .01810 | .884 | 76.19 | 78.41 |
| 0040 nonlinear | 32 + 8 | 3.766 | .01275 | .00475 | .03225 | .756 | 72.24 | 77.84 |
| **0041 curve** | **32 + 8** | **2.905** | .01241 | .00453 | .03094 | .757 | **69.84** | **72.61** |
| 0039 nonlinear | 32 + 16 | 3.959 | .00545 | .00305 | .01835 | .884 | 78.41 | 83.41 |
| **0042 curve** | **32 + 16** | **1.960** | **.00520** | **.00276** | **.01730** | **.882** | **74.44** | **75.43** |
| 0043 faster projections | 32 + 8 | 3.034 | .01152 | .00433 | .02883 | .788 | 71.61 | 76.46 |
| 0044 decoder sensitivity | 32 + 8 | 3.396 | .01119 | .00421 | .02750 | .789 | 73.70 | 78.24 |

**RGB alone.** 0041 and 0042 preserve all 85,568,323 RGB parameters.
Axis v1 1k roundtrip at 1024² is **.3076 patch FID and 38.27 dB**
on both, compared with Ming at 3.5760 and 34.09 dB. The unchanged
32-channel RGB branch scores **122.35 FID** in the independent
[3,925-photo Imagenette test](#2026-12-14--rgb-only-pretraining-and-the-zero-opacity-code)
with the same DiT settings. This reuses the measured 0133 score
after checking the weights. The older tables showing a photo DiT
trained on the entire RGBA code answer a different question.

**How certain is the ranking?** On reconstruction, 0042 improves
over Ming by .828 FID with paired sampling SE .085. On generated
layers 0041 improves over Ming by 5.09 FID (SE 1.42) and over
0042 by 4.60 (SE .98). The gap between 0042 and Ming is only .49
(SE 1.23). KID favors Ming over 0042 on generated layers. On
masks, both 0041 and 0042 beat Ming by over 11 FID. The five-minute
timed layer FIDs are 69.57 / 74.73 / 74.96 for 0041 / 0042 / Ming.
These checks vary the evaluation sample, with a single generator
training seed. They do not establish an ordering for every downstream
model. [Results with paired controls](../../research/ar10_rgba/log.md#rgba-generation-for-round-7).

### Alpha training recipe

1. Initialize a second copy of the complete local 0133. Replicate
   a single signed alpha plane over its three input channels after
   applying the [reversible opacity curve](../../research/ar10_rgba/instruction.md#delicate-transparency)
   with b = 1/32. Average its three decoded planes before clipping
   and inversion. The curve gives near-empty and near-solid pixels
   more separation without applying an opacity cutoff.
2. Keep the 32-channel inner model. Add a learned 32 → K posterior
   and K → 32 expansion initialized from [uncentered PCA](../../scripts/data/calibrate_ar10_gray.py).
   The mean and expansion each include a width-64 SiLU residual
   with zero final weights at initialization. Use a separate linear
   log-variance head. Train every alpha parameter. Draw samples
   and compute KL at **K**, the transmitted width.
3. Train on 256² crops. The pool includes 20,389 real assets from
   Crello, AM-2k and Kenney. Each batch contains two opaque photos
   and two layers sampled across text, art, cutouts, soft interiors,
   effects and fur. Use L1 on signed transformed grayscale plus
   10⁻⁴ times KL summed across K and divided by 32. Use AdamW
   at 5×10⁻⁶ including the projections. See the [complete recipe](../../research/ar10_rgba/log.md#reproducing-the-16-channel-teacher)
   for schedules, initialization and sampling.
4. Retain the original RGB cache and run only RGB on opaque
   images. The [opaque-zero adapter](../../research/ar10_rgba/alpha/README.md)
   was validated separately on 0037 and 0038. All round 7 numbers
   above use ordinary raw means.

### What changed the result

- **Independent paths.** Early equal-width trials favored a shared
  network for fine edges. However, the shared models depended on
  otherwise invisible RGB values. Adding 60 RGB feature reads to
  the small alpha branch improved robustness to noise but exposed
  it to hidden color. Varying hidden colors changed alpha by zero
  on the independent models.
- **Grayscale transfer.** A full local RGB VAE applied to grayscale
  alpha was already strong without training. Fine-tuning the copy
  with 32 alpha channels gave the sharpest lettering but poor
  generation in the small DiT. Keeping the pretrained layers and
  compressing only the code was effective. Earlier small branches
  suffered when an auxiliary perceptual loss included the Gram
  term. The selected teachers use only grayscale L1 and KL.
- **Small opacity errors matter.** Tiny false alpha over large
  empty regions inflated composite FID. Dropping byte one erased
  real content. With the curve, 0042 lost **1.4%** of 21,348 faint
  interior pixels on 14 layers, versus 15.9% for 0037 and 2.1% for
  its direct parent 0039. The 34 real transparent objects in AIM
  remained a harder case. Mean alpha error was .00871 versus
  Ming's .01943, yet 0042 erased 13.2% of their 1–4 byte pixels
  versus 8.5% for 0039.
- **Noise and locality.** At 10% of each latent channel's training
  standard deviation, mean absolute opacity change was .00344 for
  0042, .00389 for 0041 and .00287 for Ming. For 0042, 97.9% of
  change energy lay within four pixels of an edge. No excess at
  the 8-pixel grid was evident in the flat-plane diagnostic.
  Changing distant pixels at fixed shape left the tested central
  encoder and decoder responses exactly unchanged.

### Reconstruction controls and remaining uncertainty

The **lowest measured composite FID** was **1.401** from the full
32-channel opacity model 0029 using the arcsine encoder and sine
inverse at inference. The piecewise curve with b = 1/8 gave
**1.409**, with lower alpha error and sharper edges. This is close
to the 1.365 reference using true alpha. With 16 opacity channels,
0030 reached **1.802** and **1.840** on the same two transforms.
These are valid paired encoder/decoder controls. They require
re-encoding the data. The generator results for the original
models cannot be transferred to the changed coordinates.

[Applying a fade](../../research/ar10_rgba/log.md#final-round-7-checks)
to held-out layers exposed the value of the curve. At 4/255 of the
original opacity the coverage Dice on 128 native subjects reached
.916 on 0042, .835 on 0041 and .429 on Ming. Simply adding b = 1/8
to 0037 raised Dice from .817 to .953. It remains open how much
training with the curve helps over applying it to fixed weights.

**Limits of the recommendation.** The 16-channel teacher still
smooths the finest strands. The best curve width, impact of the
residual projections, and optimal share of all-opaque examples
remain open. The 1024² batch-one mean decode was 183 ms for 0042
and 201 ms for 0041 versus 90 ms for RGB 0133 on RTX 5090. Both
full branches run even for the narrower opacity code in RGBA mode.
No timed RGBA Steppe transfer study, long-run generator confirmation
or opacity decoder distillation was completed. No weights were
published. AR10 finished after round 7. See the [handoff](../../research/ar10_rgba/handoff.md)
for how to reproduce the teacher and distinguish an exact replay
from a new production model.

### Local comparison images

The [overview script](../../scripts/analysis/rgba/overview.py)
can reproduce the score table. On the research machine open these
PNGs under `dev/ar10_rgba/images/`.

- `ar10-summary.png` shows the principal candidates and references.
- `round07-strokes.png` shows lettering, artwork, fur, hair and glass.
- `ar10-fade-4.png` shows fades with identical display gain.
- `generation/layers/910/0041-matched.png` and
  `generation/layers/910/0042-matched.png` show class-conditional
  samples and masks. The short runs still produce malformed text
  and fragmentary objects.

```bash
folder=scripts/analysis/rgba
.venv/bin/python -I "$folder/overview.py" ming 0000 0003 0009 0015 0016 0028 0029 0030 0031 0037 0038 0040 0041 0042 0043 0044 --separate --tag ar10-summary
.venv/bin/python -I "$folder/fade_grid.py" ming 0037 0037+shoulder_125 0041 0042 --level 4 --tag ar10
```

### Reading the final results table

The [2026-12-14 CSV](ar10_rgba.csv) contains the 28 timed models, the
untuned two-copy control 0028 and three references. Read `run` as text
to preserve leading zeros. Blank cells mean unavailable or inapplicable.
The `oracle` row supplies source alpha to the same RGB model as 0133.
`ming` uses the external 16-channel model.

- **Reconstruction** uses the raw bf16 posterior means and no HFF.
  Axis v1 1k uses 1024² RGB. Encode and decode times are mean ms at
  batch one on RTX 5090. The independent trials ran concurrently.
  `composite_fid_8192` and `composite_fid` score all 8,192 native
  renders at 8,192 VAE updates and at the final checkpoint respectively.
  The two hash columns identify those files.
- **Details** use the final weights. Thin-text Dice pools the two
  views at threshold 128. AIM transparency MAE uses 34 external
  objects. The 10% noise column gives the mean absolute opacity
  change on 128 native examples with channelwise perturbations
  scaled by training standard deviation.
- **Generation** uses the [two 128² benchmarks](../../research/ar10_rgba/learnability/README.md#separate-rgb-and-rgba-scores-from-round-7),
  seed 910, EMA, 24 uniform Euler steps, no guidance or HFF.
  `15136` compares equal DiT updates. `300s` is the first snapshot
  reaching five minutes. Layer metrics use 2,048 generated native
  examples on black and white. Mask metrics use 2,368 mattes.
  The RGB-only Imagenette result appears once, on 0133.

The [exporter](../../scripts/analysis/rgba/phase_results.py) checks
checkpoint hashes, manifest identities, matched steps and common
layer-probe draws. To verify the table on the intact research host,
run from the repository root with all round outputs present.

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/phase_results.py | diff -u reports/vaes/ar10_rgba.csv -
```
