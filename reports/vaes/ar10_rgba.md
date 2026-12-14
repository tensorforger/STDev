# AR10 · A local 8× VAE for transparent layers and photographs

**2026-12-13 · [Experiment log](../../research/ar10_rgba/log.md) · [Evaluation protocol](../../research/ar10_rgba/instruction.md)**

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

[Round 4](../../research/ar10_rgba/log.md#round-4--can-the-opacity-branch-use-the-original-features)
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
