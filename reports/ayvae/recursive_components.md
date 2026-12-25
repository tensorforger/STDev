# Where the translated chain gains quality

2026-12-24 · AR13 component study · 8 × RTX 5090 · [Protocol](../../research/ar13_recursive/instruction.md)
· [Run tables and recipes](../../research/ar13_recursive/log.md)
· [Reproduction](../../docs/pipelines/ayvae.md#ar13-frozen-ayvae-fine-tuning)

The strongest component to tune depends on the source and which other checkpoint will be paired with it.
Optimizing a translator through a fixed upscaler can substantially improve a second enlargement even when
training stops after one enlargement. Updating both networks at once gives them room to specialize to
each other. In the H3 experiment, using just one member of that pair worsened 2× patch FID in either
direction. For a reusable translator, keep its own image loss and check it with a common upscaler.

## Controlled intervention

The starting weights are [the released translators](translator_release.md) and the 100M
[one-step Ay student](compact.md). The [Q013 comparison](../vaes/taiga_components.md)
motivated backpropagating an RGB image loss through the frozen decoder. Here the new question is
where to apply that loss in a longer computation.

- The 1× update translates a native 1024², 768² or 512² posterior mean and reconstructs the image.
- The enlargement update translates a native mean encoded at half size, upscales once and compares
  against the full-size target. The optimizer updates the translator, the upscaler or both.
- The 4× evaluation starts at 256² and applies the same upscaler twice. Training in these first two
  rounds never sees this second pass. All native codecs and the entire AyVAE stay frozen. Every run
  checks that only the intended inference parameters change.

Use 3,200 AdamW updates with a peak rate of 2e−5, warming up for 160 steps, holding until halfway
and then decaying linearly. One 512² output crop per step retains the conditioning statistics of the
full image. The ordered pool contains 2,048 screened 1024², 2,048 768² and 4,096 512² inputs drawn
with probabilities .60, .25 and .15. The loss uses signed RGB L1 × .65, VGG LPIPS × .25 with a
Gram term of .6, DINOv2-S running moments × .2 and adversarial loss × .01 on VGG feature maps.
The [trainer](../../research/ar13_recursive/training_v1.py) saves raw BF16 and EMA weights.
The reported EMA is updated every eight optimizer steps with decay .98 after a short warmup.

## Full-size confirmation

Axis v1 1k, 1024² RGB outputs. One-step translators and 100M upscalers, High, null HFF, guidance 1,
unit Gaussian starts, translator seed 917, image index for the first upscaler step and index plus
100,000 for the second. The [research sampler](../../research/ar13_recursive/evaluate.py) uses CUDA noise.
Each intervention uses a source-specific model. Lower patch FID and LPIPS are better.

| Source | Checkpoints | 2× patch FID | 4× patch FID | 2× / 4× PSNR dB | 2× / 4× LPIPS |
|---|---|---:|---:|---:|---:|
| FLUX.2 | Released pair | 2.0355 | 8.9316 | 29.84 / 25.73 | .0609 / .1695 |
| FLUX.2 | Joint 0003 | 1.7469 | 6.4639 | 30.66 / 26.44 | .0524 / .1443 |
| H3 | Released pair | 6.2398 | 20.3921 | 25.86 / 22.70 | .1236 / .2637 |
| H3 | Translator 0006 through released upscaler | 5.1546 | 12.8017 | 26.81 / 23.65 | .1104 / .2299 |
| H3 | Joint 0007 | 4.9045 | 14.4010 | 26.92 / 23.84 | .1079 / .2261 |

The 4× advantage of 0006 on H3 comes with a slight loss in PSNR and LPIPS relative to 0007.
Against stock, 0006 improves LPIPS on 96.5% of images at 4× and 0003 on 92.1%.
The [image-level sensitivity calculation](../../scripts/analysis/ar13_recursive/paired.py)
gives a 4× patch FID change of −7.59 for H3 and −2.47 for FLUX.2.
The corresponding local standard errors are .32 and .16.
These errors reflect which images are included. Training randomness and selection contribute separate uncertainty.

At 1× the same 0006 translator scores 2.0891 against 1.7157, and 0003 scores .7642 against .5524.
A small standalone penalty on a short run can hide a large penalty on all 1,000 images.
The shared objective in [round 2](../../research/ar13_recursive/dual_v3.py) explicitly supervises the
intermediate translation, either on its own update or in the same update as the upscaled result.

## What happens if the components are exchanged?

These numbers use **Axis 192**, the fixed prefix with its own real statistics. Keep their scale separate
from the full benchmark. Sampler and image size match the full-size confirmation. Each cell is 2× / 4× patch FID.

| Components | FLUX.2 | H3 |
|---|---:|---:|
| Both released | 8.078 / 22.285 | 17.641 / 38.587 |
| Joint translator, released upscaler | 8.225 / 20.868 | 18.162 / 33.182 |
| Released translator, joint upscaler | 7.529 / 21.020 | 18.177 / 44.687 |
| Both joint | 7.272 / 19.148 | 14.971 / 31.942 |
| Trained separately and combined | 7.542 / 19.633 | 16.074 / 34.649 |
| Alternating losses on translator, released upscaler | 7.640 / 19.952 | 14.975 / 30.285 |

Here the independently trained translator optimizes only its standalone output. The independently
trained upscaler sees the released translator. Alternating 1× and 2× tasks in 0010 and 0014 updates
only the translator with equal sampling probability. The H3 joint upscaler also increases patch FID
on direct Ay RGB inputs from 6.510 to 8.639. This is the motivation for mixing sources and direct
Ay examples in subsequent upscaler training.

## Public runtime check

The [public replay](../../scripts/analysis/ar13_recursive/deployment.py) uses ComfyUI-Steppe 2.0.0,
CPU noise and its RGB opacity convention. Full Axis 1k, FLUX.2 2×, null HFF and guidance 1,
one call per component. The public Steppe 2.0 control scores 2.0714 in 125.2 ms.
Converted 0003 reaches 1.7439 in 129.7 ms. The Steppe 1.x 200M native path with FLUX.2 small
decoder scores 1.7102 in 137.8 ms. See the [original release comparison](release_benchmark.md)
for historical controls. This diagnostic pair is a training reference.

## 2026-12-24 update · confirmation with standalone supervision

Full Axis 1k, 1024² targets, research sampler, seed 917, EMA, one call per component, U100, null HFF,
guidance 1, High. Joint uses a shared feature and adversarial loss on the intermediate translation
and the final upscale. Alternating trains the translator alone, with equal probability of full 1×
supervision and 2× supervision through the fixed released U100. The training pool, schedule and model
sizes are unchanged. The [full log](../../research/ar13_recursive/log.md) gives timing and uncertainty.

| Source | T and U weights | Patch FID 1× | 2× | 4× | PSNR at 2× / 4× | LPIPS at 2× / 4× |
|---|---|---:|---:|---:|---:|---:|
| H3 | Stock | 1.7157 | 6.2398 | 20.3921 | 25.86 / 22.70 | .1236 / .2637 |
| H3 | Joint 0013 | 2.0677 | 4.7877 | 14.4791 | 26.97 / 23.97 | .1074 / .2244 |
| H3 | Alternating 0014 and stock U | 1.7235 | 4.7488 | 13.0730 | 26.71 / 23.51 | .1093 / .2319 |
| FLUX.2 | Stock | .5524 | 2.0355 | 8.9316 | 29.84 / 25.73 | .0609 / .1695 |
| FLUX.2 | Joint 0009 | .6123 | 1.7682 | 6.7426 | 30.69 / 26.67 | .0520 / .1419 |
| FLUX.2 | Alternating 0010 and stock U | .5650 | 1.8452 | 6.8324 | 30.28 / 26.14 | .0563 / .1551 |

With this schedule, the joint models lead on fidelity at both enlargements. H3 benefits more from the
alternating model at 4× patch FID. At 1×, both alternating models increase PSNR and reduce LPIPS, despite
a small patch FID cost. On H3, 96.1% of the 1,000 images improve in PSNR and 97.8% in LPIPS. The
standalone patch FID difference is small relative to the image-level standard error (+.0078 ± .0275).

A [paired comparison of candidates](../../scripts/analysis/ar13_recursive/contrast.py)
puts the H3 alternating-minus-joint change at −.039 ± .055 for 2× and −1.406 ± .253 for 4×.
On FLUX.2 the corresponding differences are +.077 ± .016 and +.090 ± .095.
The H3 2× and FLUX.2 4× results are too close to distinguish on this evidence.

## 2026-12-24 update · training the second component

Repeating a 2× model at inference can benefit from using its own earlier output during
training. The effect depends on the input model. These are full Axis 1k measurements at
1024², Ay High, EMA, one call at each stage, null HFF, guidance 1, CUDA draws with seed 917.
The [round log](../../research/ar13_recursive/log.md) gives independent components and swaps.

All tuned rows in each family share one translator, 0029 for H3 and 0025 for FLUX.2. They
alternate 1× translation and 2× training through the original upscaler. The 100M upscaler
is fine-tuned on a mixture of translations and direct Ay latents. Both upscaler arms have 7,200
updates. In 0035, 32% use two passes with gradients through the second pass. Both students
use the same 2× sampler, invoked twice for a 4× output.

| Source | Components | 1× patch FID | 2× | 4× | PSNR at 2× / 4× | LPIPS at 2× / 4× |
|---|---|---:|---:|---:|---:|---:|
| H3 | Released | 1.7157 | 6.2398 | 20.3921 | 25.86 / 22.70 | .1236 / .2637 |
| H3 | Updated T | 1.4599 | 4.1951 | 12.1452 | 26.74 / 23.52 | .1066 / .2248 |
| H3 | Updated T and U 0034 | 1.4599 | 4.2215 | 11.4008 | 26.84 / 23.73 | .1064 / .2195 |
| H3 | Updated T and U 0035 | 1.4599 | 4.2695 | 10.6753 | 26.82 / 23.73 | .1067 / .2185 |
| FLUX.2 | Released | .5524 | 2.0355 | 8.9316 | 29.84 / 25.73 | .0609 / .1695 |
| FLUX.2 | Updated T | .5058 | 1.7355 | 6.6276 | 30.25 / 26.11 | .0554 / .1524 |
| FLUX.2 | Updated T and U 0034 | .5058 | 1.7348 | 5.9446 | 30.59 / 26.55 | .0526 / .1414 |
| FLUX.2 | Updated T and U 0035 | .5058 | 1.8115 | 5.9204 | 30.53 / 26.53 | .0535 / .1418 |

Relative to 0034, two-pass supervision changes H3 4× patch FID by −.726 ± .085 and
FLUX.2 4× by −.024 ± .046. The first-pass cost is +.048 ± .017 and +.077 ± .009.
These are paired local image standard errors at one inference seed. H3 benefits from the
second-pass objective. For FLUX.2, single-pass training already gives most of this 4× gain.
Evaluate the exact pair on a large sample before selecting universal weights.

## 2026-12-24 update · public node comparison

The same components also run in the [pinned Steppe 2.0.0 library](../../scripts/analysis/ar13_recursive/runtime.py).
The public node draws CPU noise and restores opacity for RGB inputs between stages.
We use Axis v1 1k, native posterior means, 1024² outputs, guidance 1, null HFF and seed
917 for translation. The upscaler uses the image index, plus 100,000 on the second pass.
Every model uses the released one-step architecture and either released or fine-tuned EMA
weights. Steppe 1.x uses its 200M FLUX.2 upscaler and small decoder. The H3 input reaches
it through the released H3 to FLUX.2 translator. The Ay routes use U100 and frozen High.

| Path | H3 2× | H3 4× | FLUX.2 2× | FLUX.2 4× |
|---|---:|---:|---:|---:|
| Steppe 1.x | 3.8676 | 12.7123 | 1.7102 | 4.9189 |
| Steppe 2.0 | 6.3235 | 19.3053 | 2.0714 | 8.5878 |
| 0029 or 0025, released U100 | 4.2056 | 11.8300 | 1.7616 | 6.4894 |
| 0029 or 0025, recursive 0035 | 4.2626 | 10.4705 | 1.8234 | 5.7805 |

Both new translators substantially narrow the gap at 2×. The additional change of upscaler
matters at 4×, where H3 overtakes the older route. FLUX.2 is still behind it. Use
[public_panel.py](../../scripts/analysis/ar13_recursive/public_panel.py) to verify the actual
file digests in these comparisons. Keep research and public noise protocols separate.

In the CUDA-draw 4× evaluation above, there are 15 H3 and 19 FLUX.2 images where LPIPS
increases by more than .02 after tuning both components. The most affected textures include
moss, foliage and fine grain. With the same models on actual generator inputs, we observed
both cleaner drawn lines and changes to fabric patterns. The [round 5B review](../../research/ar13_recursive/log.md)
also finds that original H3 latents and the re-encoding of their own decoded images can produce
a larger difference after tuning. Stability under this perturbation and accuracy on the clean
reconstruction benchmark measure different properties.

## 2026-12-24 update · changing the consumer

Keep the RF1 translator fixed at H3 0029 or FLUX.2 0025. Start the 500M one-step upscaler
at its own released weights. Use 7,200 batch-one updates of 512² outputs, half-precision
cached means, mixed 512² to 1024² source targets, frozen Ay High and the same RGB recipe
as U100. Run 0036 learns only from 2× outputs. In 0037, 32% of updates use the live first
pass as a detached observation for the next 2×. Inference uses the same candidate for
both steps, EMA, seed 917, unit starts, null HFF and guidance 1.

Axis v1 1k, 1024² output with the research sampler. Each entry is **2× / 4×**.

| Source | Translator and upscaler | Patch FID | PSNR dB | LPIPS |
|---|---|---:|---:|---:|
| H3 | Released 500M pair | 6.308 / 21.140 | 25.88 / 22.77 | .1243 / .2658 |
| H3 | 0029 and 0036 | 3.928 / 10.751 | 26.90 / 23.82 | .1053 / .2163 |
| H3 | 0029 and 0037 | 3.985 / 9.871 | 26.90 / 23.84 | .1056 / .2167 |
| FLUX.2 | Released 500M pair | 2.030 / 9.259 | 29.93 / 25.88 | .0610 / .1712 |
| FLUX.2 | 0025 and 0036 | 1.572 / 5.430 | 30.87 / 26.82 | .0498 / .1346 |
| FLUX.2 | 0025 and 0037 | 1.670 / 5.340 | 30.80 / 26.79 | .0509 / .1360 |

Supervising a second step helps H3 at 4×. Its patch FID change is −.880 ± .093 when the
same 1,000 images are paired. FLUX.2 gains just .089 ± .066 there while giving up
.098 ± .012 at 2×. These are standard errors for image composition at fixed seeds.

With the public Steppe 2.0.0 runtime and CPU draws on the same Axis set, 0036 with the
tuned translators reaches **1.573 / 5.353** on FLUX.2 and **3.939 / 10.543** on H3.
Against the 1.x 200M route in the previous table, this wins FLUX.2 2× and H3 4×.
The four new latencies range from 217 to 259 ms, against 138 to 166 ms for 1.x.
The [AR13 log](../../research/ar13_recursive/log.md) records both same-size and native
controls, plus the paired standard errors against the 500M release.

### When the broader training mix helps

On Axis 192, U100 0035 uses translated H3, FLUX.2, Wan and direct Ay. U100 0056 expands
the input distribution to all 11 pilot translators. With released H3, FLUX.2 and Wan
translators the combined 2× and 4× patch FID improvement drops from 10.4% to 9.3%.
With 0029, 0025 and 0038, it rises from 17.48% to 18.76%. Both comparisons use the
geometric mean relative to the released Steppe 2.0 pair at each scale, the same sampler,
one call per stage, High, null HFF and guidance 1. During an upscaler search, evaluate
each candidate with the translators intended for deployment.

## 2026-12-24 update · tuning the pair a second time

Use the RF1 translators 0029 and 0025 with 0070, a 100M one-step upscaler
trained on direct Ay and all eleven previously tuned one-call translators.
The upscaler saw 20% second-pass training examples and a penalty for
systematic RGB bias across the 16×16 output grid of a latent token. On
Axis 192, with 0029, 0025 and 0038, this penalty cut mean periodic RMS
from .406 to .128 levels, relative to 0064 with no such penalty. The
average 2× and 4× patch FID changes were within the inference seed range.

Continue training all three models together for 4,800 updates at 2e−5 in 0083.
Each step uses one scene from H3, one from FLUX.2 and one mixed replay example.
The translation and 2× objectives alternate between the two live inputs. On 20%
of updates all three examples use a second pass. The loss propagates through
both upscales and the translator on the live paths. Wan 0038 stays frozen.
See [round 9](../../research/ar13_recursive/log.md#round-9--tuning-translators-and-upscalers-together-2026-12-24)
for all controls, including a run from fully released weights.

Axis 192, 1024² output, frozen Ay High, research sampler, EMA, seed 917,
guidance 1, null HFF. Values are patch FID. The T and U swap columns use
only that component from 0083, keeping the other from the starting pair.

| Source | Scale | Starting pair | T swap | U swap | Both |
|---|---:|---:|---:|---:|---:|
| H3 | 2× | 13.953 | 13.992 | 13.913 | 13.948 |
| H3 | 4× | 28.403 | 28.005 | 27.872 | 27.455 |
| FLUX.2 | 2× | 7.250 | 7.281 | 7.047 | 7.039 |
| FLUX.2 | 4× | 17.891 | 17.669 | 17.553 | 17.233 |
| Wan 2.1 | 2× | 8.569 | — | 8.491 | — |
| Wan 2.1 | 4× | 19.695 | — | 19.491 | — |

These differences are small. The FLUX.2 first pass benefits primarily from
the additional upscaler updates. Both components contribute at 4×. H3
standalone translation shifts from 5.820 to 5.946, FLUX.2 from 2.023 to
2.095. Using only 1× and 2× supervision in 0082 helps 2× more
but gives up second-pass quality, including on the third translator. Use the same source pairs at
1,000 images to decide whether the additional stage is worth retaining.

### Sensitivity of generated images

For 16 untouched 1024² H3 and 16 FLUX.2 Klein generations, decode the
4× prediction after changing just one noise seed at a time. Use the
public CPU sampler, seed 917 for translation, scene index then scene
index + 100,000 for the upscaler calls, with an increment of 73,000 at
the selected stage. RF1, High, null HFF and guidance 1. The 500M pilots
use EMA from 0029 or 0025 plus 0036. Each cell gives median RGB RMS
change in byte levels after averaging the 4096² output back to 1024².

| Source | Pair | Translator seed | First pass | Second pass |
|---|---|---:|---:|---:|
| H3 | Steppe 2.0 500M | 7.446 | 5.224 | 1.707 |
| H3 | 500M pilot | 5.738 | 3.758 | .921 |
| FLUX.2 | Steppe 2.0 500M | 1.394 | 1.755 | .816 |
| FLUX.2 | 500M pilot | .578 | 1.349 | .591 |

The 500M pilots became less sensitive to each of the three draws. Changing
the earlier seed has a much greater effect than changing just the final
one. A blurrier output could also be more repeatable, so consult the
reconstruction benchmark and the generated comparisons as well.

## 2026-12-24 update · does an extra projected pass help at 8×?

Start with 128² native codes and enlarge three times to a 1024² image.
Full Axis v1 1k. The public ComfyUI-Steppe nodes use one call per stage,
High on Ay, guidance 1, null HFF and CPU Gaussian draws with seed 917
for translation and image index + 100,000 per additional enlargement.
The 1.x baseline uses its 200M FLUX.2 model, small decoder and released
H3→FLUX.2 translator where applicable. The 2.0 and trained upscalers have 100M
parameters. Each trained chain uses T0029 for H3 or T0025 for FLUX.2 and
EMA weights throughout.

| Patch FID | 1.x | 2.0 | Direct 4× supervision | With projected third step |
|---|---:|---:|---:|---:|
| H3 | 30.2687 | 43.5415 | 21.9715 | 22.9020 |
| FLUX.2 | 14.1231 | 28.1223 | 14.5190 | 15.2088 |

The direct arm, U0064, spends 20% of the updates on two enlargements
with a known RGB target. U0068 reallocates 12 percentage points to a third
step beyond the target, with a projection constraint. At inference, the
direct arm does better even on the third enlargement. U0068 increases
patch FID by .931 ± .109 on H3 and .690 ± .080 on FLUX.2 relative to U0064.
Local standard errors keep all patches from each image together. Compared
with Steppe 1.x, U0064 improves PSNR and LPIPS on both sources. Its FLUX.2
patch FID difference of +.396 ± .280 is inconclusive.

The [round log](../../research/ar13_recursive/log.md) also records seed
repetitions and the advance from exposing a translator to native noise.
Synthetic stress, native reconstruction and real generated codes have
different failure modes. Only the first two have a known RGB target.

## 2026-12-25 update · joint continuation on all 1,000 images

Axis v1 1k, 1024² target, High, null HFF, guidance 1, research sampler,
seed 917. Each stage uses one call. Start at T0029 on H3, T0025 on FLUX.2
and the shared U0070. All weights are EMA. Swap the separately tuned translator
or 100M upscaler with the matching component of the joint model 0083.

| Source | Scale | Steppe 2.0 | Starting pair | Swap T | Swap U | Joint | Joint vs start ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| H3 | 2× | 6.2398 | 4.2204 | 4.3613 | 4.2000 | 4.2866 | +1.57% ± .88 |
| H3 | 4× | 20.3921 | 10.4799 | 10.3622 | 10.2603 | 10.0025 | −4.56% ± .88 |
| FLUX.2 | 2× | 2.0355 | 1.7482 | 1.7627 | 1.6822 | 1.6764 | −4.11% ± .99 |
| FLUX.2 | 4× | 8.9316 | 5.6859 | 5.5010 | 5.4429 | 5.1902 | −8.72% ± .79 |

Patch FID at 4× benefits from both components. For FLUX.2 at 2×, swapping U
alone preserves almost the entire gain. Across these four chains the
[paired analysis](../../scripts/analysis/ar13_recursive/paired_panel.py)
gives −4.02% ± .61 points for the ratio of geometric mean patch FIDs,
+.016 dB PSNR and −.00146 LPIPS. Uncertainty refers to the image sample at
fixed weights and seeds. The standalone trade is measurable. H3 goes from
1.4599 to 1.4894 versus a release value of 1.7157. FLUX.2 goes from .5058
to .5381 versus .5524. Compare independently retraining each component on
the same batches before attributing the effect to gradient coupling.

## 2026-12-25 update · preserving the 1× translator

The same RGB fine-tune can improve paired fidelity but raise patch FID at
the original size. Two adjustments recover most of the gap. First expand
the stand-alone supervision with full-size photo means. Then keep separate
moving means and covariances of the frozen DINO patch features for 1× and
2×. This isolates each distribution loss while keeping the critic shared.
See [the standalone trainer](../../research/ar13_recursive/standalone_v16.py).

Axis v1 1k at 1024², translator only at inference, RF1, EMA, seed 917,
frozen High decoder, null HFF, guidance 1. The last column is the separate
Axis 192 screen, relative to the initial pilot, with U0070 held fixed.

| Source | Stock 1× | Initial pilot | More 1024² photos | Also separate moments | 2× and 4× combined change |
|---|---:|---:|---:|---:|---:|
| Wan 2.1 | .6760 | .7695 | .7347 | .6769 | +.01% |
| Ming | .7081 | .8141 | .7724 | .6983 | −.11% |

The final 1× scores tie the original releases at current sample precision.
The new models add .703 and .668 dB and reduce LPIPS by .00160 and .00193.
Sampling 1× more often also works on Wan but costs some second-pass quality.
See [round 12](../../research/ar13_recursive/log.md#round-12--recover-translation-at-1-2026-12-25)
for controls and paired deltas.

## 2026-12-25 update · which component should learn restoration?

The training sequence takes a native clean mean through variable latent
noise, a native decode and re-encode, translation and enlargement. For the
teacher-free translator experiment only T is trainable. For the upscaler
experiment, the translated inputs come from the fixed warm T. Evaluate four
combinations of the resulting models. Use T0029 or T0088 on H3 and T0025
or T0092 on FLUX.2. Use U0070 or U0097 on both. All use EMA. Both indicates
combining the two independently trained models. The earlier
[component study](../../research/questions/q013_taiga_components.md) addresses a
different question involving decoder updates.

Axis 192, 512² to 1024², RF1, U100, research sampler, seed 917, High,
null HFF, guidance 1. Each cell is the percent change in patch FID from
the clean-trained starting pair on the same test input. Severe adds
.16 standard deviation noise to normalized native codes. JPEG 72 is
applied after native decoding and before re-encoding.

| Input | Starting pair | T | U | Both |
|---|---:|---:|---:|---:|
| H3 clean | 0% | +1.59% | +1.72% | +3.62% |
| H3 severe | 0% | −44.67% | −26.64% | −51.47% |
| H3 JPEG | 0% | +5.86% | +6.18% | +14.94% |
| FLUX.2 clean | 0% | +.01% | +2.28% | +2.64% |
| FLUX.2 severe | 0% | −1.45% | −.63% | −1.52% |
| FLUX.2 JPEG | 0% | +.39% | +17.73% | +18.24% |

The intervention is strongest at the source-specific translator. Heavy
training on noisy round trips in the universal upscaler transfers poorly
to JPEG artifacts. In particular, FLUX.2 is already relatively robust to
the artificial noise. Avoid extrapolating a gain on one specific simulation
to unobserved image generator failures.

## 2026-12-25 update · translator checkpoints retained for comparison

The project switched to upscaler-only research after the first city zoom.
The 22 translator EMAs below are optional results from completed experiments.
Use the released translators to measure what the new upscalers contribute.
These 22 are a complete set of candidates. The clean 192-image screen and
targeted full-set confirmations have different coverage. In particular,
a good chain score does not guarantee a lower standalone patch FID.

| Source | One call | Four calls |
|---|---:|---:|
| MiniMax H3 | 0029 | 0078 |
| FLUX.2 | 0025 | 0079 |
| Wan 2.1 | 0109 | 0039 |
| dinac3 | 0040 | 0048 |
| FLUX.1 | 0041 | 0049 |
| KVAE 3.0 | 0042 | 0050 |
| SD 3.5 | 0043 | 0051 |
| SD 1.5 | 0044 | 0052 |
| SDXL | 0045 | 0053 |
| Ming | 0111 | 0054 |
| Qwen | 0047 | 0055 |

The private checkpoint prefix `ar13_recursive_translators_20261225`
contains the raw research EMAs, their public-format equivalents and
the pinned manifest. [Storage verification](../../scripts/analysis/ar13_recursive/artifacts.py)
read back each file and checked its digest. A second restore to a separate
directory passed [the release check](../../scripts/analysis/ar13_recursive/check_release.py)
for all 22. The original public-format files live in
`outputs/exports/Steppe-Translators-AR13/`. To restore just those,
configure the repository's checkpoint access and run the following commands.

```bash
folder=outputs/exports/Steppe-Translators-AR13
python -I scripts/analysis/ar13_recursive/artifacts.py restore \
  --prefix ar13_recursive_translators_20261225 \
  --digest bbd433ba1a21fa600df62672f31ba33801868bda8b485ff93c5e545435eb9317 \
  --directory "$folder" --only exports
python -I scripts/analysis/ar13_recursive/check_release.py --family translators --release "$folder"
```

The second command also needs the reference manifest and released
weights as described in [the pipeline](../../docs/pipelines/ayvae.md#ar13-frozen-ayvae-fine-tuning).
Omit `--only exports` to restore the training-format candidate files as well.

## 2026-12-25 update · full confirmation of translator restoration

Axis v1 1k at 2×, RF1, released U100 and frozen High, research sampler,
seed 917, null HFF and guidance 1. Apply each of the four held-out
defects from the [restoration screen](../../research/ar13_recursive/log.md#round-10--restoration-inside-a-translator-2026-12-24)
to the same 512² input and measure patch FID against the clean 1024² target.
These tests isolate the translator before changing the upscaler.

| Source | Translator | Clean | Mild | Severe | JPEG | Prior upscale |
|---|---|---:|---:|---:|---:|---:|
| H3 | Released | 6.240 | 9.273 | 124.489 | 9.875 | 19.659 |
| H3 | 0029 | 4.195 | 7.414 | 117.184 | 9.301 | 16.528 |
| H3 | 0088 | 4.327 | 7.120 | 57.775 | 10.106 | 16.261 |
| FLUX.2 | Released | 2.036 | 2.741 | 3.277 | 5.561 | 9.313 |
| FLUX.2 | 0025 | 1.735 | 2.623 | 2.818 | 5.244 | 8.277 |
| FLUX.2 | 0092 | 1.748 | 2.549 | 2.746 | 5.189 | 8.299 |

On H3, restoration training cuts severe-noise patch FID by 50.7%
against 0029. Severe-noise PSNR rises from 19.11 to 21.39 dB and LPIPS
falls from .425 to .304. Clean patch FID worsens by 3.15% and JPEG
by 8.65%. On FLUX.2 the mean of the four damaged patch FID ratios
improves by only 1.55%, with nearly unchanged LPIPS. Retain the clean
0029 and 0025 as the optional one-step translators.
