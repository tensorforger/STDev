# Local 8× RGB and opacity VAE · 2026-12-14 · four RTX 5090s

The production V1 models use two independent encoders and a common 48-channel
code. The [training guide](../../docs/pipelines/vae.md) includes commands to
restore each model from R2. The [decoder comparison](#2026-12-14--which-decoder-to-use)
covers accuracy, latency and preview quality.

## Summary

- **Teacher for quality.** The 72,592-step raw RGB teacher scored .2948 patch
  FID on Axis v1 1k, versus .3076 for AR9 0133, .7150 for FLUX.2 and 1.7010
  for KVAE. With the 105,016-step EMA opacity teacher, AR10 native composite
  patch FID reached 1.4176 versus 1.9603 for 0042. All reconstruction numbers
  use bf16 posterior means and no HFF.
- **WiT for fast decoding.** The 10.17M-parameter joint decoder at 183,672 EMA
  reached .4744 RGB and 3.3627 native composite patch FID. It decoded one
  1024² RGBA image in 6.71 ms versus 197.71 ms for the full teacher.
- **Preview for composition.** The 576,656-parameter standalone preview at
  158,432 raw decoded in .70 ms. Its 256² thumbnails scored 39.80 dB to the
  teacher on 64 photos and 37.19 dB on 64 native layer mosaics.
- **Learnability depends on the task.** Across two 30-minute EMA DiTs, RGB
  Imagenette FID was 78.68 versus 79.06 for 0133. AR10 generation composite
  FID was 57.42 versus 51.25 for 0042, and mask FID was 61.38 versus 53.19.
  These probes use 24 uniform Euler steps, no guidance and no HFF. Keep 0042
  as a generation baseline despite the production teacher's cleaner roundtrips.

## 2026-12-14 · Reference reproduction

The training target is a pair of local encoders with 32 RGB and 16 opacity coordinates.
The [production commands](../../docs/pipelines/vae.md) use the
[0133 RGB recipe](../../research/ar09_vae/log.md#reference-training-recipe) and the
[0042 opacity recipe](../../research/ar10_rgba/log.md#reproducing-the-16-channel-teacher).

All three references use the 1,000 ordered 1024² ground truths of
`axis_v1_1k_flux2_2x`, raw weights, bf16 posterior means, no HFF and no sampling noise.
Reconstructions are clamped and rounded to bytes. Patch FID uses all 16,000
non-overlapping 256² tiles. The first two rows use the single-GPU
[roundtrip benchmark](../../scripts/benchmarks/vae_roundtrip.py). The last tests
[distributed evaluation](../../scripts/pipelines/vae/check_axis.py) on four RTX 5090s.

| Reference | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | MSE ↓ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|
| KVAE-2D-3.0 original | 1.701036 | 0.930844 | 37.3282 | 0.000330124 | 1.4071 |
| FLUX.2 full, klein-4B | 0.715033 | 0.715186 | 36.5657 | 0.000410853 | 1.5773 |
| AR9 0133, 46,960 updates | 0.307572 | 0.231052 | 38.2682 | 0.000318756 | 1.3445 |

All references reproduced the archived patch FID to six decimal places.
The four-GPU check took 44.5 seconds and agreed with the single-GPU 0133
evaluation within 0.000001 on all five metrics. Repeated comparisons on
the same images inform the stopping rule. This makes Axis a validation set.

## Training inputs

The RGB sampler targets 50% 4KLSDB, 30% ReLAION high resolution and 20%
[Curated Danbooru 2026](https://huggingface.co/datasets/aipracticecafe/curated-danbooru-2026).
The [producer](../../src/stdev/pipelines/vae/producer.py) pins each revision and
filters ratings before decoding the illustrations. It rejects the seven known
4KLSDB overlaps and screens all three sources for high centered 32² luminance
correlation to Axis, including mirrors. This heuristic can miss altered crops.
Each source has its own rolling cache of lossless RGB patches. Multiple crops
can come from one downloaded image. Data counts in the trainer refer to crops.

## 2026-12-14 · Reproduction and isolation checks

The [independent opacity model](../../src/stdev/pipelines/vae/alpha.py)
uses 16 transmitted channels, initialized from a fresh projection of the
selected RGB encoder. The [calibration replay](../../scripts/pipelines/vae/calibrate.py)
with historical 0133 reproduced the AR10 raw second-moment basis, spectrum
and variance corrections with zero maximum absolute error. Its leading 16
directions covered 94.2715% of the uncentered energy on the 416 calibration
planes. Those planes come from 384 training subjects and 32 constants.

[The CPU regression test](../../scripts/pipelines/vae/check_alpha.py) matched
all 370 initialization tensors, then reproduced the raw 0042 posterior means
and decoded values exactly on 128², 104×176 and 256×192 inputs. Altering the
entire RGB plane left the opacity code unchanged. The reversible 1/32 curve
had maximum signed FP32 roundtrip error 5.96 × 10⁻⁸ on a 65,536-value ramp.
On the original held-out roundtrips the production stroke scorer reproduced
AR10 counts exactly in all 14 groups at both thresholds.

[The decoder check](../../scripts/pipelines/vae/check_decoders.py) loaded the
archived RGB-only 0165, 0168 and 0170 decoders into the production blocks.
All three reproduced raw FP32 outputs bitwise on three latent shapes. Every
48-channel variant returned four planes with finite decoder gradients while
both supplied encoders stayed frozen. This tests the implementation separately
from the quality of the new weights.

For distillation, [the photo audit](../../scripts/pipelines/vae/check_photos.py)
checked 8,256 source images. There were 8,246 distinct decoded RGB hashes.
Maximum correlation to Axis or a mirror was 0.96590, below the 0.975 rejection
threshold. We kept the first 8,192 distinct images. The 4KLSDB filenames at
all seven known overlap indices agreed with their original shard offsets.
The [crop test](../../scripts/pipelines/vae/check_crops.py) verified the mapping
of each 8×8 output block to its latent cell and deterministic continuation of
the sampler.

[Endpoint replay](../../scripts/analysis/rgba/endpoints.py) matched all original
0042 results, including the 21,348 native faint interior pixels on 14 layers.
At 256² the archived model erased 1.3865% of those pixels, with an absolute
error of 0.1141 byte levels. The [lettering intervention](../../scripts/analysis/rgba/cues.py)
changed RGB at 22,986,087 zero-opacity pixels on 384 fitted text views and
left every positive-opacity pixel intact.

[Paired comparisons](../../scripts/analysis/production_vae/paired_scores.py)
reproduced the four archived FID calculations and all their leave-group-out
estimates within 2 × 10⁻¹¹ of the archived FP64 analyses. For native
reconstruction the 0042 posterior means gave 1.960340 across 8,192
256² renders. The other three tests use the same 128² DiT protocol at
15,136 updates, EMA seed 910, sample seed 810, 24 uniform Euler steps,
no guidance and no HFF. The 0133 photo FID was 122.3517 on 3,925 Imagenette
images. The 0042 layer and mask FIDs were 74.4366 and 75.4281 over 4,096
renders and 2,368 mattes. The photo omissions use 25 groups of 157 items.
For layer and mask scores, 16 balanced groups keep all views and backgrounds
of one subject together. These tests use archived Inception features.


## 2026-12-14 · RGB teacher

The selected RGB teacher is `vae_rgb_v1`, raw step **72,592**. The four RTX
5090s completed 72,600 DDP updates on 904,816 crops. Of those, 453,287 came
from 4KLSDB, 270,988 from ReLAION and 180,541 from general-rated Danbooru.
The online producers committed 180,128, 150,944 and 88,064 crop records
respectively, counting the initial cache fill. These counters include new
crops on repeat visits to a source file. Eight 4KLSDB candidates triggered
the overlap screen. Disk retention was 40 / 24 / 16 GiB.

Each row uses raw or EMA weights as marked, bf16 posterior means, no HFF,
the same Axis v1 1k set and byte rounding as the references above.

| Weights | Elapsed min | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | MSE ↓ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| AR9 0133 raw | 120 | .307572 | .231052 | 38.2682 | .000318756 | 1.3445 |
| 21,920 raw | 60 | .323410 | .254849 | 38.1825 | .000322240 | 1.3588 |
| 29,144 raw | 80 | .309194 | .233106 | 38.2245 | .000319879 | 1.3567 |
| 43,616 raw | 120 | .311948 | .218800 | 38.3235 | .000313890 | 1.3466 |
| 50,864 raw | 140 | .318368 | .213062 | 38.3298 | .000314467 | 1.3479 |
| 65,344 raw | 180 | .298628 | .192171 | 38.4299 | .000309903 | 1.3324 |
| **72,592 raw** | **200** | **.294776** | **.185281** | **38.4396** | **.000309523** | **1.3298** |
| 72,600 raw | 201 | .294841 | .185419 | 38.4410 | .000309575 | 1.3297 |
| 72,600 EMA | 201 | .295915 | .186887 | 38.4358 | .000309575 | 1.3305 |

The six ten-minute checks after minute 80 all failed to set a new patch FID
minimum. Decay therefore began just after the minute-140 evaluation and ran
for one hour, to 5 × 10⁻⁸. The final update group ran after the minute-200
evaluation. Its raw and EMA checkpoints received separate evaluations. The
run spent 11,176 seconds in active training at 81.0 crops/s. Production times
include periodic validation. AR9 charged 120 minutes of training on one GPU.
The comparison changes the data, crop shapes, global batch and training budget.

Patch FID decreased 4.16% and FID decreased 19.81% from 0133. The selected
teacher improved per-image PSNR on 999 photos, with mean change +0.1715 dB
and median +0.1402 dB. It reduced ΔE00 on 931. The sole PSNR regression
was image 0771 at −0.2965 dB. The [audit](../../scripts/analysis/production_vae/audit_run.py)
checked the sample order, all 22 evaluations against TensorBoard, all 356
Adam step counters, the four RNG states and the R2 records for steps 21,920,
43,616, 65,344 and 72,600. Every downloaded training checkpoint matched the
local SHA-256 and loaded. The selected FP32 file is
`checkpoints/vae_rgb_v1/steppe_vae_rgb_v1_raw_step72592.safetensors` in R2,
SHA-256 `dc1a06a54d54d861c4abf118e4e482a5073cb5d8b9aad32c4c51c761f3880a49`.


## 2026-12-14 · RGB learnability

The [paired Imagenette probe](../../scripts/pipelines/vae/learnability.py)
used two independent training seeds. Within each seed, 0133 and the new
RGB teacher shared identical DiT initialization, training draws, actual
updates and elapsed time. The 21.925M-parameter DiTs use batch 192 and
EMA weights. Each row generates 3,925 class-conditional 128² photos with
24 uniform Euler steps, label permutation seed 710 and sampling seed 810,
without guidance or HFF. Both VAEs use raw bf16 posterior means and
train-only channel statistics. Clean reconstruction FID on the validation
set was 2.41662 for 0133 and 2.11325 for the selected RGB model.

| Seed | EMA snapshot | 0133 FID | RGB FID | 0133 KID | RGB KID | 0133 class % | RGB class % |
|---:|---|---:|---:|---:|---:|---:|---:|
| 910 | 5 min, 14,752 | 124.452 | 123.746 | .07722 | .07815 | 56.94 | 56.08 |
| 911 | 5 min, 14,752 | 122.708 | 122.047 | .07568 | .07726 | 54.70 | 55.31 |
| 910 | Matched 15,136 | 122.352 | 121.887 | .07550 | .07642 | 58.14 | 57.07 |
| 911 | Matched 15,136 | 121.473 | 121.222 | .07442 | .07644 | 55.29 | 55.95 |
| 910 | 30 min, 89,072 | 79.872 | 78.968 | .04152 | .04177 | 74.88 | 75.82 |
| 911 | 30 min, 89,072 | 78.239 | 78.383 | .04020 | .04099 | 75.95 | 76.03 |

The exact AR9 initial weights and draw fingerprint at update 15,136
reproduced its 122.351715 FID for seed 910. At 1,800.85 active seconds
the two-seed mean was 79.06 for 0133 and 78.68 for the production teacher.
Paired FID differences were −0.904 (sampling SE 0.624) and +0.144
(SE 0.727). The 8-pixel boundary ratio fell from 1.0293 to 1.0235 and
1.0231 respectively. KID rose slightly on both seeds. The evidence supports
comparable RGB learnability. The run `vae_rgb_dit_v1` also retains all
3,925 predictions per seed and each input VAE for replaying the decoders.
The distributed Axis replay reproduced the original and 0133 patch feature
arrays byte for byte against AR9's `0133_0.json` digests.

### 2026-12-14 · RGB generation against FLUX.2 and KVAE

The [AR9 references](ar09_generation.md#update-2026-12-12--a-second-four-way-30-minute-comparison)
and both local models used the same Imagenette 128² protocol above. All four
seed-911 runs have identical initial DiT weights (SHA-256 prefix
`0bf3e3910247e7`), batch 192, EMA .999, sampling seed 810 and 3,925 generations
with 24 uniform Euler steps, no guidance or HFF. Each VAE decodes its own
predictions. The generation metrics therefore include decoder quality.

| Frozen RGB VAE | 30 min updates | Generation FID ↓ | KID ×1k ↓ | Class accuracy ↑ | Reconstruction FID ↓ |
|---|---:|---:|---:|---:|---:|
| KVAE-2D 3.0 original | 87,104 | 67.39 | 33.20 | 80.64% | 3.420 |
| FLUX.2 full | 87,104 | 69.39 | 32.33 | 80.38% | 2.761 |
| AR9 0133 raw | 89,072 | 78.24 | 40.20 | 75.95% | 2.417 |
| Production RGB raw 72,592 | 89,072 | 78.38 | 40.99 | 76.03% | 2.113 |

The two reference DiTs ran for 1,800.72 active seconds, the two local
DiTs for 1,800.85 seconds. The local pair completed 2.3% more updates.
The production teacher led on reconstruction and trailed FLUX.2 by
9.00 generation FID and KVAE by 11.00. An independent check at exactly
15,136 updates with seed 910 gives the same ordering between the released
and local models. With matching initialization and training draw fingerprints,
generation FID was 108.88 for KVAE, 116.52 for FLUX.2, 122.35 for 0133
and 121.89 for production.

#### Does reconstruction quality explain the generation gap?

The [reference check](../../scripts/analysis/production_vae/rgb_references.py)
repeats the [AR9 control](ar09_generation.md#2026-12-13--controlling-for-reconstruction-in-generation-fid)
for the same 30-minute seed-911 EMA models, 24 Euler steps and no guidance or HFF.
Keep all 3,925 generations fixed. Replace the reference photos with their
reconstructions under the corresponding frozen VAE. The last three columns use
the [velocity test](../../research/ar09_vae/learnability/train.py) before decoding.
They measure mean squared error on standardized latent coordinates for 100
validation examples per class, with the same noise draws at each noise fraction.

| RGB VAE | FID to photos ↓ | FID to own reconstructions ↓ | MSE at 0.2 | MSE at 0.5 | MSE at 0.8 |
|---|---:|---:|---:|---:|---:|
| KVAE-2D 3.0 original | 67.39 | 65.61 | 1.1125 | .8571 | .8258 |
| FLUX.2 full | 69.39 | 67.89 | 1.1668 | .9589 | .8867 |
| AR9 0133 raw | 78.24 | 77.25 | 1.1416 | .9230 | .8152 |
| Production RGB raw 72,592 | 78.38 | 77.73 | 1.1249 | .8950 | .7986 |

Using each VAE's own reconstructions preserves the ranking. The production
teacher trails FLUX.2 by 9.83 and KVAE by 12.11 FID on that comparison.
It also has the smallest velocity error at 0.8. Low latent error at one
noise level alone does not predict the quality of a full sampling trajectory.
The test controls for the average reconstruction shift. Decoder responses to
generated codes can still differ. The result supports a generation gap for
this small DiT, and leaves the encoder's individual contribution unresolved.


## 2026-12-14 · Opacity initialization and references

For the opacity copy, the leading 16 directions of the new uncentered
grayscale moment captured 94.2591% of the energy, versus 94.2715% for 0133.
The new [calibration](../../scripts/pipelines/vae/calibrate.py) uses the same
416 training inputs and has SHA-256
`ef3616206824d2f220b3a982acd4a776713b36a7582565fd9a67f76b5a2e8342`.
On two real batches the [initialization test](../../scripts/pipelines/vae/check_alpha.py)
verified exact transfer of all 356 RGB tensors and nonzero gradients in all
370 opacity tensors by the second step. The four initially inactive tensors
were the inputs and biases behind two zero-initialized projections.

The [reference check](../../scripts/pipelines/vae/check_native.py) reproduced
the following rows from AR10 on four GPUs. Use frozen raw bf16 posterior
means, no HFF, 1,024 held-out native subjects, two 256² views and four
backgrounds per view. The oracle replaces the decoded opacity with the
source matte. It needs extra information unavailable in normal operation.

| Reference | Composite patch FID ↓ | PSNR, dB ↑ | LPIPS ↓ | Alpha MAE ↓ | Edge MAE ↓ |
|---|---:|---:|---:|---:|---:|
| 0133 with true alpha | 1.364506 | 51.2007 | .001761 | .000000 | .000000 |
| Ming, 16 channels total | 2.788292 | 39.0731 | .011693 | .007971 | .044784 |
| AR10 0042, 32 + 16 channels | 1.960340 | 45.8175 | .005200 | .002760 | .017296 |


## 2026-12-14 · Independent 16-channel opacity teacher

The [opacity run](../../src/stdev/pipelines/vae/alpha_training.py) `vae_alpha_v1`
started from the selected 72,592-step RGB weights with independent trainable
parameters and a 1/32 reversible grayscale shoulder. Its loss was signed
grayscale L1 plus 0.0001 times the sum of the 16 KL terms divided by 32.
The four GPUs processed 1,764,576 crops in 12,460.8 active seconds (141.6/s).
Half were opaque controls. The other half comprised 221,323 text, 158,326 art,
105,995 cutout, 132,216 soft, 44,263 effects and 220,165 fur crops from four
views of 20,389 training subjects. The four shapes were 256², 192×256,
256×192 and 192², sampled with 70/10/10/10 percent probability by step.

The table uses the AR10 native validation set and protocol above. All rows
use bf16 posterior means and no HFF. Production rows keep the RGB parent
frozen. Minutes include periodic evaluation. The [full history](../../scripts/analysis/production_vae/curves.py)
can be drawn from the 25 evaluations in `outputs/training/vae_alpha_v1/`.

| Step and weights | Minute | Composite patch FID ↓ | PSNR, dB ↑ | LPIPS ↓ | Alpha MAE ↓ | Edge MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| AR10 0042 raw | — | 1.960340 | 45.8175 | .005200 | .002760 | .017296 |
| 5,136 raw | 10 | 1.870202 | 46.1374 | .005132 | .002830 | .017935 |
| 28,000 raw | 60 | 1.587117 | 47.7146 | .003609 | .002116 | .012797 |
| 50,576 raw | 110 | 1.431805 | 48.2819 | .003204 | .001907 | .011023 |
| 77,728 raw | 170 | 1.443646 | 48.5403 | .003063 | .001827 | .010266 |
| 105,008 raw | 230 | 1.419027 | 48.9929 | .002944 | .001701 | .009167 |
| 105,016 raw | 231 | 1.419131 | 48.9943 | .002941 | .001701 | .009168 |
| **105,016 EMA** | **231** | **1.417564** | **48.9918** | **.002941** | **.001702** | **.009175** |

Six consecutive evaluations failed to beat the minute-110 patch FID.
The learning rate decayed from 5 × 10⁻⁶ to 5 × 10⁻⁸ over one hour after
the minute-170 check. The terminal EMA narrowly won on composite patch FID.
Raw weights had slightly lower alpha error. Relative to 0042, the selected
pair reduced composite patch FID by 27.69%, edge MAE by 46.95% and overall
alpha MAE by 38.34%. Reusing these subjects to choose weights makes them
a validation set. The composite comparison changes both branches.

All five Axis v1 1k RGB scores remained exactly equal to those of the selected
RGB parent. On the true 1024² opaque input the EMA had opacity MAE 1.44 × 10⁻⁶
and maximum error 0.000112. Every pixel rounded to 255. The audit verified
all 370 optimizer counters, the four RNG states and TensorBoard records.
R2 downloads of steps 28,000, 55,088, 82,296 and 105,016 matched local
SHA-256 digests and loaded. The selected FP32 file is
`checkpoints/vae_alpha_v1/steppe_vae_alpha_v1_ema_step105016.safetensors`,
SHA-256 `d77d86587ca0ae545e52c39e8746b34a1850327287f8bd49b1d5ce39212894ec`.

## 2026-12-14 · Generation with 48 channels

The [layer probe](../../scripts/pipelines/vae/layer_learnability.py)
`vae_alpha_dit_v1` compares the original 0042 pair with raw RGB at 72,592 and
EMA opacity at 105,016. Both encode to 32 + 16 bf16 posterior means, standardized
using the 37,888 AR10 generation training views. Each 21.974M-parameter DiT
uses batch 192 and EMA weights. Use the same class permutation (seed 710),
24 uniform Euler steps, initial noise seed 810 and no guidance or HFF on 128²
images. Composite FID uses 4,096 renders of 2,048 color-trusted predictions.
Mask FID includes all 2,368 predictions. The clean row encodes and decodes
the held-out targets directly. Lower scores are better.

| Seed | Snapshot | 0042 composite FID | New pair | 0042 mask FID | New pair |
|---|---|---:|---:|---:|---:|
| — | Clean roundtrip | 6.516 | 4.894 | 5.000 | 3.158 |
| 910 | 5 min, 14,512 | 74.717 | 81.448 | 75.489 | 85.778 |
| 911 | 5 min, 14,512 | 77.326 | 82.166 | 76.996 | 87.900 |
| 910 | Matched 15,136 | 74.437 | 81.753 | 75.428 | 84.838 |
| 911 | Matched 15,136 | 74.244 | 78.815 | 74.478 | 85.026 |
| 910 | 30 min, 86,976 | 50.013 | 56.735 | 51.462 | 60.496 |
| 911 | 30 min, 86,976 | 52.479 | 58.111 | 54.912 | 62.259 |

Seed 910 reproduced AR10's 0042 FIDs of 74.436629 and 75.428084, initial
weights and training draw digest at 15,136 updates. All four learners ran
for 1,800.06 active seconds. The 12 EMA files and raw prediction sets were
finite, class sequences matched, and all 48 FID and KID log entries agreed
with TensorBoard. At 30 minutes the two composite FID increases were
6.72 ± 0.78 and 5.63 ± 0.56. The mask FID increases were 9.03 ± 0.82
and 7.35 ± 0.87. These are [paired sampling standard errors](../../scripts/analysis/production_vae/paired_scores.py)
from 16 balanced omissions. Each omission kept both views of each subject
together. All 16 differences had the same sign for both metrics and seeds.

The new pair improves clean reconstruction but makes generation harder
for this small DiT. At 30 minutes composite KID also rose in every
color-trusted class for both seeds. On 1,024 held-out examples with noise
fraction 0.8 the mean velocity MSE for the final 16 coordinates increased
from .4511 to .4779. At 0.2 it fell from .4068 to .3966. Both pairs
underestimate overall foreground coverage, averaging .2042 and .2047
against the real .2419. There is no comparable regression in the independent
32-channel RGB test. The layer probe changes both code spaces and cannot
assign a causal share to either encoder or decoder. Preserve 0042 as the
small-generator control.

## 2026-12-14 · Packaged teacher and branch checks

The [complete teacher](../../scripts/pipelines/vae/export.py) combines raw RGB
at 72,592 and EMA opacity at 105,016. The bf16 file in R2 is
`checkpoints/vae_alpha_v1/steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors`,
SHA-256 `15ca87961ba7f9fefbf3b46fa65ac01ae065e3a4c70cde743291f0ebdac364d7`.
The accompanying JSON has the same stem. Downloading into a fresh directory
and decoding a non-square input worked without access to the optimizer state.

[Validation from the serialized weights](../../scripts/analysis/production_vae/validate_bundle.py)
repeated the Axis v1 1k and AR10 native scores using bf16 posterior means,
no HFF and the original protocols. The Axis patch FID change against 0133
was −.01280 ± .00109. The native composite patch FID change against 0042 was
−.54278 ± .03922. These paired sampling errors group the 16 patches of each
photo and the eight renders of each foreground. All 20 Axis group omissions
and all 16 native omissions favored the production model.

Exchanging the independent branches separates the two improvements. Each row
uses the same 8,192 native composites. True alpha requires the source matte.

| RGB | Opacity | Composite patch FID ↓ | PSNR, dB ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| 0133 raw | 0042 raw | 1.960340 | 45.8175 | .005200 |
| 72,592 raw | 0042 raw | 1.805174 | 46.3270 | .004905 |
| 0133 raw | 105,016 EMA | 1.607677 | 48.2901 | .003255 |
| 72,592 raw | 105,016 EMA | 1.417564 | 48.9918 | .002941 |
| 0133 raw | True alpha | 1.364506 | 51.2007 | .001761 |
| 72,592 raw | True alpha | 1.176516 | 52.2106 | .001434 |

Both replacements improve reconstruction with the other branch held fixed.
The larger change comes from the opacity replacement in both comparisons.

### Opacity outside the selection metric

Two 256² views per held-out AR10 subject, raw 0042 versus the same packaged
teacher, bf16 posterior means, no HFF. The 500 AIM subjects, 160 fur subjects
and two bubble subjects were excluded from the selection score. Across the four
native categories the highest alpha MAE came from soft layers in both models.

| Set | 0042 alpha MAE | New alpha MAE | 0042 edge MAE | New edge MAE |
|---|---:|---:|---:|---:|
| All 1,686 | .002657 | .001730 | .017484 | .010291 |
| Native 1,024 | .002760 | .001702 | .017296 | .009175 |
| Text | .001351 | .000612 | .015865 | .007007 |
| Art | .001664 | .000859 | .012697 | .006478 |
| Cutout | .005056 | .003416 | .025923 | .015045 |
| Soft | .008958 | .006576 | .027032 | .018859 |
| AIM | .002772 | .001956 | .018012 | .012050 |
| Fur | .001655 | .001214 | .017204 | .012029 |
| Bubbles | .001703 | .001182 | .004372 | .002870 |

At opacity threshold 128, thin-text Dice over both views rose from .8821
to .9478. The 384 fitted text views alone scored .9445. Extending the
foreground color, replacing it with a flat gray, or substituting a photo
did not change any opacity bytes. On the 21,348 faint interior pixels
with values 1–4, byte MAE fell from .1141 to .0671. The share lost entirely
increased slightly from 1.39% to 1.42%. Keep continuous coverage through
decoding and avoid a low-end cutoff.

The [fade test](../../scripts/analysis/production_vae/opacity.py) measures
mean coverage Dice on active native subjects out of 128. Each column gives
the maximum source opacity in byte units. Both models use the trained 1/32
shoulder without additional processing.

| Model | 1 | 4 | 8 | 32 | 128 | 255 |
|---|---:|---:|---:|---:|---:|---:|
| 0042 raw | .8979 | .9158 | .9496 | .9686 | .9762 | .9803 |
| 105,016 EMA | .9355 | .9657 | .9724 | .9805 | .9845 | .9872 |

Adding Gaussian noise at 10% of each channel's training standard deviation
(seed 765) increased the native change in opacity relative to a clean decode
from .003436 with 0042 to .004033 with the new teacher. Despite this greater
sensitivity, the noisy output still had lower MAE to source (.006137 vs
.006647). RGB-only noise had exactly zero effect on opacity. Replacing all
invisible RGB with random values also had zero effect on opacity.

The packaged teacher replayed all 3,925 RGB predictions per seed byte for byte
with the actual opaque code. It reproduced both 30-minute RGBA generation
scores. Repeating the seed-910 DiT sampler also reproduced all 2,368 final
raw 48-channel predictions exactly, including the endpoints of the first
128 [preview trajectories](../../scripts/analysis/production_vae/preview.py).

## 2026-12-14 · Joint decoder inputs

The [pair builder](../../scripts/pipelines/vae/cache_pairs.py) used the same
two frozen teachers, raw RGB at 72,592 and EMA opacity at 105,016. It encoded
whole frames at bf16 posterior means with no HFF. Aligned training crops
contain 32² raw FP16 codes and 256² teacher RGB bytes plus continuous FP16
signed gray. The [sampler](../../src/stdev/pipelines/vae/pairs.py) supplies
two opaque photos, an intact layer and an independent photo and matte per
four examples. Separate full-resolution templates for 640² and 1024² keep
the opaque encoder's real boundary conditions.

| Source | Full resolution | Examples |
|---|---:|---:|
| 4KLSDB | 1024² | 8,192 |
| ReLAION | 640² | 4,928 |
| General-rated Danbooru | 640² | 3,264 |
| AR10 layers | 256² | 81,556 |

The frozen plan `vae_pairs_v1` skipped seven ReLAION shards with repeated
RGB bytes. The two online sources contributed 8,192 distinct crop hashes.
After the four-rank build, all 2,942 arrays in 1,152 directories passed
the SHA-256 readback. The arrays occupy 76.86 GiB. The plan and completed
manifest both have SHA-256
`a11047bcf1f0f374ed933c142389aa79c792ae2c9ae8b79211ed860947e19d6c`.

## 2026-12-14 · Main joint WiT

`vae_wit_v1` trains a single [10,173,712-parameter decoder](../../src/stdev/pipelines/vae/decoder.py)
from scratch. Raw 48-channel codes feed four shifted-window blocks of width
384, a 192/96 head with direct latent conditioning from initialization, and
four output channels. Three carry signed RGB. The fourth uses the teacher's
inverse grayscale shoulder. The two trained encoders remain frozen. The
[objective](../../src/stdev/pipelines/vae/distillation.py) is RGB L1 plus
0.25 × (VGG LPIPS + 0.6 × normalized Gram) plus signed gray L1.

The global batch was 32, twice the AR9 batch. At this size the four GPUs
sustained 816.3 crops/s over 7,200.1 active seconds. The trainer used
2,938,752 opaque photos, 1,469,376 intact RGBA examples and 1,469,376
independent combinations. AdamW warmed to 0.0003 over 400 updates,
then held that peak through minute 60 of active training. Linear decay
over the remaining hour reached 0.000003. EMA decay was .999.

The RGB columns use Axis v1 1k and the composite columns use the AR10
1,024-subject native validation set. Both use bf16 posterior means and
no HFF. Minutes include validation. The teacher row uses raw RGB at 72,592
and EMA opacity at 105,016. Lower patch FID and higher PSNR are better.

| Weights | Minute | RGB patch FID | RGB PSNR, dB | Composite patch FID | Composite PSNR, dB | Edge MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | — | .294776 | 38.4396 | 1.417564 | 48.9918 | .009175 |
| 15,560 raw | 10 | 1.425043 | 34.6745 | 6.770140 | 35.3330 | .066086 |
| 44,568 raw | 30 | .858070 | 35.7060 | 5.602657 | 38.2895 | .037063 |
| 88,200 raw | 60 | .693469 | 36.3773 | 4.488854 | 40.8174 | .029879 |
| 131,592 raw | 90 | .570988 | 36.8338 | 3.969126 | 41.9864 | .026011 |
| 175,160 raw | 120 | .484984 | 37.1219 | 3.310170 | 43.3181 | .022131 |
| 183,672 raw | 126 | .476159 | 37.1437 | 3.361172 | 43.4035 | .021819 |
| **183,672 EMA** | **126** | **.474350** | **37.1427** | **3.362721** | **43.4028** | **.021837** |

The terminal EMA had the lowest geometric mean of the two patch FIDs
(1.262976). The second hourly checkpoint at 175,160 had lower composite
patch FID. It remains available for applications prioritizing that score.
All 14 evaluations matched TensorBoard. The three R2 training checkpoint
downloads passed the SHA-256 and optimizer checks at 88,200, 175,160 and
183,672. Both the complete VAE and the standalone decoder passed an
independent R2 restore and produced identical outputs on raw and normalized
codes for a non-square input.

### Main WiT on fixed inputs

The [package comparison](../../scripts/analysis/production_vae/compare.py)
verified exact equality of all 232 stored encoder tensors between the teacher
and the selected WiT. Against the teacher the Axis v1 1k patch FID difference
was +.17957 ± .00586 and the AR10 native composite difference was
+1.94516 ± .10595. All paired omissions favored the teacher. On opaque Axis
photos, .00117% of decoded pixels fell below byte 255. Mean continuous
opacity error was .000030.

The packaged WiT keeps each encoder independent, but the joint decoder can
use RGB to predict opacity. On the [AR10 response check](../../scripts/analysis/production_vae/opacity.py),
randomizing RGB at fully transparent pixels changed native opacity by .002413
MAE, versus zero for the teacher. Substituting a photo behind the 384 fitted
text masks lowered thin Dice from .8585 to .8456. The teacher held at .9445
in both conditions. Storing RGB under transparent pixels consistently matters
for the joint decoder.

The [tile test](../../scripts/analysis/production_vae/performance.py) used Axis
0350, Axis 0841 and a 16-layer mosaic. Keeping the input shape fixed, changing
every value beyond the 24-cell context produced zero change inside the 256²
central core for both the encoders and decoders. Changing shapes for actual
512² core tiling introduced small bf16 rounding differences. The maximum
per-image RMS difference in the WiT decode was .000766 RGB and .000580 alpha
in unit pixels. The corresponding teacher differences were .000559 and
.000193. Standardizing and then reversing the supplied statistics left the
full-frame bf16 decodes unchanged on all three inputs.

## 2026-12-14 · Preview

`vae_preview_v1` trains the 576,656-parameter five-convolution preview
from scratch. It uses three successive 2× pixel shuffles, with 128, 64
and 32 feature channels. It receives the same raw codes and teacher
targets as the WiT. Keep the 0.0003 peak rate, 400-step warmup and final
half decay, with global batch 16 and Gram coefficient 1.2 inside the
perceptual term. In 1,800.0 active seconds it saw 1,267,456 opaque
examples, 633,728 intact layers and 633,728 independent combinations.

The evaluation protocol is identical to the main WiT. The teacher row
uses 72,592 raw RGB and 105,016 EMA opacity, with bf16 posterior means
and no HFF on Axis v1 1k and AR10 native composites. Minutes include
periodic validation.

| Weights | Minute | RGB patch FID ↓ | RGB PSNR, dB ↑ | Composite patch FID ↓ | Composite PSNR, dB ↑ | Edge MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | — | .294776 | 38.4396 | 1.417564 | 48.9918 | .009175 |
| 52,976 raw | 10 | 5.382015 | 30.3721 | 15.062418 | 29.6540 | .131156 |
| 103,304 raw | 20 | 4.250878 | 31.1786 | 11.509585 | 31.5342 | .112870 |
| 153,520 raw | 30 | 2.893757 | 32.2773 | 10.080290 | 32.7432 | .100652 |
| 158,432 EMA | 31 | 2.897947 | 32.3189 | 10.059857 | 32.7799 | .101112 |
| **158,432 raw** | **31** | **2.887337** | **32.3117** | **10.055234** | **32.7861** | **.101117** |

The terminal raw decoder had the lowest geometric mean (5.388214) and
both individual patch FIDs. All five evaluations matched TensorBoard.
The training checkpoint passed the R2 download and optimizer checks.
The [paired comparisons](../../scripts/analysis/production_vae/paired_scores.py)
against the teacher gave an increase of 2.5926 ± .0621 for Axis patch
FID and 8.6377 ± .2626 for native composite patch FID.

## 2026-12-14 · Which decoder to use

All three packages accept the same 32 RGB and 16 opacity coordinates.
The following rows use bf16 posterior means and no HFF on Axis v1 1k
and AR10 native composites. Decode times measure one 1024² RGBA frame
on an RTX 5090. The [full comparison CSV](production.csv) includes
weight hashes, timing, memory, opacity, generation and preview measurements.

| Package | Axis patch FID ↓ | RGB PSNR, dB ↑ | Native composite patch FID ↓ | Alpha edge MAE ↓ | Decode ms ↓ |
|---|---:|---:|---:|---:|---:|
| AR9 0133 + AR10 0042 raw | .3076 | 38.27 | 1.960 | .0173 | — |
| Teacher, RGB raw 72,592 + opacity EMA 105,016 | .2948 | 38.44 | 1.418 | .0092 | 197.71 |
| Joint WiT, EMA 183,672 | .4744 | 37.14 | 3.363 | .0218 | 6.71 |
| Preview, raw 158,432 | 2.8873 | 32.31 | 10.055 | .1011 | .70 |

The teacher and main WiT both clear the 0.75 Axis patch FID target in
[the project plan](../../CONTEXT.md#8-plan). That target covers RGB
reconstruction only. For a downstream generator, compare the teacher and
intended deployment decoder on identical predicted codes. No production
upscaler or translator was evaluated in this run.

[The comparison](../../scripts/analysis/production_vae/compare.py) verified
that both joint models preserve all 232 stored encoder tensors exactly and
share the same normalization and generated inputs. Both full VAE packages
and the two standalone decoders were downloaded from R2 and verified
independently. The standalone models matched their full packages on CPU
and GPU for both raw and standardized codes.

The [rectangular input test](../../scripts/pipelines/vae/check_inference.py)
checked two native mosaics at seven sizes per package on GPU, including
504×776 and 1024×640. With both encoding and decoding tiled at 384²,
the largest RGBA RMS deviation from a full roundtrip was .000652 for the
teacher, .000778 for WiT and .000680 for preview. These differences are on
the unit scale, with bf16 posterior means and no HFF. Altering only RGB left
all 16 opacity coordinates unchanged. Replacing the opacity with a full
opaque plane exactly matched the helper for 32-channel image codes.

### Decode time and memory

Batch one, 1024² RGBA, eager bf16 on the same RTX 5090, no HFF. Each row
uses posterior means from the same Axis photo. The [timing code](../../scripts/analysis/production_vae/performance.py)
uses three warmups and ten synchronized calls. Weight size covers both
encoders and the relevant decoder or decoders. Peak allocation is the
extra GPU memory used by a single decode. Speedup refers to decoding alone.

| Model | Decoder parameters | Full weights MiB | Encode ms | Decode ms | Decode p95 ms | Peak MiB | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher, RGB raw 72,592 + opacity EMA 105,016 | 101,607,046 | 326.43 | 66.65 | 197.71 | 215.29 | 1,673 | 1× |
| WiT, EMA 183,672 | 10,173,712 | 152.04 | 65.04 | 6.71 | 6.77 | 258 | 29.5× |
| Preview, raw 158,432 | 576,656 | 133.73 | 67.22 | .70 | .72 | 58 | 283.2× |

The two students reduce decoding cost. Encoding still costs about 66 ms.
The 19.41 MiB WiT and 1.10 MiB preview standalone files can share raw
codes with an existing encoder or generator.

### Fixed 30-minute DiT predictions

Each row replays the [same saved codes](../../scripts/analysis/production_vae/replay.py)
from the production encoders' two DiT tests. Use 24 uniform Euler steps,
sampling seed 810 and no HFF or guidance. The weights and number of samples
per seed are as in the two probe sections above. The RGB test appends the
actual opaque code to all 3,925 generations per seed. The layer test uses
all 48 predicted coordinates. Each cell gives FID for seed 910 then 911.

| Decoder | Imagenette RGB | AR10 composites | AR10 masks |
|---|---:|---:|---:|
| Teacher, raw RGB + EMA opacity | 78.97 / 78.38 | 56.74 / 58.11 | 60.50 / 62.26 |
| WiT, EMA 183,672 | 87.17 / 87.00 | 60.75 / 61.69 | 66.74 / 68.35 |
| Preview, raw 158,432 | 111.96 / 111.81 | 66.64 / 67.91 | 82.32 / 83.52 |

Choose the teacher for evaluating generators, fine strokes, or independent
opacity editing. The WiT trades some fidelity for much faster final decoding.
An encoder-compatible decoder swap alone changes all three generation FIDs.

### Live previews

The [preview check](../../scripts/analysis/production_vae/preview.py)
compares both students with the teacher's decode of the exact same codes.
Numbers are mean per-view PSNR in dB over black and white composites.
The first two columns use 64 Axis photos and 64 mosaics of 1,024 held-out
native layers. Downsample premultiplied RGBA from 1024² to 256² by area
averaging. The last four columns use clean estimates at the original 128²
from the first 128 seed-910 RGBA DiT trajectories, 24 uniform Euler steps,
without guidance or HFF.

| Decoder | Photos | Mosaics | Euler 1 | Euler 5 | Euler 12 | Euler 24 |
|---|---:|---:|---:|---:|---:|---:|
| Teacher, raw RGB + EMA opacity | reference | reference | reference | reference | reference | reference |
| WiT, EMA 183,672 | 49.73 | 50.08 | 39.56 | 35.72 | 39.02 | 39.24 |
| Preview, raw 158,432 | 39.80 | 37.19 | 34.12 | 31.14 | 31.21 | 31.05 |

Returning a 256² premultiplied RGBA8 thumbnail to CPU RAM took .86 ms
for preview and 7.61 ms for WiT. For a 4096² canvas, the preview returned
1024² pixels in 11.76 ms (p95 19.67 ms, 960 MiB peak activation memory).
The timing uses 12 calls after three warmups. The 4096² input repeats a
1024² latent grid for timing only. Use preview to judge composition during
sampling. Thin text Dice at threshold 128 was .4344, against .8652 for
WiT and .9478 for the teacher. The preview is unsuitable for inspecting
opacity edges or judging final lettering.

### Artifacts and recovery

All four runs live in the R2 bucket `checkpoints`. A full inference bundle
includes both encoders and its training-only channel statistics. Each student
also has a standalone decoder with the same statistics. Use
[the restore commands](../../docs/pipelines/vae.md#use-the-trained-v1-models)
and check the included manifest against the downloaded bytes.

| R2 prefix | Selected FP32 component | Resumable steps |
|---|---|---|
| `vae_rgb_v1` | `steppe_vae_rgb_v1_raw_step72592.safetensors` | 21,920 · 43,616 · 65,344 · 72,600 |
| `vae_alpha_v1` | `steppe_vae_alpha_v1_ema_step105016.safetensors` | 28,000 · 55,088 · 82,296 · 105,016 |
| `vae_wit_v1` | `steppe_vae_wit_v1_ema_step183672.safetensors` | 88,200 · 175,160 · 183,672 |
| `vae_preview_v1` | `steppe_vae_preview_v1_raw_step158432.safetensors` | 158,432 |

| R2 object in `checkpoints` | SHA-256 |
|---|---|
| `vae_alpha_v1/steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors` | `15ca87961ba7f9fefbf3b46fa65ac01ae065e3a4c70cde743291f0ebdac364d7` |
| `vae_wit_v1/steppe_rgba_vae_wit_v1_bf16.safetensors` | `71d20bfcc5d912f09e7eea496a67d1bfcbe794def3c256c22f8dbaed9f969eed` |
| `vae_wit_v1/steppe_rgba_decoder_vae_wit_v1_bf16.safetensors` | `18e4a91f93d33daedc0a892e968853b45cfad91ae1021ac1f3628a56c49dad77` |
| `vae_preview_v1/steppe_rgba_vae_preview_v1_bf16.safetensors` | `008d94861b614058802856e40255e7210dc264b44053a3994e2988e5c83dc2f7` |
| `vae_preview_v1/steppe_rgba_decoder_vae_preview_v1_bf16.safetensors` | `97019432a5b2f425432aab200b5a30413098f575e26a692ba8f844928556cd7e` |

The run audits checked all 66 reconstruction evaluations and verified
12 resumable checkpoints after download. The DiT audits separately checked
364 TensorBoard scalar readings, 16 EMA files and 16 sets of predicted codes.
Training logs and DiT predictions are local under `outputs/training/`.
The full comparison CSV is under `outputs/benchmarks/steppe_vae/`.

The four production stages, both DiT comparisons, pair preparation and
validation took about 12 hours on the four RTX 5090s. Only `wit` and
`preview` were trained as joint decoders. The `small` and `large` presets
remain untrained. The [fresh-machine export check](../../docs/pipelines/vae.md#what-survives-a-machine-change)
used the verified teacher's normalization in place of the local DiT record.
It reproduced the full WiT and its standalone decoder byte for byte and
rejected a mismatched RGB step.
