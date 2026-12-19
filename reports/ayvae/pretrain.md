# Steppe–AyVAE RGBA base pretrain

## 2026-12-16 · Launch and early checks

`ayvae_pretrain_v1` started training at 03:17:52 UTC on eight RTX 5090s.
The 502,302,560-parameter model trains on seven devices. GPU 3 encodes
new data and runs evaluations. The [sizing study](scaling.md) explains the
choice of model. The [production guide](../../docs/pipelines/ayvae.md#production-pretrain)
covers the clock, data quotas, launch, controls, diagnostics and recovery.

### Axis v1 1k

The hour-one snapshot was taken at step 4,800, during the 2 h 24 min LR
warmup. Raw weights had lower patch FID than decoded Ay plus bicubic.
Bicubic led on full-image FID, PSNR and roundtrip agreement. The short
sizing trials had completed their LR decay by hour one, so their endpoints
represent a different part of training.

| Weights or reference | Patch FID ↓ | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|---:|
| Ay high oracle | 0.2945 | 0.1853 | 38.44 | 0.6564 | 0.837 |
| Decoded Ay low + bicubic | 7.6734 | 0.9734 | 32.04 | 4.2880 | 1.541 |
| 1 h raw | 5.1542 | 3.5660 | 28.91 | 11.2030 | 2.287 |

The [benchmark](../../src/stdev/pipelines/ayvae/pretrain/benchmark.py)
uses `axis_v1_1k_ayvae`, clean opaque 512² inputs, 1024² targets, the
Ay teacher RGB decoder, seed 0, null HFF and four corrected Euler calls
with shift 1.25 and correction 0.55. The oracle decodes the target mean.
The bicubic reference decodes the input mean and doubles the pixel
resolution. Both bypass the upscaler. The full check took 657 seconds
on the encoder device and used 8.57 GiB of peak PyTorch allocations.

### Hourly visual diagnostics

Thirty [fixed cases](../../src/stdev/pipelines/ayvae/pretrain/selection.py)
span all eight Axis categories. The selection deliberately emphasizes
small print, faces, texture and high-contrast edges. Compare the same
subset across hours. This set is harder than the full benchmark even
for decoded Ay plus bicubic, which loses 4.62 dB of PSNR on the subset.
All model rows use the same sampler and HFF setting as the full benchmark.

| Weights or reference | Step | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|
| Ay high oracle | — | 34.38 | 1.1691 | 1.165 |
| Decoded Ay low + bicubic | — | 27.41 | 8.4138 | 2.289 |
| 1 h raw | 4,800 | 24.41 | 21.6712 | 3.383 |
| 2 h raw | 9,647 | 25.18 | 16.8606 | 3.038 |
| 3 h raw | 14,527 | 25.34 | 16.0721 | 2.928 |

Hour one produced sharper edges but distorted storefront letters in
0298, the eye in 0354 and the texture of the tree in 0530. The panel on
the left uses a bicubic enlargement of the supplied low RGB pixels.
The middle is the prediction and the right is ground truth. The
[numerical references](../../scripts/pipelines/ayvae/visual_references.py)
include the Ay codec. The scores use the full frame. The visual check
took 29.35 seconds and saved every full-resolution prediction, its
256 px comparison crops and per-image metrics.

### Training and data

The first 3,600.5 active seconds covered 729,816,960 target tokens and
33,600 presentations, averaging 202,698 tokens/s. Maximum allocation
was 23.10 GiB across the seven trainers. The first full local checkpoint
at step 2,381 reloaded with finite raw and EMA weights, consistent
optimizer steps and one random state per training rank.

| Source | Share of presentations | Share of target tokens |
|---|---:|---:|
| 4KLSDB | 24.97% | 45.34% |
| ReLAION | 24.96% | 31.48% |
| curated-danbooru-2026 | 25.09% | 15.18% |
| PrismLayersPro | 24.98% | 8.01% |

The H3-style log-area quotas yielded an average of 21,721 target tokens
per image, up from 12,894 in the sizing projection. At the same token
budget this reduces the projected count of image presentations. Portrait,
landscape and square targets accounted for 49.10%, 44.01% and 6.89%.
16.73% of presentations had an aspect ratio of at least 2:1 in either
direction. Measured source corruption was 20.20% and HFF dropout 10.11%.
Two complete windows had each been used four times. The third window
was partway through its second pass at hour one.

### Hour two

All 30 cases gained PSNR relative to hour one. Mean roundtrip MSE fell
22.2%. The small signs in 0298 were more distinct but the finest
characters still broke up. The trainer had processed 1,463,685,312
target tokens and 67,529 images at step 9,647. The second hour averaged
203,839 target tokens/s with three complete windows ready ahead of the
trainer. This check used only the visual subset.

### Hour three

The first scheduled R2 checkpoint was
`checkpoints/ayvae_pretrain_v1/checkpoint_000014527.pt`. It captured
2,198,362,112 target tokens and 101,689 presentations. A fresh download
of the 8,037,488,662-byte object matched the local SHA-256
`34ded021323b656c3ca282d3db94fe3f25f3928848e417c90a4d76ea295c7f23`.
The downloaded raw, EMA, calibration and optimizer tensors were finite.
All 399 optimizer entries were at step 14,527 and the checkpoint contained
seven CUDA random states.

The trainer averaged
203,549 target tokens/s over three active hours, reached the scheduled
8e-4 LR after warmup and kept the global batch at seven. No service had
restarted. The first seven windows were complete. Actual cumulative reuse
was 3.85× through the partially consumed eighth window.

On the fixed inspection set all 30 cases had higher PSNR than at hour one.
18 of 30 improved over hour two. These are basic metrics for the selected
images. Full-set evaluations use independent scheduled snapshots.

To review a check on this machine, see the
[controls and inspection files](../../docs/pipelines/ayvae.md#pause-inspect-and-resume).
The first three hours have portable HTML sheets in their respective
`visual/raw/` directories. The PNGs and TensorBoard panels are generated
by the evaluator at each active hour.

## 2026-12-16 · Check at 16.75 hours

### Sampling quality

The requested full check captured step 81,623 after 60,308.58 active
seconds. The 1,000 images, Ay decoder, RGB resolution, seed 0, null HFF
and four corrected Euler calls at shift 1.25 and correction 0.55 match
the [hour-one evaluation](#axis-v1-1k). Relative to hour 12, raw patch FID
rose 57.8% and PSNR fell 1.23 dB. This was large enough to warrant checks
on the exact same step's EMA and an adjacent raw snapshot.

| Axis v1 1k | Step | Patch FID ↓ | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Decoded Ay low + bicubic | — | 7.6734 | 0.9734 | 32.04 | 4.2880 | 1.541 |
| 1 h raw | 4,800 | 5.1542 | 3.5660 | 28.91 | 11.2030 | 2.287 |
| 12 h raw | 58,435 | 2.1836 | 1.4686 | 30.80 | 6.5666 | 1.800 |
| 12 h EMA | 58,435 | 1.9632 | 1.2880 | 30.75 | 6.6201 | 1.756 |
| 16.75 h raw | 81,623 | 3.4468 | 2.4172 | 29.58 | 10.3070 | 2.106 |
| 16.75 h EMA | 81,623 | 1.9199 | 1.2816 | 30.92 | 6.4472 | 1.736 |
| 17 h raw | 82,838 | 2.2548 | 1.5732 | 30.47 | 6.9027 | 1.798 |

At 16.75 hours, the exponential moving average (EMA, decay 0.995)
reduced patch FID by 44.3% relative to the raw weights at the same
update. The matched EMA comparison improved all five metrics from hour
12 to 16.75, with a 2.20% reduction in patch FID and a 0.18 dB increase
in PSNR. By hour 17 raw patch FID had recovered much of the drop but was
still 3.26% higher than at hour 12. The EMA change is small on this
single evaluation set. These snapshots support checking both weight
sets when raw quality moves abruptly.

The [fixed visual check](#hourly-visual-diagnostics) reproduced the drop
on the 30 inspection cases. Relative to hour 12, roundtrip errors rose on
all 30. At the same step, EMA improved PSNR on 27 of 30 and reduced both
roundtrip metrics on all 30. The raw snapshot 1,215 updates later gained
PSNR on 26 of 30 relative to the dip. EMA drew clearer leaf veins in
0400 and more distinct fabric markings in 0354. The eye in 0354 and the
small letters on the sign in 0298 still differed from the target.

| Fixed 30, same sampler | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|
| Decoded Ay low + bicubic | 27.41 | 8.4138 | 2.289 |
| 12 h raw | 25.97 | 12.5028 | 2.642 |
| 16 h raw | 25.73 | 13.2442 | 2.724 |
| 16.75 h raw | 24.92 | 20.8865 | 3.180 |
| 16.75 h EMA | 26.08 | 12.2636 | 2.562 |
| 17 h raw | 25.62 | 13.2073 | 2.657 |
| 18 h raw | 25.65 | 13.0641 | 2.631 |

### Online loss and data

At step 81,623 the trainer had consumed 571,361 presentations and
12,332,076,096 target tokens. Measured throughput averaged 204,483
tokens/s over seven training ranks. The sizing study projected 203,732
tokens/s over the whole schedule. The mean target size was 21,584 tokens
per image. Source corruption was 20.05% and HFF dropout was 10.00%.
The four source shares by image count were each within 0.01 percentage
points of 25%.

Online velocity MSE weights each log interval by the increase in target
tokens. The last hour before the manual snapshot averaged 0.48122.
The longer intervals below reduce variation from the changing mix of
crops, input corruption and flow times. The mean gradient norm in the last
interval was 0.0427, with no clipping after the first 1.29 hours.

| Active hours | RGBA MSE | RGB | Alpha |
|---|---:|---:|---:|
| 0–1 | 0.80082 | 1.07366 | 0.25515 |
| 4–8 | 0.50850 | 0.74175 | 0.04200 |
| 8–12 | 0.49487 | 0.72355 | 0.03751 |
| 12–16.75 | 0.48902 | 0.71615 | 0.03475 |

Three 4KLSDB timeouts restarted the producer on window 42. The affected
files were staged with Xet and verified against the pinned revision's
SHA-256 digests. A PrismLayersPro transfer resumed after an HTTP timeout.
The next commit at 20:32 UTC contained 3,584 distinct pairs in 799 shapes
with all source and area quotas satisfied. The trainer still had about
56 minutes of cached examples after recovery. There were no trainer
restarts, data waits or rollbacks. R2 sizes and SHA-256 metadata matched
the local receipts for hours 3, 6, 9, 12 and 15. The
[recovery guide](../../docs/pipelines/ayvae.md#launch-and-recover)
describes the optional producer transport switch.

### Held-out loss trajectory

The [fixed validation check](../../scripts/analysis/ayvae_scaling/pretrain_loss.py)
reuses all 1,024 RGBA validation pairs in the [sizing study](scaling.md).
It replays both flow draws with the original noise, logit-normal times and
10% HFF dropout. Per-image errors of the linear reference matched the
archived scores exactly on all eight partitions. The objective is the
target-token-weighted mean squared velocity error across 32 RGB and 16
alpha channels. It uses no sampling or decoding. The main fit uses each
snapshot's actual token count and fraction of the 48-hour schedule.

| Weights | Target tokens (B) | RGB | Alpha | RGBA ↓ | Main fit |
|---|---:|---:|---:|---:|---:|
| Linear reference | — | 1.75235 | 1.75562 | 1.75344 | — |
| 1 h raw | 0.7298 | 0.84808 | 0.11843 | 0.60486 | 0.54845 |
| 12 h raw | 8.8298 | 0.69860 | 0.05361 | 0.48360 | 0.47763 |
| 16.75 h raw | 12.3321 | 0.70134 | 0.05512 | 0.48594 | 0.47208 |
| 17 h raw | 12.5140 | 0.69309 | 0.05017 | 0.47878 | 0.47185 |
| 18 h raw | 13.2511 | 0.69314 | 0.05195 | 0.47941 | 0.47097 |

Loss at 16.75 hours exceeded the 12-hour value by 0.00233. At hour 17
it was 0.00482 below hour 12, with 1,005 of 1,024 images improving.
The 95% interval for this difference was −0.00508 to −0.00455 over 2,000
paired image resamples. This measures sensitivity to the evaluation images
at fixed checkpoints and draws. It omits training randomness and fit
uncertainty.

| Mixed validation, same draws | 12 h raw | 16.75 h raw | 17 h raw |
|---|---:|---:|---:|
| 4KLSDB | 0.61343 | 0.61945 | 0.60972 |
| PrismLayersPro | 0.44890 | 0.44489 | 0.44040 |
| ReLAION | 0.41541 | 0.41687 | 0.41027 |
| curated-danbooru-2026 | 0.32626 | 0.32596 | 0.32199 |

From hour 12 to hour 17 the measured improvement was 1.00%, against
1.21% predicted. The absolute loss at 17 hours was 1.47% higher than the
main extrapolation. Starting the fit at minute 15 of the short trials
instead gives 0.51798 at this point. Neither fit includes an explicit
warmup term, and the longest sizing trial was one hour at a smaller
model size. The modest improvement at constant LR supports keeping the
scheduled change to batch 14 and LR 0.001131 at 19 h 12 min, then linear
decay from hour 24. The
[reproduction commands](../../docs/pipelines/ayvae.md#evaluation-logs-and-storage)
also produce a plot that separates the online and validation losses.

## 2026-12-16 · Hour 18 and input recovery

At step 87,721 the seven trainers had processed 614,047 presentations and
13,251,131,840 target tokens. The overall rate was 204,492 tokens/s.
The average online velocity MSE rose from 0.48227 in hour 17 to 0.49191
in hour 18. It averaged 0.48975 across hours 12–18, compared with 0.49487
across hours 8–12. The final hour's mean gradient norm was 0.0423 with
no clipping. Cumulative HFF dropout was 10.01% and input corruption 20.01%.

On the same 1,024 validation pairs the raw loss was 0.47941, up 0.13%
from hour 17 and down 0.87% from hour 12. The main fit projected a 1.39%
decline over those six hours. The measured loss was 1.79% higher than
the projection at hour 18. Relative to hour 12, 979 pairs improved and
the paired change was −0.00419 (95% image bootstrap −0.00447 to −0.00393).
All four source means remained below hour 12, at 0.61065 for 4KLSDB,
0.44230 for PrismLayersPro, 0.41082 for ReLAION and 0.32115 for Danbooru.
This is a slower gain than projected, with no evidence of sustained loss
divergence. The LR and batch schedule remained unchanged.

The sixth R2 upload was
`checkpoints/ayvae_pretrain_v1/checkpoint_000087721.pt`.
The object size (8,037,488,662 bytes) and SHA-256 metadata matched the
local file, whose digest was
`6a760708f7278ce8d7d0f032282ca4e7ae725559cd373e683cb2eaf09a74646b`.
The local checkpoint reloaded on CPU with finite raw, EMA, calibration
and optimizer values. All 399 optimizer entries were at step 87,721 and
all seven CUDA random states were present. All 18 scheduled visual checks
had 30 valid predictions and 30 valid comparison PNGs on the same images.

A later PrismLayersPro timeout on window 44 triggered the fourth restart
of the data producer. The new process used Xet and resumed at the last
committed cursors. Windows 44 and 45 delivered 52,782 and 82,203 new
target tokens/s respectively. The trainer consumed the equivalent of
51,123 new tokens/s at four presentations per pair. The buffer reached
73 minutes when window 45 committed. Both windows met the exact source
and size quotas. The trainer continued with zero restarts and zero
rollbacks throughout. Network throughput varied considerably.

For subsequent starts, the producer retains the files needed to replay
an interrupted window and allows up to 1,200 seconds for an Xet worker
to deliver the next pair. A simulated interruption preserved all input
files. The retry committed new cursors across four shard-list boundaries
and released only consumed shards. The live encoder continued with its
original 420-second timeout after switching to Xet. The retention and
timeout changes take effect on its next start.

## 2026-12-17 · Scheduled 24-hour benchmark

The [scheduled benchmark](../../docs/pipelines/ayvae.md#evaluation-logs-and-storage)
started automatically on GPU 3 at step 105,617. All three rows use raw
weights from the same 502M pretrain and the same Axis v1 1k evaluation.
The 1,000 clean, opaque RGB examples use 512² inputs, 1024² targets,
the Ay teacher decoder and four corrected Euler calls with shift 1.25,
correction 0.55, seed 0 and null HFF.

| Axis v1 1k | Step | Patch FID ↓ | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1 h raw | 4,800 | 5.1542 | 3.5660 | 28.909 | 11.2030 | 2.287 |
| 12 h raw | 58,435 | 2.1836 | 1.4686 | 30.805 | 6.5666 | 1.800 |
| 24 h raw | 105,617 | 2.1503 | 1.3877 | 30.813 | 6.5116 | 1.772 |

Relative to hour 12, patch FID fell 1.52% and full-image FID fell 5.51%.
PSNR rose by only 0.0085 dB. Low-resolution MSE and chroma error fell
0.84% and 1.54%. These are descriptive differences on one fixed set.
The raw model has recovered from the [earlier dip](#sampling-quality).
This scheduled check did not evaluate EMA or transparency. It took
654 seconds and used 8.57 GiB of peak PyTorch allocations. All five
metrics matched the values served by TensorBoard.

On the [fixed 30 harder examples](#hourly-visual-diagnostics), raw
PSNR increased from 25.972 to 26.013 dB. Relative to hour 12, PSNR
improved on 17 cases, roundtrip MSE on 24 and chroma error on 26.
The larger lettering in 0298 was clearer than at hour one, though
fine characters still differed from the target. All 24 hourly sets
retained 30 full predictions and 30 comparison panels apiece.

The snapshot covered 823,354 presentations and 17,760,085,376 target
tokens, averaging 205,554 tokens/s. The seven trainers continued at
batch 14 with no trainer restarts or rollbacks. The scheduled linear
learning-rate decay started at hour 24. The eighth R2 checkpoint was
`checkpoints/ayvae_pretrain_v1/checkpoint_000105617.pt`. Its object
size of 8,037,488,662 bytes and SHA-256 metadata matched the upload
receipt, `bc6a19d0c763efb5b58a9006ffcd329fcecbf4b51bb5b63c347e6350b2781f5c`.

## 2026-12-17 · EMA at 24 and 25.87 hours

The scheduled 24-hour check used raw weights only. Two additional
[evaluations](../../docs/pipelines/ayvae.md#evaluation-logs-and-storage)
measured the EMA (decay 0.995) of the 502M model in `ayvae_pretrain_v1`.
The first captured the live model at step 110,280. The second used the
retained hour-24 snapshot at step 105,617 to isolate the effect of EMA.
Both snapshots had identical calibration vectors. Each run used all
1,000 clean opaque RGB pairs from Axis v1, 512² → 1024², the Ay teacher
decoder, four corrected Euler calls, shift 1.25, correction 0.55, seed 0
and null HFF.

| Axis v1 1k | Step | Patch FID ↓ | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 16.75 h EMA | 81,623 | 1.9199 | 1.2816 | 30.924 | 6.4472 | 1.736 |
| 24 h raw | 105,617 | 2.1503 | 1.3877 | 30.813 | 6.5116 | 1.772 |
| 24 h EMA | 105,617 | 1.8952 | 1.2081 | 30.884 | 6.3747 | 1.721 |
| 25.87 h EMA | 110,280 | 1.7927 | 1.2085 | 30.888 | 6.3713 | 1.718 |

At step 105,617, EMA improved all five metrics. Patch FID fell 11.87%,
FID fell 12.94% and PSNR rose 0.071 dB. Low-resolution MSE fell 2.10%
and chroma error fell 2.87%. Over the next 4,663 updates, EMA patch FID
fell a further 5.41%. Full-image FID moved by just +0.00036 and PSNR by
+0.004 dB. These differences describe one fixed set and seed.

| Fixed 30 inspection images, same sampler | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---:|---:|---:|
| 24 h raw | 26.013 | 12.3196 | 2.598 |
| 24 h EMA | 25.999 | 12.1289 | 2.541 |
| 25.87 h EMA | 26.051 | 11.9271 | 2.526 |

At hour 24, EMA reduced roundtrip MSE on 27 of the 30 images and chroma
error on 28. PSNR rose on 13. The largest PSNR drops were on board
markings (0843, −0.613 dB) and leaf veins (0400, −0.475 dB). This small
selection gave a different direction for mean PSNR from the full set.
Both EMA steps were verified in TensorBoard, including all 30 detail
panels at each step. The hour-26 raw visual check also completed.

## 2026-12-17 · Axis at 38.20 hours

At step 141,011 of `ayvae_pretrain_v1`, EMA gave the lowest reported
patch FID among the AyVAE, FLUX.2 and Wan 2.1 image upscalers on the
clean Axis v1 1k task with null HFF. All use 512² bilinear inputs,
1024² RGB targets and native 256² patches. The comparison includes each
model's own VAE and sampler. The historical scores come from the linked
benchmarks. Noise draws differ across implementations.

| Base model and weights | Sampler | Patch FID ↓ | FID ↓ | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---|---:|---:|---:|---:|
| [FLUX.2 raw](../flux2/comparison_benchmark.md) | 30 Euler, shift 2 | 1.72 | 1.95 | 6.4 | 1.81 |
| [Wan 2.1 EMA](../wan2_1/comparison_benchmark.md) | 20 Euler, shift 4 | 4.31 | 3.01 | 16.4 | 2.35 |
| AyVAE raw | 4 corrected Euler, shift 1.25 | 1.9276 | 1.1915 | 6.4222 | 1.702 |
| AyVAE EMA | 4 corrected Euler, shift 1.25 | 1.6439 | 1.0363 | 5.9701 | 1.660 |

AyVAE used correction 0.55 and seed 0. PSNR was 30.783 dB raw and
31.145 dB EMA. EMA patch FID was 4.4% below FLUX.2 and 61.9% below
Wan. The [FLUX.2 pretrain score](../flux2/pretrain.md) of 1.69 used
ground-truth HFF. The margin over FLUX.2 is a single-run observation.

## 2026-12-18 · Completed 48-hour pretrain

Training reached step 165,351 after 172,800.55 active seconds, 1,659,630
image presentations and 35,799,047,296 target tokens. The 502,302,560
parameter base finished its scheduled decay with no trainer restarts or
rollbacks. The scheduled evaluation worker completed raw and EMA Axis
checks and the launcher exited successfully.

The final R2 checkpoint is
`checkpoints/ayvae_pretrain_v1/checkpoint_000165351.pt` (8,037,488,662
bytes, SHA-256 `ce61deb3c0a3a08024c6b94d0d28941a56e855f044cda7c90e381ca38c89a813`).
All 16 upload receipts matched remote object sizes and SHA-256 metadata.
The local checkpoint's SHA-256 matched the final receipt. After conversion
to the evaluation dtype, all 399 raw tensors, 399 EMA tensors and four
calibration vectors matched the hour-48 snapshot.

### Final loss against the scaling fit

The [original prediction](scaling.md) for 502M was 0.452895. The
[fixed validation check](#held-out-loss-trajectory) measured **0.437798**
on the final raw weights, 0.015097 or 3.33% lower. Substituting the actual
token count into the original main fit gives 0.452748, a 3.30% gap.
The last hour's online training loss averaged 0.451285 by target token.
Only the held-out comparison reuses the sizing data and draws.

| Mixed RGBA validation, 1,024 pairs | RGB ↓ | Alpha ↓ | Combined ↓ | Main fit |
|---|---:|---:|---:|---:|
| Linear predictor | 1.75235 | 1.75562 | 1.75344 | — |
| 18 h raw | 0.69314 | 0.05195 | 0.47941 | 0.47097 |
| 48 h raw | 0.63917 | 0.03505 | 0.43780 | 0.45275 |

This is velocity MSE with two matched flow draws per example and 10% HFF
dropout, without a sampler or decoder. All eight partitions reproduced
the archived linear-reference errors exactly. From hour 18 to hour 48,
the measured drop was 0.04161 versus 0.01822 predicted, with improvements
on all 1,024 pairs. The paired image bootstrap interval for the measured
drop was 0.04027–0.04296 (95%). It excludes training and fit uncertainty.
A single completed size cannot establish the optimal parameter count.

### Final sampler sweep

All 16 evaluations use step 165,351, the same 1,000 clean opaque RGB
pairs on Axis v1 (`axis_v1_1k_ayvae`), 512² → 1024², unit Gaussian
noise with seed 0 and matched positions, null HFF, the Ay teacher RGB
decoder and native 256² patches. The [scheduled evaluation](../../docs/pipelines/ayvae.md#evaluation-logs-and-storage)
provided the corrected four-call baselines. The [sampler command](../../scripts/analysis/ayvae_scaling/sampler_axis.py)
reproduces the sweep settings. The new and earlier evaluation paths
gave identical decoded pixels on a batch of eight for corrected three,
corrected four and plain eight calls. Timing under concurrent load is
unsuitable for comparing inference latency.

| Weights | Solver | Calls | Shift | Correction | Patch FID ↓ | FID ↓ | PSNR ↑ (dB) | Low-res MSE ↓ (×10⁴) | Chroma ΔE₀₀ ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decoded Ay low | Bicubic | — | — | — | 7.6734 | 0.9734 | 32.04 | 4.2880 | 1.541 |
| EMA | corrected Euler | 3 | 1 | 0.6 | 1.7074 | 1.0433 | 31.278 | 5.7222 | 1.6189 |
| EMA | corrected Euler | 4 | 1.25 | 0.55 | 1.6331 | 1.0580 | 31.129 | 5.9231 | 1.6448 |
| EMA | Euler | 4 | 1.25 | 0 | 2.1846 | 1.0555 | 31.636 | 5.1453 | 1.5485 |
| EMA | corrected Euler | 6 | 1.25 | 0.55 | 1.5485 | 1.0754 | 31.017 | 6.1006 | 1.6736 |
| EMA | corrected Euler | 8 | 1.25 | 0.55 | 1.5238 | 1.0913 | 30.978 | 6.1735 | 1.6862 |
| EMA | Euler | 8 | 2 | 0 | 1.7306 | 1.0217 | 31.454 | 5.4321 | 1.5863 |
| EMA | corrected Euler | 16 | 1.25 | 0.55 | 1.4680 | 1.1352 | 30.985 | 6.2116 | 1.6989 |
| EMA | Euler | 30 | 2 | 0 | 1.4433 | 1.0662 | 31.176 | 5.9381 | 1.6602 |
| raw | corrected Euler | 3 | 1 | 0.6 | 1.6985 | 1.0369 | 31.276 | 5.7194 | 1.6193 |
| raw | corrected Euler | 4 | 1.25 | 0.55 | 1.6226 | 1.0486 | 31.126 | 5.9199 | 1.6452 |
| raw | Euler | 4 | 1.25 | 0 | 2.1717 | 1.0465 | 31.634 | 5.1427 | 1.5488 |
| raw | corrected Euler | 6 | 1.25 | 0.55 | 1.5389 | 1.0676 | 31.013 | 6.0989 | 1.6742 |
| raw | corrected Euler | 8 | 1.25 | 0.55 | 1.5143 | 1.0850 | 30.974 | 6.1708 | 1.6867 |
| raw | Euler | 8 | 2 | 0 | 1.7177 | 1.0130 | 31.450 | 5.4301 | 1.5868 |
| raw | corrected Euler | 16 | 1.25 | 0.55 | 1.4610 | 1.1280 | 30.982 | 6.2088 | 1.6995 |
| raw | Euler | 30 | 2 | 0 | 1.4362 | 1.0603 | 31.174 | 5.9340 | 1.6607 |

Raw weights had lower patch FID by 0.48–0.75% and lower whole-image
FID in every matched comparison. EMA gained less than 0.005 dB in
PSNR in each. The raw 30-call Euler model gave the best patch FID
(1.4362), 11.49% below the raw four-call default. Sixteen corrected
calls came within 1.73% of that patch FID. Six calls improved patch
FID by 5.16% over four at equal shift and correction. Extra calls
also cost more, and the best whole-image FID among the upscalers was
1.0130 with eight plain Euler calls. At four calls and shift 1.25,
adding the correction lowered raw patch FID from 2.1717 to 1.6226
while reducing PSNR by 0.508 dB.

These differences describe one seed. The 30-call recipe changes both
solver and shift relative to the four-call default. This sweep does
not evaluate transparency, generated latents, or downstream students.
The [39-hour fixed-grid adaptation](../../research/questions/q006_ayvae_sampler.md)
is a separate experiment. All 80 scalar results were verified in
TensorBoard under `sampler_165351`, with model calls on the horizontal axis.
