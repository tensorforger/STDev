# AR09 · How small can the local decoder be?

**2026-12-13 · [Decoder distillation protocol](../../research/ar09_vae/instruction.md#frozen-encoder-distillation-from-round-38)**

## Decoder distillation recipe

Keep **0133** for final quality. Use **0168** for fast 1024² rendering
and **0170** for a live view of composition. The optional **0154**
fills the gap between them. The [timings](#choosing-a-decoder) and
[aligned tile requirements](#how-to-tile-the-decoder) include all four.

1. **Keep one latent representation.** Start with [0133](../../research/ar09_vae/runs/run_0133.py),
   the local fine-tuned KVAE. Keep both halves frozen and retain
   the 50.80M decoder for maximum quality. For each 1024² RGB
   training image `x`, store `z = E(x)`, the raw 32 × 128 × 128
   posterior mean, in FP16. Use the same convention as the existing
   generator. Keep the posterior and its scaling unchanged.
2. **Make the clean RGB target.** Decode the whole code with
   the frozen 0133 decoder and save the rounded RGB bytes
   `T(z)`. Use corresponding 32² latent and 256² RGB crops with
   origins aligned to 64 image pixels. A photo target is the
   corresponding crop from `x`. Compare the two in [this example](../../scripts/analysis/ar09_vae/distill_supervision.py).
3. **Start from [0165](../../research/ar09_vae/runs/run_0165.py).**
   Use the local 4 × 384 WiT and 192/96-channel subpixel upsampler.
   Train only the decoder. Each batch contains 16 targets from
   clean teacher renders. The controlled trial uses 8,192
   photographs. With RGB in [−1, 1], optimize
   `L1 + 0.25 × (VGG LPIPS + 0.6 × Gram)`. Use all five LPIPS
   stages and normalized Gram matrices at the first three.
   AdamW uses β = (0.9, 0.99), weight decay 0.01 and gradient norm
   limit 1. Warm up over 400 updates to 3e−4, hold through half
   the budget and decay linearly to 1% of peak. For the reported
   30-minute test that meant 22,216 updates.
4. **To reproduce 0168 exactly,** follow [0141 → 0144 → 0148](#what-another-two-hours-bought)
   and then [0168](#conditioning-a-trained-model). After the full
   teacher is available, the four stages take 30, 60, 30 and 30
   minutes. Each batch uses 16/0, 12/4, 8/8 and 8/8 photo/teacher
   crops respectively. Peak rates are 3e−4, 1e−4, 8e−5 and 8e−5.
   Raise Gram from 0.6 to 1.2 after the first stage. In the last
   stage add zero-initialized affine conditioning from the raw code
   at 2× and 4×. Continuing the newer 0165 the same way remains
   untested. Keep generated targets and hidden losses optional.
5. **Compare on fixed generator outputs before adopting a decoder.**
   The same encoder makes swapping decoders feasible. The quality
   of decoded images can change dramatically even when every
   predicted latent is identical. Check native reconstruction,
   2×, small-image generation, 10% jitter, aligned tiled inference
   and measured batch-one latency. See the [reproduction commands](../../research/ar09_vae/instruction.md#frozen-encoder-distillation-from-round-38).

## Question

Can a faster decoder render the same 0133 latents, including codes
a generator actually predicts? The starting point is the local
[0133 KVAE conversion](ar09_vae.md), with the original 50.80M decoder
retained for quality. Every new decoder uses the identical 34.77M
encoder, including its original posterior mean and log variance.
KL was active while training that encoder. Its weights and posterior
are fixed here. This lets the comparisons reuse trained generators
and individual outputs. Any difference within a fixed-code test
comes from decoding.

### References

| Decoder | Parameters, M | Decode ms | Reconstruction patch FID ↓ | PSNR dB ↑ | 2× patch FID ↓ | DiT FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 full, separate representation | — | 123.97 | 0.7150 | 36.57 | 2.2439 | 116.52 |
| 0133 local KVAE | 50.80 | 87.29 | 0.3076 | 38.27 | 1.9906 | 122.35 |
| 0141 WiT, 30 min | 10.14 | 6.58 | 0.9312 | 35.33 | 2.7678 | 134.89 |
| 0143 wide WiT, 30 min | 29.98 | 15.10 | 0.9808 | 35.22 | 2.8250 | 134.44 |
| 0144 WiT, 90 min | 10.14 | 6.52 | 0.7135 | 35.78 | 2.5254 | 134.65 |

The [30-minute decoders](ar09_frozen_decoders.md) start from
random weights. [0144](ar09_responses.md) continues 0141 for an
hour with a frozen encoder and some clean teacher supervision.
The released FLUX.2 row uses its own encoder and generators.

### Evaluation

Use raw bf16 VAE weights and posterior means, with no HFF. Each
[Axis v1 1k reconstruction](../../research/ar09_vae/benchmark.py)
uses 1,000 RGB images at 1024², byte rounding and 16 native
256² Inception patches per photograph. The standard eager
decode latency is batch one on an RTX 5090. It excludes encoding,
sampling and display.

The [downstream evaluator](../../scripts/analysis/ar09_vae/distill_eval.py)
uses two separate tests.

* For 2× upscaling use the 120-minute 0133 Steppe, 512² → 1024² on
  Axis v1 1k, raw weights, 30 Euler steps, shift 2, temperature 1,
  seed zero. Keep the 1,000 original FP32 predictions identical.
* For generation use the five-minute 0133 class-conditional DiT,
  Imagenette 128², 15,136 updates, 21.925M parameters, seed 910,
  EMA 0.999, 3,925 generations, 24 uniform Euler steps, seed 810
  and no guidance. Compare generation FID, KID and nearest-class
  accuracy. All decoders use the exact same generated codes.
  The DiT gives a second generator and different resolution.
  This test measures transfer to one small generative model.

### How the teaching pairs were made

The [cache builder](../../scripts/data/cache_ar09_distillation.py)
uses the original 0133 means of screened 4KLSDB training images
at 1024² and 512². From the first 20,000 take 2,048 photos without
replacement, excluding known overlaps and the 24 monitors. For
each, render the clean HR code and the output of the 30-step
Steppe conditioned on the LR code. Use fresh training noise in
each batch. Save each code in FP16 and its teacher rendering
as RGB bytes. This keeps the original full-image context when
the student is trained on crops. No Axis labels or benchmark
predictions enter the teaching targets.

The [audit](../../scripts/analysis/ar09_vae/distill_audit.py)
rechecked 640 file hashes and matched every clean code against
the original cache. The RMS edit in 0133 per-channel training
standard deviations averaged 0.677 ± 0.067 across images
(mean ± SD). For comparison, the [round 37](ar09_responses.md)
held-out 30-step estimate was 0.674. The strongest four-step
teaching edit in that round averaged 0.578.

For internal alignment take the output of the final residual block
before each of the teacher's three upsampling operations. At each
scale standardize channels, fit PCA on 32 training photos, retain
96, 48 and 24 coordinates in increasing spatial order, and whiten
the scores. These subspaces explain 58.5%, 41.2% and 41.2% of the
standardized variance. Store signed bytes with 24 levels per SD.
On a sampled grid the largest fraction reaching a quantization
limit was 0.162%. This is a compressed target. A negative outcome
would leave other choices of layer, basis and loss open.

### Shared training setup

Each 30-minute arm runs on one 5090. The teaching cache, CUDA
graph warmup and benchmark time are separate. Check parameter
hashes after warmup and clear the optimizer state before timing.
Use AdamW (β₁ 0.9, β₂ 0.99, decay 0.01), unit gradient clipping,
400 updates of warmup and linear decay over the last 45% of the
time budget to 1% of the peak. The base loss on RGB in [−1, 1]
is L1 + 0.25 × (VGG LPIPS + 1.2 × normalized Gram discrepancy).
Use all five LPIPS stages and the first three for Gram.

For the first comparisons each batch contains sixteen 256² crops,
aligned to a 64-pixel grid. Eight match real photographs. Four
match clean teacher renders. The last four match either more
clean renders at independent locations or the actual generated
outputs corresponding to the preceding four clean crops.
Training uses original full-frame latent means throughout.

## Round 38 · Separating three kinds of supervision

The four training runs share 0144's exact weights. Gloo exchanges
elapsed time after each eight updates. Each GPU has an independent
optimizer and sees the same number of crops. Peak decoder learning
rate is 8e−5. All arms use the same seed. The first real batch and
the first four clean teaching crops agree across runs. Arms 0149
through 0151 share the complete input stream.

| Run | Last four crops | Extra objective relative to the RGB loss |
|---|---|---|
| [0148](../../research/ar09_vae/runs/run_0148.py) | Independent clean samples | None |
| [0149](../../research/ar09_vae/runs/run_0149.py) | Same photographs after Steppe 2× | None |
| [0150](../../research/ar09_vae/runs/run_0150.py) | Same as 0149 | Signed change in fine RGB detail |
| [0151](../../research/ar09_vae/runs/run_0151.py) | Same as 0149 | Spatial projections of three hidden layers |

0149 changes the distribution of codes and pairs two targets at
the same spatial position. This also reduces the number of distinct
locations compared with 0148. It does not isolate those effects.

**Signed RGB changes.** Subtract the teacher from the student for
each teaching image. Take the difference between this error on the
generated code and the clean code at the same location. Remove a
separable blur with taps (1, 4, 6, 4, 1) / 16 and reflected padding.
Add 0.6 × mean absolute value of this residual. Matching the response
allows the teacher itself to change texture between clean and
generated codes.

**Hidden activations.** Fit a channel-only LayerNorm and a 1×1
projection to the teacher's spatial principal components after the
WiT trunk and the two residual blocks. Average the three MSEs on
the eight teaching crops and multiply by 0.04. Readouts use a peak
learning rate of 0.001 and separate unit gradient clipping. They
have 49,896 parameters and are discarded before inference.

### A check at 15 minutes

The [CPU comparison](../../scripts/analysis/ar09_vae/distill_curve.py)
uses FP32 decoders on the first 32 Axis images, a central 256² crop
and 64 pixels of context on all sides. Its reference is the saved
bf16 full-frame 0133 rendering at each location. The RMS mismatch
between signed detail changes was 5.275, 5.304, 5.093 and 5.331
byte levels for 0148–0151, respectively. Relative to 0149, adding
the signed loss reduced that error on all 32 images. The starting
0144 measured 5.331. This small-sample agreement test does not
measure perceptual quality.

### Results at 30 minutes

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0148 | 0144 | More clean teacher RGB | 10.136 | 22,016 | 0.6642 | 0.7128 | 35.958 | 0.0004964 | 1.722 | 7.53 | 2.4541 | 134.04 |
| 0149 | 0148 | 30-step Steppe RGB | 10.136 | 22,016 | 0.6774 | 0.7302 | 35.902 | 0.0005017 | 1.737 | 6.57 | 2.4533 | 134.86 |
| 0150 | 0149 | Signed detail change | 10.136 | 22,016 | 0.6985 | 0.7468 | 36.002 | 0.0004893 | 1.725 | 6.52 | 2.4905 | 134.77 |
| 0151 | 0149 | Three feature targets | 10.136 | 22,016 | 0.6923 | 0.7580 | 35.831 | 0.0005085 | 1.746 | 7.06 | 2.4774 | 135.74 |

All four continuations ran for 1,800.54 s. Counting 0141 and 0144,
these decoders have had 120 minutes of training after preparing
the original 0133 model. They share the same inference graph. The
variation in single-run decode times is measurement noise. A separate
timing on live preview codes gave 6.84, 6.54, 6.48 and 6.64 ms.

**Use clean RGB as the default.** Moving from 0144 to 0148 improves
reconstruction by 0.0493 patch FID and 0.175 dB and improves Steppe
by 0.0713 patch FID. Generated RGB scores 0.0008 better on Steppe,
with a paired jackknife standard error of 0.0037. Its independent DiT
FID is 0.82 worse. The KID increase times 1,000 is 0.279 ± 0.119.
All training comparisons use a single seed. Paired errors here and
below describe sensitivity to the fixed evaluation samples only.

Compared with 0149, adding signed detail supervision improves
reconstruction PSNR by 0.100 dB at a cost of 0.0211 reconstruction
patch FID and 0.0372 ± 0.0027 on Steppe. Feature supervision costs
0.0240 ± 0.0037 on Steppe. In the 2× jackknife each of 20 groups
removes 50 photos together with all of their patches, the same
groups used for [round 37](ar09_responses.md).

### Did the students learn what we asked for?

An [independent readout](../../scripts/analysis/ar09_vae/distill_probe.py)
fits three linear maps per student with ridge penalty 0.005. Discard
the trained 0151 readouts. Use normalized student features and
unclipped teacher PCA scores in CPU FP32. Fit on 64 pairs of 256²
teacher crops from the training set. For each stage sample one site
within each of 16×16 spatial strata per image, sharing draws across
student and teacher. A regularly spaced grid could repeatedly sample
one subpixel phase. These results use the stratified draws.

The table gives held-out R² at latent resolution, 2× and 4×. The
denominator is target energy around the training-set mean for the
selected components. The Axis subsets are 64 held-out photos and
the corresponding predictions, cropped to 256². DiT uses 256
generations at native 128². An additional 256 real Imagenette
images and 128² crops of the Axis codes check resolution effects.

| Decoder | Clean Axis | Steppe | DiT |
|---|---|---|---|
| 0144 | .510 / .376 / .236 | .513 / .378 / .235 | .481 / .379 / .213 |
| 0148 | .521 / .380 / .238 | .523 / .382 / .238 | .495 / .385 / .218 |
| 0149 | .518 / .377 / .236 | .521 / .379 / .235 | .494 / .386 / .216 |
| 0150 | .524 / .384 / .241 | .527 / .387 / .240 | .501 / .393 / .221 |
| 0151 | **.744 / .761 / .610** | **.745 / .763 / .610** | **.719 / .766 / .606** |

The 0151 features retained substantially more of the selected
teacher representation, even on the DiT. On real 128² Imagenette
the finest readout also rose from .227 on 0149 to .631 on 0151.
A strong linear readout shows that the information is available.
It does not establish how the decoder uses that information.

The [response measurement](../../scripts/analysis/ar09_vae/distill_response.py)
compares the RGB change from the original HR code to the actual
Steppe prediction against the same change for the teacher. The
128 images are the same as in round 37. The matched white control
has identical per-image, per-channel change energy. RMS errors are
in byte levels, pooled over images and pixels. Fine error uses the
same signed blur residual as training. The last two columns use
the same generated DiT images and Hann-windowed luminance band of
0.375–0.5 cycles per pixel as [the previous study](ar09_responses.md).

| Decoder | Steppe error ↓ | Fine error ↓ | White error ↓ | DiT fine power vs 0133 | DiT fine correlation ↑ |
|---|---:|---:|---:|---:|---:|
| 0133 | 0 | 0 | 0 | 1 | 1 |
| 0144 | 5.822 | 5.155 | 5.531 | .693 | .573 |
| 0148 | 5.665 | 5.016 | 5.405 | .717 | .608 |
| 0149 | 5.710 | 5.059 | 5.445 | .775 | .604 |
| 0150 | **5.484** | **4.826** | **5.277** | .736 | **.626** |
| 0151 | 5.731 | 5.064 | 5.499 | .765 | .601 |

0150 reproduces the teacher's signed changes most faithfully here.
It still loses to clean supervision on all three FIDs. Matching
the expected pixels more closely can coexist with a worse match
to the distribution of image patches. The experiment leaves open
whether a smaller weight, early-only supervision or a change to the
RGB head can turn that improved agreement into a perceptual gain.

## Round 39 · What do ten million weights buy?

We reinitialize the decoder, keep all of 0133's encoder and train
on 0148's clean stream with peak LR 0.0003. Each GPU runs for
1,800 s independently. Checkpoints at 2,048 and 4,096 steps
make it possible to distinguish learning per example from
learning per minute. All models see the same crops up to the
shortest run's last update. Only the decoder consumes time in
the forward model. The fixed loss network, data and optimizer
are included in every run.

| Decoder | Structure, coarse to fine | Parameters M | Dense GMAC at 1024² |
|---|---|---:|---:|
| 0133 reference | KVAE with base width 128 | 50.802 | 5,126 |
| [0152](../../research/ar09_vae/runs/run_0152.py) | 4 × 384 WiT, residuals at 192 and 96 | 10.136 | 277 |
| [0153](../../research/ar09_vae/runs/run_0153.py) | Same local KVAE topology with base width 56 | 9.916 | 985 |
| [0154](../../research/ar09_vae/runs/run_0154.py) | 2 × 192 WiT, residuals at 96 and 48 | 1.803 | 57.5 |
| [0155](../../research/ar09_vae/runs/run_0155.py) | Three 3×3 convolutions, 128 hidden channels, shuffle 8 | .406 | 6.64 |

0153 preserves 0133's two-block middle, local attention, three
residual blocks at each resolution, latent-conditioned affine
maps, nearest-neighbor upsampling and full-resolution output.
The base width gives a 2.2% difference in parameter count from
0152. The [operation count](../../scripts/analysis/ar09_vae/distill_cost.py)
covers convolutions and linear layers. It omits the attention
matrix products and activation functions. Even at this size
the full-resolution stage alone costs 347 GMAC, more than all
of 0152. The WiT decoders keep attention on the latent grid
and end with a subpixel projection from half resolution.

### Preview controls

To simulate an interactive preview, [replay Steppe](../../scripts/analysis/ar09_vae/distill_preview.py)
and predict the clean endpoint from the current state and velocity
at steps 1, 5, 15 and 30. Use the same LR condition and same initial
noise as the standard evaluation. Check the last prediction
against the saved codes, exactly. Decode each with 0133 to make
a reference for that step. We measure consistency with this slower
renderer on 64 Axis images. Mean per-image PSNR uses a 4×4 box
average of clipped RGB bytes for both sides.

For an inexpensive control, [fit two affine decoders](../../scripts/analysis/ar09_vae/distill_linear.py)
in FP64 from 262,144 local training examples. Each training photo
provides 64 random positions for each of the clean and generated
codes paired with the teacher's 8×8 RGB tile. A single latent site
has far less predictive power than a neighborhood. Both linear
models leave grid artifacts in the preview.

| Control | Parameters | Full RGB ms | Step 1 dB | Step 5 | Step 15 | Step 30 |
|---|---:|---:|---:|---:|---:|---:|
| 1×1 + shuffle | 6,336 | .168 | 18.90 | 19.19 | 19.19 | 19.14 |
| 3×3 + shuffle | 55,488 | .124 | 25.09 | 25.28 | 25.27 | 25.25 |

These are separate fitted controls. The 30-minute students train
only on real codes, and include real RGB among their targets.
Sub-millisecond measurements depend on kernel selection and host
overhead. We also time conversion and transfer separately below.

### Same number of updates versus same elapsed time

Each cell lists PSNR to the photograph (dB, higher is better),
then RMS byte error to the teacher on Steppe predictions and
on DiT samples (lower is better). Use the same FP32 CPU crop
check as in round 38 and 256 fixed DiT samples at 128². The
[plot](../../scripts/analysis/ar09_vae/distill_learning.py)
uses only these four observed checkpoints per run.

| Decoder | 2,048 updates | 4,096 updates | 15 min | 30 min |
|---|---|---|---|---|
| 0152 | 26.88 / 12.50 / 14.81 | 30.43 / 8.93 / 11.60 | 31.49 / 7.43 / 9.40 | 34.33 / 5.49 / 7.20 |
| 0153 | 29.54 / 9.43 / 12.40 | 31.33 / 7.72 / 10.81 | 31.76 / 7.22 / 10.09 | 33.49 / 6.07 / 8.51 |
| 0154 | 27.64 / 11.89 / 15.92 | 29.20 / 10.33 / 13.74 | 31.47 / 7.53 / 9.56 | 33.64 / 6.15 / 8.11 |
| 0155 | 25.62 / 15.71 / 21.53 | 26.57 / 14.12 / 19.28 | 28.28 / 11.71 / 15.80 | 29.02 / 10.91 / 14.59 |

At 4,096 matched steps the narrow KVAE wins on 31 of 32 crops,
by 0.89 dB on average. It needs 11.37 minutes for these updates
compared with 5.15 for 0152. At 15 minutes each wins on 16
images. After decay at 30 minutes 0152 wins on all 32. The
two-block WiT is close at 15 minutes and falls 0.69 dB behind
by 30 minutes. A different training budget could change this
ranking. None of the early checks measures FID.

### Results at 30 minutes

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0152 | 0148 | Clean RGB, fresh WiT | 10.136 | 23,288 | 1.0259 | 1.3059 | 34.829 | 0.0006162 | 1.915 | 6.64 | 2.8863 | 137.28 |
| 0153 | 0152 | KVAE base width 56 | 9.916 | 10,744 | 1.5355 | 1.8582 | 34.042 | 0.0007132 | 2.112 | 25.29 | 3.4426 | 141.64 |
| 0154 | 0152 | WiT depth 2, width 192 | 1.803 | 34,424 | 1.2988 | 1.8394 | 34.006 | 0.0007245 | 2.076 | 3.09 | 3.1666 | 142.95 |
| 0155 | 0152 | 3 conv at latent size | 0.406 | 36,720 | 10.7175 | 10.7951 | 28.648 | 0.0021491 | 3.459 | 0.30 | 11.7623 | 200.71 |

Choose WiT over the width-reduced local KVAE at this budget.
Compared with 0153, 0152 sees 2.17× as many examples in the
same time and decodes 3.81× as fast on the standard test. It lowers reconstruction patch FID by 0.510 and Steppe
patch FID by 0.556. The small 0154 WiT also beats 0153 on
both patch scores, with similar PSNR and slightly worse DiT FID.

There is one warning about the starting recipe. The earlier
0141 used the same architecture and scored 0.9312, 2.7678 and
134.89 after 23,496 updates, versus 23,288 for 0152. It had
real supervision only, Gram weight 0.6, a different seed and
a different training cache. The evidence for clean RGB teaching
in the continuation does not establish that it should be used
from the first update.

### Where does the detail become predictable?

A [separate readout](../../scripts/analysis/ar09_vae/distill_trunk.py)
takes one feature vector before upsampling and tries to predict
the teacher's co-located 8×8 tile. Fit 192 affine outputs from
standardized features using the same ridge penalty, crops and
stratified sites as the internal probe. Compare raw RGB and its
signed high-pass residual after clipping the FP32 teacher. In this
diagnostic all teacher outputs are rendered on the actual crops.
This avoids a mismatch between available context and target. The
readout has no access to neighboring feature vectors or the raw
latents unless they are the named input.

| Input to the linear readout | Channels | Steppe RGB R² | Steppe detail R² | DiT detail R² |
|---|---:|---:|---:|---:|
| Raw latent | 32 | .822 | .075 | .101 |
| 0133 first convolution | 512 | .929 | .144 | .178 |
| 0133 after middle attention and residuals | 512 | .953 | .128 | .157 |
| 0133 before first upsample | 512 | .947 | .210 | .244 |
| 0148 before first upsample | 384 | .971 | .319 | .336 |
| 0151 before first upsample | 384 | .973 | .323 | .340 |

The WiTs make more detail linearly accessible at this particular
point. The full model performs substantial nonlinear processing
on larger feature maps and repeatedly reads the raw latent. It
can use information the probe cannot. In particular a larger
readout R² does not imply a better final decoder. The result
motivates testing an additional rendering stage on the fast
decoder before replacing the entire low-resolution trunk.

The same measurement for 0152, 0153 and 0154 gives Steppe
detail R² of .299, .093 and .194, respectively. Their separate
photo readouts of the teacher's *finest* activation subspace
reach .230, .374 and .199. This gives another case where better
prediction of teacher features coexists with worse 2× FID.

### Preview quality and sensitivity

| Student | Eager ms | Graph ms | Step 1 dB | Step 5 | Step 15 | Step 30 | Last change error ↓ | 8 px jitter ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0148 | 6.84 | 6.48 | 45.69 | 45.64 | 45.84 | 46.47 | .946 | 1.034 |
| 0152 | 6.56 | 6.34 | 43.15 | 43.15 | 43.33 | 43.71 | 1.165 | 1.034 |
| 0153 | 26.17 | 29.20 | 42.13 | 42.30 | 42.31 | 41.99 | 1.194 | 1.029 |
| 0154 | 3.08 | 2.30 | 41.64 | 41.69 | 41.80 | 42.03 | 1.233 | 1.056 |
| 0155 | .322 | .146 | 34.35 | 34.71 | 34.68 | 34.48 | 1.428 | 1.269 |

Eager and graph timings here are separate replay measurements
of full 1024² decoding. A CUDA graph uses a static buffer. Last
change error averages per-image RMS discrepancy in the change
between previews at steps 15 and 30, in byte levels. The
[jitter diagnostic](../../scripts/analysis/ar09_vae/distill_response.py)
adds white noise at 10% of each channel's training SD to 24
fixed 4KLSDB codes. Compare RMS gradients of the change in RGB
across latent tile boundaries with interior gradients. A ratio
near one is desirable. The full 0133 reference measures 1.004.

These 24 images are the historical calibration subset. It differs
from the 24 excluded training monitors. Ten images are in the first
20,000 training rows and four in the first 8,192. Take this as a
sensitivity check on fixed codes. The 1k Axis benchmark and the
DiT replay remain separate from decoder training.

The three-layer model reaches about 34.5 dB for thumbnails
throughout sampling. At full size its correlation with the
teacher in the finest DiT band is .010 despite retaining 66%
of the power. It is unsafe to use this preview as a judge of
the final texture or to select models by its FID.

### Folding the preview filter into the RGB weights

[Average groups of neighboring subpixel filters and biases](../../scripts/analysis/ar09_vae/distill_direct.py)
in the output convolution before the final shuffle. This gives
the 4× smaller image directly from 198,412 weights for 0155.
The standard 405,952-weight checkpoint remains intact. In FP64
before clipping the two calculations agree within 1e−10 on an
odd latent grid. Clipping, bf16 and rounding introduce small
differences in use.

| Input canvas | Full decode ms | Direct ms | Full to CPU ms | Direct to CPU ms | Peak scratch MiB, full → direct |
|---|---:|---:|---:|---:|---:|
| 1024² | .278 | .303 | .408 | .419 | 24 → 9 |
| 2048² | .542 | .297 | .714 | .464 | 96 → 36 |
| 4096² | 2.324 | .842 | 3.038 | 1.154 | 384 → 144 |

For these timings use a single otherwise idle GPU. Repeat the
same real preview code to create the larger shapes. Report
the median of five means, each with 25 synchronized calls.
The CPU timings include decoding, clipping, any averaging,
RGB8 conversion and transfer, excluding display and sampling.
For this deployment test, both versions round only after
pooling. At step 30 the direct path achieves 34.455 dB versus
34.464 dB for the standard path. Between the two versions
the RMS difference is .55 byte levels. At 1024² the gain is
memory only. The larger sizes benefit in both measures.

## Round 40 · Reusing the latent and changing where upsampling happens

Keep the same initialization procedure, schedule and crop stream
as round 39. Test a larger window transformer, feed the original
latent to the two upsampling stages, or move some of the few-layer
preview computation to a finer grid. There are no fixed transform
coefficients in any of these decoders.

| Decoder | Change | Parameters M | Dense GMAC at 1024² |
|---|---|---:|---:|
| 0152 | Four 384-wide WiT blocks | 10.136 | 276.7 |
| [0156](../../research/ar09_vae/runs/run_0156.py) | Six 512-wide blocks, residuals at 256 and 128 | 23.265 | 578.8 |
| [0157](../../research/ar09_vae/runs/run_0157.py) | Add raw latent modulation at 2× and 4× | 10.155 | 277.0 |
| 0155 | Three convolutions on latent grid, shuffle 8 | .406 | 6.64 |
| [0158](../../research/ar09_vae/runs/run_0158.py) | Three convolutions, shuffle 2 then 4 | .360 | 7.25 |
| [0159](../../research/ar09_vae/runs/run_0159.py) | Four convolutions, shuffle 2 three times | .409 | 11.17 |

Before each residual block in 0157, multiply by (1 + gain)
and add a bias. A zero-initialized 1×1 projection of the 32
original channels supplies both per-channel maps at each scale.
The maps are constant within a latent cell. A CPU check on a
17 × 23 latent grid reproduces 0152's initial output bit for bit
and confirms gradients in all four projections.

The 0158 and 0159 previews first use a 128-channel projection
and a 2× subpixel upsampler to 64 channels. The four-layer
version includes another 2× upsampler to 32 channels. Each
uses 3×3 filters with SiLU after each hidden stage. They keep
the standard 8× RGB interface.

### Results at 30 minutes

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0156 | 0152 | Wider WiT at depth 6 | 23.265 | 17,648 | 1.0446 | 1.3234 | 34.795 | 0.0006199 | 1.938 | 11.78 | 2.9548 | 137.73 |
| 0157 | 0152 | Direct latent feedback | 10.155 | 22,920 | 0.8546 | 1.0559 | 35.120 | 0.0005782 | 1.901 | 6.49 | 2.6725 | 137.82 |
| 0158 | 0155 | 3 conv, shuffle 2 × 4 | 0.360 | 41,144 | 9.5096 | 10.6848 | 29.448 | 0.0017910 | 3.354 | 0.34 | 10.7614 | 194.26 |
| 0159 | 0155 | 4 conv, shuffle 2 × 2 × 2 | 0.409 | 36,368 | 6.6227 | 8.2477 | 30.373 | 0.0014933 | 3.061 | 0.47 | 8.1743 | 177.92 |

**The low-cost change helps.** Relative to 0152, 0157 adds
19,008 parameters. It improves reconstruction by 0.1714 patch
FID and 0.291 dB at about the same decode latency. Replaying
the upscaler on these codes improves patch FID by 0.2138 ± 0.0112.
On the small DiT, FID is 0.54 higher, KID × 1,000 is 0.466 ± 0.386
higher and nearest-class accuracy is 0.84 ± 0.46 percentage
points higher. The transfer benefit is clearest on Steppe.
The 23M model costs 1.77× as much time per decode as 0152 and
raises 2× patch FID by 0.0685 ± 0.0107 at equal training time.

For comparison, below are the same [paired CPU checkpoints](../../scripts/analysis/ar09_vae/distill_curve.py)
as in round 39. Cells show photo dB, Steppe RMS and DiT RMS.

| Decoder | 2,048 updates | 4,096 updates | 15 min | 30 min |
|---|---|---|---|---|
| 0156 | 28.75 / 10.41 / 13.81 | 29.61 / 9.52 / 11.91 | 31.84 / 7.20 / 9.35 | 34.30 / 5.52 / 7.25 |
| 0157 | 28.82 / 10.09 / 12.81 | 30.89 / 8.24 / 10.67 | 32.78 / 6.44 / 8.58 | 34.51 / 5.27 / 6.79 |
| 0158 | 25.78 / 15.39 / 21.09 | 26.91 / 13.55 / 18.35 | 28.95 / 10.70 / 14.17 | 29.62 / 10.00 / 13.11 |
| 0159 | 26.21 / 14.77 / 20.54 | 27.46 / 12.84 / 17.30 | 29.51 / 10.10 / 13.18 | 30.40 / 9.22 / 11.91 |

The first 4,096 updates take 309 s for 0152 and 314 s for 0157.
0157's advantage there is 0.46 dB on average, with 28 wins out
of 32. At 30 minutes the gap is 0.18 dB with 32 wins. The
feature diagnostics also locate where the work moved. Compared
with 0152, the early linear readout of Steppe detail falls from
.299 to .268. Prediction of the teacher's finer representations
rises from .356 and .229 to .397 and .277. There is now a direct
path to the raw code after the trunk. Even the .351 early
detail readout of the wider 0156 fails to predict its rank.

### Four layers for live preview

| Decoder | Full RGB ms | Step 1 dB | Step 5 | Step 15 | Step 30 | Last change error | Full 4096² to CPU ms | Folded to CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0155 | .30 | 34.35 | 34.71 | 34.68 | 34.48 | 1.43 | 3.04 | 1.15 |
| 0158 | .34 | 35.45 | 35.75 | 35.70 | 35.42 | 1.43 | 4.27 | 2.83 |
| 0159 | .47 | 37.02 | 37.28 | 37.22 | 36.88 | 1.38 | 8.23 | 7.18 |

Full RGB is the standard Axis 1024² timing. The last two columns
return a 1024² RGB8 preview from a 4096² canvas. 0159 can fold
only the last 2×, so it still averages by 2 after clipping.
This costs 0.34 RMS byte levels versus the unfused path on step 30.
At 1024² the ordinary path takes 0.56 ms including transfer
to a CPU thumbnail, versus 0.57 ms for the special projection.

The additional layer in 0159 lifts final preview PSNR by 2.39 dB
over 0155 with just 3,532 more parameters. Compute and memory
increase when moving work to finer resolutions. Its native
texture remains weak. On the fixed DiT, the finest band has
74% of the original power but correlation of only .021 to the
teacher. Use 0159 when judging composition during sampling.
Use the normal fast or full renderer when inspecting detail.

### Checking the grid on independent images

The [independent test](../../scripts/analysis/ar09_vae/distill_grid.py)
uses 128 Axis photos from the response experiment. The first
column compares across-cell and interior RMS gradients of the
**change** caused by the same 10% per-channel Gaussian draw
(seed 390014). The next tests the **change** from an encoded
HR photo to the final Steppe prediction. The last two use the
actual Steppe image, then a 4×4 box-filtered preview where the
same boundaries occur every two pixels. Values near the
reference are desirable. A different ratio can arise from
smoothing as well as added seams.

| Model | 10% jitter | Steppe change | Steppe output | Steppe thumbnail |
|---|---:|---:|---:|---:|
| 0133 | 1.011 | .965 | 1.018 | .999 |
| 0148 | 1.040 | .988 | 1.023 | 1.001 |
| 0152 | 1.040 | .989 | 1.038 | 1.002 |
| 0153 | 1.030 | 1.001 | 1.028 | 1.010 |
| 0154 | 1.063 | 1.013 | 1.039 | 1.005 |
| 0155 | **1.267** | **1.164** | **1.220** | **1.102** |
| 0156 | 1.042 | .994 | 1.032 | 1.002 |
| 0157 | 1.041 | .986 | 1.030 | 1.004 |
| 0158 | 1.139 | 1.064 | 1.029 | 1.043 |
| 0159 | 1.068 | .997 | 1.002 | 1.024 |

These independent data confirm the ladder of jitter sensitivity
seen in the standard calibration subset. For 0155 and 0159 the
jitter ratios have leave-one-image-out standard errors of .0027
and .0016. Replacing the single 8× shuffle substantially reduces
excess boundary gradients on real outputs. A smaller excess
remains on thumbnails. All these models lack a hard DCT path.

### Which layers use the extra latent input?

For [a controlled intervention](../../scripts/analysis/ar09_vae/distill_paths.py),
take the same 32 paired crops from a high-resolution photograph
and its Steppe prediction. Independently choose which code enters
the trunk and each modulation site in 0157. Render all eight
combinations. The fully clean and fully generated cases must
reproduce the ordinary decoder in CPU FP32. Compare the change
from the clean case to the corresponding change in the teacher.

| Sites switched to Steppe | RMS change error | Fine change error |
|---|---:|---:|
| None | 11.593 | 9.034 |
| Both conditioning sites only | 11.410 | 8.815 |
| Trunk only | 7.212 | 5.851 |
| Trunk and 2× | 7.103 | 5.755 |
| Trunk and 4× | 6.540 | 5.726 |
| All three | 6.344 | 5.681 |

Averaging marginal RGB changes across all six possible switch
orders gives a Shapley decomposition. Project the three changes
onto the total change and divide by its squared norm. Over the
32 crops, 91.2% goes through the trunk, 3.9% through 2×
conditioning and 4.9% through 4×. The smaller contributions
still improve rendering agreement. The 4× site has a larger
effect on RGB than it does on the fine residual. These shares
describe this trained decoder under input swaps. They are
not estimates of what another network could learn after retraining.

## Round 41 · Can the upsampling head recover more texture?

Keep 0148's learned weights and give the decoder another 30
minutes. Use 8e−5 peak LR, seed 160041 and the same clean
8 + 8 mixture. Pair the four runs by exchanging elapsed time
every eight updates. Each uses an independent optimizer.

| Run | Full-resolution residual | Gram weight |
|---|---|---:|
| [0160](../../research/ar09_vae/runs/run_0160.py) | Off | 1.2 |
| [0161](../../research/ar09_vae/runs/run_0161.py) | Off | 4.8 |
| [0162](../../research/ar09_vae/runs/run_0162.py) | On | 1.2 |
| [0163](../../research/ar09_vae/runs/run_0163.py) | On | 4.8 |

Keep the existing RGB head. The extra path takes the 96 channels
at half resolution, applies channel-only LayerNorm and a 3×3
convolution, then shuffles to 32 channels at full resolution.
Two more 3×3 convolutions with SiLU regress the RGB correction.
A zero output projection preserves the initial result. The branch
adds 121,027 weights and 39.56 GMAC at 1024². A CPU check
confirmed identical initial outputs on both 32 × 32 and 17 × 23
latent grids. The four continuations amount to 150 minutes of
total decoder training each, excluding teacher preparation.

### Results at 30 minutes

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0160 | 0148 | Continue unchanged | 10.136 | 20,992 | 0.6398 | 0.6761 | 36.078 | 0.0004844 | 1.701 | 6.54 | 2.4248 | 133.91 |
| 0161 | 0160 | Gram 4.8 | 10.136 | 20,992 | 0.6471 | 0.8101 | 35.688 | 0.0005276 | 1.770 | 6.62 | 2.4272 | 135.13 |
| 0162 | 0160 | Full-resolution correction | 10.257 | 20,992 | 0.6358 | 0.6672 | 36.083 | 0.0004840 | 1.700 | 7.85 | 2.4182 | 133.70 |
| 0163 | 0162 | Correction and Gram 4.8 | 10.257 | 20,992 | 0.6425 | 0.7968 | 35.697 | 0.0005267 | 1.770 | 8.06 | 2.4207 | 135.17 |

The plain continuation improved all three FIDs over 0148. For
Steppe, patch FID fell by 0.0294 ± 0.0025. The small change in
generation FID came with an inconclusive KID × 1,000 increase
of 0.090 ± 0.133. The new head improved Steppe patch FID by
a further 0.0066 ± 0.0021 relative to 0160 at an extra 1.31 ms.
Those error bars describe image sampling with one set of weights.
Treat the 0.0040 reconstruction gap as a tie for model selection.

The stronger Gram loss improves one statistic of texture. The
DiT's finest band has 79% of teacher power on 0161, up from 72%
on 0160. But correlation with the teacher drops from .623 to
.584, fine response RMS error rises from 4.93 to 5.17 byte levels
and reconstruction PSNR falls 0.39 dB. The higher weight has a
similar effect on the model with the extra head. All four models
have similar Axis 8-pixel jitter ratios of 1.039–1.041.

All four 1,800.69 s records passed checks on the timed training,
encoder, saved results, locality and both downstream evaluations.
The outer script was edited during execution and returned a shell
error after the four workers reported success. The saved metrics
and individual logs were verified independently.

### What another two hours bought

The following is the actual training path of 0160. Each stage
uses a fresh AdamW state, 400-step warmup and a new learning-rate
decay. Decoder weights carry over. The peak learning rates are
3e−4, 1e−4, 8e−5 and 8e−5 in that order. The first stage uses
Gram 0.6. Later stages use 1.2. In [0144](ar09_responses.md) eight
of the twelve real examples are encoded at crop size. The rest
use codes cropped from full-frame maps. The encoder stays fixed.

| Decoder | Total min | Updates this stage | Photo / teacher | Reconstruction patch FID | Steppe patch FID | DiT FID |
|---|---:|---:|---:|---:|---:|---:|
| 0133, teacher | — | — | — | 0.3076 | 1.9906 | 122.35 |
| 0141 | 30 | 23,496 | 16 / 0 | 0.9312 | 2.7678 | 134.89 |
| 0144 | 90 | 31,976 | 12 / 4 | 0.7135 | 2.5254 | 134.65 |
| 0148 | 120 | 22,016 | 8 / 8 | 0.6642 | 2.4541 | 134.04 |
| 0160 | 150 | 20,992 | 8 / 8 | 0.6398 | 2.4248 | 133.91 |

The path after 0141 closes 47% of its gap to the full renderer
on reconstruction, 44% on Steppe and 8% on the small DiT.
These percentages use the raw metric differences to 0133.
The schedule, targets, caches and number of updates all change.
This is evidence for continuing a good checkpoint. It gives no
reliable estimate of the number of hours needed to reach parity.

## Round 42 · Do clean teacher targets help from scratch?

Start the same 4 × 384 WiT four times from 0141's seed-zero
initialization. Reuse its first 8,192 photographs, latent means
and exact sequence of crop locations. Set the peak rate to
3e−4, Gram weight to 0.6 and start decay at half time. Synchronize
elapsed time as in round 41. Only the supervision changes.

| Run | Photo crops | RGB from 0133 | Other targets |
|---|---:|---:|---|
| [0164](../../research/ar09_vae/runs/run_0164.py) | 16 | 0 | — |
| [0165](../../research/ar09_vae/runs/run_0165.py) | 0 | 16 | — |
| [0166](../../research/ar09_vae/runs/run_0166.py) | 8 | 8 | — |
| [0167](../../research/ar09_vae/runs/run_0167.py) | 8 | 8 | Three hidden projections as in 0151 |

The feature loss has weight 0.04 for the first quarter of
training and falls linearly to zero at half time. It is measured
on the teacher half of the batch. All four arms use real HR
latents only. For each of the 16 positions the same code and
crop are used across arms. The two mixed runs use ground truth
at positions 1–8 and the teacher at 9–16.

[Preparing the extra targets](../../scripts/data/cache_ar09_matched.py)
took about four minutes on four GPUs plus validation. The 108 GiB
cache contains RGB and three compressed feature levels from
full-frame renders. Among 879 photographs in common with the
round 38 cache every RGB byte matched. One of the 5,530,189,824
finest projection bytes differed by one quantization unit
(1/24 of a standard deviation). The other levels matched exactly.
The validation allows at most one unit for activations and requires
exact RGB. No target was patched.

### Results at 30 minutes

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0164 | 0141 | Photos only | 10.136 | 22,216 | 0.9271 | 1.0105 | 35.292 | 0.0005587 | 1.805 | 6.51 | 2.7725 | 134.97 |
| 0165 | 0164 | Teacher only | 10.136 | 22,216 | 0.8282 | 0.9995 | 35.436 | 0.0005388 | 1.810 | 6.58 | 2.6174 | 134.73 |
| 0166 | 0164 | Half and half | 10.136 | 22,216 | 0.8899 | 1.0145 | 35.344 | 0.0005502 | 1.811 | 6.51 | 2.7128 | 134.64 |
| 0167 | 0166 | Mix + early features | 10.136 | 22,216 | 0.8709 | 0.9825 | 35.463 | 0.0005375 | 1.789 | 6.64 | 2.6957 | 134.75 |

All four runs completed in 1,800.65 seconds. They pass the
[initialization, batch and training checks](../../scripts/analysis/ar09_vae/distill_audit.py).
The photo-only control is close to the earlier 0141 (0.9312,
2.7678 and 134.89 in 23,496 updates). Use 0164 as the control
here because synchronization lowers the common step count.

**Use teacher RGB for a fresh decoder at this budget.** At
fixed inputs 0165 gains 0.0989 ± 0.0071 reconstruction patch FID
and 0.1551 ± 0.0157 Steppe patch FID over 0164. It improves PSNR
against the original photograph on 962 of 1,000 images by an
average of 0.144 ± 0.003 dB across all images. The photo patch
advantage holds for all twenty omissions of 50 images. Compared
with 0167, the closest alternative in patch FID, the advantage
is 0.0427 ± 0.0045. These comparisons use a single training seed.

The teacher-only decoder's DiT KID × 1,000 changes by −0.519 ±
0.345 versus 0164 and nearest-class accuracy by +0.20 ± 0.42
percentage points. All four generation FIDs are within 0.33.
This result gives little evidence for a DiT preference. The
teacher-only decoder is more faithful on the highest frequency
band, whose correlation to the 0133 render rises from .505 to
.563. On the 128-image response check it reduces the RMS error
of the signed change in Steppe detail from 5.45 to 5.26 byte
levels. Its 8-pixel jitter ratio is 1.043 versus 1.050 on 0164.

**Temporary feature matching helps the mix.** At 15 minutes
0167 trails 0166 on the 32 CPU crops by 0.74 dB. After the
auxiliary weight reaches zero and the LR decays, 0167 leads by
0.076 dB on those crops. On the final Axis photos it improves
PSNR on 971 of 1,000 images over 0166, gains 0.119 dB on average
and reduces reconstruction patch FID by 0.0190 ± 0.0042. The
Steppe gain is 0.0170 ± 0.0081. A linear readout of the three
teacher features on held-out DiT generations rises from
.463 / .370 / .216 to .584 / .481 / .292. At inference 0167
has exactly the same architecture as the others. This round
did not combine pure teacher RGB with auxiliary supervision.

### Why can teacher targets improve agreement with photos?

For every photograph `x`, first form the same code `z = E(x)`.
A photo target is `x`. A teacher target is `T(z)`, the full
local 0133 decoder's clean RGB reconstruction. The small student
receives only `z`. In either case apply the same L1, LPIPS and
Gram losses to the student output and its target. The benchmark
always compares against original photo pixels. See the [illustrated
example](../../scripts/analysis/ar09_vae/distill_supervision.py).

The teacher is a predictable function of the full code. The
original photo can contain information lost in encoding. A crop
may also omit some context used in the teacher's full-frame
render. The hypothesis is that cleaner supervision helps a small
decoder reproduce the predictable part of an image. The test
below distinguishes moving toward the original photo from
making unrelated changes, without assuming that explanation.

Using the [saved 32 full-frame images](../../scripts/analysis/ar09_vae/distill_targets.py),
write the student change from the teacher as
`S(z) − T(z) = a × (x − T(z)) + r`. Choose a single scalar
`a` by least squares over RGB pixels so that `r` is orthogonal
to the photo difference. The photo RMS error of 0133 is 4.548
byte levels on this subset. The projection is a descriptive
coefficient. A positive value can also result from smoothing.
All RMS values pool pixels before taking the square root.

| Run | Photo RMS ↓ | RMS to teacher ↓ | a | RMS of r ↓ |
|---|---:|---:|---:|---:|
| 0164 | 5.605 | 4.598 | .252 | 4.454 |
| 0165 | 5.499 | 4.266 | .209 | 4.159 |
| 0166 | 5.549 | 4.420 | .228 | 4.297 |
| 0167 | 5.496 | 4.324 | .222 | 4.204 |

Photo supervision moves the student a little further toward
the photo in the direction where it differs from the teacher.
The rest of the error grows enough to outweigh that gain. On
the same images' CPU center crops the coefficient changes from
.253 to .211 and residual RMS falls from 4.910 to 4.569 for
0164 → 0165. At 15 minutes the residual RMS gap is already
6.383 → 5.767.

## Round 43 · Isolate decoder depth, late conditioning and preview depth

Use one 30-minute clock per GPU again. The first experiment
starts with 0148. All others start fresh. The seed and data
match each named control at the same update. In every case the
only encoder weights are from 0133.

| Run | Control | Change | Decoder M | Dense GMAC at 1024² |
|---|---|---|---:|---:|
| [0168](../../research/ar09_vae/runs/run_0168.py) | 0160 | Insert zero-initialized conditioning after 120 minutes | 10.155 | 277.0 |
| [0169](../../research/ar09_vae/runs/run_0169.py) | 0157 | Six WiT blocks at width 384 | 13.136 | 326.9 |
| [0170](../../research/ar09_vae/runs/run_0170.py) | 0159 | One extra 3×3 convolution and SiLU on the latent grid | .557 | 13.59 |
| [0171](../../research/ar09_vae/runs/run_0171.py) | 0157 | Two WiT blocks at width 384 | 7.174 | 227.1 |

### Matching the two, four and six-block models

All three use the same local Steppe blocks. Each pair attends
to 8×8 windows at the latent resolution. The second layer offsets
the windows by four cells without wraparound. Residual upsampling
uses the same 192 and 96 channels, subpixel convolutions and
zero-initialized modulation from the original 32-channel code.
All three see eight photos and eight clean renders per batch,
with peak rate 3e−4, Gram weight 1.2 and seed 148038.

The [four-block reference](../../research/ar09_vae/runs/run_0157.py)
is from round 40. The two-block model retains its input projection,
first two blocks and upsampler initialization. Skipping two active
blocks changes its initial output. The six-block model appends
two blocks with zero output projections in both residual paths.
The six and four-block models have identical initial predictions.
CPU tests on a 17 × 23 latent grid confirmed the shared weights
and nonzero gradients on all four new output projections.

Evaluate [the complete Axis and Imagenette sets](../../scripts/analysis/ar09_vae/distill_depth.py)
after 2,048, 4,096 and 11,512 updates. The last count is 0157's
15-minute checkpoint. Repeat the three existing endpoint evaluations
with the same code and require agreement within 1e−5. Use the same
16 crops per update for equal-update comparisons. At equal time,
the throughput differences count toward the result.

### Results at 30 minutes per arm

| Run | Comparison | Change | Decoder M | Steps | patch_fid ↓ | FID | PSNR | MSE | ΔE00 | Decode ms | 2× patch_fid ↓ | DiT FID ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0168 | 0160 | Late conditioning | 10.155 | 23,496 | 0.6364 | 0.6737 | 36.096 | 0.0004827 | 1.700 | 6.42 | 2.4216 | 133.91 |
| 0169 | 0157 | 6 × 384 + conditioning | 13.136 | 21,040 | 0.8287 | 1.0049 | 35.166 | 0.0005732 | 1.897 | 8.40 | 2.6094 | 137.80 |
| 0170 | 0159 | 5-layer preview | 0.557 | 40,416 | 4.0111 | 5.0486 | 30.923 | 0.0013867 | 2.858 | 0.56 | 5.4978 | 169.55 |
| 0171 | 0157 | 2 × 384 + conditioning | 7.174 | 24,984 | 0.9625 | 1.2586 | 34.960 | 0.0005910 | 1.922 | 5.45 | 2.8020 | 139.04 |

0168 continues an existing model to 150 total decoder minutes.
The other three train from random decoder weights for 30 minutes.
The original 0133 encoder and both evaluated sets of generated codes
remain fixed. Each model passed its separate locality and encoder
checks. For matched depth the order is 0171, 0157 and 0169.

| Timing | 2 blocks | 4 blocks | 6 blocks |
|---|---:|---:|---:|
| 2,048 steps | 143.1 s | 154.4 s | 170.9 s |
| 4,096 steps | 291.8 s | 314.2 s | 345.5 s |
| 11,512 steps | 821.7 s | 900.1 s | 983.4 s |
| Updates at 30 minutes | 24,984 | 22,920 | 21,040 |

All three checkpoints at 11,512 updates were still on the same LR
plateau. The repeated 30-minute endpoints agreed within 1e−5
of the original results. Each cell below contains Axis photo
patch FID, Steppe 2× patch FID and Imagenette DiT FID.

| Budget | 2 × 384 | 4 × 384 | 6 × 384 |
|---|---|---|---|
| 2,048 | 9.334 / 10.667 / 177.20 | 9.052 / 10.433 / 176.77 | 9.418 / 11.058 / 175.80 |
| 4,096 | 5.120 / 6.947 / 169.58 | 4.300 / 6.085 / 163.63 | 6.969 / 8.700 / 169.76 |
| 11,512 | 2.556 / 4.596 / 148.07 | 2.115 / 4.053 / 145.31 | 2.814 / 4.781 / 148.81 |
| 30 min | 0.962 / 2.802 / 139.04 | 0.855 / 2.673 / 137.82 | 0.829 / 2.609 / 137.80 |

**Four led on both patch scores at every intermediate update.
Six finished ahead after decay.** The 2 → 4 improvement was
0.1079 ± 0.0063 on reconstruction and 0.1295 ± 0.0093 on Steppe.
For 4 → 6 it was 0.0259 ± 0.0039 and 0.0631 ± 0.0086. The DiT
KID change for the last pair was +0.014 ± 0.373 per thousand.
The comparison supports extra depth if decoder time permits.
The DiT result gives little reason to pay for six blocks by itself.

The earlier 32-crop check confirms why it is important to measure
the intended endpoint. At 11,512 steps six led the four-block model
on crop PSNR, 33.06 versus 32.78 dB, even as the latter had a
substantial lead on both full-set patch FIDs. At 15 minutes two
led both on crop PSNR. A single intermediate PSNR measurement
would have selected a different model.

### Conditioning a trained model

**0168 is the practical fast candidate.** Starting at the same
0148 checkpoint as 0160, the added direct code path improved
reconstruction patch FID by 0.0034 ± 0.0012 and PSNR by 0.0185 dB.
Steppe patch FID improved by 0.0032 ± 0.0028 and DiT FID stayed
at 133.91. Both train for the same 30 minutes. The independently
timed 0168 got 23,496 updates, versus 20,992 for the synchronized
0160. These small gains cannot be assigned solely to conditioning.
Against the full-resolution 0162, the reconstruction difference
is +0.0006 ± 0.0010. Treat all three as close in quality.

The [path intervention](../../scripts/analysis/ar09_vae/distill_paths.py)
attributes 97.7% of the RGB change to the trunk in 0168, with
1.0% and 1.3% contributed by conditioning at 2× and 4×. Starting
with these paths from the first update gives the 2, 4 and 6-block
models trunk shares of 91.0%, 91.2% and 91.3%. The late insertion
changes the routing much less. The experiment with the clearest
evidence for the architectural change is still 0152 → 0157.

### Five layers for a real-time preview

The [five-layer decoder](../../research/ar09_vae/runs/run_0170.py)
keeps the latent grid for three convolutions. It begins at 128
channels, then uses three successive 2× shuffles to 64, 32 and
3 channels. It trails 0159 at 4,096 updates on the crop check
by 0.84 dB and finishes ahead by 0.50 dB at 30 minutes. This run
also completed 40,416 updates versus 36,368 for 0159. The timings
and update counts differ across cards.

| Run | Step 1 | Step 5 | Step 15 | Step 30 | Last change error | 10% jitter | Steppe image | Thumbnail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0133 | reference | reference | reference | reference | 0 | 1.011 | 1.018 | .999 |
| 0159 | 37.02 | 37.28 | 37.22 | 36.88 | 1.38 | 1.068 | 1.002 | 1.024 |
| 0170 | 38.39 | 38.71 | 38.66 | 38.26 | 1.31 | 1.039 | .987 | 1.014 |

The first four measurements compare 256² thumbnails in dB on
the same 64 Axis examples. The last three are the independent
128-image boundary ratios. Full-resolution Steppe patch FID falls
by 2.677 ± 0.119. The new preview still scores 5.498, compared
with 1.991 on 0133. Its DiT correlation with the teacher's
finest band is just .003, even with 84% of the power. Use 0170
for composition and progress. Judge fine texture with a larger
decoder.

For a 4096² canvas, returning a 1024² RGB8 preview to the CPU
took 8.88 ms by the full path and 7.87 ms after folding the final
2×. The latter differed by 0.39 RMS byte levels at step 30.
For a 1024² input the corresponding times were 0.62 and 0.61 ms.

### How to tile the decoder

The [tile test](../../scripts/analysis/ar09_vae/distill_tiles.py)
traces the exact support of a **256² aligned output core**. It
includes both the full-resolution head and the conditioning paths
where present. Verify with two actual Steppe outputs (Axis 0350
and 0841), using FP32 CPU. Zeroing all latents beyond the stated
margin while keeping the tensor shape fixed caused exactly zero
change in the core for every tested decoder. Changing the tensor
shape can introduce small rounding differences.

| Decoder | Context per side, latent sites | RGB equivalent | Start grid | RMS with correct margin | RMS after adding 32 px |
|---|---:|---:|---:|---:|---:|
| 0133 | 24 | 192 px | 64 px | .000022 | 1.786 |
| 0171, 2 blocks | 16 | 128 px | 64 px | <.00001 | 1.842 |
| 0157, 4 blocks | 24 | 192 px | 64 px | <.00001 | 1.846 |
| 0169, 6 blocks | 32 | 256 px | 64 px | <.00001 | 2.033 |
| 0168, fast | 24 | 192 px | 64 px | <.00001 | 1.700 |
| 0154, compact | 16 | 128 px | 64 px | <.00001 | 1.861 |
| 0170, preview | 4 | 32 px | 8 px | <.00001 | <.00001 |

Errors are RMS byte levels before clipping versus the full-frame
render. The last column moves the cropped tensor's origin by half
an attention window. Even with more context this changes window
partitions. For full and WiT decoders keep the expanded tile's
origin at multiples of eight latent positions relative to the full
image. Clip context at the true image edges. For the convolutional
preview the latent grid itself supplies the only alignment rule.

## Choosing a decoder

**2026-12-13.** Keep one 0133 encoder. The [comparison table](../../scripts/analysis/ar09_vae/distill_options.py)
checks the same encoder digest for all 24 students. The Steppe and
DiT comparisons use the same predicted codes per example. Quality
numbers below use the [evaluation above](#evaluation). They measure
the effect of swapping the decoder on an existing generator.

| Role | Run | Decoder M | Axis patch FID ↓ | 2× patch FID ↓ | DiT FID ↓ | 1024² ms | 1080p ms | UHD ms | UHD peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 0133 | 50.80 | 0.3076 | 1.9906 | 122.35 | 101.24 | 207.44 | 849.71 | 13,171 |
| Fast | 0168 | 10.15 | 0.6364 | 2.4216 | 133.91 | 8.62 | 17.60 | 82.28 | 1,990 |
| Compact | 0154 | 1.80 | 1.2988 | 3.1666 | 142.95 | 3.91 | 6.23 | 29.56 | 930 |
| Live preview | 0170 | 0.56 | 4.0111 | 5.4978 | 169.55 | 0.53 | 1.60 | 3.74 | 373 |
| Full-resolution head | 0162 | 10.26 | 0.6358 | 2.4182 | 133.70 | 10.62 | 25.29 | 103.22 | 1,954 |
| Fresh, teacher RGB | 0165 | 10.14 | 0.8282 | 2.6174 | 134.73 | 8.92 | 19.58 | 85.59 | 1,848 |
| Fresh, 2 × 384 | 0171 | 7.17 | 0.9625 | 2.8020 | 139.04 | 6.62 | 14.20 | 62.13 | 1,990 |
| Fresh, 4 × 384 | 0157 | 10.15 | 0.8546 | 2.6725 | 137.82 | 8.69 | 19.19 | 82.93 | 1,990 |
| Fresh, 6 × 384 | 0169 | 13.14 | 0.8287 | 2.6094 | 137.80 | 10.82 | 23.40 | 100.42 | 1,990 |

The [timing test](../../scripts/analysis/ar09_vae/distill_timing.py)
shuffles 25 resident decoders on one idle RTX 5090. It reports the
median of five pass means per decoder. Each pass uses four warmup
forwards, then 25, 15 and 7 synchronized wall times at 1024²,
1920 × 1080 and 3840 × 2160 respectively, increased to 35 if the first
timing took under 8 ms. The input is one final Steppe code extended by
repetition to fill larger grids. PyTorch 2.14.1, eager bf16 weights,
FP32 input and output on GPU, batch one. Exclude encoding, sampling,
transfer and display. Peak allocation is above resident weights. The
individual AR09 benchmark and live preview timings earlier in this
report remain separate measurements.

A second idle RTX 5090 repeated six decoders with matching weight
and input hashes. At 1024² the respective times for 0133, 0168,
0154 and 0170 were 96.74, 8.37, 3.78 and 0.53 ms. At UHD they were
801.13, 83.45, 29.42 and 4.59 ms. Large occasional stalls affect
the short calls. For 0168 at 1024² the median of pass p95s was
31.81 ms on the first card and 29.21 ms on the second. For 0170
it was 0.54 and 0.53 ms. Do not treat either throughput or latency
as a frame deadline. The 0159 and 0170 latency order changed
between cards. Choose 0170 on preview fidelity.

**Decision.** At 1024² the fast decoder gives about 11.6–11.7×
the full decoder's speed. It saves 85% of the full decoder’s UHD
working memory. The small quality difference from 0162 does not
justify the latter's cost for the fast preset. The [depth comparison](../../scripts/analysis/ar09_vae/distill_depth_plot.py)
supports four blocks for this role. A six-block continuation at
150 minutes remains unmeasured.

Keep 0133 as the reference for texture, 0168 for fast work and
0170 for live composition. Add 0154 only where the memory or
latency budget makes the fast decoder impractical. The 64 final
Steppe thumbnails reached 46.78, 42.03 and 38.26 dB against the
full reference for fast, compact and preview. Preserve the full
teacher for quality checks after a swap, especially for generated
images. The best fast student still trails 0133 by 0.4310 in
Steppe patch FID and 11.56 in DiT FID.

The [reproduction commands](../../research/ar09_vae/instruction.md#same-card-timing-and-local-pngs)
write the PNG figures and the complete 25-row CSV locally. Research
weights stay on this machine. For [RGBA](../../research/ar10_rgba/instruction.md)
adapt and evaluate the full teacher first. Repeat decoder distillation
only after selecting the representation.
