# AR09 · Can a small local WiT decode frozen KVAE latents?

**2026-12-13 · [Round 36](../../research/ar09_vae/log.md#round-36--axis-v1-1k-30-minutes).**
For low latency, start with **0141**, the local 0133 encoder plus the 10M
WiT decoder. Keep the original 0133 decoder for the highest quality.
The new decoder cuts batch-one decode time from 87.29 to 6.58 ms.
The cost is 0.624 patch_fid on reconstruction, 0.777 on 2× upscaling
and 12.54 FID in the short DiT test. Increasing the decoder to 30M
does not recover those losses in the same 30 minutes.

The released KVAE encoder is a poor match to both new decoders.
Changing only the outer frame of a photograph can shift the center
of a local reconstruction by several RGB levels. Keeping the original
GroupNorm statistics removes much of that drift. This supports
adapting the encoder when training a fast decoder. Preserve a frozen
copy for downstream comparisons.

## What changed

The owner relaxed the encoder locality requirement. All four decoders
are local. The released encoder still uses whole-image GroupNorm and
spatial attention. 0133 replaces GroupNorm with pointwise affine maps
and uses window attention. It also received two hours of joint training
in [round 34](../../research/ar09_vae/log.md#round-34--axis-v1-1k-120-minutes).
This comparison cannot separate conversion from that earlier training.

| Run | Frozen encoder | New decoder | Latent blocks | Widths from coarse to fine |
|---|---|---:|---:|---|
| [0140](../../research/ar09_vae/runs/run_0140.py) | Released KVAE-2D-3.0 | 10.14M | 4 | 384, 192, 96 |
| [0141](../../research/ar09_vae/runs/run_0141.py) | Local 0133 | 10.14M | 4 | 384, 192, 96 |
| [0142](../../research/ar09_vae/runs/run_0142.py) | Released KVAE-2D-3.0 | 29.98M | 9 | 512, 224, 112 |
| [0143](../../research/ar09_vae/runs/run_0143.py) | Local 0133 | 29.98M | 9 | 512, 224, 112 |

The 10.14M decoder starts with exactly the weights used to initialize
0134. Each size starts identically across the two encoder arms. The
decoder uses alternating unshifted and four-token-shifted 8×8 windows
without wraparound, 64-dimensional heads, spatial MLPs, channel-only
LayerNorm, local residual blocks and three 2× pixel shuffles. There is
no DCT path. The 34.77M encoder stays frozen throughout the main runs.

We encoded 8,192 distinct 1024² 4KLSDB photographs once, before
cropping, to preserve each encoder's normal context. This prefix
precedes the known Axis overlaps. Preparing both full-resolution
posterior caches took about 5½ minutes across four RTX 5090s outside
the training clocks. Each GPU trained one decoder for 30 minutes on
batches of 16 random 256² crops aligned to 64 pixels. Training uses
posterior means to match the downstream caches. The original and
local posteriors have very different predicted variances. A mean KL
coefficient of 1e−4 adds a constant when the encoder is frozen.

The loss combines RGB L1 on [−1, 1] with 0.25 × (VGG LPIPS +
0.6 × Gram distance) and KL. AdamW uses β = (0.9, 0.99), weight decay
0.01, gradient clipping at 1, 400 warmup steps to 3e−4 and linear
decay to 1% in the second half. No adversarial training, teacher
loss or added latent noise. The larger decoder receives fewer
updates in the same time. There is one training seed.

[Reproduction commands](../../research/ar09_vae/instruction.md#replaying-the-frozen-encoder-tests)
cover the controls and additional probes. Results are in
`outputs/analysis/ar09_vae/frozen_decoders/`, with PNGs under
`dev/ar09_vae/images/frozen-decoders/`. Run `results.py --frozen` for
a separate decoder-only CSV. Both original leaderboards retain their
joint training budgets.

## Axis v1 1k reconstruction

All rows use 1,000 1024² RGB photos and 16,000 native 256² patches.
Raw bf16 weights, posterior means, no HFF. Timings are official
batch-one measurements in milliseconds per 1024² photo on RTX 5090.

| Model | patch_fid ↓ | FID ↓ | PSNR ↑ | MSE ↓ | ΔE00 ↓ | Encode / decode ms | Updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.2 full | 0.7150 | 0.7152 | 36.57 | 0.0004109 | 1.577 | 65.91 / 123.97 | released |
| KVAE released | 1.7010 | 0.9308 | 37.33 | 0.0003301 | 1.407 | 74.81 / 204.21 | released |
| 0140 | 3.1041 | 8.6048 | 29.66 | 0.0014128 | 3.774 | 75.47 / 8.51 | 24,072 |
| 0142 | 2.5816 | 6.9796 | 30.11 | 0.0012914 | 3.589 | 72.97 / 15.25 | 17,040 |
| 0133 local KVAE | 0.3076 | 0.2311 | 38.27 | 0.0003188 | 1.345 | 32.32 / 87.29 | previous 120 min |
| 0141 | **0.9312** | 0.9731 | 35.33 | 0.0005544 | 1.798 | 32.30 / **6.58** | 23,496 |
| 0143 | 0.9808 | 1.0569 | 35.22 | 0.0005679 | 1.827 | 32.70 / 15.10 | 15,304 |

Replacing the 0133 decoder with 0141 saves 80.71 ms per decode, a
13.3× speedup for that stage. Reconstruction costs 2.93 dB and
0.6236 patch_fid. Every new decoder loses PSNR on every Axis image
against its own original decoder. At matched 10M initialization the
local encoder gains 5.67 dB over the released encoder. The gain is
5.11 dB at 30M. The original pairs differed by only 0.94 dB.
The native comparisons in `roundtrip.png` include changes of tone
in grass and sky for both released-encoder variants.

By comparison, [0134](../../research/ar09_vae/runs/run_0134.py)
jointly adjusted a local FLUX.2 encoder for 120 minutes with the same
initial 10M decoder. Its reconstruction scored 0.6663 patch_fid
at 6.51 ms decode. The duration, encoder and objective all differ.

### Timing and paired checks

Three independent timing passes on the same weights gave median
decode latencies of 7.38, 7.99, 13.64 and 16.17 ms for 0140–0143
in order. The earlier 0133 replay measured 90.03 ms. For 0141
the three means ranged from 6.63 to 8.97 ms, so the exact speedup
depends on the pass. The 11.3× median speedup is decoder-only.

Replaying all 16,000 patches per model reproduced the four official
patch_fid scores to within 0.000001. The 30M minus 10M difference
is −0.5225 ± 0.0424 with the released encoder and +0.0496 ± 0.0056
with local 0133. The direction held in all 20 whole-photo jackknife
omissions in both cases. This does not account for training seed
variation. For 0133, 0141 and 0143 in order, reconstruction luma
power at 3/8 to 1/2 cycles per pixel was 0.986, 0.670 and 0.650
relative to the source. Correlation with the source in that band
was 0.729, 0.456 and 0.419.

## Which encoder operation changes tone?

A [previous FLUX.2 tiling experiment](flux2_small_decoder_tiling.md)
measured a change of about 25% of latent standard deviation in low
frequencies when encoding the same content in a different context.
Even four hours on full-image targets left the local decoder's
low-pass drift almost unchanged, from 0.0142 to 0.0144.

For KVAE we changed the outer 128-pixel frame of a 1024² photograph
to the corresponding frame of a different image. The inner 768²
remained identical. We measured the shift at the central 128²,
320 pixels away from the changed frame. This is a stress test with
a sharp transition, separate from ordinary reconstruction.

[The intervention](../../scripts/analysis/ar09_vae/frozen_normalization.py)
ran on 12 of the 24 held-out photographs in CPU float32. At
all 22 encoder GroupNorms we can substitute the *original* image's
group means and reciprocal standard deviations. At the single
global attention layer we can substitute the original keys and
values while keeping the queries from the current input. These
are interventions for diagnosis. They require a second, unmodified
image. All four conditions below use the same trained
decoder for the original and the modified codes.

| What stays fixed when changing the outer frame | Central raw code RMS change | 0140 RGB RMS change | 0142 RGB RMS change |
|---|---:|---:|---:|
| Neither | 0.12320 | 4.167 | 3.656 |
| GroupNorm statistics | 0.07753 | 1.347 | 1.843 |
| Attention keys and values | 0.15450 | 4.721 | 4.789 |
| Both | 0.00007 | 0.002 | 0.016 |

Values are pooled RMS differences against each original decode on
a 0–255 RGB scale before quantization. Holding normalization fixed
reduces the RGB shift by 68% for 0140 and 50% for 0142. This helps
on 12/12 and 11/12 photos respectively. The attention intervention
alone increases the pooled shift. Attention may compensate for some
of the normalization change. The two effects cannot be added.
The tiny residual when both are fixed is close to the observed
float32 encoder replay error, below 0.00008 raw code RMS.
See `normalization.png` for the intervention chart.

This identifies a concrete source of remote dependence. It neither
measures the fraction of ordinary patch_fid due to GroupNorm nor
proves an information-theoretic limit on local decoding.

### How much the center changes in ordinary inference

On 24 held-out 4KLSDB images, the [GPU version](../../scripts/analysis/ar09_vae/frozen_context.py)
compared two interventions. The first replaces the RGB frame before
encoding. The second replaces only the outer 16 latent rows and
columns after encoding. Entries use RMS differences in 8-bit levels
before rounding. The first two columns are reconstruction errors on
the unmodified images, for the per-image RGB average and on 32×32
pooled pixels. The last two columns measure changes in the central
128² when replacing the outer frame.

| Decoder | Image mean error | Pooled error | RGB frame | Latent frame |
|---|---:|---:|---:|---:|
| Released KVAE | 0.323 | 0.723 | 1.047 | 6.653 |
| 0140 | 3.158 | 5.174 | 3.799 | 0 |
| 0142 | 2.965 | 4.924 | 3.455 | 0 |
| 0133 | 0.064 | 0.254 | 0 | 0 |
| 0141 | 0.197 | 0.603 | 0.011 | 0 |
| 0143 | 0.152 | 0.608 | 0.135 | 0 |

All new decoders ignore sufficiently distant codes. The released
encoder changes the central wrapper codes by 0.142 RMS when only
the RGB frame changes. The 0133 encoder gives zero central change.
A finite encoder followed by a finite decoder can still see farther
than either alone. This matters for the small nonzero RGB effects
with local encoders. The large pooled errors for 0140 and 0142
show a tone problem even on unaltered photographs.

[Decoder dependency traces](../../scripts/analysis/ar09_vae/frozen_locality.py)
give sufficient aligned margins of 192 pixels for the 10M decoder
and 320 for the 30M decoder per side of a 256² output core, with
tile starts aligned to 64 pixels. On Axis 0350 and 0841, replacing
everything outside those bounds gave exactly zero change at fixed
tensor shape. Decoding the actual smaller tile can change bf16 kernel
rounding. The mean absolute changes were 0.11 and 0.02 byte levels
for the two sizes, with a maximum below 1.5 levels. These are
decoder-only margins.

## What training recovered in 30 minutes

These CPU float32 measurements use 24 fixed 1024² 4KLSDB images
outside the 8,192-image decoder set. Some images may have been used
for the earlier 0133 fine-tune. Each parent supplied the exact same
posterior means to all its decoders. These are separate from Axis.
The last two columns describe the response to the same white noise
at 10% of each channel's standard deviation over the 24 images.
G10 is the RMS gradient of the induced error at eight-pixel
boundaries divided by the RMS gradient in the interior.

| Decoder | PSNR 10 min | 20 min | 30 min or reference | High-band power | High-band correlation | Noise PSNR | G10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Released KVAE | — | — | 36.05 | 0.684 | 0.695 | 39.89 | 1.002 |
| 0140 | 27.86 | 29.02 | 30.19 | 0.542 | 0.338 | 39.74 | 1.040 |
| 0142 | 27.87 | 29.03 | 30.49 | 0.508 | 0.326 | 39.74 | 1.030 |
| 0133 | — | — | 36.41 | 0.998 | 0.694 | 39.41 | 1.003 |
| 0141 | 31.95 | 32.66 | 34.10 | 0.677 | 0.432 | 40.11 | 1.042 |
| 0143 | 29.83 | 32.35 | 33.99 | 0.678 | 0.396 | 40.15 | 1.023 |

The high band measures luma at 3/8 to 1/2 cycles per pixel. Power
is relative to the source. 0141 and 0143 end with similar amounts
of fine texture. More of it agrees with the original on 0141. All
four still improve in the final ten minutes. The larger local model
gains 1.65 dB over that interval. Comparing at 30 minutes does not
establish which size wins a longer run. See `training.png`.

### Matched perturbations on the GPU

The [standard AR09 noise test](ar09_noise.md) uses 256 4KLSDB
1024² images for calibration and 24 for decoding, with raw weights
and a single forward. Each channel uses its own standard deviation.
The PSNR columns compare the perturbed and clean decodes. G2 and
G10 measure excess gradient at the 8-pixel boundary at 2% and
10% white noise.

| Decoder | 10% white dB | 10% smooth dB | G2 | G10 |
|---|---:|---:|---:|---:|
| FLUX.2 full | 39.91 | 34.64 | 0.997 | 0.995 |
| Released KVAE | 40.07 | 34.01 | 1.003 | 1.003 |
| 0140 | 39.87 | 32.64 | 1.023 | 1.041 |
| 0142 | 39.88 | 33.03 | 1.018 | 1.030 |
| 0133 | 39.48 | 33.14 | 1.003 | 1.004 |
| 0141 | 40.12 | 32.91 | 1.025 | 1.042 |
| 0143 | 40.15 | 32.98 | 1.015 | 1.025 |

The local 10M model has a smaller total response to white noise
than 0133 but more boundary energy and a slightly larger response
to smooth noise. Uniform noise PSNR misses both effects. The 30M
decoder has a smaller boundary excess on the same latent space.
The separate CPU examples are in `dev/ar09_vae/images/round36-detail.png`
and `dev/ar09_vae/images/round36-errors-8x.png`. Both use Axis 0350,
per-channel noise of 0, 2, 5 and 10%, and the same underlying normal
draw across rows.

## Transfer to already trained models

Each of the 112 encoder state tensors per run matched its source
exactly, including dtype. The first 64 validation codes matched
the original cached means bit for bit. So did full-resolution
codes on Axis photos 0350 and 0841. The released wrapper retains
the original per-channel normalization. The 0133 wrapper uses raw
posterior means. We verified identical hashes of the DiT weights,
generated latents, validation codes and labels within comparisons.

### Steppe 2× at 120 minutes

We replayed the [existing 0133 upscaler](ar09_steppe.md) on all
1,000 Axis v1 photographs at 512² → 1024². Raw AR03 0016 weights,
47.565M parameters, 30,720 updates, Euler 30, shift 2, temperature 1,
seed 0 reset per batch of eight, no HFF. Original and standardized
latent MSEs matched for every photo. All 158 saved predictions
matched bit for bit. We decoded the same float32 predictions with
three bf16 decoders, four at a time. The 0133 replay matched all
original metrics. There is no matching released-KVAE Steppe run.
The separately trained FLUX.2 full Steppe control scored 2.2439
patch_fid and 29.900 dB under the same protocol.

| Decoder | patch_fid ↓ | FID ↓ | PSNR ↑ | LR MSE ↓ | Chroma ΔE00 ↓ | High-band power | High-band correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0133 | **1.9906** | 1.7077 | 30.386 | 0.000754 | 1.866 | 1.011 | 0.098 |
| 0141 | 2.7678 | 2.3174 | 30.305 | 0.000782 | 1.957 | 0.674 | 0.071 |
| 0143 | 2.8250 | 2.4283 | 30.316 | 0.000782 | 1.969 | 0.666 | 0.066 |

The PSNR change is small and 0141 actually wins on 525 of 1,000
images. The new decoders lose roughly one third of the parent's
high-frequency luma power. Their patch_fid penalties are +0.7772
and +0.8344 with paired jackknife standard errors 0.0345 and 0.0355
over 20 groups of 50 whole images. Both penalties persist under
every omission. This measures sensitivity to the photos, conditional
on one training run. Smooth color step excess using the same HR
mask for all decoders was +0.012, +0.049 and +0.017 percentage
points respectively. See `steppe.png` for example crops.

### Imagenette generation

The [class-conditional 21.925M DiT test](ar09_generation.md)
uses 3,925 Imagenette 128² generations per model, EMA 0.999,
24 uniform Euler steps, sampling seed 810 and no guidance or HFF.
Both five-minute checkpoints use 15,136 updates and training seed
910. The 30-minute released-KVAE checkpoint uses 87,104 updates
and seed 911. All three parent replays reproduced their original
FIDs. The 30-minute replay reproduced every saved image byte.

| Encoder | DiT min | Decoder | FID ↓ | KID ×1k ↓ | Class accuracy ↑ | High-band power vs parent |
|---|---:|---|---:|---:|---:|---:|
| Released KVAE | 5 | Original | 108.88 | 67.80 | 65.02% | 1.000 |
| Released KVAE | 5 | 0140 | 130.39 | 82.81 | 55.82% | 0.728 |
| Released KVAE | 5 | 0142 | 128.62 | 81.31 | 56.84% | 0.677 |
| Local 0133 | 5 | Original | 122.35 | 75.50 | 58.14% | 1.000 |
| Local 0133 | 5 | 0141 | 134.89 | 82.06 | 52.00% | 0.577 |
| Local 0133 | 5 | 0143 | 134.44 | 81.20 | 51.90% | 0.558 |
| Released KVAE | 30 | Original | 67.39 | 33.20 | 80.64% | 1.000 |
| Released KVAE | 30 | 0140 | 91.15 | 49.27 | 72.69% | 0.801 |
| Released KVAE | 30 | 0142 | 88.93 | 47.36 | 73.76% | 0.744 |

The 0141 change costs 6.14 ± 0.54 percentage points of accuracy
and +6.55 ± 0.56 KID ×1k. For 0142 at 30 minutes the corresponding
changes are −6.88 ± 0.50 points and +14.16 ± 0.46 KID ×1k.
Errors are paired standard errors conditional on the trained model
and fixed real set. The encoder, training latents, denoising problem
and downstream weights were identical within each group. A worse
image FID here therefore measures a decoder penalty. It cannot
establish worse latent learnability. The difference between the two
encoder families changes direction between reconstruction and
five-minute generation. See `generation.png` for the first sampled
image of each class within all three groups.

## Does a small encoder fine-tune help?

After the frozen comparison, start two continuations from each 10M
checkpoint. Both update the decoder at 5e−5. The joint arm also
unfreezes the full encoder at 5e−6, including its normalization
parameters. The released encoder retains spatial GroupNorm and
global attention in both arms. We ran 256 matched updates, encoding
one complete 1024² photograph and decoding four aligned 256² crops
per step. Each pair starts with identical weights and the same
training pixels, crop schedule and optimizer initialization. We
verified these hashes and checked the frozen controls for zero
code drift. The optimizer restarts with a 16-step warmup and a
linear second-half decay to 5%. The loss is the same as in the main
runs, with KL on the full posterior. The effects include a change
of batch composition and learning rate relative to the starting run.

### Axis v1 1k after 256 updates

The [supplementary evaluation](../../scripts/analysis/ar09_vae/frozen_adaptation_axis.py)
uses the same 1,000 RGB images, 1024², raw bf16 weights, posterior
means and no HFF. These short probes have their own files. They
are outside both timed leaderboards.

| Start | Extra updates | patch_fid ↓ | FID ↓ | PSNR ↑ | MSE ↓ | ΔE00 ↓ |
|---|---|---:|---:|---:|---:|---:|
| 0140 | None | 3.1041 | 8.6048 | 29.665 | 0.0014128 | 3.774 |
| 0140 | Decoder | 3.2375 | 8.5985 | 29.433 | 0.0015009 | 3.872 |
| 0140 | Joint | **3.0470** | 7.8588 | 30.090 | 0.0013352 | 3.619 |
| 0141 | None | **0.9312** | 0.9731 | 35.333 | 0.0005544 | 1.798 |
| 0141 | Decoder | 1.0071 | 1.1147 | 35.216 | 0.0005631 | 1.826 |
| 0141 | Joint | 0.9725 | 1.0574 | 35.297 | 0.0005513 | 1.817 |

On the released encoder, joint training gained 0.657 ± 0.018 dB
over the matched decoder continuation and 0.425 ± 0.021 dB over
untouched 0140. The gains covered 949 and 754 of 1,000 photos,
respectively. The corresponding changes for 0141 were +0.081 ±
0.005 dB over the decoder continuation and −0.036 ± 0.005 dB from
the original weights. Standard errors are over paired photographs.

### Where the changes came from

On the separate set of 24 photographs, 0140's pooled 32-pixel RGB
error was 5.17 initially, 5.47 after decoder-only training and
5.02 after joint training. The RGB frame perturbation changed
the center by 3.80, 3.91 and 3.41 byte levels respectively.
Its central latent response hardly changed, from 0.1268 to 0.1261
raw RMS. The local 0141 joint arm had a pooled error of 0.72 versus
0.61 initially. Joint training moves the codes on ordinary inputs
by 5.62% of a channel standard deviation on 0140 and 8.46% on
0141, measured as RMS after channel standardization. The frozen
controls stayed bitwise identical. The older Steppe and DiT
comparisons apply to the original frozen checkpoints only.

## Decision for a longer test

Use the 0133 encoder with the original 10M decoder design of 0141.
Continue fitting the decoder on unchanged full-image codes for
longer, with particular attention to fine detail on generated codes.
Compare the same images and downstream predictions against 0133.
The older 0133 decoder is still the quality reference. Keep 0143
as the wider control if lower boundary response is important.

If preserving the released encoder's generation characteristics
is a priority, test a gradual joint conversion of its normalization
with the local decoder, using a matched frozen arm and a penalty
for drifting from the original codes. Then train fresh downstream
models against the changed representation. The short unfreezing
probe supports that direction but leaves a large gap to local
0133 and does not establish a production recipe for the global
encoder.
