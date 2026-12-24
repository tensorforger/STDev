# Taiga · Speed, tiling and memory

2026-12-24 · AR12 on RTX 5090

For Low, **choose widths separately for the two encoders**. On H3,
keeping the residual blocks and reducing the last hidden width meets
the quality threshold at 0.300 ms. On FLUX.2 the same threshold allows
removing both blocks at 0.191 ms. For all efforts, compute global
conditioning once. On very large images the hidden states can stay in
CPU RAM while the GPU processes one aligned region at a time.

[Recipe](taiga_recipe.md) · [Pipeline](../../docs/pipelines/taiga.md) ·
[Measurements](../../research/ar12_taiga/results.json) ·
[Experimental log](../../research/ar12_taiga/log.md)

## Where to remove computation in Low

Use a [convolutional preview](../../src/stdev/pipelines/taiga/direct.py)
with a shared affine transform from the full native frame. Project
the stride-16 input to 128 channels, apply SiLU, average spatially in
FP32 and predict gains and offsets for the first local layer. For
FLUX.2 this projection sees all four stride-eight values in a 2×2
patch. H3 contributes one vector per cell. A learned 5×5 for H3 or
3×3 for FLUX.2 gives 128-channel features on the stride-eight grid.
After the residual blocks, project to 48 subpixels per stride-four
site or directly to 192 per stride-eight site.

Start at the raw weights of H3 0094 or FLUX.2 0067. Give each model
30 further minutes with the same seed, five-source mixture, 256²
base crop, LR 1.6e−4 and a phase penalty. Use the DINOv2 moment
and token losses with the VGG perceptual and adversarial terms.
For [channel reduction](../../src/stdev/pipelines/taiga/channels.py)
refit layers on screened training activations from 512 images before
RGB tuning. The [training comparison](../../research/ar12_taiga/log.md#round-16c--how-little-capacity-is-enough)
includes the transfer errors and fixed-time controls.

* 0130/31 keep the two residual blocks. 0132/33 reduce both internal
  branches from 128 channels to 64. 0134/35 reduce them to 32.
* H3 0136 keeps the two blocks and goes from 64 to 32 features at
  stride four. 0138 removes one block and keeps 64 features.
* FLUX.2 0137 and 0139 start at 0065 with the 4× head. 0137 keeps
  a single trunk convolution. 0139 replaces this with a residual
  block. Their comparison to 0131 includes a different starting
  point as well as a different final head.

Axis v1 1k, 1,000 images at 1024², clean frozen means, seed 917, raw
BF16, direct deterministic decoding, no HFF. Standard and fused times
are synchronized batch-one medians over 31 frames after six warmups.
Both are CUDA graphs. Fused adds the descriptor and direct RGB write
described below. The quality columns use the fused path. Phase RMS is
the luma bias over a 16×16 cell in 8-bit levels. Pool is the reserved
graph pool only. The output and weights cost additional memory.

Stock references with CUDA graphs on the same set and precision
give patch FID 2.4689, whole FID 4.367 and 29.785 dB in 44.97 ms on
H3. For FLUX.2 these are 0.7128, 0.716 and 36.566 dB in 172.42 ms.

| Run | Parameters | Standard ms | Fused ms | Fused p95 | Pool MiB | Patch FID | Whole FID | PSNR | Phase RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0130 | 1,470,512 | 0.3634 | 0.3288 | 0.3417 | 22.0 | 4.6076 | 6.687 | 28.639 | 1.044 |
| 0132 | 1,175,472 | 0.3051 | 0.2748 | 0.2861 | 22.0 | 5.0089 | 7.042 | 28.506 | 1.051 |
| 0134 | 1,027,952 | 0.2802 | 0.2525 | 0.2661 | 24.0 | 5.4775 | 7.478 | 28.361 | 1.040 |
| 0136 | 1,309,104 | 0.3207 | 0.2995 | 0.3162 | 22.0 | 4.8596 | 6.795 | 28.564 | 1.065 |
| 0138 | 1,175,344 | 0.2979 | 0.2681 | 0.2806 | 22.0 | 5.7456 | 7.588 | 28.260 | 1.055 |
| 0131 | 1,111,616 | 0.3197 | 0.2702 | 0.2767 | 22.0 | 3.4108 | 4.886 | 30.446 | 1.980 |
| 0133 | 816,576 | 0.2595 | 0.2186 | 0.2347 | 22.0 | 4.0494 | 5.876 | 30.152 | 1.979 |
| 0135 | 669,056 | 0.2367 | 0.1896 | 0.2006 | 24.0 | 4.9957 | 7.148 | 29.817 | 1.955 |
| 0137 | 622,768 | 0.2261 | 0.1913 | 0.1993 | 22.0 | 4.4097 | 7.909 | 30.355 | 1.483 |
| 0139 | 770,352 | 0.2642 | 0.2248 | 0.2328 | 42.0 | 3.4721 | 6.305 | 30.616 | 1.517 |

On H3 the 64-wide branches in 0132 narrowly miss 5. Removing one
block in 0138 gives similar latency but loses another 0.737 patch FID.
The later width reduction in 0136 costs 0.252 patch FID relative to
0130. That still leaves some room under 5. On FLUX.2, 0137 beats 0135
by 0.586 patch FID, 0.538 dB and 0.47 luma levels of phase error.
It loses 0.76 whole FID. The 1.6 µs latency gap is too small for
a reliable speed ranking from independent timing blocks.

## Pay for one RGB output

1. [Pack and pool](../../src/stdev/pipelines/taiga/fused_context.py)
   the full-frame descriptor during the conversion of native NCHW
   codes to channels-last features. This path supports up to 65,536
   stride-16 sites. Use tiles above the limit.
2. [Order the filters](../../src/stdev/pipelines/taiga/fused_preview.py)
   by subpixel phase. Combine bias, shuffle, residual addition,
   modulation and activation where applicable.
3. [Capture the prefix](../../src/stdev/pipelines/taiga/replay.py)
   up to the input of the last convolution. Write the
   [last 3×3 projection](../../src/stdev/pipelines/taiga/fused_rgb.py)
   into fresh FP32 RGB at its final pixel coordinates. This saves
   copying a 12 MiB output at 1024² while preserving earlier returned
   tensors on subsequent calls. Consecutive invocations share the
   captured features and use an event for cross-stream dependencies.

Across 0130–0139, fused and standard graphs differ by less than
0.0002 patch FID. The choice of convolution tiles can affect the
order of floating-point operations. The benchmark includes the copy
of normalized FP32 inputs to graph storage and returns independent
floating-point RGB. It excludes compilation, encoder work, host
transfers and byte conversion. Use the repeated measurements on
one GPU to rank very similar models.

## Keeping global information with bounded GPU memory

Pass the same global descriptor to every tile of a direct decoder.
For a [flow](../../src/stdev/pipelines/taiga/streamed.py) share the
aligned base, spatial context, window origins and sampling noise.
Compute the statistics for each group normalization across the full
frame. Save the region surrounding each requested output center so
convolutions and shifted attention see their required neighbors.
Keep only the center after each stage.

Two settings handle different memory budgets.

* With `offload_tokens=True`, stream the wide transformer states
  through host memory. On one real 4K landscape and one portrait,
  [pinned pitched copies](../../scripts/analysis/ar12_taiga/check_host.py)
  matched ordinary host buffers exactly with four blocks per
  transfer. The four-call decoders 0078, 0079 and 0083 were
  1.36–1.66× faster with pinned transfers. Groups of two blocks
  were fastest among the tested settings for these six cases.
* With `offload_state=True`, also keep native means, solver state
  and the frame-wide features in CPU RAM. The direct model can
  accumulate its global descriptor across tiles. Request CPU output
  to avoid storing a full RGB frame in VRAM. Use a shared explicit
  noise tensor to match a CUDA decode because sampling directly on
  CPU changes the random draw at the same integer seed.

### First allocation check

[Trial packages](../../research/ar12_taiga/host_state.json), BF16
optimized inference, no HFF. Use a 512-pixel core with CPU state
and output. Use pinned transfers in groups of four where applicable.
Test one 3840 × 2160 landscape photograph from a screened 4KLSDB
shard. Use seed 917 for the shared unit Gaussian field on stochastic
models. The 7680 × 4320 stress test stitches four native grids and
has no paired original. Each row is one cold call per size.
Report the largest allocated GPU memory including weights, with
extra allocations during decoding in the next column. Exclude
preparing the matched noise and CPU RAM. The errors compare the 4K
result against the full decode of the same model, in 8-bit levels
before clipping. An identical reference would have zero error.

| Runs H3 / FLUX.2 | Sampling | Peak at 4K and 8K, MiB | Extra MiB | Mean absolute error |
|---|---|---:|---:|---:|
| 0094 / 0067 | Direct Low | 44 / 42 | 10 / 8 | 0.006 / <0.001 |
| 0088 / 0089 | Direct WiT | 264 / 265 | 196 / 196 | 0.076 / 0.066 |
| 0086 / 0087 | One prediction | 358 / 358 | 166 / 166 | 0.144 / 0.107 |
| 0078 / 0079 | Four predictions, 103M | 674 / 674 | 341 / 341 | 0.187 / 0.132 |
| 0082 / 0083 | Four predictions, 502M | 1,440 / 1,441 | 341 / 341 | 0.128 / 0.108 |

Four predictions use shift 1.25 and correction 0.55. The peaks
matched to the nearest MiB at the two resolutions. The largest
channel difference reached 14.94 levels even though the mean stayed
below 0.19. These tests measure PyTorch allocations and numerical
agreement on this GPU. Driver allocations, CPU memory requirements,
transfer time and local image errors also matter in an application.

## 2026-12-24 update · Quantizing the flow projections

Keep BF16 for the default. On an RTX 5090, quantizing the four
main projections of each flow block to E4M3 cut latency by 8–31%
across ten tests. All ten point estimates worsened on patch FID,
whole-image FID, PSNR, AlexNet LPIPS and block color error.
Calibrate on eight full training frames for the desired solver.
Use separate scales for inputs and weights, held constant through
each inference. Keep the rest of the decoder in its original
precision.

Axis v1 1k at 1024², raw weights, unit noise at seed 917, no HFF.
Compare optimized CUDA graphs on normalized frozen native means.
Times in ms include activation conversion. Controls use the captured
stock decoder. One-call WiT uses a fixed time. Two calls use shift
2/3 and correction 0.77. Four use shift 5/4 and correction 0.55.
Report representative rows from the
[ten measured pairs](../../research/ar12_taiga/log.md#e4m3-velocity-predictor-on-full-images).

| Source | Weights | Calls | BF16 patch FID | FP8 patch FID | Δ PSNR | BF16 → FP8 ms |
|---|---|---:|---:|---:|---:|---:|
| H3 | Stock | — | 2.4689 | — | — | 45.0 |
| H3 | 0128 | 1 | 1.2361 | 1.2504 | −0.011 | 22.4 → 18.2 |
| H3 | 0112 | 2 | 1.1866 | 1.1920 | −0.047 | 39.4 → 28.1 |
| H3 | 0106 | 2 | 1.1151 | 1.1246 | −0.048 | 91.7 → 84.4 |
| FLUX.2 | Stock | — | 0.7128 | — | — | 172.4 |
| FLUX.2 | 0129 | 1 | 0.4899 | 0.5155 | −0.020 | 22.2 → 17.8 |
| FLUX.2 | 0105 | 4 | 0.3936 | 0.4072 | −0.065 | 124.1 → 102.8 |
| FLUX.2 | 0115 | 2 | 0.3795 | 0.3896 | −0.010 | 235.6 → 162.7 |

For FLUX.2, an alternative at similar speed to the FP8 0105
uses three calls in BF16. It gives 0.3937 in 108.3 ms.
Retiming preserves quality more reliably in this comparison.
The [FP8 path](../../src/stdev/pipelines/taiga/float8.py)
remains available for explicit latency tradeoffs.

### Native memory at 4K

The large-image controls decode the same 16 native mean grids
to RGB on CPU. H3 uses the released tiling and FLUX.2 decodes
the full frame. BF16 on an RTX 5090, no HFF. Each orientation
has one warmup. Take the median time, maximum allocated GPU
memory and mean unrounded PSNR against the source photos.

| Encoder | PSNR, dB | Median s | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|
| H3 | 30.153 | 2.552 | 1,093 | 288 |
| FLUX.2 | 36.394 | 2.066 | 14,349 | 14,207 |

These measurements include returning the result to CPU.
Use the [native photo control](../../scripts/analysis/ar12_taiga/native_uhd.py)
and the same file manifest to calculate paired PSNR differences
with Taiga at a 512-pixel core.

### Gated residual and normalization fusion · 24 December 2026

Can a single kernel multiply the gated update, add it to
the residual and perform the following adaptive LayerNorm?
Use BF16 on an RTX 5090. Force a rounded BF16 multiply
in the skip path to avoid changing its value through a fused
multiply-add. On synthetic inputs shaped 2×96×128 with 576 or
1,152 channels the 4-row 4-warp version reproduces the skip
exactly. In the subsequent normalized output, 2 of 28,311,552
entries differ at width 576 and none at 1,152. Speedups in
isolation are about 18 and 46 microseconds per invocation.

Test the whole optimized CUDA Graph using three 1024² training
images with unit texture noise, seeds 917–919 and no HFF.
Report unequal unrounded output values out of 9,437,184, with
maximum absolute differences in pixel levels. Timing uses five
shuffled blocks and the median paired improvement over the
existing optimized graph. Use raw models, 0106 and 0112 on H3,
0105 and 0115 on FLUX.2. For 0115 use three calls at shift 5/6.

| Model | Calls | Rows | Warps | Changed RGB | Max error | Before ms | After ms | Gain ms | Faster blocks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0106 | 2 | 4 | 4 | 5308701 | 26.3498 | 91.25 | 90.16 | +1.09 | 5/5 |
| 0106 | 2 | 2 | 2 | 5319936 | 23.0347 | 91.25 | 90.17 | +1.08 | 5/5 |
| 0105 | 4 | 4 | 4 | 4689899 | 12.9492 | 123.23 | 121.09 | +2.11 | 5/5 |
| 0105 | 4 | 2 | 2 | 4684856 | 14.7546 | 123.23 | 121.05 | +2.22 | 5/5 |
| 0112 | 2 | 4 | 4 | 5269604 | 11.3306 | 38.48 | 37.44 | +1.03 | 5/5 |
| 0112 | 2 | 2 | 2 | 5281650 | 9.4629 | 38.48 | 37.41 | +1.02 | 5/5 |
| 0115 | 3 | 4 | 4 | 3985744 | 9.1827 | 298.72 | 294.17 | +4.64 | 5/5 |
| 0115 | 3 | 2 | 2 | 3981695 | 11.9531 | 298.72 | 294.13 | +4.59 | 5/5 |

All candidates win all five timing blocks, yet the largest
pixel deviations are 9–26 levels. A test at the scale of a
single residual is insufficient to warrant substituting the
kernel in a decoder. Keep the established inference path.

See the [probe](../../scripts/analysis/ar12_taiga/check_gates.py) and [kernel](../../scripts/analysis/ar12_taiga/gated_projection.py).

## 2026-12-24 update · How far can the Low projection shrink?

**32 channels before the last convolution are worth testing, but
the quality cost depends on the rest of the model.** Try narrowing
one stage at a time. Retain 64 channels when this test is impractical.
On the same 18-minute training schedule, going from 64 to 32
channels costs 5.44 ± 0.45% patch FID on H3 and 25.82 ± 0.84% on
FLUX.2. The H3 tower still has two residual blocks. The smaller
FLUX.2 variant has none. The paired image uncertainties do not
account for differences between training seeds or architectures.

All trained candidates here project 4× directly to RGB with
one last convolution. The compressed models start with a
[refit using training features](../../scripts/analysis/ar12_taiga/fit_channels.py)
on 512 screened images. Compare at the same 18-minute clock
after the fit. Runs 0172/74/76 use 0132 as their starting point.
Runs 0173/75/77 use 0137. The last row uses a different starting
model, 0139, with one residual block in place of a trunk projection.

Use native clean Axis v1 1k means, 1,000 1024² frames, no sampling,
seed 917 and no HFF. Use raw BF16 CUDA graphs with fused input
packing and fresh output. Time one image per call, including
input and output handling, on one RTX 5090 per encoder.
The median pools 155 calls per method across five shuffled blocks.

| Encoder | Run | Channels | Median ms | p95 ms | Patch FID | PSNR dB | LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|
| H3 | Native graph | — | 45.752 | 46.056 | 2.4689 | 29.78 | — |
| H3 | 0172 | 64 | 0.2782 | 0.2938 | 4.9216 | 28.55 | 0.09511 |
| H3 | 0174 | 32 | 0.2328 | 0.2416 | 5.1890 | 28.48 | 0.09826 |
| H3 | 0176 | 16 | 0.2165 | 0.2288 | 7.2199 | 28.28 | 0.10873 |
| FLUX.2 | Native graph | — | 172.819 | 173.065 | 0.7128 | 36.57 | — |
| FLUX.2 | 0173 | 64 | 0.1929 | 0.2099 | 4.1590 | 30.45 | 0.06904 |
| FLUX.2 | 0175 | 32 | 0.1456 | 0.1612 | 5.2328 | 30.07 | 0.08092 |
| FLUX.2 | 0177 | 16 | 0.1265 | 0.1435 | 7.4714 | 29.38 | 0.10289 |
| FLUX.2 | 0179, one residual | 32 | 0.1814 | 0.1980 | 4.2588 | 30.33 | 0.07967 |

The fastest passing models in this sweep are 0172 and 0179.
The narrower 0174 and 0175 save 16% and 20% respectively
against those choices, if training can recover their quality.
These comparisons are sensitive to microseconds. For example,
0175 has an initial single-block median of 0.1739 ms. Across
the dedicated repeats its block medians range from 0.1447
to 0.1481 ms. See [all 18 trials](../../research/ar12_taiga/log.md#same-card-timing-across-all-low-variants).

### Convolution fusion on trained Low weights

Repeat the fastest initial layer replacements on actual tuned
weights. Use the same 37 training images per source, BF16,
direct with no HFF. Compare the complete graphs after input and
RGB fusion. The time reported is the median paired gain over
11 shuffled blocks of 31 synchronized single-image calls per
method on one RTX 5090. Each configuration gives spatial sites,
output channels, input channels, pipeline stages and warps.
Compare the two H3 residual branches or the FLUX.2 stem.
Measure errors on unclamped floating RGB in pixel levels.
Only the fastest replacement per model appears here.

| Run | Layer | Variants | Fastest replacement | Original µs | Gain µs | Faster blocks | RMS error | Max error |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 0132 | second | 4 | 128 × 64 × 32 × 3 × 4 | 282.31 | +2.59 | 6/11 | 0.03260 | 1.99 |
| 0137 | stem | 2 | 128 × 64 × 32 × 3 × 4 | 191.33 | +1.22 | 7/11 | 0.00000 | 0.00 |
| 0174 | second | 4 | 64 × 64 × 64 × 3 × 4 | 230.35 | +3.42 | 11/11 | 0.03291 | 1.49 |
| 0175 | stem | 2 | 128 × 64 × 32 × 3 × 4 | 146.57 | +2.13 | 10/11 | 0.00000 | 0.00 |
| 0176 | second | 4 | 128 × 64 × 32 × 3 × 4 | 215.20 | +2.33 | 9/11 | 0.03331 | 1.99 |
| 0177 | stem | 2 | 64 × 64 × 32 × 3 × 4 | 128.83 | +4.89 | 11/11 | 0.00000 | 0.00 |
| 0178 | second | 2 | 128 × 64 × 32 × 3 × 4 | 214.67 | +3.89 | 6/11 | 0.00000 | 0.00 |
| 0179 | stem | 2 | 128 × 64 × 32 × 3 × 4 | 182.60 | +2.58 | 11/11 | 0.00000 | 0.00 |

The FLUX.2 stem is the only replacement that preserves all
output values across all four trained models in this test.
It saves 2.13 µs on 0175 and 2.58 µs on 0179. Both are under
1.5% and within the range of block medians in the dedicated
timing test. The H3 operation consistently saves 3.42 µs on
0174 but has a 1.49-level maximum error. No change to the
scored implementation. Keep the [prototype](../../scripts/analysis/ar12_taiga/feature_projection.py)
available for profiling on other GPUs.

## 2026-12-24 update · Partial windows and deployed models at 4K and 8K

At 4K the tiled Medium decoders improve PSNR over native by
0.471 ± 0.084 dB on H3 and 0.193 ± 0.067 dB on FLUX.2. Both
gains are smaller than at 1024² on Axis. The populations and
sizes differ. The comparison uses 16 matched photographs.
The largest mean absolute deviation of any of the six tiled
outputs from its full-frame control is 0.1911 levels. The
average movement of the residual across internal joins is
within 0.003 levels of the mean over all horizontal and
vertical neighbors.

**CPU state is the bounded-memory option.** Keep the image,
coarse features and sampler on the host in addition to the
wide transformer grids. For the tested landscape pair this
keeps GPU allocation unchanged to 0.1 MiB between 4K and 8K.
The earlier method that moves just the wide features to
host RAM still needs space for the remaining full-frame
state on the GPU. The two timing tests differ in workload
and number of repeats. The 8K mosaic tests allocation and
throughput. It has no known reference image.

At sizes divisible by 16 but not 64, keep a partial final
attention window. The [runtime](../../src/stdev/pipelines/taiga/partial.py)
masks invalid keys, returns only valid queries and stops
each depthwise convolution at the real image boundary. This
replaces replication in the deployed models. All six packages
retain the same weights. Both 1024² benchmark sets and the
72 original generator samples have no partial windows.

For eight 1056² photographs, H3 Medium's excess bottom-strip
error falls from 6.42 to −0.06 levels, FLUX.2 Medium's from
3.99 to 0.03. The reference is real RGB. Agreement with stock
also improves at the bottom of the eight new generator draws.
H3 Medium retains 2.21 levels of excess bottom disagreement
there, compared to 9.32 with replication. Either decoder can
differ from an ideal result. The full-frame and tile controls
share the same edge treatment.

Use the [replay procedure](../../docs/pipelines/taiga.md#check-partial-windows-tile-joins-and-large-image-details)
and the [selection tables](taiga_verification.md) to recover these
results. The [edge report](../../scripts/analysis/ar12_taiga/border_report.py)
also prints the individual reference and original boundary rows,
including the two 64-aligned geometries.

### Error at the physical edge

Read every tuple as **top / bottom / left / right**. For one image and
side, take the mean absolute RGB error within 4 or 16 pixels of the
edge, minus that at distances 32 through 63. Exclude 64 pixels at
both ends. Positive values mean more error near the edge. Units are
8-bit levels. Average per-image differences. Blue minus red uses
signed error instead. Max uses the worst per-image mean on each side.

Use the selected BF16 decoders, no HFF, and the deployment samplers.
H3 uses High 0188 EMA at two calls with shift 2/3 and correction
0.66, Medium 0194 raw at one call and Low 0192 EMA direct. Both
stochastic models use unit noise. FLUX.2 uses raw High 0189 and
Medium 0191 at three calls and shift 5/6 with correction 0.4 and
0.55 and noise 0.75 and 0.3 respectively. Low 0193 is raw and direct.

### Correction for partial windows

The exported weights are unchanged. The runtime now excludes out-of-frame
keys from attention, skips invalid queries, and ends each depthwise convolution
at the image boundary. Each window stays in its original stride-eight coordinate
system. Compare the former replicated boundary with the current runtime.
The rows below use the 16-pixel statistic, averaged over the same images.
All available aligned control images match by SHA-256. Low is unchanged.

| Source | Target | H × W | N | Decoder | Replicated boundary | Masked boundary |
|---|---|---|---:|---|---|---|
| H3 Image | RGB | 1040 × 1024 | 8 | High | +0.37 / +3.17 / -0.02 / +0.27 | +0.37 / +0.09 / -0.02 / +0.27 |
| H3 Image | RGB | 1040 × 1024 | 8 | Medium | +0.34 / +6.89 / -0.08 / +0.19 | +0.34 / +0.03 / -0.08 / +0.19 |
| H3 Image | RGB | 1024 × 1040 | 8 | High | +0.29 / +0.07 / +0.12 / +4.10 | +0.28 / +0.07 / +0.12 / +0.63 |
| H3 Image | RGB | 1024 × 1040 | 8 | Medium | +0.26 / +0.02 / +0.07 / +6.33 | +0.26 / +0.02 / +0.07 / +0.58 |
| H3 Image | RGB | 1056 × 1072 | 8 | High | +0.32 / +2.75 / +0.14 / +3.35 | +0.32 / +0.09 / +0.15 / +0.47 |
| H3 Image | RGB | 1056 × 1072 | 8 | Medium | +0.28 / +6.69 / +0.05 / +5.78 | +0.28 / +0.04 / +0.06 / +0.31 |
| H3 Image | RGB | 784 × 1360 | 8 | High | +0.17 / +3.88 / +0.00 / +4.02 | +0.17 / +0.10 / +0.00 / +0.77 |
| H3 Image | RGB | 784 × 1360 | 8 | Medium | +0.15 / +7.05 / -0.01 / +6.54 | +0.15 / +0.12 / -0.02 / +0.73 |
| H3 Image | RGB | 1056 × 1056 | 8 | High | +0.34 / +2.48 / +0.03 / +3.38 | +0.35 / -0.05 / +0.03 / +0.25 |
| H3 Image | RGB | 1056 × 1056 | 8 | Medium | +0.32 / +6.42 / -0.04 / +6.03 | +0.32 / -0.06 / -0.04 / +0.21 |
| FLUX.2 | RGB | 1040 × 1024 | 8 | High | +0.19 / +2.83 / +0.05 / +0.16 | +0.20 / +0.03 / +0.05 / +0.17 |
| FLUX.2 | RGB | 1040 × 1024 | 8 | Medium | +0.30 / +4.10 / +0.10 / +0.25 | +0.30 / +0.05 / +0.10 / +0.25 |
| FLUX.2 | RGB | 1024 × 1040 | 8 | High | +0.16 / +0.05 / +0.10 / +2.60 | +0.16 / +0.05 / +0.09 / +0.24 |
| FLUX.2 | RGB | 1024 × 1040 | 8 | Medium | +0.28 / +0.03 / +0.16 / +3.65 | +0.28 / +0.02 / +0.16 / +0.36 |
| FLUX.2 | RGB | 1056 × 1072 | 8 | High | +0.16 / +3.00 / +0.05 / +2.40 | +0.17 / +0.04 / +0.05 / +0.18 |
| FLUX.2 | RGB | 1056 × 1072 | 8 | Medium | +0.28 / +3.94 / +0.10 / +2.64 | +0.28 / +0.06 / +0.10 / +0.28 |
| FLUX.2 | RGB | 784 × 1360 | 8 | High | +0.16 / +2.64 / +0.01 / +2.79 | +0.16 / +0.07 / +0.01 / +0.33 |
| FLUX.2 | RGB | 784 × 1360 | 8 | Medium | +0.32 / +3.80 / +0.05 / +3.93 | +0.32 / +0.10 / +0.05 / +0.41 |
| FLUX.2 | RGB | 1056 × 1056 | 8 | High | +0.17 / +3.01 / +0.04 / +2.57 | +0.18 / +0.01 / +0.04 / +0.19 |
| FLUX.2 | RGB | 1056 × 1056 | 8 | Medium | +0.29 / +3.99 / +0.09 / +3.30 | +0.30 / +0.03 / +0.09 / +0.28 |
| H3 Image | Stock | 1056 × 1056 | 4 | High | -0.17 / +7.42 / +0.29 / +2.26 | -0.17 / +1.86 / +0.30 / +0.04 |
| H3 Image | Stock | 1056 × 1056 | 4 | Medium | -0.15 / +9.32 / +0.28 / +4.19 | -0.15 / +2.21 / +0.28 / +0.36 |
| FLUX.2 | Stock | 1056 × 1056 | 4 | High | +0.03 / +1.75 / +0.03 / +3.77 | +0.05 / +0.30 / +0.03 / +0.30 |
| FLUX.2 | Stock | 1056 × 1056 | 4 | Medium | +0.09 / +2.48 / +0.59 / +4.93 | +0.09 / +0.31 / +0.59 / +0.62 |

### Large images with 512-pixel tile centers

All large-frame measurements below use the current runtime. High and Medium mask the final partial attention windows. Low has no such windows.

The 4K test uses 16 real images in two orientations. Error is the mean absolute difference from a full-frame decode with identical noise, in 8-bit levels before clipping. Edge error compares the change in that difference across tile boundaries with adjacent-pixel differences across the full image.

The 8K stress test assembles four 4K latent maps. The 8K time and memory refer to whichever orientation used more memory. Peak allocated GPU memory includes weights and input. Extra memory excludes them. CPU output and host buffers are outside these counts.

| Decoder | 4K s | Peak MiB | Extra MiB | Error | Edge / all | 8K s | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image High | 1.181 | 685 | 349 | 0.1911 | 0.2445 / 0.2465 | 4.774 | 904 | 560 |
| MiniMax-H3-Image Medium | 0.432 | 390 | 196 | 0.1537 | 0.2008 / 0.1986 | 1.679 | 937 | 734 |
| MiniMax-H3-Image Low | 0.049 | 78 | 41 | 0.0099 | 0.0164 / 0.0162 | 0.178 | 210 | 164 |
| FLUX.2 High | 4.090 | 1465 | 349 | 0.0974 | 0.1421 / 0.1437 | 16.290 | 2239 | 1076 |
| FLUX.2 Medium | 1.443 | 698 | 349 | 0.1251 | 0.1740 / 0.1761 | 5.768 | 997 | 601 |
| FLUX.2 Low | 0.042 | 96 | 48 | 0.0001 | 0.0003 / 0.0002 | 0.201 | 286 | 190 |

### Reconstruction on the 16 real 4K photographs

Compare tiled Taiga with native H3 tiles and full-frame FLUX.2 on the same clean posterior means. Average PSNR per photograph after clipping and before byte rounding. Use BF16, no HFF, and seed 917 plus the photo index for stochastic Taiga. Uncertainty is the paired standard error over these 16 photos.

| Decoder | Stock dB | Taiga dB | Δ dB ± SE | Higher PSNR |
|---|---:|---:|---:|---:|
| MiniMax-H3-Image High | 30.153 | 30.572 | +0.419 ± 0.090 | 14/16 |
| MiniMax-H3-Image Medium | 30.153 | 30.624 | +0.471 ± 0.084 | 15/16 |
| MiniMax-H3-Image Low | 30.153 | 29.465 | -0.688 ± 0.107 | 0/16 |
| FLUX.2 High | 36.394 | 36.663 | +0.269 ± 0.073 | 14/16 |
| FLUX.2 Medium | 36.394 | 36.587 | +0.193 ± 0.067 | 12/16 |
| FLUX.2 Low | 36.394 | 31.715 | -4.679 ± 0.441 | 0/16 |

### Keep the image and sampler state in CPU RAM

These measurements use the same weights, one 4K landscape photograph and an 8K mosaic. Peak memory includes the model. Extra memory counts additional GPU allocations during the call. The input and assembled output live on CPU. As in the tiled test above, the stochastic models use pinned host buffers and groups of two blocks. Prepare matched texture noise before timing. Warm up once, then take the median time and highest memory usage over two calls. Error is measured against the matching full-frame 4K reconstruction.

| Model | 4K s | Peak MiB | Extra MiB | 4K MAE | 4K max | 8K s | Peak MiB | Extra MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3-Image High | 1.433 | 673.7 | 341.3 | 0.1964 | 13.95 | 6.030 | 673.7 | 341.3 |
| MiniMax-H3-Image Medium | 0.633 | 357.6 | 165.9 | 0.1492 | 5.10 | 2.759 | 357.6 | 165.9 |
| MiniMax-H3-Image Low | 0.052 | 42.5 | 8.6 | 0.0103 | 1.49 | 0.222 | 42.5 | 8.6 |
| FLUX.2 High | 4.474 | 1441.4 | 341.3 | 0.1008 | 6.97 | 18.820 | 1441.4 | 341.3 |
| FLUX.2 Medium | 1.768 | 674.3 | 341.3 | 0.1279 | 10.15 | 7.395 | 674.3 | 341.3 |
| FLUX.2 Low | 0.048 | 40.5 | 7.7 | 0.0001 | 1.00 | 0.181 | 40.5 | 7.7 |
