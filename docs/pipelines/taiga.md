# Taiga image decoders

Taiga changes the RGB decoder of a frozen image VAE. Each effort has
its own safetensors file. Loading one effort requires only that file
and the STDev inference code. The optional image VAE wrapper adds the
native encoder. The benchmark uses its clean posterior mean throughout.

See the [selected models and timings](../../reports/vaes/taiga.md),
[AR12 setup and reproduction commands](../../research/ar12_taiga/instruction.md),
[measurements](../../research/ar12_taiga/log.md) and
[alternative decoders](../../research/ar12_taiga/references.md).

## Load a decoder

From the repository root, follow [setup](../setup.md). Use isolated
Python and a CUDA PyTorch build with BF16 for the measured path.
The project checkpoint store uses the credentials from `.env`.
After a selection has been archived, restore one file or all six.

```bash
source .venv/bin/activate
python -I scripts/pipelines/taiga/archive.py restore --source flux --effort medium
python -I scripts/pipelines/taiga/archive.py restore
```

The files live under `outputs/exports`. For a trial or a downloaded
file use `TaigaDecoder(path)` directly. The model retains its source,
effort, network settings, native normalization, optimizer step and
checkpoint digest in its metadata.

### Inference outside this checkout

[Build the archive](../../scripts/pipelines/taiga/bundle.py) after
writing the artifact manifest. Validate its imports and PNGs with
the [isolated CPU comparison](../../scripts/analysis/ar12_taiga/check_bundle.py).

```bash
python -I scripts/pipelines/taiga/bundle.py
python -I scripts/analysis/ar12_taiga/check_bundle.py
```

Extract `outputs/exports/taiga_runtime.zip` on the inference machine.
It contains Python source, the decoder SHA-256 digests, a quickstart
and [a CLI](../../scripts/pipelines/taiga/decode.py). Supply the
matching weight separately. From the extracted `taiga` folder, with
PyTorch, NumPy, Pillow and safetensors installed, run

```bash
python -I decode.py taiga_flux_v1_medium_bf16.safetensors codes.npy --layout normalized
python -I decode.py taiga_h3_v1_high_bf16.safetensors raw.safetensors --key latents --layout raw --core 512 --offload-tokens --name tiled
```

Outputs are numbered PNGs under `outputs/analysis/<name>`. The CLI
decodes one image at a time and increments the initial seed per
image. The Python API below also accepts full batches.
For the measured full-frame CUDA path pass `--graph`. This captures
the optimized decoder once, uses both fusion switches on Low
and replays it for the remaining images. Set the same CUDA
device and software versions to compare with the benchmark.
The graph timing excludes model loading, capture and PNG output.

For an internal archive with all three weights for one native encoder,
first build the runtime and complete the selected
[generator checks](../../scripts/analysis/ar12_taiga/generated_check.py).
Use the original machine to validate the reference PNGs.

```bash
for family in h3 flux; do
    python -I scripts/pipelines/taiga/kit.py "$family"
    python -I scripts/analysis/ar12_taiga/check_kit.py "$family"
done
```

Extract `outputs/exports/taiga_h3_v1.zip` or
`outputs/exports/taiga_flux_v1.zip` and open `START.md`.
Each archive includes two normalized generator inputs, stock
images, six expected Taiga images and SHA-256 checksums. The
examples work without downloading a generator or native VAE.
Verify numerical agreement on matching hardware and software.

### Partial windows at the frame boundary

Use the current bundled runtime for widths or heights divisible by
16 but not 64. The default `TaigaDecoder` keeps partial windows in
their original coordinates. Invalid keys cannot participate in
attention. Each block also stops its depthwise convolution at the
true image boundary. Host-state tiles use the same geometry. Low
and images aligned to 64 on both axes take their original paths.
No new weights are necessary.

To replay the earlier controls in Python, use
`TaigaDecoder(path, mask_partial=False)`. The original tile study
in `check_uhd.py`, `check_8k.py` and the paired generated controls
use replication for their old baselines. Use `--mask-partial` with
either large-frame script and `--mask-partial --tag masked` with
`check_state.py` for the new stochastic model measurements.
The selection replay does this automatically. The main 1024² benchmark and
all 72 main generated inputs are aligned to 64.

### Native inputs

| Source key | Native means | Normalization before decoding |
|---|---|---|
| `h3` | B × 24 × H/16 × W/16 | Per-channel H3 mean and standard deviation |
| `flux` | B × 32 × H/8 × W/8 | Pack each 2 × 2 neighborhood into 128 channels, apply the Klein batch norm statistics, unpack |

H and W must be multiples of 16. The public decoder accepts four
dimensions or the STDev five-dimensional layout with a single time
step after channels. It returns unclamped floating-point RGB on the
unit scale in NCHW format. A pipeline that already uses normalized
STDev coordinates can pass the tensor straight to the decoder.

```python
import torch
from stdev.vaes.taiga import TaigaDecoder

decoder = TaigaDecoder.from_effort("flux", "medium")

def decode_raw(raw: torch.Tensor) -> torch.Tensor:
    """Raw FLUX.2 posterior means [B,32,h,w] to RGB [B,3,8h,8w] in [0,1]."""
    latents = decoder.normalize(raw)
    return decoder.decode(latents, seed=917).clamp(0, 1)
```

Use `normalize` exactly once on the raw posterior mean, before any
diffusion token packing. For **normalized stride-16 image tokens**
use `decoder.unpack(packed, (height, width))` with the intended RGB
height and width in pixels. It returns the same FP32 spatial layout
as `normalize`. This operation only changes layout. A token sequence
has shape B × (H/16 × W/16) × D with the image in row-major order.
Remove reference and padding tokens and resolve any position IDs
before calling it. D is 24 on H3 and 128 on FLUX.2, where each
group of four values uses the row-major order of a 2×2 cell in
one channel. For a B × D × H/16 × W/16 packed grid, omit the size.
With CPU-resident state pass `on_cpu=True` to `unpack`.

```bash
python -I decode.py taiga_flux_v1_low_bf16.safetensors image_tokens.npy --layout packed --image-size 1024 1536 --name packed
```

The H3 native image
encoder uses ImageNet normalization on input pixels. The FLUX.2
encoder expects pixels on the signed scale. The following wrapper
handles both conversions for unit RGB.

```python
from stdev.paths import EXPORTS_DIRECTORY
from stdev.vaes.taiga import TaigaVAE, decoder_name
from stdev.weights import weight_path

vae = TaigaVAE(
    EXPORTS_DIRECTORY / decoder_name("h3", "high"),
    weight_path("h3_vae").parent,
)
```

Use `vae.encode(pixels)` to get normalized FP32 posterior means with
the singleton time axis. Use `vae.decode(means)` for ordinary
decoding or `vae.decoder.decode(means, seed=917)` for repeatable
texture. This wrapper instantiates the original VAE once and drops
its decoder. Use the standalone decoder when the original encoder
is already available in the inference pipeline.

## Large images and repeated calls

Pass the whole code to `decoder.decode(means, core=512, destination="cpu", seed=917)`.
The tile core counts output pixels. Positive multiples of 64 maintain
window and pixel-shuffle alignment. Use `core=0` for full-frame
rendering. Tiling computes the whole-image conditioning once, keeps
the internal noise consistent and writes non-overlapping centers
after discarding margins. Splitting the input and invoking the
decoder independently on each region changes the context, especially
for FLUX.2. Whole-frame statistics, some coarse feature maps and
optional noise fields still grow with image area. A CPU destination
also moves the assembled RGB image out of VRAM.

For the stochastic bridge and flow families, set `offload_tokens=True`
with a positive core size to move wide intermediate transformer maps
to host RAM. This [path](../../src/stdev/pipelines/taiga/streamed.py)
projects local features from the global stride-16 map as needed.
It sends the center of each tile to the host between groups of four
blocks. Allow room for up to two intermediate maps of B × ⌈H/64⌉ ×
⌈W/64⌉ × 64 × transformer width elements in the model dtype, plus
any host output. The extra host transfers cost time. Use
`token_group` to change the number of transformer blocks per
transfer. More blocks per group increase the required overlap.
The default source conditioner runs on the full coarse grid.

With `pin_tokens=True` the intermediate maps use page-locked
host memory. This requires a CUDA decoder and the `cuda-bindings`
runtime (tested with 13.5.1). Rectangular transfers run on the
calling stream and finish before the workspaces are freed.
Allow additional system RAM for pinned allocations. On an
8K frame the two BF16 maps alone take about 1.12 GiB at
width 576, or 2.24 GiB at width 1152.

For a tighter device memory budget, pass `offload_state=True`
and a CPU destination. On direct models, this collects the global
descriptor across all input tiles before rendering any of them.
Use it without token transfer options. On a bridge or flow
decoder it includes token offload. The
[conditioner](../../src/stdev/pipelines/taiga/host.py) sends
only convolution tiles with their required margins to the GPU.
It retains all spatial positions for group normalization on the
host. Alignment, noise, solver state and raw readout inputs stay
in CPU memory between tiles. Avoid first staging the full frame on
the GPU by passing CPU inputs, as below. The CLI equivalents are
`--offload-state`, `--pin-tokens` and `--token-group`.

```python
from stdev.vaes.taiga import TaigaDecoder

decoder = TaigaDecoder.from_effort("flux", "high").accelerated()
means = decoder.normalize(raw_means, on_cpu=True)
rgb = decoder.decode(
    means, core=512, destination="cpu", seed=917, offload_state=True
)
```

The seed selects a CPU draw with state offload and a device draw
otherwise. They give different fields for the same seed. Pass an
explicit FP32 field on CPU in the first case and the same field
on the decoder device in the second case to compare pixel errors.
Even then, different convolution shapes and group reductions
can change rounding.

For a stochastic readout use a fixed seed to compare tile settings
on the same device.
Alternatively supply the same pre-scaled FP32 `noise` field with
shape B × 32 × H/8 × W/8 on the decoder device. With neither argument
the default generator advances on every call. Deterministic models
ignore the seed.

For repeated evaluation at one resolution pass normalized contiguous
FP32 CUDA means in NCHW layout to `replay = decoder.capture(example)`,
then call `replay(means)`. It copies inputs, regenerates any stochastic
field and returns a separate output tensor each time. `replay.pool_bytes`
reports the private CUDA graph pool. Keep the model on its original
device with the same weights while the graph is live. Changing the
batch or resolution requires a fresh capture. The eager path supports
different shapes without that overhead.

To use the custom BF16 kernels with Triton on CUDA, create
`fast = decoder.accelerated()` once. It returns another decoder with
the same interface. It reuses unchanged weights and prepares the
specialized projections. This works with tiled inference, and the
returned decoder can itself capture a repeated-call graph. For a
single fixed resolution the equivalent shortcut is
`replay = decoder.capture(example, optimized=True)`.

For fixed-size Low previews, add `fused_context=True` to the
optimized capture. This produces the whole-frame descriptor while
converting the FP32 native input into the layout used by the convolutions.
It retains a separate FP32 output on every call. The specialized
path uses 128 hidden channels for the descriptor, up to 128 packed
input channels per stride-16 cell and at most 65,536 such cells.
Use tiled inference for larger frames. This option can change the
last few bits of the result and has its own benchmark label.

To combine the last convolution with the RGB channel rearrangement
and scaling, add `fused_rgb=True` to the same Low capture. This
single-pass projection supports the 2×, 4× and 8× heads. The graph
retains the last hidden activation. A single CUDA kernel writes
a new FP32 output tensor on each call. Each result remains valid
on subsequent replays. A stream event guards the shared activation
until the projection completes. The timing
and quality ledgers identify it separately as `context_rgb`. Check
the timing on the target GPU, since the kernel shapes were chosen
on an RTX 5090. The output layout can be contiguous or channels-last,
with NCHW dimensions in either case.

```python
from stdev.vaes.taiga import TaigaDecoder

preview = TaigaDecoder.from_effort("flux", "low")
replay = preview.capture(
    codes, optimized=True, fused_context=True, fused_rgb=True
)
pixels = replay(codes).clamp(0, 1)
```

```python
import torch
from stdev.vaes.taiga import TaigaDecoder

fast = TaigaDecoder.from_effort("h3", "high").accelerated()

def large_image(means: torch.Tensor) -> torch.Tensor:
    """Normalized CUDA means [1,24,H/16,W/16] to unit-scale CPU RGB [1,3,H,W]."""
    return fast.decode(means, core=512, destination="cpu", seed=917, offload_tokens=True)
```

The first use of a new tile geometry can compile kernels. Keep
the original and optimized weights frozen on the same device.
The [optimized operations](../../src/stdev/pipelines/taiga/accelerated.py)
can change rounding, especially for a multi-call decoder. Use the
same path, seed and tile settings to reproduce a result. The viewer
shows complete quality scores for each measured implementation.

The experimental [FP8 path](../../src/stdev/pipelines/taiga/float8.py)
operates on dense predictor layers in the one-call and variable-time
models. Supply normalized means from a separate training split.
For the AR12 replay, use the first eight full 1024² training frames
for that source, in screened index order. Fit a power-of-two scale
for each activation tensor and weight matrix and keep them fixed.
The original decoder keeps its BF16 parameters. Use an FP8-capable
CUDA device with Triton and a PyTorch build supporting E4M3
matrix products. Recheck timing and quality on the target GPU.

```python
reduced = decoder.float8(training_means, seed=14303)
graph = reduced.capture(codes)
pixels = graph(codes, seed=917)
```

The [arithmetic and packaging check](../../scripts/analysis/ar12_taiga/check_float8.py)
tests casts, repeated seeds, output ownership and rectangular tiles.
The separate CPU interpreter check covers exactly representable
values and clipping. To score an AR12 run, add `--float8` to
`runtime.py --graph --optimized` before opening the benchmark.

For a preview with subpixel projections on CUDA, try
`decoder.capture(example, fuse_preview=True)`. The [Triton path](../../src/stdev/pipelines/taiga/preview.py)
reorders the output channels of frozen convolutions before capture.
It combines PixelShuffle with SiLU or the final conversion to FP32
unit-scale RGB. Tiny numerical differences can remain after rounding.
This option is specific to the preview architecture. The regular
inference package also works without Triton.

## Training on a new latent space

1. Define the native wrapper and record its posterior coordinate
   transform. Cache clean codes after encoding entire frames.
   Screen the training images against the benchmark before sampling.
   A crop of the full code retains the frame's global exposure.
2. Encode the same training RGB samples with the frozen Ay RGB
   encoder. Fit the [streaming ridge projection](../../src/stdev/pipelines/taiga/alignment.py)
   with [512 examples](../../scripts/analysis/ar12_taiga/fit_alignment.py).
   Use factor 1 for an 8× code or factor 2 for a 16× code. The
   projection has 32 outputs per subpixel phase. The extra dimension
   in the normal equations is an unregularized bias.
3. For direct decoding, compose the projection, inverse standardization
   and constant opaque-alpha code with the pretrained readout's input
   maps. The RGB trunk and progressive subpixel layers then have
   meaningful starting weights. Fine-tune the whole decoder.
   [Medium transfer](../../research/ar12_taiga/conditioned_v1.py)
   uses pointwise input maps. [Preview transfer](../../research/ar12_taiga/swift_v1.py)
   combines two spatial maps into one 5 × 5 kernel. The opaque
   assumption is an interior approximation at image boundaries.
4. Keep the full source frame for the global descriptor or group
   normalization. Select aligned regions for the supervised RGB
   readout. Run the [mixed sampler](../../research/ar12_taiga/multiscale_v1.py)
   on long trials. The [bounded sampler](../../research/ar12_taiga/bounded_v1.py)
   limits local area without resizing native latents. A plan with
   `mix={"photos": 1.0}` is a single-size ablation.
5. Compare direct transfer with the learned conditional path when a
   matching translator exists. A [fixed-time decoder](../../src/stdev/pipelines/taiga/bridge.py)
   folds time, guidance and gates. The [conditional flow](../../src/stdev/pipelines/taiga/transport.py)
   can instead reuse the shared native context over multiple velocity
   evaluations. Both operate on clean source means. Texture randomness
   is internal to the decoder.
6. Check the matched-size full-set patch FID, batch-one timing, PSNR,
   whole-image FID and output phases. Compare selected weights with
   stock again and test native rectangular codes in tiled mode.
   A lower patch FID alone does not establish fidelity to a particular
   original. Reserve separate images until model selection is complete.

The two registered source keys determine native weight lookup and
normalization. Portable exports accept the normalized arrays used for
training, with any channel count at either grid ratio. Other
downsampling factors require a different spatial mapping.

For the RGB stage, `--phase 1` adds a penalty for residual error
that repeats with the native encoder stride. Its effective weight
is 0.25. The default takes a signed average across the batch before
subtracting the channel mean and taking absolute values. Add
`--image-phase` to estimate phase bias independently for each
image and then average the penalties. The single-image cases are
identical. Use `--no-image-phase` to override a recipe that enables
this option. The [gradient check](../../scripts/analysis/ar12_taiga/check_image_phase.py)
compares both paths for strides 8 and 16.

### Initialize Low and Medium for a new code layout

The [initializer](../../scripts/pipelines/taiga/initialize.py) needs
no translator. Use a training-only pair of floating-point NumPy arrays
in the same row order. Supply normalized native means with shape
N × C × h × w and raw Ay RGB means with shape N × 32 × fh × fw.
The factor f is 1 or 2, inferred from the arrays. Use full source
images with both pixel dimensions divisible by 16. Screen out overlap
before producing the arrays. The command fits on the first 512 rows
and reports alignment error on the next 64. Row ordering and image
identity must already match across the two encoders.

Restore the Ay Medium and Preview weights using the
[AR12 preparation steps](../../research/ar12_taiga/instruction.md).
Then run the following with paths to the two paired arrays.

```bash
python -I scripts/pipelines/taiga/initialize.py --name another_vae --native "$NATIVE" --ay "$AY"
python -I scripts/analysis/ar12_taiga/check_initialize.py
```

The output under `outputs/analysis/taiga/initializations` contains
trainable FP32 safetensors initializations. For a new trainer import
`restore` from the initializer script. The returned module uses
`model(crop, full_frame)` for unclamped signed RGB in training, and
`model.decode(full_frame, core=512)` for unit-scale RGB at inference.
Crop the full native mean with its top and left aligned to 64 RGB
pixels. Match the dtype and device of the model or use autocast.
This command prepares weights only. Tests with extra channel counts
verify shape transfer and differentiability. AR12 quality comparisons
cover only H3 Image and FLUX.2.

### Shorten Low after training

Use `--efforts low --compact-low` at initialization for the two-block
progressive preview without the extra native path. This is the
architecture used in 0060 and 0061. The default Low is the deeper
0050 and 0051 version. Train a progressive checkpoint before deciding
how much of the upsampling path to keep.

The [compression command](../../scripts/pipelines/taiga/compress.py)
fits a shorter model from a trained FP32 adaptation and its native
training means. Supply an array under `data/training` containing
only screened rows, with both dimensions at least 256 RGB pixels.
The first 512 images fit a new projection. The following 64 give
an RMS difference from the teacher in 0–255 RGB levels, measured
on a 256² central crop with the original full-frame context.
No additional RGB, Ay or donor arrays are needed for this fit.

```bash
python -I scripts/pipelines/taiga/compress.py --initial "$LOW" --native "$NATIVE" --scale 4
python -I scripts/pipelines/taiga/compress.py --initial "$LOW" --native "$NATIVE" --scale 8
```

Choose one command for each candidate. A 4× projection retains the
first 2× stage. Add `--middle 96` to increase its width while
preserving the initial fitted output. An 8× projection replaces all
three stages. Start another Low adaptation using the resulting
initialization. Recheck the quality cutoff after RGB fine-tuning.
To remove all coarse residual blocks from a trained short model,
regress the first surviving convolution with the next command.
Omit `--skip-trunk` to keep one additional spatial convolution.

```bash
python -I scripts/pipelines/taiga/compress.py --initial "$SHORT_LOW" --native "$NATIVE" --depth 0 --skip-trunk
```

To remove feature channels, use the
[narrowing command](../../scripts/pipelines/taiga/narrow.py).
For example, compare two sizes of the final hidden layer of the
compact progressive preview using the same training means.

```bash
python -I scripts/pipelines/taiga/narrow.py --initial "$LOW" --native "$NATIVE" --stage fine --keep 24 16
```

`fine` selects channels at stride two. Use `middle` at stride four
for progressive and 4× models. Use `width` at stride eight for a
model with no residual blocks, parallel native path or trunk convolution.
Use `branch` to reduce the inner channel count of each short
residual block. The fit selects a different subset for each
block while retaining the full width of every skip connection.
The chosen hidden stage must feed a single 3×3 projection.
The command preserves the subpixel channel groups and updates
the two halves of the global affine when the stem changes. It
prints each initialization path and the change in RGB on separate
training crops. The next command for a chosen candidate is
`adapt.py` with that path as `--initial`. Validate quality and latency
on the target GPU. Narrowing can move a layer onto a slower kernel.

### Initialize High with a matching translator

For H3 and FLUX.2 use the released Steppe base for that source,
its original frozen alignment and the opaque Ay High RGB layers.
These commands reproduce all 528 initial tensors and the trainable
parameter set in 0056 and 0057. Go directly to the RGB adaptation
below, without an initial velocity stage.

```bash
python -I scripts/pipelines/taiga/initialize_high.py --matched --name h3
python -I scripts/pipelines/taiga/initialize_high.py --matched --name flux
python -I scripts/analysis/ar12_taiga/check_high_transfer.py --matched
```

The 502M FLUX.2 predictor uses the internal quality checkpoint.
Restore `ayvae_flux_v1_quality/final.safetensors` with the
[reference commands](../../research/ar12_taiga/instruction.md#reference-replay).
For this variant, 0059 first adapts velocity on paired Ay labels for
3,600 seconds at 4e−5 with 256 warmup steps. Then 0083 tunes RGB for
3,600 seconds at 6e−6 with the same warmup. The first command below
prepares the initial weights for the velocity stage.

```bash
python -I scripts/pipelines/taiga/initialize_high.py --matched --name flux --variant quality
python -I scripts/analysis/ar12_taiga/check_high_transfer.py --quality
```

### Initialize High from a different encoder

The [High initializer](../../scripts/pipelines/taiga/initialize_high.py)
uses the two arrays above and a third, aligned array of full training
means in the donor's native normalized coordinates. Choose either
`flux` or `h3` for the donor. Restore its released Steppe base
translator and the Ay High RGB readout. For example, to use FLUX.2
as the donor for a new model, set `DONOR` to its N × 32 × H/8 × W/8
array and use the following commands.

```bash
python -I scripts/pipelines/taiga/initialize_high.py --name another_vae --native "$NATIVE" --ay "$AY" --donor flux --donor-means "$DONOR"
python -I scripts/analysis/ar12_taiga/check_high_transfer.py
```

The two input projections use separate 3 × 3 affine fits on the
first 512 registered images. One estimates Ay means, with the
donor's channel center and scale and the new projection's residual
RMS. The other estimates the first hidden preactivations of the
donor context encoder at stride 16. Pack 2 × 2 cells when the
native stride is eight. The reported R² uses the training mean
and the next 64 pairs. Inspect this number before training. It
measures the initialization of a hidden layer, an incomplete proxy
for final image quality. The remaining parameters come from the
pretrained flow and RGB readout.

The synthetic check uses four additional layouts with known linear
relationships. It tests the fitted projections, gradient flow and
the full, tiled and host-offloaded paths. During training the High
decoder takes full-frame means and pixel origins for each supervised
crop. The adaptation loop supplies those origins. For inference
use `model.decode(full_frame, core=512)`.

Add `--variant quality` with `--donor flux` to try the larger
predictor on another code layout. This route refits the context
input and Ay projection solely from your calibration set. Run 0058
instead took its calibrated Ay projection from the H3 translator,
so that comparison cannot establish quality for an entirely new
encoder.

### Transfer a trained Taiga decoder

When a trained Taiga flow is available, use the
[decoder transfer](../../scripts/pipelines/taiga/transfer.py)
to start an RGB adaptation. This route uses only the packaged
decoder and two sets of normalized posterior means. It skips
Ay encoding and velocity supervision. Choose a fixed-time or
variable-time donor. Both allow the WiT readout with a direct
native input. For the High RGB readout, choose a donor without a
native skip. Prepare `NATIVE` and `DONOR` from identical training images,
in the same order and at the same pixel dimensions. Either code
can have stride 8 or 16.

```bash
python -I scripts/pipelines/taiga/transfer.py --name another_vae \
    --package "$TAIGA_DONOR" --native "$NATIVE" --donor-means "$DONOR"
python -I scripts/analysis/ar12_taiga/check_decoder_transfer.py
```

The first command prints a path under
`outputs/analysis/taiga/initializations`. Supply that file to
`adapt.py --initial` with RGB supervision. The second command
verifies both directions on equivalent code layouts, including
tile agreement, checkpoint loading and gradients.

Fit two convolutions from 512 paired images. The first predicts
the donor's linear baseline at stride 8, the second its hidden
context features at stride 16. Keep the donor's residual scale.
For WiT with a native skip, also regress the donor's raw features
on the new inputs at stride 8. Duplicate stride-16 values across
each 2 × 2 cell. Fold the resulting pointwise affine into both
input maps of the readout. Keep all additional channels from the
predictor. Inference still takes only the new encoder's codes.

The reported R² uses the next 64 images and measures each
projection separately. The baseline target is the
donor's own approximation, so its R² cannot be compared directly
to a fit against raw Ay means. Measure image quality again after
training. Keep the donor package and the two input array digests
with the run description.

For a one-call donor without a pre-existing frame correction,
optionally add `--frame-affine` to the transfer command. The
[frame fit](../../scripts/pipelines/taiga/frame_fit.py) predicts a
32-channel gain and bias from the new encoder's entire normalized
latent frame. The correction uses the same 512 training pairs.
It remains trainable in RGB adaptation. For a crop, pass the
full native frame and origin through the adaptation loader.
Both tiled inference paths reuse the same frame statistics.

For controlled comparisons keep the fitting device and thread
count identical when regenerating the projections. The AR12
Medium comparison uses CPU with `--threads 6`. Changing the
reduction order can change the final FP32 coefficients slightly.

For variable-time donors, `adapt.py` keeps the fitted 3×3 base
projection fixed by default. Add `--train-alignment` to update
that projection along with the predictor and readout under RGB
supervision. This does not change the native encoder. Use
`--no-train-alignment` to override a schedule that updates the
projection. This option is specific to RGB training of the flow.

### Transfer a trained Low preview

Use a Taiga preview with a single input convolution and a pooled
descriptor. The [direct fitter](../../scripts/pipelines/taiga/direct_transfer.py)
needs the donor package and paired normalized training means from
the two encoders. It can retain even a narrow or residual-free
preview. Use a 5×5 kernel for H3 or a 3×3 kernel for FLUX.2.
These are starting choices when testing other spaces at stride
16 and 8 respectively. Keep the image pixels aligned across the
two arrays. Use clean means for both. The two code layouts can
have different strides.

```bash
python -I scripts/pipelines/taiga/transfer.py --name another_vae \
    --package "$LOW_DONOR" --native "$NATIVE" --donor-means "$DONOR" \
    --stem-kernel 5 --match-features
python -I scripts/analysis/ar12_taiga/check_preview_transfer.py
```

The first fit reproduces the donor stem features at stride 8.
The second reproduces its descriptor input at stride 16.
Compensate for a mean shift after SiLU in the first linear bias.
With `--match-features`, fit an adjustment to the last linear
layer of the descriptor. Each channel gets a gain and bias per
frame. This helps when a change of latent space changes the
mean of the intermediate features. No projection or donor
executes at inference beyond the child's usual layers.

Supply the resulting FP32 file to `adapt.py --initial`. Use
a Low RGB recipe such as `--recipe-run 0130`. All these fits
precede decoder training. Only use a donor with the intended
RGB head. A 4× output projection and an 8× output projection
have different speed and quality tradeoffs.

### Reuse a flow for Medium

The [Medium initializer](../../scripts/pipelines/taiga/initialize_medium.py)
prepares a second route to Medium alongside the direct WiT. If the
encoder has a released one-step Steppe translator, choose the
matching weights. This reproduces the starting point of 0032/33.
Fold time one, unit guidance and null HFF into the predictor.
The RGB readout starts with the opaque branch of the joint Ay WiT.

```bash
python -I scripts/pipelines/taiga/initialize_medium.py --matched h3
python -I scripts/pipelines/taiga/initialize_medium.py --matched flux
```

For a new encoder, first adapt the High predictor as described
below. Pass its FP32 checkpoint from the portable training command
to one of the next two invocations. The first folds time one
into the predictor. A four-call parent may initially work poorly
at a single fixed time. The second retains the predictor and changes
the integration schedule to two calls. The values here come from
a training-only trajectory fit on H3 and FLUX.2. Run the RGB stage
with the resulting initialization and verify on your own validation
set before choosing between the variants.

```bash
parent=outputs/research/taiga_adapt/taiga_my_vae_high/checkpoints/model.safetensors
python -I scripts/pipelines/taiga/initialize_medium.py --initial "$parent"
python -I scripts/pipelines/taiga/initialize_medium.py --initial "$parent" --calls 2 --shift 0.6666666666666666 --correction 0.77
python -I scripts/analysis/ar12_taiga/check_medium_adapter.py
```

Both commands write a `taiga_<source>_wit_*.safetensors`
initialization. The predictor retains the calibrated input projection
and residual coordinates. The old High RGB layers are replaced,
including any skip from the native means.

### Shorten a tuned predictor

The [depth command](../../scripts/pipelines/taiga/shorten.py) works
on a portable variable-time checkpoint. Cache the full native
means for 48 screened training images. Provide their row indices
as a JSON list if they are not the first 48 images of the array.
The default check uses the final 32 of these rows and never
participates in choosing the blocks.

```bash
python -I scripts/pipelines/taiga/shorten.py --initial "$FLOW" --native my_vae/means_000.npy --rows "$ROWS" --depth 12 --name my_vae_medium_12
python -I scripts/analysis/ar12_taiga/check_depth.py
```

The [calibration](../../src/stdev/pipelines/taiga/depth.py)
removes one adjacent pair at a time. This keeps the shifted
window pattern intact. It compares the integrated latent
residual against the unpruned predictor at the same noise
draw for each image. The search uses BF16, then copies the
retained weights at their original FP32 precision. Start a
new RGB adaptation from
`outputs/analysis/taiga/initializations/my_vae_medium_12.safetensors`.
This changes the model's function. Recheck quality after training.
To adjust the surviving blocks, add `--gain-steps 48` during
shortening. On the same 16 calibration rows,
[refit two scalars](../../src/stdev/pipelines/taiga/gains.py)
per block, one for attention and one for its feed-forward path.
The multipliers are folded into the adaptive normalization gates.
This adds no decoder parameters. Compare `adjusted_check` with
the last `check` value to assess the held-back target change.
These distances describe the intermediate latent representation.
Measure final RGB quality after tuning.

For a Medium WiT still using only its internal 32 channels, add
`--readout-fit combined` to the depth command. This
[fits an affine correction](../../src/stdev/pipelines/taiga/medium_inputs.py)
from the reduced predictor and native code to the original
predictor's sample. The map folds into the readout convolutions.
The new decoder already has the native skip. Use
`--readout-fit sampled` to keep the original input width.
The calibration data and random draws are the same as for the
block selection.

The correction 0.77 in the two-call example above was validated
after the initial trajectory fit of 0.86.

### Train on paired arrays

The [adaptation command](../../scripts/pipelines/taiga/adapt.py) runs
direct Low and Medium decoders with a full-frame descriptor, folded
one-call Medium, or a variable-time flow with gradients through its
last prediction. The latter can use the Medium or High RGB readout.
It uses the same feature critics, DINOv2 statistics, optimizer, EMA, multi-size
sampler and CUDA graph checks as the AR12 experiments. It reads the
native stride and channel count from the initialization. Supply one
JSON manifest, with array paths relative to `data/training`. For
example, two shards could have this structure.

```json
{
  "mix": {"photos": 0.8, "drawings": 0.2},
  "shards": [
    {"source": "photos", "rgb": "my_set/rgb_01.npy", "native": "my_set/means_01.npy", "crop": [512, 512], "batch": 4},
    {"source": "drawings", "rgb": "my_set/rgb_02.npy", "native": "my_set/means_02.npy", "rows": [0, 2, 3]}
  ]
}
```

* Each pair consists of uint8 RGB in NHWC and floating normalized
  posterior means in NCHW. Keep row indices identical. Give explicit
  zero-based `rows` to exclude ineligible images or use a partially
  encoded shard. Otherwise all rows participate. Screen all training
  pairs, including calibration, against every reserved evaluation set
  before producing the manifest. The loader rejects benchmark paths
  but cannot detect copied images.
* Weights are probabilities per update. Each source samples uniformly
  among its eligible rows. Dimensions must be multiples of 16 and at
  least 256 pixels. An optional `crop` gives the maximum supervised
  height and width. Use 64-pixel origin alignment and multiples of
  256 for the DINOv2 regions. `batch` caps the number of examples per
  step. The default pixel cap is 1,048,576 for the direct and folded
  models and 524,288 for multi-call RGB training. For variable-time
  flows at width 1,152 or greater the cap defaults to 393,216
  for RGB and 524,288 for velocity. Peak learning
  rates default to 1.6e−4 for direct, 2e−5 for folded and 6e−6 for
  variable-time predictors. The last also uses pixel weight 0.65.
  These are starting values for adaptation.
* Use `--check` to validate the input geometry and checkpoint on CPU.
  Run `--smoke` on a free CUDA device before timing a training job.
  It exercises every shape and writes a separate temporary checkpoint.

```bash
recipe=(python -I scripts/pipelines/taiga/adapt.py --initial "$INITIAL" --manifest "$MANIFEST" --name taiga_my_vae_medium_v1)
"${recipe[@]}" --check
"${recipe[@]}" --smoke
"${recipe[@]}" --seconds 3000 --rate 0.00016 --warmup 512 --distribution 0.2
```

This example uses direct Medium. For the other architectures, change
the name and initialization and omit the explicit `--rate`. Test each
new layout with its own smoke job before starting timed optimization.

* `--phase 1` penalizes a repeating bias at the native stride. The
  coefficient sits inside the perceptual term. `--jitter 16` is the
  default span for shared random shifts of feature targets and
  predictions. Pixel supervision stays aligned.
* `--pixel` sets the L1 coefficient on signed RGB. It defaults to
  0.65 on variable-time flows and 1 on the other RGB decoders.
  `--crop-alignment` selects 64 or 256 for rounding crop extents
  down under the pixel cap. Origins remain aligned to 64.
* `--warmup` is counted in optimizer updates. `--hold 0.5`
  starts linear learning rate decay halfway through the timed
  training stage. The ramp for the RGB adversarial weight starts
  at `--critic-start 0.05` and takes `--critic-ramp 0.1` of the
  training time by default. For a five-hour continuation, using
  0.01 and 0.02 respectively starts the ramp at minute three and
  reaches the full weight at minute nine. The discriminator trains
  during this ramp. Velocity training has no adversarial loss.
* `--margin 64` renders a wider training rectangle with real latent
  neighbors where available. Only the original region enters the
  loss. Lower `--maximum-pixels` if this exceeds GPU memory.
* `--native-skip` opens a zero-initialized input to either flow
  readout or the one-call Medium readout. On a folded Medium,
  `--extra-channels 64`
  also adds 64 learned features. Choose the expansion flags together
  once, then omit them on continuation.
* `--calls`, `--shift` and `--correction` specify the sampler for
  variable-time RGB training. They also carry over to inference.
* `--gradient-calls` sets how many of the last velocity predictions
  receive an image-loss gradient. It defaults to one on each new
  RGB stage and cannot exceed the total number of calls. Increasing
  it raises activation memory and training cost. This setting leaves
  the inference sampler unchanged.
* `--double-width` doubles the attention heads and hidden channels
  of a variable-time flow at the start of this stage. It preserves
  the initial prediction up to rounding by splitting projection
  weights over duplicate features. Use it once when increasing
  capacity and omit it on continuation. Add a new native skip in
  a separate stage. See the [growth check](../../scripts/analysis/ar12_taiga/check_flow_growth.py).
* `--token-ratio` gives the ratio of the additional DINOv2 critic
  to the VGG critics in the generator loss. The default is zero.
  Use `--token-ratio 0.35 --distribution 0` to train with this
  critic alone alongside the VGG losses. With a positive ratio,
  `--ranking 0.5` replaces half the token discriminator hinge loss
  with a comparison of each generated patch to its paired reference.
  The default is independent hinge loss. `--moment-decay`
  defaults to 0.97 for DINOv2 feature statistics. `--paired-dino`
  adds paired token cosine distance at the specified weight and
  defaults to zero.

### Reuse the training settings from a trial

Use `--recipe-run` on a compatible initialization. It copies a
single stage's wall time, learning rates, warmup, seed, pixel cap,
loss settings, EMA save interval where configured, and the velocity
sampler for multi-call RGB training. The new checkpoint supplies
the architecture and native code convention. The new manifest
determines the mixture, row filters, batches and crop sizes.
Explicit command-line flags override the copied defaults.

For example, use the 40-minute direct transfer from 0116 with
a calibrated WiT initialization and a manifest specifying 256²
supervision and a batch of 16. This also works on a different
encoder with the appropriate native initialization.

```bash
trial=(python -I scripts/pipelines/taiga/adapt.py --recipe-run 0116 --initial "$INITIAL" --manifest "$MANIFEST" --name taiga_my_vae_direct)
"${trial[@]}" --check
"${trial[@]}" --smoke
"${trial[@]}"
```

Examples by decoder type include 0094 for Low after head
compression, 0128 for one-call Medium, 0112 for the two-call
WiT, 0106 for two-call High and 0115 for large four-call High.
A lighter predictor and shorter schedule can put the Ay High
renderer within the Medium latency budget. For a variable-time
flow with that renderer, pass `--effort medium` when adapting
to record the deployment level. This only changes the tag. To
shorten the trajectory, set `--calls`, `--shift` and `--correction`
or use a recipe with those settings. Transferring a decoder keeps
its effort by default.

Run 0059 selects velocity supervision with paired Ay labels.
Construct each desired architecture before training, including
any additional input channels or changes to the readout.
Earlier stages and the fits between stages are listed by
[`training_path.py`](../../scripts/analysis/ar12_taiga/training_path.py).

To reuse the exact native AR12 data layout on this machine, generate
the corresponding manifest. The RGB paths only require RGB and
clean native arrays. The velocity stage additionally checks the Ay
arrays and matching shard digests.

```bash
python -I scripts/analysis/ar12_taiga/adaptation_data.py --runs 0116 0117 0106 0115
MANIFEST=outputs/analysis/ar12_taiga/adaptation/run_0116.json
python -I scripts/analysis/ar12_taiga/check_settings.py --data 0116 0117 0106 0115
```

Without a run list, the [settings check](../../scripts/analysis/ar12_taiga/check_settings.py)
compares all supported recipes. Omit `--data` for a checkout
without the cached images. The check covers settings, crops,
batch limits, ordered shard rows and draw probabilities. The
different clock speeds of GPUs can change the number of updates.

### Adapt the latent predictor before RGB training

To adapt the High predictor first, also prepare raw Ay arrays in
N × 32 × H/8 × W/8 format, with the same training row indices and
frame geometry. Add an `ay` relative path to each shard. The
`--velocity` stage reads these labels in place of RGB and updates
only the predictor. Use 15% pure noise, a logit-normal draw for the
other training times and a 1,048,576 pixel budget on the base model. The default peak
rate for this stage is 8e−5. Start the RGB stage from the resulting
weights with a new name. The commands below show the two stages,
including their preflights. Let each stage finish before the next.

```bash
flow=(python -I scripts/pipelines/taiga/adapt.py --initial "$HIGH_INITIAL" --manifest "$MANIFEST" --name taiga_my_vae_flow --velocity --warmup 256 --seconds 3600)
"${flow[@]}" --smoke
"${flow[@]}"
input=outputs/research/taiga_adapt/taiga_my_vae_flow/checkpoints/model.safetensors
rgb=(python -I scripts/pipelines/taiga/adapt.py --initial "$input" --manifest "$MANIFEST" --name taiga_my_vae_high --warmup 256 --seconds 3600)
"${rgb[@]}" --smoke
"${rgb[@]}"
```

Launch timed jobs in a background terminal. Each writes its recipe,
manifest, TensorBoard log, training summary and FP32 `model` and `ema`
weights under `outputs/research/taiga_adapt/<name>`. For continuation
use an output safetensors file as `--initial` with a new name. The
optimizer, critics and running feature statistics restart. Use
`restore` from the adaptation script to load either trained file and
call `model.eval().decode(full_frame, core=512)` on normalized codes.

For long runs, `--save-minutes 60` adds hourly pairs of raw and
EMA decoder weights. The final ten seconds are reserved for the
last pair. Without this flag the interval is half the run, with a
ten-minute minimum. Check the training summary for actual times
and step numbers. Each snapshot can start a new adaptation or go
through the portable exporter.

### Deploy an adaptation

Use the [portable exporter](../../scripts/pipelines/taiga/pack.py)
to package `model`, `ema` or a snapshot such as `minute_0060_ema`
for the standalone decoder.
It stores geometry, network settings and checkpoint provenance,
reloads the result on CPU, and checks full and tiled decoding on
non-square synthetic means. Include the RGB stage for High. A
velocity-only checkpoint still uses the donor's original RGB readout.

```bash
python -I scripts/pipelines/taiga/pack.py outputs/research/taiga_adapt/taiga_my_vae_medium_v1/checkpoints/model.safetensors
```

```python
from stdev.paths import EXPORTS_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder

folder = EXPORTS_DIRECTORY / "taiga_adapt"
decoder = TaigaDecoder(folder / "taiga_my_vae_medium_v1_model_bf16.safetensors")
```

Pass the normalized posterior means to `decoder.decode`. Its input
layout is the one used in the training arrays, with an optional time
dimension of length one after the channels. The portable file
intentionally leaves raw-posterior conversion to the original
encoder. Calling `decoder.normalize` or constructing `TaigaVAE`
from this file raises an error. Use `decoder.accelerated()` for
the optional Triton path. Keep changing input shapes in eager mode
or use `decoder.capture(example)` per fixed shape.

On the AR12 machine the [manifest converter](../../scripts/analysis/ar12_taiga/adaptation_data.py)
exports the filtered rows and source weights for both native codes,
with 512² base photo crops. Use the following checks to test the
input path independently of the selected decoders.

```bash
python -I scripts/analysis/ar12_taiga/adaptation_data.py
python -I scripts/analysis/ar12_taiga/check_adapt.py
python -I scripts/analysis/ar12_taiga/check_adapt.py --gpu
```

### Compare packages on Axis v1 1k

Use the [comparison command](../../scripts/pipelines/taiga/axis.py)
after preparing the [AR12 RGB targets](../../research/ar12_taiga/instruction.md).
It runs the stock decoder and each package on a shared set of
normalized FP32 native means. `--vae` selects the original wrapper
in the [image VAE registry](../../scripts/benchmarks/vae_roundtrip.py).
For a new wrapper the package source defaults to the registry key.
Use `--source` if you used a different name for that space. Channels
and stride must match. The digest refers to the ordered RGB targets.

```bash
python -I scripts/analysis/ar12_taiga/check_axis.py
axis=(python -I scripts/pipelines/taiga/axis.py --vae flux2 --name flux2_replay --mode optimized --packages outputs/exports/taiga_flux_v1_*_bf16.safetensors)
"${axis[@]}" --smoke
"${axis[@]}"
```

Use `--vae minimax_h3_image` with the H3 packages. On a new latent
space the first full pass writes `native_<vae>.npy` and its JSON
metadata under `data/benchmarks/axis_v1_1k_taiga`. A smoke uses
eight examples, skips FID and writes under `dev/`. Each complete
comparison gets its own directory below
`outputs/benchmarks/axis_v1_1k_taiga/taiga_comparison`. The file
`comparison.json` gives speedup, PSNR and patch FID changes.
Per-method folders include individual latencies, whole-image FID
and sample reconstructions.

The default mode is eager on both sides. `--mode graph` uses a
batch-one graph for each decoder. `--mode optimized` also enables
Taiga's specialized kernels. For a compatible Low package, add
`--fused-preview` to combine frame averaging with input packing
and write RGB directly. Use eager mode for native implementations
that do not support graph capture. Decoders from different encoders
need separate comparisons even if their channel counts match.

## Export and recovery

Run the [exporter](../../scripts/pipelines/taiga/export.py) on a
completed run. For example, the first direct H3 Medium transfer
with feature shifts is run 0028. Its trial export stays outside
the final selection.

```bash
python -I scripts/pipelines/taiga/export.py 28 --trial
trial=outputs/analysis/ar12_taiga/packages/run_0028
python -I scripts/analysis/ar12_taiga/check_wrapper.py "$trial"/*.safetensors
python -I scripts/analysis/ar12_taiga/check_wrapper.py "$trial"/*.safetensors --device cuda
python -I scripts/analysis/ar12_taiga/check_uhd.py --packages "$trial"/*.safetensors --cores 512 1024
```

For a final export omit `--trial`, select the exact `--checkpoint`
and set `--effort` to the chosen role. The exporter compares the
inference path and research model on a non-square crop with BF16
weights before publishing the file. It refuses to replace a different
selection. The [archiver](../../scripts/pipelines/taiga/archive.py)
records filenames, byte sizes and SHA-256 values for the six exports,
their source checkpoints, run plans and training summaries. The
private project bucket is `checkpoints`. Each prefix follows
`taiga_<source>_v1_<effort>`. The archive stores decoder weights
for inference and further fine-tuning. Optimizer state and training
image caches are separate.

```bash
python -I scripts/pipelines/taiga/archive.py manifest
python -I scripts/pipelines/taiga/archive.py backup
python -I scripts/pipelines/taiga/archive.py verify
python -I scripts/pipelines/taiga/archive.py restore --research
```

Backup verifies each object by downloading it to a temporary directory.
Restore validates existing local files and downloads any missing ones.
Use the [viewer generator](../../scripts/analysis/ar12_taiga/viewer.py)
to rebuild the dashboard from the score ledger, including on a machine
without local image outputs.

## Recover a training path

Use the [dependency report](../../scripts/analysis/ar12_taiga/training_path.py)
to print the actual sequence of training and calibration commands.
It follows starting weights, donor transfers and teachers, ignoring
comparison-only runs. Shared stages appear once. The listed commands
are for a fresh machine with the shared assets in the
[reproduction guide](../../research/ar12_taiga/instruction.md#reproduction).
Use the portable adaptation commands above for a new latent space.

```bash
path=scripts/analysis/ar12_taiga/training_path.py
python -I "$path" --runs 106 115
python -I "$path" --runs 94 67 --json
python -I "$path" --source h3 --effort medium
python -I "$path"
```

The last two examples require a frozen selection. The Markdown
version includes the final checkpoint, sampling settings, separate
and combined costs, last RGB stage and export command for each
selected decoder. The JSON form includes every run setting. The scheduled minutes assume each
stage trains to completion. Actual GPU time also includes loading,
warmup, calibration, snapshots and evaluation. Retrieve the original
trained files to reproduce a measurement without training variance.

## Reproduce a selection

The [selection replay](../../scripts/analysis/ar12_taiga/replay_selection.py)
reads the six keys in `research/ar12_taiga/status.json` and resolves
their exact checkpoints, effort names, sampler parameters and kernel
choices in `results.json`. Use `--print-only` to inspect a command
without running it. Run `export` from the completed research jobs.
If the packaged files were restored from the archive, start with
the benchmark preparation in the [phase instructions](../../research/ar12_taiga/instruction.md)
and skip export. Prepare the reference features and native baselines
once per dataset. Axis is the repeatedly used validation set. Keep
the 4KLSDB holdout separate until the selection is frozen.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/holdout.py" prepare
python -I "$analysis/holdout.py" h3
python -I "$analysis/holdout.py" flux
python -I "$analysis/replay_selection.py" export h3 --print-only
for source in h3 flux
do
    python -I "$analysis/replay_selection.py" export "$source"
done
python -I scripts/pipelines/taiga/archive.py manifest
for dataset in axis holdout
do
    python -I "$analysis/confirm.py" --real --dataset "$dataset"
    for source in h3 flux
    do
        python -I "$analysis/confirm.py" --reference "${source}_stock" --dataset "$dataset" --fidelity
        python -I "$analysis/replay_selection.py" quality "$source" --dataset "$dataset"
        python -I "$analysis/replay_selection.py" paired "$source" --dataset "$dataset"
    done
done
```

On a scratch machine with existing baseline files, omit the
corresponding `confirm.py` commands. The scorer refuses to overwrite
a completed quality result. Use `--effort high` or another single
effort on the quality and paired stages to fill a missing result.
For noise sensitivity use `--seed 6129` and then `--seed 9337`
with each stochastic effort. Keep the stock seed at 917 for every
comparison. Pair runs on the same dataset and source sequentially
because they share the reference influence file.

For a complete scorecard repeat the two stochastic levels after
the first pass. Both the main decoder and its selected solver must
be unchanged. Direct decoders need only seed 917. Skip any direct
level in the loop.

```bash
for dataset in axis holdout
do
    for source in h3 flux
    do
        for effort in high medium
        do
            for seed in 6129 9337
            do
                for stage in quality paired
                do
                    python -I "$analysis/replay_selection.py" "$stage" "$source" --dataset "$dataset" --effort "$effort" --seed "$seed"
                done
            done
        done
        python -I "$analysis/replay_selection.py" variation "$source" --dataset "$dataset"
    done
done
```

The quality stage records a byte RGB array for each stochastic
pass after the latency measurement. Budget 3,145,728,000 bytes
plus a NumPy header per pass, about 70.4 GiB across both sets for
four stochastic decoders. The [seed comparison](../../scripts/analysis/ar12_taiga/seed_variation.py)
checks the ordered RGB hashes and matches each image's PSNR.
It stores compact summaries in `research/ar12_taiga/variation`.
The raw files in
`outputs/analysis/ar12_taiga/confirmation/<dataset>/replicas`
also supply the exact seed-917 outputs for the image-level checks below.

The default package check at seed 917 includes
[full-reference distances](../../scripts/analysis/ar12_taiga/full_reference.py).
The [roundtrip protocol](../../scripts/benchmarks/vae_roundtrip.py)
uses AlexNet LPIPS on the entire 1024² image and CIEDE2000 on
32 × 32 block means. Both compare byte-rounded predictions to the
matching original. Smaller distances indicate a closer match.
The paired table reports the mean change, its image-level standard
error, and how often the candidate reduced the distance. To supplement
an older Axis stock result that predates these fields, run
`python -I "$analysis/full_reference.py" h3` and repeat with `flux`.
It checks all 1,000 original PSNR values before storing the additional
distances. The new data appear after repeating the paired stage.

The paired stage also compares Low with Medium and Medium
with High at seed 917 when run on all three packages together.
It reuses the same patch features and original image ordering.
The timing stage measures all three efforts alongside stock,
the corresponding madebyollin decoder and, for FLUX.2, BFL
Small. Keep these weights available. Use one GPU per encoder
and five shuffled blocks. The following large-frame tests
use 16 real 4K reference images and two synthetic 8K mosaics of
their codes. Only the real images have reconstruction targets.
The additional state stage uses the CPU-resident mode on one
landscape image and one 8K mosaic. After one warmup, take the
median of two calls and the largest PyTorch GPU allocation.
Prepare matched noise before timing. Store this separate study
in `research/ar12_taiga/host_state.json` with the viewer.

Prepare the large frames once. The [native photo reference](../../scripts/analysis/ar12_taiga/native_uhd.py)
uses the same normalized latent cache, native tile loop for H3 and
full-frame decode for FLUX.2. It times the native path including
output transfer to CPU. These times use a different resolution and
transfer protocol from Axis. For PSNR, clip each output to the
unit range before comparing it to its source, without byte rounding.
The viewer requires identical photo manifest digests, indices and
seed conventions before reporting a matched difference. Skip the
preparation and native steps when replaying an existing cache.

```bash
python -I "$analysis/large_frames.py" prepare
python -I "$analysis/large_frames.py" h3
python -I "$analysis/large_frames.py" flux
python -I "$analysis/native_uhd.py" h3 flux --check
python -I "$analysis/native_uhd.py" h3 flux
for source in h3 flux
do
    for stage in timing photos landscape portrait state
    do
        python -I "$analysis/replay_selection.py" "$stage" "$source"
    done
done
python -I "$analysis/viewer.py"
python -I "$analysis/verify_release.py" --local
python -I "$analysis/scorecard.py" --write
```

Each 8K run reuses the prior result only for a matching file digest,
orientation, tile size, device model, kernel configuration and
number of repetitions. Keep both records if two checkpoints of
the same training run have different digests. The verifier checks
the corresponding files against their original training weights,
quality measurements, timings and large-frame checks. Omit
`--local` to verify the saved ledgers alone.

### Inspect individual wins and difficult examples

After confirming the packages and writing the paired ledgers,
compare the per-image PSNR and LPIPS across both sets. Keep the
three raw draws for each stochastic decoder. The second script
checks the stored RGB digests, finds all losses greater than 1 dB
on every seed and replays the native reference on their original
Axis batches. It also includes the largest LPIPS, block color
and mean PSNR regressions per stochastic effort. The crop is
centered on the largest increase in 32² pixel MSE of Medium
relative to native stock on the same image. The boxes in the
overviews identify those crops.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/image_outcomes.py" --write
for source in h3 flux
do
    python -I "$analysis/reconstruction_cases.py" "$source" --screen
    python -I "$analysis/reconstruction_cases.py" "$source"
done
python -I "$analysis/viewer.py"
```

Under **Selected Taiga decoders**, expand the image comparison
and choose a category or switch the whole panel to the reserved
photos. The links to the selected extreme cases appear with the
original Axis images. The group columns use per-image errors.
The patch FID scores always use all 1,000 images in their set.

To see whether the same color errors occur outside the selected
cases, split the RGB error into four nested spatial scales on
every image. Use the saved seed-917 reconstructions for High
and Medium. Replay the native decoders on one CUDA device per
invocation. Each replay must match the archived per-image PSNR,
including the stock reference. The first step can run on CPU.
For stock, redo the ordered PSNR calculation using FP32 pixels
divided by 255 before subtraction. Check the additive squared
error partition in unscaled byte units. These operations round
differently on nearly uniform images.

```bash
analysis=scripts/analysis/ar12_taiga
for source in h3 flux
do
    for dataset in axis holdout
    do
        python -I "$analysis/error_scales.py" selected "$source" "$dataset"
        python -I "$analysis/error_scales.py" native "$source" "$dataset"
    done
done
python -I "$analysis/error_scales.py" report
```

Use the paired change in squared error of the 32 × 32 pixel
block means to check broad shifts. The local and detail terms
measure additional variation at smaller scales. The four terms
add to the mean squared RGB error. Mean per-image PSNR takes a
logarithm before averaging and can rank models differently.

## Inspect native text-to-image outputs

The [AR12 generation check](../../research/ar12_taiga/instruction.md#generated-image-check)
uses text-to-image latents directly. It does not train on
the samples. With the full set of recorded latents already
available, extract the test vector archive under
`outputs/analysis/ar12_taiga/generated`. Preserve the
`flux/latents` and `h3/latents` directories. Verify each
file against its manifest. Keep the recorded Diffusers and
PyTorch versions for exact replay. For fresh prompts use the
generation instructions to create the inputs before decoding.
Use the original native VAE files and the six selected
packages. The generator checkpoints are only required to make
new draws.

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/check_paired_spots.py"
for source in flux h3
do
    python -I "$analysis/generated_check.py" "$source"
    python -I "$analysis/generated_response.py" "$source" --indices 0 1 2 3 12 13
    python -I "$analysis/generator_noise.py" "$source" --indices 0 1 2 3 12 13
    python -I "$analysis/generated_cross.py" decode "$source"
    python -I "$analysis/grain_prompts.py" decode "$source"
    python -I "$analysis/seed_imprint.py" "$source" --write
done
python -I "$analysis/generated_view.py" --publish --with-cross --with-grain
python -I "$analysis/generated_summary.py" --with-cross --with-grain --with-noise --write
python -I "$analysis/generated_view.py" --with-cross --with-grain --bundle outputs/analysis/ar12_taiga/taiga_generated.zip
python -I "$analysis/viewer.py"
```

The stand-alone CLI can also reproduce the generated-input check.
Build the runtime archive, keep the exported BF16 models and
run the following after the gallery decode. Each run extracts
the archive, launches the CLI in fresh Python processes and
compares every output byte on the portrait and tea tin. This
exercises two image inputs and two successive seeds per graph.
Exact agreement is checked on the same GPU and software stack.

```bash
python -I scripts/analysis/ar12_taiga/check_graph_bundle.py flux
python -I scripts/analysis/ar12_taiga/check_graph_bundle.py h3
```

Open `outputs/analysis/ar12_taiga/generated.html`. Start with
the image from the sampled latent. Compare a second Taiga
seed and a native mean from re-encoding the stock image.
The [noise test](../../research/ar12_taiga/instruction.md#initial-generator-noise)
isolates the part of this change along the generator's starting noise.
The summary reads the recorded measurements in the research directory.
For a new record, use `--write` on both noise tests in an empty stage.
Under **Compare generator seeds**, switch between Portrait
and Portrait · grain omitted. Each pair uses the same generator
and decoder draws at the chosen resolution. The prompt change
can move subjects in the frame.
Use the same position on all panels. Full frames do not
show the smallest changes. Check at 1× or 2×, especially
near faces, lettering, thin wires and smooth walls. For
the [real photo check](../../research/ar12_taiga/instruction.md#color-and-detail-on-historical-photos)
restore the Axis originals, run the paired photo checks below
and open `outputs/analysis/ar12_taiga/photo_spots.html`.
That page also shows the true RGB at the same positions.

### Check partial windows, tile joins and large image details

The two edge tests have different references. The photo test
uses original RGB from eight evaluation photographs. The generated
test compares with stock on the same code. Neither supplies
training data. Keep the selected BF16 files and the original
generator draws in place. The larger input archive includes
four extra 1056² draws per source. When these are already
present, the first loop checks their metadata and skips sampling.
Otherwise this step requires the original generator weights and
enough CPU memory to sample them.

```bash
analysis=scripts/analysis/ar12_taiga
for source in h3 flux
do
    python -I "$analysis/border_inputs.py" "$source"
done
python -I "$analysis/check_borders.py"
for mode in cpu cuda h3 flux
do
    python -I "$analysis/check_partial.py" "$mode"
done
for source in h3 flux
do
    for study in photos draws
    do
        python -I "$analysis/borders.py" "$study" "$source"
        python -I "$analysis/borders.py" "$study" "$source" --masked
    done
    python -I "$analysis/photo_spots.py" "$source"
    python -I "$analysis/photo_spots.py" "$source" --mask-partial
done
python -I "$analysis/photo_view.py" --mask-partial
python -I "$analysis/border_report.py" --write
python -I "$analysis/border_view.py"
python -I "$analysis/check_tile_regions.py"
for source in h3 flux
do
    python -I "$analysis/generated_tiles.py" "$source" high medium low --write
done
python -I "$analysis/generated_tiles_view.py"
python -I "$analysis/viewer.py"
```

Open `borders.html` in the analysis directory to compare the
bottom and right strips. In `tile_crops.html`, select a sample
and show the peak marker. The crop centers on the largest
channel change where possible. The 384-pixel test moves internal
joins. The CPU option uses the same CUDA draw as the GPU and
stores sampling state in host memory. Full frames and tiled results
use the same boundary rule within each comparison. The displayed
residual is amplified eight times.

The controls in `borders.py` and `photo_spots.py` use replication
unless their masking option is given. The deployment API and
`replay_selection.py` use the corrected boundary by default. Some
studies keep immutable observations and compare PNGs by digest.
For a different hardware or software stack, preserve the current
ledgers and collect separate results.

To archive all 80 generator draws with their original metadata,
including all eight partial-window inputs, run

```bash
python -I "$analysis/generated_summary.py" --with-cross --with-grain --with-noise --with-borders --inputs outputs/analysis/ar12_taiga/taiga_80_inputs.zip
```

The main generated gallery has 72 distinct inputs. The eight
additional draws belong to the edge study. The tile comparison
reuses nine inputs per source across both sets. All galleries
accept `--copy` for a self-contained HTML page except the main
generated image gallery, which uses `--inline` and `--scenes`
for selected prompts. For the main dashboard, `--copy`
copies the page alone and keeps links to neighboring assets.

For a numerical check on the most sensitive tile location, run
the following after collecting the tile measurements. Each
invocation reuses the original textile and 1056² line drawing.
Keep the full-frame reference at the same precision as the
tiled decode. The FP16 and FP32 tests cast the same BF16 file.
They separate execution precision from the stored weights.
Use `--write` only when recording a new observation.

```bash
analysis=scripts/analysis/ar12_taiga
for source in h3 flux
do
    for effort in high medium
    do
        python -I "$analysis/tile_precision.py" "$source" "$effort" --write
    done
done
python -I "$analysis/precision_report.py"
```

If an isolated pixel changes by many levels with tiling, compare
the two paths at higher precision using the same seed. This is
a diagnostic for shape-dependent rounding. It can also change
the untiled pixels. Use the ordinary PyTorch path without graph
capture or accelerated kernels. The following accepts normalized
FP32 spatial codes with the full image dimensions.

```python
import torch
from stdev.vaes.taiga import TaigaDecoder

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
diagnostic = TaigaDecoder(package, device="cuda", dtype=torch.float32)
with torch.inference_mode():
    full = diagnostic.decode(codes, seed=917).clamp(0, 1)
    tiled = diagnostic.decode(codes, seed=917, core=512).clamp(0, 1)
    print((255 * (tiled - full).abs()).amax().item())
```

Use a frame that fits in device memory at this precision.
The [generated samples](../../reports/vaes/taiga_generated.md#2026-12-24-update--precision-at-a-sensitive-pixel-in-a-tile)
illustrate the difference between increasing numerical precision
and moving the tile boundary.

### Archive an offline comparison

After the final checks, write the training path and scores,
generate the comparison pages above and refresh the dashboard.
From the repository root run

```bash
analysis=scripts/analysis/ar12_taiga
python -I "$analysis/training_path.py" >outputs/analysis/ar12_taiga/taiga_training_path.md
python -I "$analysis/scorecard.py" --write
python -I "$analysis/viewer.py"
python -I "$analysis/gallery.py" --name taiga_review --with-checks
```

Extract the whole archive and open `taiga.html` directly. It
includes 12 Axis examples for both stock models and the six
selections, the photo details page, four generated inputs per
source, edge strips, tile comparisons and the full score tables. `SHA256SUMS` covers all
included files. Rebuild the supplementary tables below to include
them in the archive. The local `generated.html` in the working
directory has the complete seed study and additional prompts.
Omit `--with-checks` for just the Axis gallery. Each archive
contains lossless image examples and no weights.

For a smaller single file with the same charts and all eight
stock and selected decoders, embed just two Axis inputs. This
example uses a portrait and a night scene. Each comparison
uses original PNG bytes, with no resizing or re-encoding.
The HTML includes the available text reports. The larger ZIP
adds the separate generated and high-resolution galleries.

```bash
python -I scripts/analysis/ar12_taiga/gallery.py --name taiga_compact --inline --samples 323 641
```

### Rebuild the dashboard without weights or images

The saved ledgers contain the completed experiments, paired
comparisons, timing samples, memory measurements, training
plans and generator statistics. In a clean checkout with the
Python environment active, run the following commands to rebuild
the dashboard and its five file downloads. These commands need
no CUDA device, training caches, network or storage credentials.

```bash
analysis=scripts/analysis/ar12_taiga
out=outputs/analysis/ar12_taiga
mkdir -p "$out"
python -I "$analysis/check_ledger.py"
python -I "$analysis/verify_release.py"
python -I "$analysis/scorecard.py" --write
python -I "$analysis/training_path.py" >"$out/taiga_training_path.md"
python -I "$analysis/generated_summary.py" --with-cross --with-grain --with-noise --write
python -I "$analysis/image_outcomes.py" --saved --write
python -I "$analysis/border_report.py" --write
python -I "$analysis/reliability.py" --write
python -I "$analysis/error_scales.py" report
python -I "$analysis/precision_report.py"
python -I "$analysis/readout_report.py"
python -I "$analysis/viewer.py"
```

The [experiment check](../../scripts/analysis/ar12_taiga/check_ledger.py)
verifies the training clocks, run identities, evaluation counts,
fixed data and seed settings, ordering of dependencies and saved
arithmetic of each paired change. It counts previous stages once
even when several replays use the same checkpoint. The release
check separately verifies the six selected models.

Open `outputs/analysis/ar12_taiga/taiga.html`. The five downloads
are the score tables, training path, generator study, per-image
outcomes and weight checksums. Adjacent files cover the edge
study (`taiga_borders.md`), difficult cases (`taiga_reliability.md`),
error by scale (`taiga_scales.md`), numerical precision in tiled
decoding (`taiga_precision.md`) and exchanging the RGB renderers
after transfer (`taiga_readouts.md`). The commands check recorded
identities and rebuild tables from existing measurements.
To check actual weight bytes, restore them and use the local
verification procedure above. To inspect pixels use the offline
comparison archive or regenerate the images.
