# Separate RGB and opacity VAEs

**Scope at the end of AR10, 2026-12-14.** This document describes the optional
opaque-zero adapter and its controls. The [final teachers](../handoff.md)
use raw means. The exact zero guarantee below applies to the adapted
coordinate system tested on 0037 and 0038. The [final evaluation](../learnability/README.md#separate-rgb-and-rgba-scores-from-round-7)
runs the RGB model alone on opaque photos.

The two models share an 8× grid. Keep the existing 32 channels of
[RGB 0133](../../../reports/vaes/ar09_vae.md) and a separate opacity
VAE with K additional channels. In the [initial projection study](../log.md#round-6--learn-the-two-channel-projections--2026-12-13)
K = 16 in 0037 and K = 8 in 0038. Each opacity VAE consumes a single
plane in [0,1] and never looks at RGB. The RGB model does not read
opacity. This allows an existing RGB pretraining cache to work with
a new opacity model.

## Contract

- A fully opaque input has **all-zero deterministic opacity codes**.
  All-zero opacity codes decode to exactly one. This includes the
  edges. In straight RGBA, decoding all four channels therefore
  leaves an RGB-only photograph fully visible.
- Keep RGB and alpha independent in storage. Training or rendering
  can concatenate their tensors when required. For opaque images,
  add zeros in memory just before consumption. The data loader can
  skip the alpha encoder, its model weights and all stored alpha
  tensors. At RGB-only inference, decode just the first 32 channels.
- The guarantee concerns the posterior mean. Drawing a posterior
  sample adds nonzero noise by design. While training a diffusion
  model, decide explicitly whether to add noise to a missing channel
  and whether to include it in the loss.
- Per-channel scaling alone preserves the neutral point. Subtracting
  a nonzero population mean after this operation moves it. Fit the
  scales on the training data alone and keep the RGB statistics
  used by the original RGB model. Distinguish an all-opaque image
  from an asset whose alpha was unavailable in the source.

## Example

Run from the repository root with the local checkpoints present.
The RGB path only needs the original 0133 weights. The alpha loader
maps the relevant tensors from the existing AR10 checkpoint into
a standalone model. No weight file is copied or uploaded.

```bash
.venv/bin/python -I - <<'PY'
import sys
import torch
from stdev.paths import RESEARCH_DIRECTORY
sys.path.insert(0,str(RESEARCH_DIRECTORY/"ar10_rgba"/"alpha"))
from codec import RGBVAE, load_alpha, padded_rgb

with torch.inference_mode():
    rgb = RGBVAE().to("cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    x = torch.rand(2, 3, 128, 128, device="cuda")
    z = rgb.encode(x)
    packed = padded_rgb(z, 16)
    assert packed.shape == (2, 48, 1, 16, 16)
    assert torch.equal(z, packed[:, :32])
    assert packed[:, 32:].count_nonzero() == 0

    opacity = load_alpha("0037", "cuda", torch.bfloat16)
    a = torch.ones_like(x[:, :1])
    assert torch.equal(opacity.encode(a), packed[:, 32:])
    assert torch.equal(opacity.decode(packed[:, 32:]), a)

    a[:, :, 32:96, 16:80] = .25
    alpha_codes = opacity.encode(a)
    alpha_result = opacity.decode(alpha_codes)
    rgb_result = rgb.decode(z).clamp(0, 1)
    rgba = torch.cat((rgb_result, alpha_result), dim=1)
    print(rgba.shape)
PY
```

## How the frozen model is adapted

Let E be the original grayscale encoder returning the mean, and
D the matching clipped unit-opacity decoder. Precompute **u = E(1)**
and **w = D(u)** on a constant plane with the requested size and
precision. The two public operations are

```text
encode(a) = E(a) − u
decode(z) = clamp(1 − (w − D(z + u)) / w, 0, 1)
```

The division is elementwise. Reference tensors depend on the
chosen weights, size and numerical kernels. They contain no
information from the image. Every output retains the original
bounded spatial support. Compute the reference at the same batch
shape as the actual operation. Even identical inputs can give
slightly different floating-point results when changing batch size.
Share the reference across batch rows only when the rows agree
exactly. [The implementation](codec.py) caches four shapes by default.
Call `opacity.prepare(batch, height, width)` to warm a shape.
A cold start requires a constant encode and decode. Call
`opacity.clear_cache()` after any in-place weight change. Use this
adapter with frozen weights.

This changes the exposed coordinates. Feeding the new codes into
an existing raw decoder requires restoring the offset first. Use
`opacity.recover(codes)` for that conversion. For distillation, a
student can instead learn from the new codes directly. The original
VAE trained with its KL prior on the unshifted coordinates. These
shifted coordinates generally have nonzero population mean.

The [tests](check.py) exercise batch sizes 1, 2, 3, 5 and 64, mixed
opaque/partial batches, incomplete windows, real layers and up to
1080×1920. [Evaluation](evaluate.py) first reproduces every baseline
alpha byte and render feature. Variants check the original decoder,
white calibration, correction near white and both endpoints.
`--replicate` is an ablation that changes spatial padding. It can
remove the border variation at the cost of increased edge error.
`--storage` rounds the shifted latents to FP16 or bf16 before restoring
the offset and scoring. Run the tests on an idle GPU.

```bash
folder=research/ar10_rgba/alpha
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/check.py" 0037 0038
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/check.py" 0037 0038 --device cuda --large
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/evaluate.py" 0037 0038
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/evaluate.py" 0037 0038 --storage
```

## Historical generation controls

As of 2026-12-14 the padding experiments are closed. Use the
[separate RGB and RGBA benchmarks](../learnability/README.md)
for new model decisions. The following commands document the
original study. The mixed-data proposal was never run and the
width and duration study ended before completion.

Keep the [original comparisons](../learnability/README.md)
unchanged. [Opaque pretraining](padded_training.py) takes only
the RGB encoder. `diffuse` sends ordinary diffusion noise through
all padded coordinates with zero clean targets. `mask` keeps those
inputs zero, omits their loss and leaves their output rows and
input columns inactive. `preserve` additionally transfers the
exact original RGB input matrix scale. All three use the same
DiT width and data for a given K. The photo evaluator scores only
RGB. At sampling time the inactive columns cannot affect it.

[Transparent generation](generation.py) tests the new coordinate
system with the same 128² class-conditional DiT and held-out layers.
`std` and `rms` apply the indicated per-channel scale without
subtracting a side mean. `center` is the diagnostic which additionally
subtracts the mean. Only the first two preserve the zero code.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/padded_training.py" 16 preserve --smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/padded_training.py" 16 preserve
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/generation.py" 0037 rms --smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/generation.py" 0037 rms
```

## Deferred proposal for mixed RGB and RGBA pretraining

[The joint test](mixed.py) uses 96 RGB photos and 96 transparent
layers per update. It trains one DiT with ten photo classes and five
layer classes. The 30,272-update comparison exposes each task to
the same number of examples as 15,136 updates of its separate DiT.
Use the same 0133 photo RGB center and scales on both halves. Fit
the opacity scales only on the training layers. For the RGB half
the loader calls only the color encoder and appends zeros.

- `joint` adds Gaussian noise on all channels for every example.
- `masked` leaves opacity at zero on RGB examples. It computes a
  mean RGB loss on the photograph half, a mean full-code loss
  on the layer half and averages the two. Alpha weights are shared
  with the layer examples and can train. At sampling time the
  requested RGB mode keeps alpha inputs zero at every step.

Evaluate each task with the usual 24-step Euler sampler and its
original held-out reference. Use the same policy for both joint
datasets within a comparison. The mixed classifier can use the
task identity from its label. An unlabelled generator would need
a way to express whether the requested output should be opaque.

```bash
folder=research/ar10_rgba/alpha
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/mixed.py" 0037 masked --smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/mixed.py" 0037 masked
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I "$folder/mixed.py" 0037 joint
```

## Why a zero target can take work

With noise fraction t and clean code x, the AR10 rectified flow uses
`state = (1−t)x + tε` and `velocity = ε − x`. A clean opacity code
of zero gives a random state tε and target ε. The exact velocity on
that coordinate is state/t. The reverse uniform Euler sampler always
evaluates at positive t and therefore never divides by zero.

[The padding controls](padding_study.py) use the same examples,
initial trunk and primary random draws as the 32-channel 0133 photo
test. All 48-channel arms share the same initial input matrix,
including random opacity columns. Their output matrix starts at
zero. Compare these treatments on 3,925 held-out photos.

- `rgb` uses only the first 32 channels.
- `mask` supplies zeros and omits the opacity loss.
- `inert` supplies zeros and uses the full mean loss, including
  zero velocity targets. The output rows remain zero throughout.
- `input` supplies independent scaled noise and trains only the
  RGB velocity. At sampling either apply the exact opacity update
  or clamp opacity inputs to zero as a diagnostic.
- `light`, `medium` and `full` supply scaled noise and train both
  predictions, giving each opacity coordinate .01, .1 or 1 times
  the weight of an RGB coordinate. Normalize by the sum of weights.
- `full --replay` reuses the saved 48-channel network and evaluates
  ordinary, exact and clamped opacity dynamics with common RGB noise.

The cancelled scaling plan increased width from 384 to 576, keeping the
64-dimensional heads and the eight blocks. Compare weight averages
at 15,136, 30,272 and 60,544 updates in one trajectory. Each run
uses an independent process. [Variance analysis](../../../scripts/analysis/rgba/padding_variance.py)
holds the photo, time, class and color noise fixed while drawing
eight independent opacity noise tensors. Average the unbiased
within-example variance of RGB predictions. Subtract this variance
from total RGB MSE to estimate the MSE of the conditional mean.

```bash
folder=research/ar10_rgba/alpha
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/padding_study.py" input --smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$folder/padding_study.py" input
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I "$folder/padding_study.py" full --replay
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -I "$folder/padding_study.py" full --width 576 --seed 911 --multiples 1 2 4
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -I "$folder/padding_study.py" rgb --width 576 --seed 911 --multiples 1 2 4
```

[Plot the results](../../../scripts/analysis/rgba/padding_summary.py)
with the default command for the short controls, or `--scale`
after both paired widths and seeds complete. Figures go in
`dev/ar10_rgba/images/`.

## Storage and tile boundaries

If saving shifted opacity means, use FP16 after subtracting the
white template in FP32. Restore the offset in FP32 before casting
to the decoder precision. With 0037 through 0040, rounding shifted
codes to FP16 changed composite FID by less than .01 in absolute
value. RGB-only examples still require no stored opacity.

A plain slice of an encoded frame loses the original boundary
coordinates and context. To decode a tile, give the region decoder
the full shifted codes and dimensions in **latent cells**.

```python
tile = opacity.decode_region(alpha_codes, top=2, left=3, height=8, width=9, halo=32)
assert tile.shape[-2:] == (64, 72)
```

This uses 8-cell window alignment, the parent offset, and a
tile-specific white response so that a zero input stays neutral.
The parent shape needs a precomputed reference. Preparing that
reference cold still requires a full-size constant pass. If a
sampler crops its training data before encoding, create the
reference for the cropped input shape. If it crops cached codes,
retain the parent shape and origin through decoding. The
[held-out crops](crops.py) and [larger tile tests](tiles.py)
cover these cases. On the tested 0037 and 0038 cuts, a 32-cell
halo reproduced the FP32 CPU result exactly. GPU bf16 kernels
introduced at most two opacity byte levels of variation.
