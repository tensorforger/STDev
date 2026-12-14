# AR10 downstream tests with Steppe

**Status at close, 2026-12-14.** AR10 completed [smoke tests](../log.md#oracle-substitutions-and-a-steppe-smoke-test).
The protocol below has no timed transfer comparison. See the [production handoff](../handoff.md)
for the measured teacher results.

Use the [AR09 opaque protocol](../../ar09_vae/steppe/README.md) for
the 1,000-photo Axis comparison. The following additional experiment
uses actual transparent layers. It has different sources, dimensions,
training budget and calibration, so keep its scores separate.

## A clean 2× step on layers

Use all channels of the frozen VAE. Recover the exact 37,888 training
views in [the layer DiT split](../learnability/README.md) at 256² and
their corresponding 128² inputs. Combine each 2×2 block in associated
color, round alpha to the nearest byte, divide by the unrounded
coverage, round RGB and set invisible RGB to 128. Verify every reduced
crop against the frozen bytes. Encode the two sizes independently
with raw bf16 weights and deterministic posterior means. Store training
means in GPU memory as FP16. Use the same HR per-channel center and
population standard deviation for both. The flow target is the high
code minus bilinear-interpolated low code, divided by the per-channel
population standard deviation of this residual on training pairs.

Load [AR03 0016](../../ar03_flux2/runs/run_0016.py) via
[the AR09 loader](../../ar09_vae/steppe/protocol.py). Keep all 12
transformer blocks, the low-resolution source branch and the residual
flow. Adapt only the two input projections and the output head if the
channel count changes. Keep the two halves of the main stem aligned.
The overlapping columns share their initialization before a fan-in
correction. Use the same random draws in the first 32 noise channels.
The initial trunk hash is independent of the width.

Run separate single-GPU trials with seed 0, batch 16 and one static
CUDA graph per model. The same seed controls model initialization.
For training, use AR03's logit-normal times, AdamW β = (0.9, 0.95),
weight decay 0.01, gradient norm cap 1, peak LR 0.0017 and 1,000 warm-up
updates. Clear optimizer moments and check all initial weights after
capture at zero LR. Save a matched snapshot at 15,136 updates. Decay
linearly to 1% of the peak after the later of this snapshot and half
the 1,800-second training clock. Save raw timed weights. Exclude
encoding, warmup, checkpoint writes and evaluation from training time.

Evaluate at 128→256 using the same two held-out views of all 1,686
assets, four backgrounds and byte quantization as in the
[AR10 reconstruction benchmark](../instruction.md#measures-used-for-selection).
The model only sees the associated-color reduction of the input.
Use bf16 weights, 30 Euler steps, shift 2, noise scale 1, seed 0
reset per batch, no CFG or HFF. At 32 channels verify equality with
the AR03 sampler on the first batch. Use associated-color bicubic
enlargement as the pixel baseline. The normal reconstruction rows
are a control that can see the full 256² input. Interpret FID together
with the actual edge and opacity errors.

## Checks and commands

Use one model per GPU, in argument order, up to four. A smoke run uses
the actual model, 80 pairs, 32 updates, 28 benchmark views and the
full sampler. Prepare the frozen inputs and the final VAE weights from
the numbered AR10 runs first. The CPU checks require no GPU or weights.

```bash
folder=research/ar10_rgba/steppe
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/backbone.py"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/layers.py"
bash "$folder/layers.sh" --smoke bicubic ming 0000 0002
```

Omit `--smoke` to train and score the timed checkpoint. A second call
with `--matched` uses the saved matched checkpoint. Use `--decoder`
with a compatible student to score a direct swap. Confirm all teacher
encoder tensors and the held-out posterior means match before replaying
the exact same saved raw codes. All outputs stay local in
`outputs/research/ar10_rgba/steppe/layers/<seed>/<VAE>/`. Smoke
artifacts go in `dev/ar10_rgba/smoke_steppe`.

Widths above 48 keep all earlier projection columns before the
fan-in scaling. Extra noise has a separate generator registered
with the CUDA graph. For coordinates 49–64 use training seed
offset 349 and inference seed offset 423. Use
`bash research/ar10_rgba/steppe/layers.sh --smoke 0028` to test
the full two-copy width before a timed run.
