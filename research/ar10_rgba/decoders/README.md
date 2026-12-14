# Decoder checks for RGBA

**Status at close, 2026-12-14.** AR10 reached preparation and smoke checks
for opacity distillation. No trained alpha student is recommended yet.
The [finalists](../handoff.md) have saved layer predictions. Opaque-only
generation used the independent RGB benchmark. The `photo` swap needs a
historical full-code photo probe on that exact teacher. The `steppe`
swap needs a timed teacher trial, which remains open.

Use the full model's complete encoder as the fixed reference. For a
new AR10 student, compare all named FP32 encoder tensors, including
the side path, then require exactly equal bf16 posterior means on the
full 128² layer set and four additional 256×320 images. An independent
opacity decoder permits reusing a color decoder trained for
[AR09 0133](../../../reports/vaes/ar09_distillation.md#choosing-a-decoder).
The [loader](legacy.py) checks equality of the entire frozen RGB model
with 0133, equality of the substituted color encoder and equality of
every alpha tensor before transferring only the RGB decoder. A one-way
read in the encoder preserves this option. A decoder which uses color
features would require corresponding features from the new decoder.

Run these checks at the repository root. Start with the existing AR09
RGB weights on CPU. This first check requires no AR10 model.

```bash
folder=research/ar10_rgba/decoders
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/legacy.py" 0133 0168 0154 0170
```

Set `teacher` to an AR10 run ID. For the frozen 0133 option, use
`rgb0168`, `rgb0154` or `rgb0170` for `candidate`. A four-digit ID
selects a complete AR10 model. Use the teacher ID again for a replay
control. Smoke uses smaller sets and stores results separately.

```bash
.venv/bin/python -I "$folder/evaluate.py" "$teacher" "$candidate" --smoke
.venv/bin/python -I "$folder/evaluate.py" "$teacher" "$candidate" --tasks reconstruction
.venv/bin/python -I "$folder/evaluate.py" "$teacher" "$candidate" --tasks layers
.venv/bin/python -I "$folder/timing.py" "$teacher" "$candidate" --smoke
.venv/bin/python -I "$folder/timing.py" "$teacher" "$candidate"
```

[Reconstruction](../instruction.md) calls the unchanged Axis and
transparent benchmark. Run the [DiT probes](../learnability/README.md)
and [Steppe trials](../steppe/README.md) on the teacher before testing
their saved generated codes. For DiT use `--seed`, `--seconds` and
`--updates` from the original experiment. Matched outputs use that
experiment's saved predictions. Timed outputs reuse those predictions
if the checkpoints coincide, otherwise replay the specified EMA and
cache the raw codes with their digest. After a timed teacher trial, use
`--tasks steppe --key timed` with the corresponding `--steppe-seed`.
The analysis results live under `outputs/analysis/rgba/decoder_swap`
and plots under `dev/ar10_rgba/images/swaps`. No weight export.

[Latency](timing.py) uses one idle GPU, resident bf16 modules, one
FP32 input and an unclipped FP32 output on device. Encode four copies
per dimension of held-out text crop 266, then repeat and trim the
code grid for 1024², 1920×1080 and 3840×2160. Shuffle model order
independently over five passes. Use four warmups and 25, 15 or 7
synchronized wall measurements per pass, increased to at least 35
for a decoder under 8 ms on the first pass. Measure the median of
the pass means and of the p95 values, plus peak allocation above
resident weights. For a separate alpha module, run its component
timing only after checking recombination exactly. Report the total
latency measured on one combined forward, including slicing and
layout conversions.

## Reusing both pretrained decoders

For [0028](../runs/run_0028.py), the complete alpha and RGB copies
match the same 0133. A candidate such as `gray0168` reuses 0168
only to compute opacity. `both0168` calls the same 0168 decoder on
the RGB codes and again on the grayscale codes, sharing its parameter
storage. The latter still entails two decodes. Both choices require
equality of every RGB and grayscale tensor to 0133 before the swap.
A fine-tuned opacity encoder fails this condition. The RGB-only
replacement can still work independently.

```bash
folder=research/ar10_rgba/decoders
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/legacy.py" --owner 0028 --dual
.venv/bin/python -I "$folder/evaluate.py" 0028 both0168 --smoke
.venv/bin/python -I "$folder/evaluate.py" 0028 both0168 --tasks reconstruction layers photo
```

## Distilling an independent opacity decoder

Cache the training means of a frozen grayscale side encoder at 256².
[Cache preparation](../../../scripts/data/cache_ar10_distill.py)
takes one randomly chosen view per training subject with seed 1382,
or all views with `--views 4`. Append the constant opaque case. Keep
the original six foreground sampling weights. Require exact recovery
of the bf16 means stored in FP16. Save rounded opacity bytes from the
frozen side decoder and check two batches against the full RGBA path.
The smoke cache has its own location under `dev/ar10_rgba`.

```bash
.venv/bin/python -I scripts/data/cache_ar10_distill.py "$teacher" --smoke
.venv/bin/python -I scripts/data/cache_ar10_distill.py "$teacher"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/rgba/decoder_initialization.py "$student"
```

[Check the student](../../../scripts/analysis/rgba/decoder_initialization.py)
for exact code and RGB preservation, frozen gradients and local support
before the first update. With teacher, student and AR09 color decoder
IDs in `teacher`, `student` and `color`, evaluate a combined substitution
with `"$student+rgb$color"` as the candidate in the commands above.
Require both RGBA encoders to match the original exactly. Verify the
complete color branch equals 0133 before substituting the AR09 student.
