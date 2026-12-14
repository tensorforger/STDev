# AR10 handoff for production training

**Research finished 2026-12-14.** [Final comparison](../../reports/vaes/ar10_rgba.md#2026-12-14--ar10-summary-after-seven-rounds)
· [Measured runs](../../reports/vaes/ar10_rgba.csv) · [Training recipe](log.md#reproducing-the-16-channel-teacher)

Use **[0042](runs/run_0042.py) for the full-quality teacher**. Freeze the local 32-channel
RGB VAE and train a second copy for opacity with 16 transmitted channels. Keep
**[0041](runs/run_0041.py) with eight** as the alternative for smaller generators.
Both use stride eight. Neither encoder nor decoder exchanges features with the other
branch. Both have about 171M parameters. Reducing the code width saves downstream
work but leaves two full decoders.

| Model | RGB Axis patch FID | Native composite FID | Thin text Dice ↑ | Generated layer FID | Generated mask FID |
|---|---:|---:|---:|---:|---:|
| AR09 0133 with original alpha supplied | 0.3076 | 1.365 | 1.000 | — | — |
| Ming, 16 shared channels | 3.5760 | 2.788 | .842 | 74.93 | 86.49 |
| 0042, 32 + 16 | 0.3076 | **1.960** | **.882** | 74.44 | 75.43 |
| 0041, 32 + 8 | 0.3076 | 2.905 | .757 | **69.84** | **72.61** |

Reconstruction uses raw bf16 posterior means, Axis v1 1k at 1024² and 1,024 native
layers × two 256² views × four backgrounds. Generation uses a fresh 128² DiT per
code, seed 910, 15,136 updates, EMA, 24 uniform Euler steps and no guidance. No HFF
in either test. Treat 0042 and Ming as tied on generated layer FID. This short
single-seed comparison cannot establish the best width at production scale.

## Start with the RGB weights

There are two ways to use the research results on a new machine. No research
checkpoints were uploaded. The research weights live outside version control.

- **Restore a measured pair** if the local artifacts are available. Each final
  `model.pt` holds both `rgb.*` and `alpha.*` in a raw state dict. The standard
  [loader](../../src/stdev/benchmark/run_files.py) constructs a run. Its `load()`
  method builds the model and loads both branches strictly. Inference requires
  only the paired checkpoint. The 8,192-update `matched.pt` is a comparison
  snapshot. Neither file contains optimizer state for a training resume.
- **Train a new pair** by following the [AR09 setup](../ar09_vae/instruction.md#reproduction-on-a-fresh-machine)
  and [RGB recipe](../ar09_vae/log.md#reference-training-recipe). Convert KVAE-2D-3.0
  with 52 calibrated channel-affine replacements, zero convolution padding and 8×8
  local attention. The original global encoder supplies a training-only target.
  [0133](../ar09_vae/runs/run_0133.py) used 46,960 updates in two hours. The archived
  launcher defaults to 35 minutes, so an exact recipe replay needs a longer timeout
  such as `TRAINING_TIME_LIMIT=135m`. Use fresh output directories to avoid overwriting
  retained research models. Pin the chosen RGB checkpoint before training alpha.

The [reference hashes](reference.sha256) identify the local files used for the
comparison. They include the upstream weights, calibration, selected manifests,
RGBA crop arrays and the three final checkpoints. From the repository root on a
restored host, use `sha256sum --check research/ar10_rgba/reference.sha256`. These
are byte identities of historical files. A reserialized or retrained file can
have a different hash. We verified all 356 RGB tensors in both finalists against
0133, covering 85,568,323 parameters.

For a CPU loading check with the original 0042 pair in place, run this from
the repository root. For 0041 change the run ID and expect 40 channels.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 .venv/bin/python -I - <<'PY'
import torch
from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

run = load_run(RESEARCH_DIRECTORY / "ar10_rgba" / "runs" / "run_0042.py")
model = run.load(device="cpu", dtype=torch.float32)
with torch.inference_mode():
    image = torch.full((1, 4, 128, 192), 0.5)
    code = model.encode(image)
    restored = model.decode(code)
assert code.shape == (1, 48, 1, 16, 24)
assert restored.shape == image.shape and torch.isfinite(restored).all()
PY
```

## Initialize the alpha model

1. Prepare the [AR10 data](instruction.md#reproduction-on-a-fresh-machine). Keep
   the [subject split](log.md#data-freeze) and AIM-500 holdout intact. Review
   permitted uses of the research sources before building a production corpus.
   Retain real text, fur, effects and weak transparent interiors.
2. Run [grayscale calibration](../../scripts/data/calibrate_ar10_gray.py) on the
   chosen frozen local RGB encoder. Use 64 subjects per training category, one
   view each, seed 10815, plus 16 zero and 16 solid planes. The FP32 CPU pass
   uses **linear signed opacity before the curve**. Compute the uncentered
   second moment of posterior means. Form B by stacking its K leading
   eigenvectors as rows. Initialize the mean map with B, the log-variance
   map with elementwise B² and fitted offsets, and the expansion with Bᵀ.
   Use the zero-initialized nonlinear residuals on the mean and expansion as
   in 0042.
3. **Recalibrate when the parent weights change.** The archived script reads
   0133 and writes `data/training/ar10_gray_0133/basis.pt` once. The run files
   compare the parent hash *stored inside the basis* with the historical value.
   They do not hash the actual parent on disk. In the production port, give each
   parent and training split its own calibration path. Verify the actual RGB
   and training-manifest digests against the calibration manifest and check the
   basis digest before initialization.
4. In both finalists, `pretrained=True` starts two copies of 0133 and initializes
   the projections. Runs 0039 and 0040 describe earlier designs only. No earlier
   AR10 training checkpoint enters this initialization. Freeze every RGB tensor.
   Train the entire alpha copy including the projections.
5. Follow the [exact loss and schedule](log.md#reproducing-the-16-channel-teacher).
   Use the [reversible curve](instruction.md#delicate-transparency) with b = 1/32.
   Train with sampled codes, L1 on the unclamped mean of the three decoded
   grayscale planes and KL weighted by 10⁻⁴, summed over K and divided by 32.
   Apply the inverse curve after averaging and clamping at inference. The alpha
   stage has no perceptual or alignment loss. Preserve continuous opacity until
   rendering. Removing byte-one values erases genuine content.

Each finalist used one GPU for 30 minutes, batch four at 256², two opaque examples and
two sampled layers. Peak AdamW rate was 5×10⁻⁶ throughout the alpha model. 0042
reached 14,960 steps and 0041 reached 14,672. The four GPUs ran independent trials.
Larger batches, distributed training and longer schedules still need validation.

## Use and evaluate the codes

- The [public interface](interface.py) takes straight RGBA in [0,1] with shape
  `[B,4,H,W]` and dimensions divisible by eight. It returns FP32 raw posterior
  means `[B,32+K,1,H/8,W/8]`, RGB first. Keep the two codes separately in storage.
  Decode in raw units. RGB can overshoot [0,1]. Clamp for display. Keep tile
  origins on the 64-pixel window grid and validate the overlap against full frames.
- **RGB only** uses just the original RGB model and its own benchmark. There is
  no need to run an alpha network on opaque photographs. The [opaque-zero adapter](alpha/README.md)
  is a separate change of coordinates validated on 0037 and 0038. Raw 0041 and
  0042 codes carry no all-zero opacity convention.
- **RGBA** uses the [layer benchmark](learnability/README.md#separate-rgb-and-rgba-scores-from-round-7). Fit channel centers
  and scales on training means and invert the transform before decoding. The
  probe saves them under `data.center` and `data.scale` in its metrics. Rebuild
  affected caches and refit the statistics after changing an encoder or curve.
  Track [fades and thin details](log.md#final-round-7-checks), edge errors,
  hidden-color independence, noise response and seams alongside composite FID.
- For faster decoding, freeze the selected encoders and compare candidates on
  identical reconstructed and generated codes. [AR09 students](../../reports/vaes/ar09_distillation.md#choosing-a-decoder)
  0168, 0154 and 0170 target the original 0133 RGB coordinates. A replacement
  RGB parent needs a new compatibility check and fresh distillation targets.
  [Alpha decoder distillation](decoders/README.md) and [RGBA Steppe](steppe/README.md)
  reached preparation and smoke tests. Neither has a timed AR10 result.
