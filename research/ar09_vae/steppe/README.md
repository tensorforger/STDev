# AR09 Steppe 2× comparison

Compare FLUX.2 full and three local 120-minute VAE checkpoints on the same
latent upscaling task. Each GPU trains its own Steppe model. The only shared
training quantities are the clock and control hashes. The class-conditional
[DiT test](../learnability/README.md) probes a different use of the latent space.

## Controls

Load [AR03 run 0016](../../ar03_flux2/runs/run_0016.py) directly. Use
47,565,288 parameters, width 384, 12 blocks, head dimension 64,
alternating 8×8 windows, convolutional MLP, learned source, residual
flow and logit-normal training time. Keep the two source residual blocks.
There is no HFF input. Use the clean 4KLSDB task from AR03 with the same
source images for every VAE. Comparisons in this experiment use the new
matched FLUX.2 reference. AR03 production candidates also use ReLAION
and source corruption.

- Training uses the first 20,000 cached 4KLSDB 1024² images and clean
  512² pairs from OpenCV bilinear resizing. All seven known overlaps with
  Axis have larger indices. Each VAE encodes both resolutions with its own
  posterior mean at bf16. Cache training codes as fp16 and Axis codes as
  fp32. Divide whole batches into contiguous ranges. Each GPU encodes its range
  with every VAE and writes disjoint rows of the shared memory maps. Pool
  the sums and second moments in float64 across all four ranges. Verify
  the ordered hash of the paired RGB batch digests, the manifest order
  and VAE weights when comparing caches.
- Center each channel using the training HR mean and divide by its HR
  population standard deviation. Use that same affine transform on LR.
  AR03 models the residual to a 2× bilinear interpolation of LR and scales
  each channel by the population standard deviation of this residual over
  training pairs. The resulting target is the raw HR minus raw bilinear LR
  divided by the raw residual scale. The decoder sees unstandardized
  wrapper codes. There are no per-image statistics or Axis calibrations.
- Batch 4, AdamW (0.9, 0.95), weight decay 0.01, gradient clipping at 1,
  1,000 warmup updates to 0.0017. Hold the peak until 60 minutes and
  decay linearly to zero at 120 minutes. Each rank compiles the original
  TransformerBlock and SourceEncoder on a single static 128² training
  shape. Complete forward and backward warmup before starting the timer.
  Draw samples uniformly with replacement. Use a seed of 0 on all GPUs.
  Synchronize elapsed time by CPU maximum every eight updates. Each GPU
  has its own optimizer. The ranks verify initial weights, image indices,
  sigmas, a sample of each noise tensor, snapshots and final update count.
  Save raw weights at 30, 60, 90 and 120 minutes. Intermediate saves count
  towards the budget.
- Score the final raw Steppe weights by the standard
  [latent upscale protocol](../../../scripts/benchmarks/latent_upscale.py).
  Use all 1,000 Axis v1 photographs at 512→1024, the AR03 30-step Euler
  sampler with shift 2, temperature 1 and seed 0 reset per batch
  of eight. Decode each batch in two groups of four to match the
  roundtrip decoder batch and bound peak memory.
  Use the evaluated VAE for both encoding and decoding. Pixel metrics
  use clipped 8-bit RGB, 16,000 native 256² patches and the same Inception
  statistics as other 2× rows. The primary metric is patch_fid. Raw latent
  MSE has model-dependent units. A second version uses the HR channel
  scales. Batch-one latency includes a compiled single forward and a
  separate measurement for all 30 steps plus decoding. Quality uses the
  eager sampler.

## Commands

From the repository root after [preparing AR09](../instruction.md).
A preflight can use existing short VAE runs. Smoke caches and weights
live under `dev/ar09_vae/steppe`. Smoke training still uses the real
model dimensions, optimizer, loss and compiler. Scores from the 64
training pairs, 16 updates and 16 Axis samples serve only to check the code.

```bash
experiment=research/ar09_vae/steppe
AR09_STEPPE_COMPILE_SMOKE=1 bash "$experiment/run.sh" smoke flux2
bash "$experiment/run.sh" smoke flux2 0103 0106 0110
```

For the full comparison set `models` to an array of four IDs, starting
with `flux2` and followed by the chosen 120-minute VAE numbers.
The runner accepts separate `encode`, `train` and `benchmark` stages or
`all` for the whole experiment. The optional `AR09_STEPPE_MINUTE` setting
chooses an earlier saved model for an additional evaluation.

```bash
bash "$experiment/run.sh" all "${models[@]}"
AR09_STEPPE_MINUTE=30 bash "$experiment/run.sh" benchmark "${models[@]}"
```

The four training caches require about 98 GiB in
`data/training/ar09_steppe_20k`. Axis encodings need another 10 GiB
in the benchmark cache. Allow 5 GiB for weights and samples. Use the
session logs in `dev/ar09_vae/steppe` to diagnose failures. Full weights,
TensorBoard, training history, control hashes, metrics and example images
live in `outputs/research/ar09_vae/steppe/<name>`. Keep them local.

The benchmark also saves a per-image PSNR and an eight-pixel gradient
profile on quantized prediction minus ground truth. The [comparison
script](../../../scripts/analysis/ar09_vae/steppe.py) verifies the controls,
reports 95% paired bootstrap intervals over images for PSNR differences,
and writes fixed crop PNGs to `dev/ar09_vae/images/steppe`.

```bash
.venv/bin/python -I scripts/analysis/ar09_vae/steppe.py "${models[@]}"
```

The overview includes an analysis by quintile of the original images'
Immerkaer HFF. This is postprocessing only. The right-hand plot groups the
paired PSNR changes into five bins of 200 images with 95% bootstrap
intervals. Read it alongside the full-set patch_fid in the table.

### Paired omissions for patch_fid

The Steppe benchmark also records the 16 patch activations used by the
standard Inception model for each of the 1,000 images. A forward hook
copies these features without changing the estimator. This records about
125 MiB per full benchmark. Use the same computer to extract the real
features and evaluate sensitivity to removing whole photographs.

```bash
script=scripts/analysis/ar09_vae/patch_effect.py
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python -I "$script" --extract original
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 .venv/bin/python -I "$script" --minute 120 "${models[@]}"
```

With a fixed permutation (seed 12345), remove 50 photos at a time in 20
disjoint groups, keeping the other 950 photos on both sides. Compute
patch_fid for each omission from the remaining features with float64
covariances. Report the full-set difference and the range of differences
under omission. For the delete-group jackknife standard error, take the
population standard deviation of the 20 differences times √19. Check
the full result against both the original real-image statistics and a
fresh calculation on the saved features. These tests hold training
weights and sampled noise fixed. They measure dependence on which photos
enter the benchmark. They do not measure variation across training seeds.

### Comparing flow errors during training

This optional diagnostic runs after the full image benchmark. Use the same
128 evenly spaced Axis images at each of 30, 60, 90 and 120 minutes.
For each VAE, let r be the training-standardized HR residual and n the
common unit Gaussian noise (CPU seed 51702). Form x = (1−s)r + sn at
s = 0.1, 0.3, 0.5, 0.7 and 0.9. Measure the error of one model prediction
against n−r. Measure the error of a Gaussian reference on exactly the
same tensors. Assuming r and n are independent unit Gaussians, the
squared-error minimizing prediction without a condition is
(2s−1)x / ((1−s)²+s²). Report the ratio of the two empirical MSEs. Use
raw Steppe checkpoints, one forward in training autocast, no HFF,
decoding, Euler trajectory or guidance. This uses the true HR target
and should be interpreted separately from sampled image quality.

```bash
script=scripts/analysis/ar09_vae/steppe_velocity.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 .venv/bin/python -I "$script" --smoke flux2 0113
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$i" OMP_NUM_THREADS=4 .venv/bin/python -I "$script" "${models[i]}" &
done
wait
.venv/bin/python -I "$script" --report-only "${models[@]}"
```

The smoke example requires the two corresponding smoke caches and
checkpoints. It runs the small CPU code path on two examples, three
noise levels and the weights saved after 16 smoke updates. Only the
full comparison writes the plot under
`dev/ar09_vae/images/steppe/velocity-axis-128.png`. The CSV under
`outputs/analysis/ar09_vae/steppe_velocity` includes the velocity MSE,
the ratio, the inferred clean HR error in standardized coordinates and
a 95% paired bootstrap interval for the raw velocity MSE difference to
FLUX.2. The comparison verifies the common image list, noise and Steppe
controls and the identity of the weights used in the full benchmark.

### Comparing with a linear predictor

The [local prediction study](../../../reports/vaes/ar09_steppe.md) defines
the small-crop diagnostic and the analytic velocity baseline. After the
matched encoding stage, repeat the fits on the actual Steppe caches
with `--full`. This takes the same 128 training and 128 evaluation
photos with their full spatial extent. Use the 20,000-pair training
scales, without re-estimating normalization on Axis.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
folder=scripts/analysis/ar09_vae
.venv/bin/python -I "$folder/linear_upscale.py" --full "${models[@]}"
.venv/bin/python -I "$folder/linear_upscale.py" --full --report-only "${models[@]}"
.venv/bin/python -I "$folder/linear_chart.py" --full "${models[@]}"
```

The Steppe comparison CSV also reports a gradient ratio at the
eight-pixel boundaries divided by the four-pixel midpoints. Both
positions have the same phase of the 2× input grid. It uses RMS
gradients of the signed RGB error pooled over the full Axis set. The
difference to FLUX.2 has a paired percentile interval from 10,000
bootstrap resamples of the photos. Also inspect the 95th percentile
of the individual boundary-to-midpoint ratios.

### Steps near smooth regions

For every photo, the pixel evaluation also counts
[coherent steps](../learnability/README.md#occasional-color-steps)
on 1024² predictions and references. Use all interior eight-pixel
boundaries and average the counts at −4 and +4 for the midpoints.
Along each boundary take consecutive disjoint eight-pixel segments.
A segment qualifies when the RMS of the two neighboring differences
is below four byte levels. The central step is the RGB RMS after
averaging the signed difference along the eight pixels. Report the
fraction reaching four and eight byte levels.

Compute this twice on predictions, first using the predicted
neighbors to identify smooth regions and then using the original
photo's neighbors. The second version evaluates the same sites for
all VAEs. It can include textures generated on originally smooth
regions. Neither test assumes the original photo has zero block
structure. The comparison to FLUX.2 uses a paired standard error on
the ratio estimators, treating a whole photo as one observation.
These counters run on already quantized outputs outside of the
timed trajectory. The analysis verifies them against the first 32
saved PNGs per benchmark.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 \
    .venv/bin/python -I scripts/analysis/ar09_vae/steppe_steps.py --check "${models[@]}"
```

The check compares 128² results against the original DiT counter,
tests transpose symmetry and detects all 16,256 injected eight-byte
steps on a 1024² synthetic example. Add `--smoke` to check the pilot
artifacts instead.

### Texture and real error directions

The [observer](observation.py) receives the same raw HR predictions
and rounded pixels as the benchmark. It saves the first 32 predicted
latent maps, 128 evenly spaced maps, and the maps for Axis 0350 and
0841, eliminating duplicates. The latter two have additional PNGs.
A CPU worker computes pooled luma spectra for all 1,000 images outside
the timed trajectory. It measures the four radial bands used in the
[texture study](../../../scripts/analysis/ar09_vae/fidelity.py) and the
neighborhoods of three axial [harmonics](../../../scripts/analysis/ar09_vae/harmonics.py).
Recheck the first 32 entries against their RGB PNGs. The CSV includes
differences from the first model with percentile intervals from
10,000 paired resamples of whole photographs.

```bash
folder=scripts/analysis/ar09_vae
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python -I "$folder/frequency.py" --check 0132 0130
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python -I "$folder/frequency.py" --minute 120 --verify "${models[@]}"
```

On the 128 evenly spaced photos, subtract the encoded HR image from
the final Steppe prediction and divide by training HR channel scales.
Rescale this whole error vector to RMS 0.1 per photo. Compare with
independent Gaussian noise at the same RMS and the real error vector
from the photo half a list away. Restore the channel scales and add
each perturbation to the true HR code. Use the same decoder, report
the change in clipped [0,1] pixels relative to the clean decode, and
verify the complete predicted code reproduces the recorded PSNR.
This test uses the target image. It measures the decoder's response
to different kinds of error. The standard image benchmark remains
the source for the upscaling scores.

```bash
script=scripts/analysis/ar09_vae/steppe_response.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python -I "$script" --smoke 0113 flux2
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$i" OMP_NUM_THREADS=4 .venv/bin/python -I "$script" "${models[i]}" &
done
wait
.venv/bin/python -I "$script" --report-only "${models[@]}"
```

The smoke pass uses the corresponding pilot caches and synthetic
errors on four center crops. It verifies the edge and flat masks with
the original CPU implementation. The full pass requires the saved
predictions from the standard Steppe comparison.

### CPU preview of an intermediate Steppe checkpoint

The [preview script](../../../scripts/analysis/ar09_vae/steppe_preview.py)
opens the completed raw Steppe snapshot without loading the optimizer.
It samples on CPU with the original AR03 Euler loop in float32. Use
the same cached low-resolution posterior means, shift 2, temperature 1
and seed 0 reset per pair. Check the initial noise hash across the four
VAEs, the decreasing 30-step time sequence and all 48 displayed crops.
The CPU noise stream and inference precision differ from the final
GPU benchmark. The eight images are selected examples. Only use
the standard full-set measurements for ranking the upscalers.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
preview=scripts/analysis/ar09_vae/steppe_preview.py
.venv/bin/python -I "$preview" --smoke 120 0113 flux2
.venv/bin/python -I "$preview" 30 flux2 0132 0133 0130
.venv/bin/python -I "$preview" 30 --report-only
```

The smoke pass requires the earlier pilot output. It tests a
256² output instead of the full 1024². The preview PNG goes to
`dev/ar09_vae/images/steppe/preview-30-cpu.png`.

Use the same script to recheck the selected crops from the full
GPU benchmark, including the two additional photos 0350 and 0841.
The uncoded bicubic comparison uses the cached 512² source without
an LR VAE. Its smoke pass must reproduce the eight preview scores
and both color-step measures. It reports no IS or FID.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
preview=scripts/analysis/ar09_vae/steppe_preview.py
.venv/bin/python -I "$preview" 30 --bicubic --smoke
.venv/bin/python -I "$preview" 30 --bicubic
.venv/bin/python -I "$preview" 120 --benchmark
```

Files are in `outputs/analysis/ar09_vae/steppe_preview/` with the
final detail gallery at `dev/ar09_vae/images/steppe/details-120-gpu.png`.

## Regenerating cached Steppe pairs

The Steppe checkpoint, Axis maps and original `statistics.json` can stay on disk
when the larger 512² and 1024² training maps are removed. Reuse the encode
command above for the affected VAE before training again. It checks the original
source and weights, rebuilds missing maps, compares the training pixel digest and
all six normalization vectors, and restores the original metadata for exact
benchmark replay. Rebuild timings go into `statistics.rebuilt.json`. A mismatch
leaves `statistics.previous.json` for diagnosis.
