# AR09 class-conditional generation test

How easily can the same small DiT learn the distribution of four frozen VAE representations?
Run this comparison after VAE round 11. Generation, roundtrip and 2× upscaling answer different questions.
Only the standard Axis v1 1k roundtrip contributes to the VAE reconstruction leaderboard.

## Preselected models

| Frozen encoder and decoder | Reason to include |
|---|---|
| FLUX.2 full | Official klein-4B reference with 32 channels at stride eight |
| 0022 | Lowest single-seed reconstruction patch_fid so far, with DCT and a periodic noise response |
| 0031 | DINOv2 alignment and strong whitened linear probe |
| 0034 | Training-time latent noise and low flat-region sensitivity without a fixed transform |

The three AR09 checkpoints saw only the 4KLSDB training split. FLUX.2 has a separate pretraining history.
The variants differ in several ways, so this is a comparison of complete VAEs. Causal claims about an individual
design choice will require matched controls.

## Protocol

- Use fastai [Imagenette](https://github.com/fastai/imagenette) 160 px release, its original ten classes
  and official split. Train on 9,469 images at 128². Use one center crop and one fixed random square crop
  per image with both mirrors. The 3,925 held-out center crops are reserved for evaluation. Cache creation
  hashes the archive and checks for exact center-crop overlap. The class labels are the folder labels.
- Encode the four train views once with frozen bf16 VAEs and posterior means. Standardize the 32 channels
  with train-only statistics, cached in float32. FLUX.2 uses its standard wrapper before this shared
  transform. Pack the 16×16 latent grid into 64 nonoverlapping 2×2 tokens, 128 scalars each.
- Train one [DiT](https://arxiv.org/abs/2212.09748) variant per VAE. Use 21,924,992 parameters,
  eight blocks, width 384, six heads, QK RMS normalization, fixed 2D positions, adaLN-Zero, class
  and time conditioning, and full attention over the 64 tokens. The VAE locality rule applies to the
  AR09 VAEs. Train rectified flow on linear interpolants between standardized means and unit Gaussian
  noise. Predict noise minus clean latent by MSE. Draw the noise fraction from sigmoid of a standard
  normal. No classifier-free guidance or class dropout.
- One GPU each, batch 192 with replacement, bf16 autocast, float32 weights, fused AdamW with
  betas 0.9 and 0.95, decay 0.01, gradient clipping at norm 1. Warm up to 3e-4 over 1,000 steps
  and decay to 3e-5 over the final third. Use EMA decay 0.999 throughout.
- Capture the step with zero LR, verify new random draws on replay and reset AdamW state.
  All workers compare initial weight hashes and check fingerprints of the random draws and step
  counts at segment boundaries. Training is synchronized every 16 updates by a shared clock,
  without exchanging any gradients or model state. This gives every DiT the same training budget
  and number of updates. Each segment ends at the first group boundary after 300 s. Caching,
  graph capture, smoke tests, evaluation and checkpoint writing are outside the six segments.
- At each five-minute checkpoint, use the EMA weights and 24 uniform Euler steps, no HFF,
  common Gaussian seeds and a common permutation of held-out class labels. Decode all 3,925
  generations and evaluate the quantized RGB images against the same held-out originals. Also
  benchmark each VAE's reconstructions of the originals once.

## Interpretation

The primary result is the generation FID curve and its 30-minute endpoint. Smaller is better.
Use the repository's FIDEvaluator with 2,048-dimensional Inception features. A separate set of
3,925 real training center crops matched to the validation class counts gives a finite-sample
comparison. This value is neither a lower bound nor a correction to subtract.

Record full-sample unbiased KID with a cubic kernel, and nearest-class-center accuracy with
centroids estimated from training center crops. This accuracy is an Inception feature diagnostic.
Compare each generation's closest unit-feature cosine over **all** 37,876 training views with
the same measurement for held-out images. Inspect individual high matches before inferring copying.
Compare velocity MSE at noise fractions 0.2, 0.5 and 0.8 on paired class-balanced train and validation
subsets of 1,000 images each. Intrinsic flow losses differ across representations, so use their
within-model gaps to flag overfitting. A single train seed, ten classes, a short sampling schedule
and 128² inputs limit generalization to other tasks.

## Reproduce

From the repository root, after the [VAE setup](../instruction.md) and with the three local
checkpoints available, run the following in a background terminal with four free GPUs.

```bash
.venv/bin/python -I scripts/data/cache_ar09_imagenette.py
bash research/ar09_vae/learnability/run.sh
```

The launcher also accepts `prepare`, `smoke` or `train` separately. The smoke uses two four-second
training segments with 80 generated images per checkpoint and writes only scratch results.
The timed run writes `outputs/research/ar09_vae/learnability/curves.csv`, per-VAE metrics, EMA
weights and Inception features at all checkpoints plus final RGB samples. Open
`dev/ar09_vae/images/dit-fid.png`, `dit-roundtrip.png` and `dit-05min.png` through
`dit-30min.png` for curves and sample sheets. Four-row sheets for each VAE are under
`dev/ar09_vae/images/dit/`. Worker logs are in `dev/ar09_vae/learnability/`.

### Boundary control before training

On all 3,925 real validation crops, the pooled RGB RMS gradient at multiples of eight pixels
is 1.149× the remaining seven phases. There is also a large peak at the fourth pixel
(20.67 vs 20.97 byte units at the eighth pixel). The ratio **boundary / midpoint** therefore
compares phase 0 to phase 4 directly, giving 1.014× on real data. Measure both ratios and
all eight phases on clean reconstructions and generated images to check for excess jumps
specific to the 8× grid. The separate [noise test](../../../reports/vaes/ar09_noise.md)
uses differences from a clean decode, so its ratios are on a different signal.

Run the following after the last checkpoint to inspect nearest training images and
estimate uncertainty in the paired KID differences from FLUX.2.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=10 .venv/bin/python -I research/ar09_vae/learnability/analyze.py
```

The PNG `dev/ar09_vae/images/dit-neighbors.png` shows the highest training similarities,
including a real held-out reference. `diagnostics.json` reports the delete-one jackknife
standard error on paired generation indices with fixed class counts. It is conditional
on the held-out reference, sampler, checkpoints and training seed. It quantifies sample
variation for KID only. It cannot establish reproducibility across training runs.

### Sampler checks

[Black Forest Labs](https://bfl.ai/techblog/representation-comparison/index.html) found that timestep
choices matter when comparing different representations. Keep the primary curve uniform at
24 Euler steps and seed 810. After the last training segment, measure all four final EMA models with
a fresh noise draw (811) and separately with the original draw at two shifted step schedules,
`s(t) = a t / (1 + (a - 1) t)` with a = 0.5 and 2.0. Write these secondary checks to
`sensitivity.json` and keep the primary score fixed. No additional training is involved.

### Cheap classification probe

Before interpreting the DiT results, fit ridge regression from the channel-wise spatial
means alone and then from the means and standard deviations (32 or 64 features) to one-hot
class targets. Use just the training center crops for the fit and report validation top-1
accuracy. The penalty is 0.01 times the number of images on training-standardized features.
Also measure the latent correlation spectrum and spatial statistics. These measurements
can help explain differences but cannot substitute for measured generation quality.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 .venv/bin/python -I research/ar09_vae/learnability/latent_probe.py
```

### Occasional color steps

After the 10-minute averages became close, add a tail diagnostic before examining
the final sample array. For 8-pixel line segments at multiples of eight, select segments
where the RMS of the two neighboring one-pixel gradients (excluding the central step)
is below four RGB byte units. Count a coherent jump when the color difference across
the central step, averaged along the segment then converted to RGB RMS, is at least four
byte units. Pool both axes. Repeat four pixels to either side as a reference. Report
the excess percentage and its paired, image-clustered standard error from the difference
of the two ratio estimators. Natural edges also contribute. Compare with real images
and a positive control adding independent RGB offsets of standard deviation two byte
units per 8×8 block before clipping and rounding.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=10 .venv/bin/python -I research/ar09_vae/learnability/edges.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=10 .venv/bin/python -I research/ar09_vae/learnability/plot_edges.py
```

The second command writes `dev/ar09_vae/images/dit-seams.png`. It selects the 10th,
50th, 75th, 90th and 99th percentiles of excess jumps for 0022 among images with
at least 100 smooth segments in each group. Each column has a common class and noise
seed across VAEs. Different compositions and different counts of smooth segments are expected.

Run `.venv/bin/python -I research/ar09_vae/learnability/classes.py` for the
per-category nearest-center accuracy matrix and `dev/ar09_vae/images/dit-classes.png`.
The classifier is shared between the real validation set and all 24 sets of generated images.

### Actual latent distributions

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 .venv/bin/python -I research/ar09_vae/learnability/distributions.py
.venv/bin/python -I research/ar09_vae/learnability/plot_distributions.py
```

These CPU measurements cover every training view and use the exact BF16 tokens
presented to the DiT. Read per-channel moments and tail counts in the per-VAE
`distribution.json` files and the pooled PNG in `dev/ar09_vae/images/dit-distributions.png`.

## Five-minute evaluation in later VAE rounds

The five-minute and final generation rankings agreed for the [first comparison](../../../reports/vaes/ar09_generation.md).
For changes related to learnability, benchmark the same 15,136 updates as that first measurement
(2,906,112 examples) and record actual elapsed seconds. The training time is about five minutes
on one 5090. The number of updates is fixed across GPUs and cohorts. Preserve the 1,000-step
warmup and constant peak LR of the full experiment's first segment, without an early decay.
Latent caching and sampling remain outside the training clock. The check is independent
of the VAE training budget. On machines with different hardware it can take longer or shorter.

First prepare the Imagenette data as above. The existing launcher accepts either a whole
round or comma-separated run IDs via the environment. It evaluates each requested model
on the same GPU after its regular Axis benchmark, skipping this step during VAE smokes.
It also prepares the shared Inception reference once. With the variable unset the VAE
round works as before.

```bash
AR09_LEARNABILITY=1 research/infra/start_round.sh ar09_vae 0044 0045 0046 0047
AR09_LEARNABILITY=0044,0047 research/infra/start_round.sh ar09_vae 0044 0045 0046 0047
```

These are alternative launch examples for fresh experiments. For completed checkpoints
use the standalone evaluator instead. One to four models run independently on GPU slots
0 through 3. Use `initial8` for the calibrated 8×8 local initialization, or `flux2` to
repeat the official reference. The standalone smoke uses 256 updates and 80 samples.

```bash
bash research/ar09_vae/learnability/quick.sh --smoke flux2 initial8 0036 0043
bash research/ar09_vae/learnability/quick.sh flux2 initial8 0036 0043
bash research/ar09_vae/learnability/quick.sh 0044 0045 0046 0047
.venv/bin/python -I research/ar09_vae/learnability/quick_report.py 0044 0045 0046 0047
OMP_NUM_THREADS=8 .venv/bin/python -I research/ar09_vae/learnability/quick_report.py --compare-to initial8 0044 0045 0046 0047
.venv/bin/python -I scripts/analysis/ar09_vae/results.py
```

The check reuses the full DiT training step, EMA and sampler and verifies the initial weight
hash and final training draw against the full baseline when available. `quick_report.py`
also verifies matched steps, sample count and random draws across models. It can read the first
point from existing complete curves. Per-model outputs are in
`outputs/research/ar09_vae/learnability/quick/`, comparison PNGs in
`dev/ar09_vae/images/dit-5min/`. Cached latents and quick scores are checked against
the weights and training manifest. The CSV in `outputs/analysis/ar09_vae/results_30min.csv`
prefers the original five-minute reference in case of a fresh repeat.

Use `--compare-to` to quantify differences between close runs. This reuses the saved
features on CPU and checks that the 3,925 requested class labels agree in order. It
reports paired differences and standard errors for KID and nearest-center accuracy
with fixed class counts. These errors describe sampling at a given checkpoint.
They exclude variation from retraining, changing datasets and changing the sampler.

### Generation with alternative decoders

Use `decoder_check.py` to hold fixed an existing FLUX.2 generation run, then change
only the decoding weights. The evaluator reverses the original FLUX.2 patchwise
normalization before decoding the raw codes. For the official small decoder, it
checks that the encoder and quantization weights exactly agree at bf16 precision.
The local initializations have different encoder weights. Their cross-decoding
scores measure compatibility with the original representation. For the primary
learnability result use a DiT trained on each encoder with the matching decoder.

```bash
.venv/bin/python -I research/ar09_vae/learnability/decoder_check.py flux2 --minute 5
.venv/bin/python -I research/ar09_vae/learnability/decoder_check.py flux2_small --minute 5
.venv/bin/python -I research/ar09_vae/learnability/decoder_check.py initial8 --minute 5
```

### Comparing both objectives

After a short evaluation, run the CPU checks on any saved caches. The scatter plot
uses the original five-minute points when available, plus all later checks.
The table shows up to 12 runs and always includes the FLUX.2 reference. Pass specific
run IDs to the plotting command to focus on a subset. See the latest PNG under
`dev/ar09_vae/images/dit-tradeoff-30min.png`.

With no run IDs the same command also draws
`dev/ar09_vae/images/dit-local-30min.png` once the two references and at least
four screened runs have measurements. Only models without DCT and trained
on the screened 4KLSDB sampler enter the local curve. Sort those by ascending
Axis patch_fid. At each new low generation FID, record the run in
`outputs/analysis/ar09_vae/frontier_30min.csv`. The table selects at most
ten of these points to keep the labels legible. Time sums the mean encoder
and decoder latencies on one image. This is a descriptive comparison of
observed scores. The curve includes small changes within training seed noise.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16
.venv/bin/python -I research/ar09_vae/learnability/latent_probe.py initial8 0036 0043
.venv/bin/python -I research/ar09_vae/learnability/distributions.py initial8 0036 0043
.venv/bin/python -I scripts/analysis/ar09_vae/generation.py
```

### Linear transfer across encoders

Fit a pointwise linear map plus bias from each VAE's standardized center-crop codes
to FLUX.2 codes on 9,469 training images. Report the held-out variance explained,
partitioning energy with successive 2×2 poolings. At each level use the mean squared
feature before pooling minus the mean squared feature after pooling. The final
component is the squared per-image spatial mean. These five orthogonal components
sum to the original energy. Measure class accuracy by sending the predicted codes
to the existing FLUX.2 ridge classifier, trained on original FLUX.2 codes. Compare
with a new classifier trained directly on the tested VAE. All maps and classifiers
are fitted on training center crops only. This experiment runs on CPU.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 .venv/bin/python -I research/ar09_vae/learnability/transfer.py flux2 initial8 0022 0031 0034 0036 0043 0044 0045 0046 0047
```

### Spatial relationships

Use 50 fixed center crops per Imagenette training class and a frozen CPU DINOv2-S
teacher at 224². For each of the 16×16 spatial grids, collect the cosine similarities
of the 32,640 distinct patch pairs and measure their Pearson correlation with the
teacher within each image. Average over the 500 images. Also compare with FLUX.2
and measure mean absolute excess over a margin of 0.25. The margin diagnostic is
inspired by the [VA-VAE paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Yao_Reconstruction_vs._Generation_Taming_Optimization_Dilemma_in_Latent_Diffusion_Models_CVPR_2025_paper.pdf).
AR09 uses standardized train codes for this diagnostic. The teacher input is
resized from the same 128² crop. Neither teacher enters the deployed VAE.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 .venv/bin/python -I research/ar09_vae/learnability/relations.py flux2 initial8 0022 0031 0034 0036 0043 0044 0045 0046 0047
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=20 .venv/bin/python -I scripts/analysis/ar09_vae/alignment_scale.py initial8 0044 0045
```

The second command is a separate loss calibration using eight 4KLSDB crops
at 256². For each image, compare the norm of the RGB L1 and VGG texture objective's
gradient to the gradient norm of each unweighted alignment loss. Record the
median ratio over the eight examples. The measurement uses the raw posterior
mean and the quantization projection's weights. It omits the discriminator.

### Repeating the 30-minute comparison

The original four-model benchmark is the default. To run an independent comparison
with different VAEs or another training seed, supply four distinct names and an
optional seed. The command keeps caches and the Inception reference shared. It
writes logs, metrics, weights and images in separate directories for those models
and seed, leaving the first comparison intact. Training initialization and draws
change with the training seed. Sampling continues to use seed 810 and the three
sensitivity checks use the same alternatives as the first experiment.

```bash
AR09_DIT_COMPARISON=flux2,0053,0054,0055 AR09_DIT_SEED=911 bash research/ar09_vae/learnability/run.sh
```

Look for subdirectories under `outputs/research/ar09_vae/learnability/comparisons/`
and `dev/ar09_vae/images/dit-comparisons/`. Set the same two variables when running
`analyze.py` on those checkpoints. Leave both unset for the first comparison
and for main-protocol five-minute evaluations.

### External KVAE reference

Use the model name `kvae` for the public Kandinsky KVAE-2D-3.0. Its source is
registered as `kvae_2d_3_0`. Use the same frozen posterior mode, training-set
standardization, class conditioning and sampler as for FLUX.2. The cache
identifies the model weights, configuration and static wrapper channel
statistics. The same optional comparison and seed settings support this model.
Its global attention and normalization are for comparison only. The original
paper uses [FD-CLIP from a 2B text-to-image system](https://arxiv.org/pdf/2611.36545#page=5)
and the numbers cannot be compared directly to these Inception FIDs.

```bash
.venv/bin/python -I scripts/setup/download_models.py --name kvae_2d_3_0
bash research/ar09_vae/learnability/quick.sh kvae
.venv/bin/python -I research/ar09_vae/learnability/quick_report.py --compare-to flux2 kvae 0063 0065
```

### Comparing with CLIP features

The [KVAE paper](https://arxiv.org/pdf/2611.36545#page=5) uses CLIP ViT-L/14 to
assess generation. For an additional view of our final checkpoints use the public
[OpenAI ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14)
image projection and the exact saved 128² RGB generations from the 30-minute
runs. No resampling is needed. The 3,925 reference images and per-class counts
are the same as for the Inception benchmark.

The CLIP calculation runs independently on CPU in float32. Use the checkpoint's
image processor at 224². Fit the sample mean and covariance of the unnormalized
768-dimensional projected vectors in float64. Report squared Fréchet distance,
plus the same distance after per-vector unit normalization as a sensitivity
check. Compute zero-shot accuracy by comparing each normalized image vector to
ten normalized text directions, one fixed English photo prompt per class. See
[the prompts and implementation](clip_eval.py). The feature cache verifies the
sample and model hashes and the exact label order. Generated-class differences
and paired standard errors use the first model as reference. Track the public
dataset, sample count and projection here separately from Kandinsky's 2B
prompt-conditioned benchmark. The absolute distances depend on these choices.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false
export AR09_DIT_COMPARISON=flux2,kvae,0075,0082 AR09_DIT_SEED=911
.venv/bin/python -I scripts/setup/download_models.py --name clip_large_14
check=research/ar09_vae/learnability/clip_eval.py
.venv/bin/python -I "$check" --smoke --extract real train
.venv/bin/python -I "$check" --extract real train
.venv/bin/python -I "$check" --extract flux2 kvae 0075 0082
.venv/bin/python -I "$check"
```

The extraction calls can be split by name across CPU workers. Real and
class-matched training features are shared across comparisons. The result is
`clip_large_14.json` in the selected comparison directory. The standard
five-minute hook and Axis benchmark are unchanged.

For the PNG summary run `.venv/bin/python -I research/ar09_vae/learnability/plot_clip.py`
in the same environment after scoring. It writes `dit-clip.png` next to
`dit-fid.png`. To check sensitivity to sampling, partition the paired
generations by requested class into 20 groups of 196 or 197 images. Hold
validation features fixed, omit one group at a time from each model and
recompute both distances. The difference between models is paired at each
omission. The report includes the range and the delete-group jackknife SE
using 19/20 times the sum of squared deviations from the mean difference
as the variance estimate. The groups overlap in the remaining images,
so the range illustrates sensitivity to omissions. A sign count does not
give 20 independent trials.

```bash
folds=research/ar09_vae/learnability/distance_stability.py
for model in flux2 kvae 0075 0082; do
    .venv/bin/python -I "$folds" --model "$model"
done
.venv/bin/python -I "$folds"
```

### Comparing DiT estimation errors with white noise

Use [denoising.py](denoising.py) to test whether the additive
[decoder sensitivity experiment](../../../reports/vaes/ar09_noise.md)
captures the spatial structure of errors from a trained generator. The
test is paired within each DiT comparison. It uses ten validation images
per class with fixed labels, image indices and Gaussian draws. Use the
original model weights and channel statistics of each DiT training run.
Check the latent cache weight hash. Encode, estimate velocity and decode
on CPU in fp32. This differs slightly from the bf16 generation pipeline.

For a standardized posterior mean $z$, perturb it to
$x_t=(1-t)z+t\epsilon$ with standard Gaussian noise and compute
$\hat z=x_t-t v_\theta(x_t,t,y)$ using one EMA forward at the
correct class. Use $t=0.10$ and $0.25$. Neither time is a prescribed
error magnitude. Report the resulting latent RMS in standardized units.
These are conditional clean-code estimates starting from actual images.
Free generation uses a different starting distribution and 24 Euler steps.

For each image, compare the clean decode with three alternatives.

1. Decode the estimated clean code.
2. Shuffle the 256 spatial cells of the estimation error, retaining the
   32 numbers within each cell together. This keeps channel statistics and
   the full set of error vectors while changing their location.
3. Draw an independent standard Gaussian tensor and match the full
   standardized error RMS per image. Keep the same Gaussian direction
   and permutation for each model and time.

All three versions add the error to the original code and use identical
inverse standardization. The script checks the RMS equality. The
[report](denoising_report.py) checks matching classes, indices, noise seed,
DiT hashes and original pixels, then verifies each 2× nearest-neighbor
preview tile against its underlying values. For each class, the PNG uses
the first sampled image. The defaults show an English springer and a
church. Per-image differences use one stratified sampling standard error
with equal class weights and fixed trained models. They do not measure
variation over training seeds. The seam ratio pools squared gradients.

Run with `AR09_DIT_COMPARISON` and `AR09_DIT_SEED` unset for the first
comparison. Use the environment shown below for the second. Pass
`--smoke` to both commands for one example per class at the lower time,
or `--minute 5` to use the first saved checkpoint.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=9
export AR09_DIT_COMPARISON=flux2,kvae,0075,0082 AR09_DIT_SEED=911
folder=research/ar09_vae/learnability
for model in flux2 kvae 0075 0082; do
    .venv/bin/python -I "$folder/denoising.py" "$model"
done
.venv/bin/python -I "$folder/denoising_report.py"
```

Look for the JSON summaries and preview tensors in the `denoise`
subdirectories of the comparison. PNGs go under the corresponding
`dev/ar09_vae/images` directory.

For the independent 15,136-update tests, run the same one-step noise
measurement with `--quick`. This selects the five-minute weights in
`learnability/quick` and verifies the VAE and dataset hashes. Every
model receives the same 100 validation photographs, label order and
noise. The two preview sheets use the same examples at both noise levels.

```bash
unset AR09_DIT_COMPARISON AR09_DIT_SEED
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
folder=research/ar09_vae/learnability
models=(flux2 kvae 0128 0129 0130 0131)
for model in "${models[@]}"; do
    .venv/bin/python -I "$folder/denoising.py" --quick "$model"
done
.venv/bin/python -I "$folder/denoising_report.py" --quick --models "${models[@]}"
```

### Pointwise channel weighting at fixed covariance

This diagnostic keeps each VAE frozen. It varies which directions carry
most of the signal power presented to the downstream DiT. Each transform
uses a single 32×32 matrix, independent of pixel location and image.
Undo it before applying the existing decoder. It has no effect on a
full-precision clean roundtrip.

Use the 37,876 cached training views of each VAE after the usual channel
standardization. Form the total covariance of the 32 channels and the
second moment of first differences between horizontal and vertical
neighbors. Use all real neighboring pairs, without padding. Whiten
the total covariance and diagonalize the difference matrix in this
basis. Sort by increasing mean squared difference. Take the first
16 directions as S and the last 16 as R. Mix each half with the
same orthonormal 16×16 Hadamard matrix.

- **Smooth** gives (3S + R, 3S − R) divided by √10.
- **Rough** gives (3R + S, 3R − S) divided by √10.

Both choices have unit variance in every output channel, zero
within-half off-diagonal covariance, and cross-half covariance
0.8 times the identity. Both have effective rank 32 / 1.64 by
squared trace over sum of squared eigenvalues. Compare these two
settings directly. The native control also differs in covariance,
rotation and rounding. The emphasis changes the effect of
isotropic diffusion noise after undoing the transform.

Fit moments in float64 using the original bf16 cache. Multiply by
the transform in fp32, then store the transformed training inputs
in bf16. Check the realized covariance, the maximum absolute mean,
and validation inversion error. Calibration estimates the effect of
rounding by transforming and inverting validation codes with the same
two conversions to bf16. No validation pixels or classes enter the fit.
Use the existing 15,136-update training loop, EMA weights and five-minute
image evaluation. Save separate results with the suffixes `smooth` and
`rough`. The two settings share the initial weights, conditional
labels, image and noise draws, sampler and frozen decoder.

```bash
folder=research/ar09_vae/learnability
models=(0130 0131)
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
    .venv/bin/python -I "$folder/spatial_basis.py" --check "${models[@]}"
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
    .venv/bin/python -I "$folder/spatial.py" 0131 smooth --cpu-check
bash "$folder/spatial.sh" --smoke "${models[@]}"
bash "$folder/spatial.sh" "${models[@]}"
```

### Fresh five-minute DiTs for short CPU continuations

The six endpoints of the [decoder penalty study](../../../reports/vaes/ar09_noise.md)
are training diagnostics starting at 0131. They have their own VAE
weight identities, caches and DiT output names. All continue for 1,024
CPU updates and use KL, L1 and VGG. The suffix P adds the gradient
penalty on noisy output. The independently trained DiTs use exactly
the ordinary five-minute protocol including a new channel calibration
on the full Imagenette training views for each model.

| Identifier | Teacher | Gram | Peaks |
|---|---:|---:|---:|
| lateRaw | 0.10 | 0.6 | 0 |
| lateWeak | 0.02 | 0.6 | 0 |
| lateRawP | 0.10 | 0.6 | 17.5622 |
| lateWeakP | 0.02 | 0.6 | 17.5622 |
| lateGram | 0.02 | 2.4 | 0 |
| lateGramP | 0.02 | 2.4 | 17.5622 |

The [loader](continuation.py) checks the source training run,
the original checkpoint digest and the pilot state dictionary digest
before the usual VAE cache checks. These temporary weights live
under `dev/ar09_vae/decoder_pilot`. Reproduce the corresponding
CPU condition before using this loader on another machine.
Only the four standard-texture models are needed for a matched
teacher × penalty comparison.

```bash
folder=research/ar09_vae/learnability
models=(lateRaw lateWeak lateRawP lateWeakP)
bash "$folder/quick.sh" --smoke "${models[@]}"
bash "$folder/quick.sh" "${models[@]}"
.venv/bin/python -I "$folder/quick_report.py" --compare-to 0131 "${models[@]}"
.venv/bin/python -I "$folder/quick_report.py" --compare-to lateRaw lateRawP
.venv/bin/python -I "$folder/quick_report.py" --compare-to lateWeak lateWeakP
```

### Extensions to the decoder penalty study

The table below gives names for additional training diagnostics.
Each has 1,024 CPU steps of batch four. A relative penalty keeps
the same forward value at a given perturbation and gives zero
first derivative in the direction of uniform rescaling.

| Identifier | Teacher | Gram | Loss | Weight |
|---|---:|---:|---|---:|
| lateLow | 0.02 | 0.6 | Peaks | 3.5124 |
| lateHalf | 0.02 | 0.6 | Peaks | 8.7811 |
| lateRatioHalf | 0.02 | 0.6 | Relative | 8.7811 |
| lateRatio | 0.02 | 0.6 | Relative | 17.5622 |
| lateRatioDouble | 0.02 | 0.6 | Relative | 35.1244 |
| lateGramRatio | 0.02 | 2.4 | Relative | 17.5622 |
| lateRawRatio | 0.10 | 0.6 | Relative | 17.5622 |
| lateFixed | Frozen encoder | 0.6 | None | 0 |
| lateFixedP | Frozen encoder | 0.6 | Peaks | 17.5622 |
| lateFixedRatio | Frozen encoder | 0.6 | Relative | 17.5622 |

For each retrained DiT, [late_detail.py](../../../scripts/analysis/ar09_vae/late_detail.py)
replays all 3,925 generations using their original CUDA seeds,
checks the boundary statistic against the original measure, and
compares high-frequency energy to Imagenette and the first model
in the list. The positional argument order in the report determines
that baseline. Keep the 640-draw CPU compatibility check separate.

For the three frozen encoders, [decoder_generation.py](../../../scripts/analysis/ar09_vae/decoder_generation.py)
compares all encoder tensors with 0131 before using the same pretrained
DiT. It checks hashes for the generated codes and denoiser and reports
paired KID and classification differences from both the original and
the ordinary decoder continuation. KL stays part of the computed loss.
With the encoder fixed, the KL and teacher terms have no effect on
decoder gradients.

```bash
folder=scripts/analysis/ar09_vae
models=(0131 lateFixed lateFixedP lateFixedRatio)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/decoder_generation.py" --check "${models[@]}"
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$i" .venv/bin/python -I "$folder/decoder_generation.py" "${models[i]}" &
done
wait
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$folder/decoder_generation.py" --report-only
```
