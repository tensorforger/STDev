# Autoresearch 09 — local RGB VAE

The user specified this phase on 2026-12-12. Minimize Axis 1k roundtrip patch_fid at 30 minutes per GPU.
The user authorized both 30 and 120 minutes per run on 2026-12-12 at 21:38 UTC.
Keep separate leaderboards, then compare 50M Steppe 2× upscalers
on the leading long-run latents and FLUX.2. See [log](log.md) for experiments.

## Budget and constraints

Four RTX 5090s, one independent run per GPU, no fixed round cap. Warm up before timing and reset weights
and optimizer state. Local checkpoints only. Every eligible VAE maps RGB to 32 channels at stride eight,
uses a stochastic posterior and a nonzero KL loss, and has bounded spatial support in both directions.
No image-wide statistics, wraparound or global attention. Frozen teachers may provide training targets only.
Use posterior means for inference. Time one decoder forward for pixel flow and document the sampling cost separately.

## Data and benchmark

Use the first 79 train_x4 shards of SingleBicycle/4KLSDB (at most 50,000 HR rows), center crop and area
resize to 1024 using scripts/data/download_flux2_sources.py. Cache RGB bytes for random crops.
Use the unchanged scripts/benchmarks/vae_roundtrip.py evaluator on axis_v1_1k_flux2_2x (1024 RGB,
bf16, PNG quantization, 16 native 256 patches per image). Record patch_fid, fid, PSNR, MSE, CIEDE2000,
batch-one latency and peak memory. Historical FLUX.2 full / small decoder patch_fid is 0.71 / 0.68.
No sampler or HFF on ordinary roundtrips. Reproduce the full reference here before comparing.

## Time allocation from round 29

On 2026-12-12 the user authorized a mixture of 30-minute and 120-minute
runs. They expect to ask for a large pretraining recipe in about ten
hours, around 07:40 UTC on December 13. Continue until asked to stop.
Use the shorter runs to test transfer to scratch models and the longer
runs to compare the strongest recipes with trained local conversions.
Train each budget from the stated starting weights. A 30-minute VAE
checkpoint is not a free warm start for a 120-minute VAE. Keep
intermediate samples separate from the formal two leaderboards.

For a 120-minute VAE run, use `SECONDS = 7200` in the run file and
`TRAINING_TIME_LIMIT=125m` for the launcher. Use the same smoke test
and benchmark, then `.venv/bin/python -I scripts/analysis/ar09_vae/results.py --minutes 120`.
Keep the five-minute DiT comparison fixed at the original 15,136 updates.

## Questions

1. Compare a local convolutional pyramid and Steppe shifted windows in a 2×2 encoder/decoder experiment.
   Test finer attention grids and a plain single-grid transformer if supported by results.
2. Compare GAN + LPIPS with pixel flow matching, including single-forward latency.
3. Test DINOv2 alignment and FLUX.2 supervision or initialization.
4. Iterate on architecture, objectives and optimization. Replicate close results. Check tile locality.
   Reconstruction scores alone cannot establish downstream learnability.

[BFL representation comparison](https://bfl.ai/techblog/representation-comparison/index.html)
motivates semantic regularization alongside perceptual compression. Its ImageNet rFID is a separate metric.
AR03 and AR08 inform fixed-time scheduling and local attention. See CONTEXT history 29 for the failure
of decoder-only localization.

## Protocol

Follow research/README.md. Freeze data, interface and benchmark before the first timed round.
Smoke first with `research/infra/start_round.sh ar09_vae 0000 0001 0002 0003 --smoke`, then omit
`--smoke` for training. Keep runs immutable, number sequentially, record parents and results every round.
Keep outputs under outputs/research/ar09_vae/run_NNNN and scratch under dev/ar09_vae.

## Reproduction on a fresh machine

From the repository root with .env configured, run the commands below. Allow ~160 GB for the
packed data plus temporary downloads. Staging may be on tmpfs with sufficient space. Keep the
staging directory available for the lifetime of the dataset because the shards are linked.

```bash
bash scripts/setup/bootstrap.sh flux2 ar09
source .venv/bin/activate
export TORCH_HOME="$PWD/models/torch" OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=1
hf download refine-axis/axis-v1_1k --repo-type dataset --include '*.jpg' --local-dir data/sources/axis-v1_1k
python -I scripts/data/cache_ar09.py --axis
python -I scripts/data/cache_ar09_axis.py
python -I scripts/benchmarks/vae_roundtrip.py --vae flux2 --speed
seq 0 9 | xargs -P10 -I@ python -I scripts/data/stream_ar09.py --rank @
python -I scripts/data/stream_ar09.py
python -I scripts/setup/preflight.py --group ar09 --group flux2 --data data/training/rgb_4klsdb_49k data/benchmarks/axis_v1_1k_flux2_2x
python -I research/ar09_vae/check_locality.py --random research/ar09_vae/runs/run_000{0,1,2,3}.py
```

The phase launcher sets the torch hub path via interface.py. Smoke checkpoints and 16-image evaluations live
under dev/ar09_vae. The metric tables use full-set runs only. To recheck a trained model use
`python -I research/ar09_vae/check_locality.py research/ar09_vae/runs/run_0000.py`.

The [local full-set reference](log.md#reference-axis-v1-1k-at-1024-px) reproduced FLUX.2 at
0.71503 patch_fid and 36.566 dB PSNR.

## Clarifications during the search

- The intended production VAE will combine the best architecture and training
  techniques. Measure initialization separately from architecture. Test the most
  effective fine-tuning changes on randomly initialized custom models and
  record which effects transfer. Compare learning curves, images per second,
  parameter allocation, clean reconstruction, noisy outputs and downstream
  modeling. Include longer scratch comparisons in the 120-minute runs.
  Production training is a later task.

- Learnability means general-purpose latent modeling. Steppe 2× is one downstream test. Keep
  diagnostics and eventual Steppe results scoped to the task measured. Future evaluation should
  include generative modeling from noise and other downstream models with matched latent scaling.
- Include the actual AR03 / production transformer block and a version with the Steppe two-path
  source encoder. Preserve strict locality in the adapted source branch.
- Investigate AR08 spatial axial RoPE, window size and padding logic, with no wraparound.
- Check decoder noise robustness against Qwen-Image 2.1 and FLUX.2 with both the AR04
  mean scale and per-channel errors. Include spatial color errors and isolate DC sensitivity.
- After inspecting the CPU grid the user prioritized avoiding periodic seams from latent errors.
  Default to fully learned models. Retain the original hard DCT path as a historical comparison
  and test smoother alternatives separately. Continue minimizing patch_fid and record both
  raw scores and the best eligible recommendation. A low clean patch_fid alone is insufficient
  to recommend a model with a visible noise grid.
- Use the user’s hypothesis that a more learnable latent space changes clean images
  through coherent local variation as a guide. Compare sensitivity in flat regions,
  response near edges and gradient-aligned displacement against FLUX.2. Also track the
  size and periodicity of the errors. Keep these exploratory diagnostics distinct from
  measured downstream learnability. High edge concentration alone is ambiguous.
- After round 11, run a separate [30-minute DiT comparison](learnability/README.md)
  with FLUX.2 full and three frozen AR09 VAEs. Score matched generations every five
  training minutes. Keep VAE training in 30-minute mode afterwards.

### Paired FLUX.2 initialization

Before the first local FLUX.2 fine-tune, calibrate the official full encoder and small decoder
on 16 center crops from the AR09 training data. The bootstrap group `flux2` includes the source.
This creates `data/training/ar09_flux2_calibration/moments.pt`. Initialization folds the
constants into trainable pointwise affine layers. Checkpoint loading uses an empty architecture
and needs neither the calibration file nor the external weights.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=24 \
  .venv/bin/python -I scripts/data/calibrate_ar09_flux2.py
.venv/bin/python -I scripts/analysis/ar09_vae/initial.py 8
```

For the full pretrained decoder add `--full` to the calibration command. This stores
its separate calibration in `moments_full.pt`. The optional second command measures a zero-update reference on Axis. Pass 4, 8, 16 or 32
as the side of each local attention window in latent cells. Both encoder and decoder start
from the pretrained convolutions. Neither path retains any GroupNorm, BatchNorm or global attention.
The latent standardization used in the FLUX.2 wrapper is omitted. Raw posterior means pass
straight through the locally initialized post-quantization convolution.

### Five-minute learnability check

After the first 30-minute DiT comparison, the user requested a short generation
benchmark when testing changes related to learnability. Use the same first 15,136
updates as the five-minute point in the full learning curves, with identical data,
initialization, warmup, sample draws, EMA and sampler. Compare with FLUX.2 full at
116.52 generation FID and 61.58% nearest-center class accuracy. Treat it as a
screen for representation changes. The longer DiT check and eventual Steppe run
remain separate. No change to the 30-minute VAE training budget or Axis benchmark.

### Training sampler control after round 14

An [overlap audit](../../reports/vaes/ar09_vae.md#data-audit-2026-12-12) found
seven near-identical photos in 4KLSDB and Axis. The first 56 timed runs used the
original uniform sampler. Starting with 0056, a per-run sampler redraws indices
24680, 26573, 28922, 33187, 34421, 42983 and 49510 using a second random stream.
It retains the 49,691-row data cache, and the original stream still generates
every normal draw and crop coordinate. There are 49,684 eligible rows. Keep
the original 1,000-image Axis leaderboard and measure the 993-image sensitivity
check separately. All earlier run files remain reproducible with their original data.

### KVAE-2D-3.0 follow-up

The user pointed to [KVAE-3.0, sections 3.1–3.3](https://arxiv.org/pdf/2611.36545#page=3)
during round 19. The [previous Axis result](../../reports/vaes/kvae_2d_3_0_roundtrip.md)
covers the released tokenizer's roundtrip behavior. Measure the released model
as an external reference under the AR09 DiT protocol too. Its global layers
exclude it from the candidate leaderboard.

Use DINOv2-B/14 with RGB normalized to ImageNet conventions after resizing the
same training crop to 224². Fit a separate time-conditioned transformer to
predict the 16×16 teacher patch directions from 2×2 patches of noisy posterior
samples. Use channel batch statistics **only** on the training-only probe
branch. The VAE reconstruction takes the same stochastic code without that
normalization or interpolation noise. Gradients from negative patch cosine
update both the probe and encoder. No velocity loss enters the VAE training.
Discard the probe and teacher at inference. Compare the paper's alignment
weight of 1.5 with lower weights, no interpolation noise and direct FLUX.2
supervision. Preserve KL and the 30-minute timer including all probe updates.
Try a separate encoder freeze with larger crops if warranted. The reference
method trains from scratch for 600k joint steps. These experiments test its
components under the AR09 budget.

The `ar09` group includes both new sources. For an existing installation use

```bash
.venv/bin/python -I scripts/setup/download_models.py --name kvae_2d_3_0 dinov2_base
.venv/bin/python -I scripts/benchmarks/vae_roundtrip.py --vae kvae_image_3_0 --name kvae --speed
bash research/ar09_vae/learnability/quick.sh --smoke kvae
bash research/ar09_vae/learnability/quick.sh kvae
```

Local KVAE initialization is a separate experiment. Calibrate all 52 group
layers on the same 16 training crops used for FLUX.2 with
`CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/data/calibrate_ar09_flux2.py --kvae`.
The calibration is kept under `data/training/ar09_kvae_calibration/`.

### Local mapping for a training-only teacher

Fit four fixed maps from KVAE-2D-3.0 raw posterior means into the raw FLUX.2
space on 128 training crops. Use 32 held-out training crops to measure both
latent fit and decoded RGB. The crops are 256² and avoid the seven excluded
rows. The fit writes `data/training/ar09_flux2_calibration/kvae_to_flux2.pt`.
The teacher and map are absent from the exported student.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 \
  .venv/bin/python -I scripts/data/calibrate_ar09_teacher.py
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 \
  .venv/bin/python -I scripts/analysis/ar09_vae/teacher_mapping.py
```

### Partial KVAE alignment

For run 0135 fit the projection on the same 128 training crops used
for the teacher maps. Whiten raw KVAE posterior means and order the
directions by the variance explained by a linear prediction from each
local 8×8 RGB tile. Fit no labels or Axis statistics. The last 16
directions of the `pixels` matrix supervise student channels 0 through
15. The other student channels have no teacher target. The VAE
uses the ordinary 32-channel posterior for sampling, KL and decoding.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=14 \
  .venv/bin/python -I scripts/data/calibrate_ar09_subspace.py
```

The training file is `data/training/ar09_kvae_calibration/subspace.pt`.
The separate analysis file `outputs/analysis/ar09_vae/subspace.pt`
includes 32 additional crops for checking the fit.

### Downstream 2× comparison

Use the [matched Steppe protocol](steppe/README.md) for the leading
120-minute VAEs and a fresh FLUX.2 full reference. Keep its 2× numbers
separate from VAE roundtrip scores and the Imagenette DiT screen.

## December 13 follow-up on frozen encoders

On 2026-12-13 the project owner permitted a global encoder and prioritized
decoder locality and latency for inference. They requested about an hour
for a four-way test of a frozen original KVAE-2D-3.0 or a frozen 0133
encoder with a fresh 10M or 30M WiT decoder. Keep these tests separate
from the first 35 rounds. In particular 0133 already received two hours
of training. The global encoder variants do not satisfy the original
two-direction locality constraint. All four decoders remain strictly local.

Use raw posterior means from entire 1024² images before 256² crop
selection, preserving the full input context of the original encoder
and 64-pixel window phase. Use the same first 8,192 distinct 4KLSDB
training rows for both encoders. All precede the excluded overlap rows.
The encoders retain their original distributions. The loss includes
1e−4 times mean KL, which is constant with respect to the decoder.
Train on the posterior means used in both downstream tasks, to avoid
changing the training perturbation with the encoder. No teacher,
GAN, DCT or latent jitter. VGG, Gram 0.6, L1, AdamW at 3e−4,
batch 16, 400-step warmup and the same 30-minute schedule as 0123.

Prepare the posterior caches once, outside the decoder timer. On this
host each of four concurrent workers can claim any unfinished shard.
The final pass assembles the manifests. The cross-check against the
0133 Steppe training cache is optional when that cache is absent.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
script=scripts/data/cache_ar09_frozen.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$script" --check
for rank in 0 1 2 3
do
  CUDA_VISIBLE_DEVICES=$rank .venv/bin/python -I "$script" --rank "$rank" &
done
wait
.venv/bin/python -I "$script" --finish
export AR09_LEARNABILITY=0 TRAINING_TIME_LIMIT=35m
bash research/infra/start_round.sh ar09_vae 0140 0141 0142 0143 --smoke
bash research/infra/start_round.sh ar09_vae 0140 0141 0142 0143
```

All four runs use the unchanged Axis v1 1k benchmark. Evaluate
downstream quality with the already-trained models in the correct
latent coordinates. No new DiT or Steppe training in this follow-up.

### Replaying the frozen-encoder tests

Use `scripts/analysis/ar09_vae/` for the following commands. The
five-minute DiTs are the original EMA checkpoints. The 30-minute
KVAE DiT belongs to the seed 911 comparison. The only compatible
120-minute Steppe checkpoint in this test is 0133. Its predictions
are regenerated in the original order in batches of eight. Each rank
handles a disjoint set of batches. The scripts also work on one GPU
with the default single rank. Keep the saved code cache separate from
the AR09 training data.

```bash
a=scripts/analysis/ar09_vae
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
run_ar09_python() { .venv/bin/python -I "$@"; }
for parent in kvae 0133
do
  CUDA_VISIBLE_DEVICES="" run_ar09_python "$a/frozen_curve.py" "$parent" --prepare
done
for name in 0140 0141 0142 0143
do
  for minute in 10 20 30
  do
    CUDA_VISIBLE_DEVICES="" run_ar09_python "$a/frozen_curve.py" "$name" --minute "$minute"
  done
  run_ar09_python "$a/frozen_locality.py" "$name"
  run_ar09_python "$a/noise.py" "$name" --batch 4
done
for parent in kvae 0133
do
  run_ar09_python "$a/frozen_context.py" "$parent"
  run_ar09_python "$a/frozen_generation.py" "$parent" 5
  run_ar09_python "$a/frozen_generation.py" "$parent" 5 --report
done
run_ar09_python "$a/frozen_generation.py" kvae 30
run_ar09_python "$a/frozen_generation.py" kvae 30 --report
run_ar09_python "$a/steppe_codes.py" 0133 smoke
run_ar09_python "$a/steppe_codes.py" 0133 create
run_ar09_python "$a/steppe_codes.py" 0133 replay
run_ar09_python "$a/steppe_codes.py" 0133 finish
for name in 0133 0141 0143
do
  run_ar09_python "$a/frozen_steppe.py" "$name"
done
for name in 0141 0143
do
  run_ar09_python "$a/frozen_steppe.py" "$name" --score
done
run_ar09_python "$a/frozen_panels.py" roundtrip generation steppe
run_ar09_python "$a/results.py" --frozen
run_ar09_python "$a/frozen_summary.py" axis curves steppe
```

For the normalization diagnostic, run `frozen_normalization.py prepare`
after preparing the **CPU** KVAE control with `frozen_curve.py`. Use
`frozen_normalization.py encoder`, then pass each of `0140` and `0142`
as the argument. Each original is paired with the previous photo's
128-pixel outer frame, keeping the inner 768² intact. The saved
prediction and intervention tensors are reproducible from the models
and the 4KLSDB and Axis inputs. Use `patch_effect.py --extract --retime`
on the four new runs and `patch_effect.py 0133 0140 0141 0142 0143`
for paired roundtrip uncertainty after preparing the reference features
as in the main study. Then use `frozen_summary.py replay`.

For the supplementary unfreezing probe, use `frozen_adaptation.py 0140`
and `frozen_adaptation.py 0141`, each with and without `--joint`. Test
all four with `--smoke` before the full diagnostic. Compare using
`frozen_summary.py adapt`. These short continuations stay separate
from the four original checkpoints and both research leaderboards.

For each of 0140 and 0141, run `frozen_adaptation_axis.py` with
the run number followed by `decoder` or `joint`. This evaluates the
corresponding 256-update checkpoint with the same Axis protocol.
The output stays in the corresponding probe directory.

After calculating the 30-minute summary and normalization results,
run `frozen_plot.py` for `training.png` and `normalization.png` in
`dev/ar09_vae/images/frozen-decoders/`.

## Continuing the 0133 encoder and 0141 WiT decoder

On 2026-12-13 the owner authorized four parallel one-hour continuations.
These use the exact 0141 stack, including the local encoder inherited
from 0133. Keep this continuation budget separate from both joint
leaderboards and the 30-minute frozen decoder comparison. Checkpoints
stay local. Reproduce the original 0133 and 0141 weights, the 20k
4KLSDB 0133 HR/LR cache and the 120-minute 0133 Steppe weights first.

Prepare the three teaching sets before training. Each uses the same
4,096 distinct 4KLSDB images, disjoint from Axis and the 24 photos
used to monitor this continuation. Clean codes, channels perturbed
with Gaussian noise, and codes partially denoised by the trained
0133 Steppe all have matching RGB targets from the original 0133
decoder. Noise energy matches the observed post-denoising change
in each channel of each image. The low-resolution condition comes
from the same photograph. See
[cache_ar09_responses.py](../../scripts/data/cache_ar09_responses.py).

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
cache=scripts/data/cache_ar09_responses.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$cache" --check
jobs=()
for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$rank .venv/bin/python -I "$cache" --world 4 --rank "$rank" &
    jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job" || exit 1; done
.venv/bin/python -I "$cache" --finish
```

The cache takes about 44 GiB of extra local disk. The launcher
synchronizes elapsed time after every eight updates via CPU Gloo.
No gradients or model state are shared. Use a fresh path for each
new quartet. Benchmark each checkpoint with the original Axis suite.

```bash
export TRAINING_TIME_LIMIT=67m AR09_LEARNABILITY=0 GLOO_SOCKET_IFNAME=lo
mkdir -p dev/ar09_vae
export AR09_TIME_GROUP="$(mktemp -d "$PWD/dev/ar09_vae/time37.XXXXXXX")/clock"
bash research/infra/start_round.sh ar09_vae 0144 0145 0146 0147 --smoke
bash research/infra/start_round.sh ar09_vae 0144 0145 0146 0147
```

Run `.venv/bin/python -I scripts/analysis/ar09_vae/response_controls.py`
with each minute (20, 40, 60). The script checks exact 0141 ancestry,
the groups of parameters that changed and, at 60 minutes, matched
update counts and initialization. For the FP32 CPU trajectory run
`response_trajectory.py 0141 60` for the starting weights, then
`response_trajectory.py NAME MINUTE` for each continuation and
checkpoint. Use `results.py --minutes 60` for the separate CSV.

### Replaying the continuation diagnostics

Reuse the round 36 caches and reference runs. From the repository
root, `analysis=scripts/analysis/ar09_vae`. Run each Python entry
point with `.venv/bin/python -I`. Select the card using
`CUDA_VISIBLE_DEVICES` and use a separate CPU process where noted.
Keep the original 0133 VAE, Steppe and DiT weights and the full
1,000-image Steppe prediction cache. The test scripts check their
identities. The diagnostic outputs go to
`outputs/analysis/ar09_vae/responses/`. Put temporary arrays in
`dev/ar09_vae/responses/` and visualization PNGs in
`dev/ar09_vae/images/responses/`.

For the noise comparison, run `response_perturb.py prepare` on CPU,
then `response_directions.py` on CPU before discarding the training
cache. It rechecks every file digest and all 131,072 paired channel
norms. Run `response_perturb.py teacher --smoke` and then omit
`--smoke`. After the teacher outputs have been prepared, evaluate
with `response_perturb.py NAME` for 0133, 0141 and 0144–0147.
Run `response_locality.py NAME` for the same WiT decoders. This
uses the original 128 fixed Axis indices and freshly simulated
four-step edits on those images. Keep these shared-code tests
separate from `noise.py NAME --batch 4`, which uses each VAE's own
codes with the usual 4KLSDB calibration.

For roundtrip scores, run `patch_effect.py --extract --retime NAME`
on GPU for each new checkpoint, then `patch_effect.py 0141 0144
0145 0146 0147` on CPU. For Steppe, check the frozen control with
`response_axis.py 0144 old_encoder old_decoder steppe conditioned
--smoke`. Run `response_axis.py NAME steppe` for all four candidates.
The fixed input is the original 0133 Steppe prediction. For 0145–0147
also run `response_axis.py NAME conditioned old_encoder old_decoder`.
This recomputes 2× predictions using the changed low-resolution
condition, the original 0133 training moments and the same Steppe
checkpoint and seed. The two crossed roundtrips reuse the standard
Axis evaluator. Compare changes in Steppe patch_fid with
`response_axis.py NAME steppe --score` and, for the three changed
encoders, `response_axis.py NAME conditioned --score`. Run
`response_summary.py all` on CPU after the measurements.

Use the five-minute DiT test from
[learnability](learnability/README.md) for all changed encoders.
Smoke with `bash research/ar09_vae/learnability/quick.sh --smoke
0145 0146 0147` and then omit `--smoke`. Use the original 0133
DiT as the matched training result for the unchanged encoders
after verifying exact parameter equality. The following commands
reuse its predictions on all six decoders. The first step checks
the stored latent and image hashes against round 36.

```bash
analysis=scripts/analysis/ar09_vae
.venv/bin/python -I "$analysis/response_generation.py" prepare
.venv/bin/python -I "$analysis/response_generation.py" all
.venv/bin/python -I "$analysis/response_generation.py" stages
.venv/bin/python -I "$analysis/response_swap.py" 0141 all --device cuda
.venv/bin/python -I "$analysis/response_semantics.py" --smoke
.venv/bin/python -I "$analysis/response_semantics.py"
for source in 0145 0146 0147; do
    .venv/bin/python -I "$analysis/response_matrix.py" "$source"
done
```

For the CPU analyses, use `response_generation.py all --report`,
`response_spectrum.py all`, `response_matrix.py report`,
`response_semantics.py --report` and `response_swap.py 0141 report
--device cuda`. Here `--device` chooses the measured results to read.
The optional `--device cpu` comparison of the RGB swaps is stored
separately. Run `response_plot.py all`, `response_panels.py swap`
and `response_panels.py generation` for the PNG figures.

For a closer look at *where* the detail changes, run
`response_swap.py 0141 regions --device cuda`. Run
`response_swap.py NAME extended --device cuda` for the four new
decoders, then `response_swap.py NAME report --device cuda` on CPU.
The latter reads the CUDA measurements. Run `response_detail.py`
after all five decoders have the same set of interventions.
Use `response_panels.py swap --name NAME --device cuda` to see one.

Check the posterior after updating a mean-based model. A trainable
log variance with KL as its only direct gradient can make native
sampling unusable. For this continuation only, test substituting the
last 32 outputs of the original 0133 encoder projection. The scripts
operate on private model copies and never write model weights.

```bash
analysis=scripts/analysis/ar09_vae
for diagnostic in posterior variance; do
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/response_$diagnostic.py"
done
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/response_panels.py" posterior
for name in 0144 0145 0146 0147; do
    .venv/bin/python -I "$analysis/response_sampling.py" "$name" --smoke
    .venv/bin/python -I "$analysis/response_sampling.py" "$name"
done
```

The first loop uses 24 center crops in CPU FP32. The second runs
the Axis v1 1k evaluator with one sampled posterior per image on GPU,
checks each mean PSNR against the official run and records the
paired PSNR with the native posterior. Use
`response_panels.py axis`, `response_panels.py steppe` and
`response_panels.py edits` on CPU for the fixed comparisons.
For the encoder statistics run both `latent_probe.py` and
`distributions.py` from the learnability directory with
`0145 0146 0147` as arguments, after caching the DiT inputs.

The CPU noise illustrations use exactly the same photo and level
settings as the previous grids. Run from the repository root.

```bash
(
export CUDA_VISIBLE_DEVICES=""
grid=scripts/analysis/ar09_vae/noise_grid.py
models=(flux2 0133 0141 0144 0145 0146 0147)
for tag in round37 round37strong; do
    levels=(0 2 5 10)
    if [[ $tag == round37strong ]]; then levels=(0 10 20 50); fi
    for name in "${models[@]}"; do
        .venv/bin/python -I "$grid" --model "$name" --tag "$tag" --levels "${levels[@]}"
    done
    .venv/bin/python -I "$grid" --tag "$tag" --levels "${levels[@]}" \
        --rows "${models[@]}" --detail-only --errors
    grid_source="outputs/analysis/ar09_vae/noise/axis_0350_cpu/$tag"
    cp "${grid_source}/axis-0350-channel-detail.png" "dev/ar09_vae/images/$tag-detail.png"
    cp "${grid_source}/axis-0350-errors-8x.png" "dev/ar09_vae/images/$tag-errors-8x.png"
done
)
```

The [round 37 report](../../reports/vaes/ar09_responses.md) describes
the separate reconstruction, downstream and stochastic tests.

After both sampling checks, `response_checkpoint.py` on CPU saves
the optional local `model_restored_variance.pt` for 0145–0147 next
to each `model.pt`. It verifies every parameter and reloads the copy
strictly. The default run loader continues to use the original file.
For the sampled version use the run's `build()` and load the
separately named state dict with `weights_only=True`. The two
variants produce the same posterior means.

To isolate why switching the 512² encoder changes Steppe quality,
replay each of the three changed conditions from the existing
`conditioned` evaluation. Each replay keeps all eight-photo batches
intact. Split the main replay command across ranks with
`--rank R --ranks N` if desired. Per-image prediction MSE and all
158 stored raw predictions must replay exactly. The new decoders
consume identical predictions within each row. This builds the
20-cell downstream comparison. For roundtrips, include every
off-diagonal pairing as well. The 0133 and paired measurements
are already available from the earlier steps.

```bash
analysis=scripts/analysis/ar09_vae
steppe="$analysis/response_condition.py"
.venv/bin/python -I "$analysis/response_axis.py" 0144 frozen_decoder --smoke
for encoder in 0147 0145 0146; do
    .venv/bin/python -I "$steppe" replay --source "$encoder" --smoke
    .venv/bin/python -I "$steppe" replay --source "$encoder"
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$steppe" seal --source "$encoder"
    .venv/bin/python -I "$steppe" render --source "$encoder" --smoke
    for decoder in 0133 0144 0145 0146 0147; do
        if [[ "$encoder" == "$decoder" ]]; then continue; fi
        .venv/bin/python -I "$steppe" render --source "$encoder" --name "$decoder"
        CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$steppe" scores --source "$encoder" --name "$decoder"
    done
    modes=(frozen_decoder)
    for decoder in 0145 0146 0147; do
        if [[ "$encoder" != "$decoder" ]]; then modes+=("decoder_$decoder"); fi
    done
    .venv/bin/python -I "$analysis/response_axis.py" "$encoder" "${modes[@]}"
done
.venv/bin/python -I "$analysis/response_sampling.py" 0146 --frozen-decoder --smoke
.venv/bin/python -I "$analysis/response_sampling.py" 0146 --frozen-decoder
(
export CUDA_VISIBLE_DEVICES=""
.venv/bin/python -I "$analysis/response_panels.py" paired
.venv/bin/python -I "$analysis/response_transfer.py"
.venv/bin/python -I "$analysis/response_overlap.py"
.venv/bin/python -I "$analysis/results.py" --minutes 60
.venv/bin/python -I "$analysis/response_overview.py"
)
```

The overview uses the original four pairs. The separate Steppe
and reconstruction matrices include all crossed combinations. Use the independent
fixed-code generation matrix to judge what changes for an
Imagenette class-conditional DiT sample.

## Frozen encoder distillation from round 38

On 2026-12-13 the owner requested several more rounds on decoder
distillation, covering decoded RGB, internal representations and
a narrow version of the original KVAE compared with several WiT
scales. Include a very shallow preview model. Keep the 0133
encoder and posterior fixed. Retain the full 0133 decoder as the
quality reference. No public artifacts or uploads.

Use 30 minutes per arm, separate comparisons for scratch decoders
and continuations. Preserve the joint VAE leaderboard. A decoder
receives the original 32-channel 0133 posterior at stride eight.
The existing encoder and its KL calibration are unchanged. Score
Axis reconstruction and repeat the two downstream tests with
identical 0133 predictions. Use DiT samples as an independent test
of whether learning to render predictions from Steppe generalizes.

### Teaching data and fixed predictions

Use the [4KLSDB teaching cache](../../scripts/data/cache_ar09_distillation.py)
with the existing HR and LR Steppe training maps, 0133 VAE and the
120-minute 0133 Steppe. Cache 2,048 training images, each in two
versions. The clean version uses the original posterior mean. The
generated version uses the original LR condition and an independent
30-step trajectory per example (shift 2, temperature 1, fresh seed
148038 + batch offset). Use full frames for the teacher's predictions.
None of the Axis predictions are training inputs. The temporary
cache takes about 58 GiB. If staging on tmpfs, symlink the directory
under `data/training/ar09_distill_0133` before calibration.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
cache=scripts/data/cache_ar09_distillation.py
analysis=scripts/analysis/ar09_vae
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$cache" calibrate
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$cache" check
jobs=()
for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$rank .venv/bin/python -I "$cache" build --rank "$rank" --world 4 &
    jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job" || exit 1; done
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$cache" seal
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/distill_audit.py"
```

The cache includes three pointwise PCA projections learned from
32 training photographs. Take the last block of 0133 before each
upsample, standardize channels, project onto the leading 96, 48
and 24 components, whiten, round to signed bytes at 24 levels per
standard deviation and clip to ±127. Only feature supervision
loads these arrays. The readouts are training-only parameters.

### First four decoder continuations

Use a fresh Gloo file for the matched comparison. The four processes
share time only. Set `AR09_LEARNABILITY=0` since the encoder is fixed
and downstream weights can be reused. For scratch size comparisons
run the same commands with the corresponding run numbers and unset
`AR09_TIME_GROUP` so each GPU can use its full budget independently.

```bash
export AR09_LEARNABILITY=0 TRAINING_TIME_LIMIT=36m GLOO_SOCKET_IFNAME=lo
mkdir -p dev/ar09_vae
export AR09_TIME_GROUP="$(mktemp -d "$PWD/dev/ar09_vae/time38.XXXXXXX")/clock"
bash research/infra/start_round.sh ar09_vae 0148 0149 0150 0151 --smoke
bash research/infra/start_round.sh ar09_vae 0148 0149 0150 0151
unset AR09_TIME_GROUP
analysis=scripts/analysis/ar09_vae
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/distill_audit.py" --training 148
.venv/bin/python -I "$analysis/distill_eval.py" --cache --smoke 0144
.venv/bin/python -I "$analysis/distill_eval.py" 0148 0149 0150 0151
.venv/bin/python -I research/ar09_vae/check_locality.py research/ar09_vae/runs/run_01{48,49,50,51}.py
```

Reuse the [verified 0133 Steppe predictions](../../scripts/analysis/ar09_vae/steppe_codes.py)
and the existing five-minute 0133 DiT and its training moments.
The evaluation recreates the same 3,925 generations, verifies their
hash, checks every encoder parameter and compares 64 real encodes
bit for bit. Run the four post-training evaluations on separate
GPUs when available. `--cache` is needed just once per machine.

### Diagnostic checks for distillation

After `distill_eval.py --cache`, these commands reproduce the smaller
checks separately from the benchmark. Use all commands from repository
root. Create preview and perturbation controls on the original 0133
first, then reuse the same files for the new decoders. Leave CUDA
enabled for the preview and response checks. Allow an extra 9 GiB
for the two temporary reference caches.

```bash
analysis=scripts/analysis/ar09_vae
models=(0148 0149 0150 0151)
.venv/bin/python -I "$analysis/distill_preview.py" --cache --smoke
.venv/bin/python -I "$analysis/distill_preview.py" --cache
.venv/bin/python -I "$analysis/distill_preview.py" 0133 0144 "${models[@]}"
.venv/bin/python -I "$analysis/distill_response.py" --cache --smoke
.venv/bin/python -I "$analysis/distill_response.py" --cache
.venv/bin/python -I "$analysis/distill_response.py" 0144 "${models[@]}"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/distill_linear.py" fit
.venv/bin/python -I "$analysis/distill_linear.py" evaluate
```

The linear controls solve a separate least-squares problem using only
4KLSDB codes and corresponding teacher output. This diagnostic is outside
the timed runs. The preview evaluator verifies that the final x₀ in
each batch matches the original 30-step prediction exactly. Reproduce
the stored round 37 edit metadata before the response check.

The CPU tools use FP32 weights for activation and convergence
measurements. The analytic operation counts use the meta device and
include convolution and linear multiply-adds only. Run the internal
probe on decoders with corresponding feature stages. The training-only
heads are absent at inference. The diagnostic fits a fresh ridge map
for every decoder and resolution. A separate seed selects one random
location per spatial stratum, matching positions between student and
teacher without selecting a single subpixel phase.

```bash
(
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
analysis=scripts/analysis/ar09_vae
models=(0148 0149 0150 0151)
.venv/bin/python -I "$analysis/distill_probe.py" --prepare 0144 0141 "${models[@]}"
.venv/bin/python -I "$analysis/distill_cost.py" 0133 0144 0143 0152 0153 0154 0155
.venv/bin/python -I "$analysis/distill_curve.py" --stage half "${models[@]}"
.venv/bin/python -I "$analysis/distill_curve.py" 0144 0141 "${models[@]}"
.venv/bin/python -I "$analysis/distill_summary.py" --detail 0144 0141 0143 "${models[@]}"
.venv/bin/python -I "$analysis/distill_summary.py" --compare 0149 0144 0148 0150 0151
.venv/bin/python -I "$analysis/distill_summary.py"
.venv/bin/python -I "$analysis/distill_panels.py" round38 0133 0144 "${models[@]}"
)
```

The jackknife uses the original Axis patch features and the same
groups as round 37. The CSV and JSON ledgers are in
`outputs/analysis/ar09_vae/distill/`. Render PNGs under
`dev/ar09_vae/images/distill/`. Reuse the same calibration cache,
projection and reference predictions in subsequent rounds.

### Separate size and update rate from transfer

For round 39 train 0152–0155 from random decoder weights with
the 0133 encoder locked. Use 0148's clean teaching stream. Keep
the seed, batch size and targets the same across architectures.
Each GPU has a private 1,800 s budget and peak LR 0.0003. Store
decoder snapshots at 2,048 and 4,096 updates, at half time and
at completion. Compare the first two at constant LR and the
others at equal elapsed time. The CPU crop checks are diagnostic.
Use the final 1k benchmark for selection. The same procedure
applies to 0156–0159, changing the run numbers throughout.

```bash
export AR09_LEARNABILITY=0 TRAINING_TIME_LIMIT=36m
unset AR09_TIME_GROUP
analysis=scripts/analysis/ar09_vae
models=(0152 0153 0154 0155)
bash research/infra/start_round.sh ar09_vae "${models[@]}" --smoke
bash research/infra/start_round.sh ar09_vae "${models[@]}"
.venv/bin/python -I "$analysis/distill_eval.py" "${models[@]}"
.venv/bin/python -I research/ar09_vae/check_locality.py research/ar09_vae/runs/run_015{2,3,4,5}.py
.venv/bin/python -I "$analysis/distill_preview.py" "${models[@]}"
.venv/bin/python -I "$analysis/distill_response.py" "${models[@]}"
(
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
.venv/bin/python -I "$analysis/distill_audit.py" --training 152
for stage in update_2048 update_4096 half model; do
  .venv/bin/python -I "$analysis/distill_curve.py" --stage "$stage" "${models[@]}"
done
.venv/bin/python -I "$analysis/distill_probe.py" 0152 0153 0154
.venv/bin/python -I "$analysis/distill_summary.py" --detail "${models[@]}"
.venv/bin/python -I "$analysis/distill_summary.py" --compare 0152 0148 0153 0154 0155
.venv/bin/python -I "$analysis/distill_summary.py"
.venv/bin/python -I "$analysis/distill_panels.py" round39 0133 0148 "${models[@]}"
.venv/bin/python -I "$analysis/distill_live.py" round39 0133 0148 0154 0155 3 1
)
```

For the few-layer preview models also measure a smaller RGB head
derived from the same weights. Run these on a free GPU. The
`--check` option only needs CPU. It compares average pooling
against weight averaging before clipping on a 13 × 19 latent grid.

```bash
analysis=scripts/analysis/ar09_vae
.venv/bin/python -I "$analysis/distill_direct.py" --check 0155
.venv/bin/python -I "$analysis/distill_direct.py" --smoke 0155
.venv/bin/python -I "$analysis/distill_direct.py" 0155
```

The paired crop plot and the latent-resolution readouts run on
CPU after the feature targets are ready. Keep the same seed and
the calibrated 0133 projection. The first call on 0133 verifies
the sampled coordinates against all 96 principal components and
caches the teacher RGB and signed detail at those positions. Reuse
this local cache for WiT and the narrow KVAE.

```bash
(
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
analysis=scripts/analysis/ar09_vae
.venv/bin/python -I "$analysis/distill_learning.py" round39 0152 0153 0154 0155
.venv/bin/python -I "$analysis/distill_trunk.py" --smoke 0133
.venv/bin/python -I "$analysis/distill_trunk.py" 0133 0148 0151 0152 0153 0154
)
```

For round 40 run the internal readouts on 0156 and 0157. The
two progressive preview decoders 0158 and 0159 can both use
`distill_direct.py`. The latter folds 2× and applies the remaining
2× box filter after clipping. Use `distill_summary.py --compare
0152 0156 0157` for the WiT comparison and `--compare 0155 0158
0159` for the small models.

### Independent periodicity checks

The 24 fixed 4KLSDB examples in the historical noise test can
overlap decoder training. Recheck on the same 128 held-out Axis
images as the Steppe response diagnostic. Reuse the channel
scales, seed the new noise draw once and give every student the
same perturbed codes. Rebuild `distill_response.py --cache`
first if the temporary archive has been cleared. The illustrative
grid renders full frames in FP32 on CPU. The aggregate test uses
the standard bf16 decoder and checks the original outputs
exactly.

```bash
analysis=scripts/analysis/ar09_vae
.venv/bin/python -I "$analysis/distill_grid.py" --smoke 0133 0155
.venv/bin/python -I "$analysis/distill_grid.py" 0133 0148 0152 0153 0154 0155 0156 0157 0158 0159
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/distill_grid.py" --tag round39 --render 0 0133 0148 0152 0153 0154 0155
```

### Same initialization and timing for decoder losses

Round 41 continues 0148. All four initial outputs agree exactly
in CPU FP32. For 0162 and 0163 only the new full-resolution
residual branch is fresh, with a zero output projection. Use
the synchronized clock as in round 38.

```bash
export AR09_LEARNABILITY=0 TRAINING_TIME_LIMIT=36m GLOO_SOCKET_IFNAME=lo
export AR09_TIME_GROUP="$(mktemp -d "$PWD/dev/ar09_vae/time41.XXXXXXX")/clock"
models=(0160 0161 0162 0163)
bash research/infra/start_round.sh ar09_vae "${models[@]}" --smoke
bash research/infra/start_round.sh ar09_vae "${models[@]}"
unset AR09_TIME_GROUP
analysis=scripts/analysis/ar09_vae
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/distill_audit.py" --training 160
.venv/bin/python -I "$analysis/distill_eval.py" "${models[@]}"
.venv/bin/python -I research/ar09_vae/check_locality.py research/ar09_vae/runs/run_016{0,1,2,3}.py
.venv/bin/python -I "$analysis/distill_preview.py" "${models[@]}"
.venv/bin/python -I "$analysis/distill_response.py" "${models[@]}"
.venv/bin/python -I "$analysis/distill_grid.py" "${models[@]}"
```

For the matched RGB experiment, round 42 reuses 0141's seed,
widths, first 8,192 photographs, crop sequence, Gram 0.6 and
decay over the last half of training. Only the posterior means
are needed from the original 0133 maps. The additional cache
covers the same 8,192 examples, without generated samples. It
requires 108 GiB inside the first distillation cache. The GPU
step can be divided with `--rank 0 --world 4` through rank 3.
Seal after all workers exit.

```bash
cache=scripts/data/cache_ar09_matched.py
.venv/bin/python -I "$cache" size
.venv/bin/python -I "$cache" check
.venv/bin/python -I "$cache" build
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$cache" seal
```

Repeat round 41's commands with a fresh clock, models 0164,
0165, 0166 and 0167, and audit 164. The hidden arm maps
1,024 shards plus the photos. Some tmux sessions inherit a
1,024 descriptor soft limit. In that case run `ulimit -Sn 4096`
in the launch shell before smoke and training. The audit checks the
decoder initialization and first real crop batch against 0141.
It compares latent and RGB hashes at the first timed update
and after 32, 2,048 and 8,192 updates. The expected real and
teacher halves must match the two pure runs. The hidden loss
in 0167 starts at 0.04, stays there for the first quarter and
decays to zero over the second quarter. It has no test-time
parameters. Only the training decoder is optimized in the other
three arms. Compare the CPU diagnostic curves at half time and
completion. The fixed-update snapshot command for the scale
experiments does not apply to rounds 41 and 42.

For 0157, `distill_paths.py` swaps the latent input independently
at all three entry points on the same first 32 Axis cores as the
curve checks. Run after the final 0157 curve exists.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/ar09_vae/distill_paths.py 0157
```

### Testing depth without changing width

The final distillation round uses independent 30-minute clocks.
0168 adds the conditioning path to the continuation in 0160.
0170 inserts one 3×3 convolution in the four-layer preview 0159.
The two other runs compare against 0157. For 0171 use its first
two blocks, consume the same initialization draws for blocks
three and four, then build the identical upsampler. For 0169
append two residual blocks with zero-initialized output projections
and leave all other weights unchanged. Test all three with
width 384 and a 192/96 head, including the two conditioning sites.

```bash
export AR09_LEARNABILITY=0 TRAINING_TIME_LIMIT=36m
unset AR09_TIME_GROUP
analysis=scripts/analysis/ar09_vae
models=(0168 0169 0170 0171)
bash research/infra/start_round.sh ar09_vae "${models[@]}" --smoke
bash research/infra/start_round.sh ar09_vae "${models[@]}"
.venv/bin/python -I "$analysis/distill_eval.py" "${models[@]}"
.venv/bin/python -I research/ar09_vae/check_locality.py research/ar09_vae/runs/run_01{68,69,70,71}.py
.venv/bin/python -I "$analysis/distill_preview.py" "${models[@]}"
.venv/bin/python -I "$analysis/distill_response.py" "${models[@]}"
.venv/bin/python -I "$analysis/distill_direct.py" 0170
.venv/bin/python -I "$analysis/distill_grid.py" "${models[@]}"
(
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
.venv/bin/python -I "$analysis/distill_audit.py" --training 168
.venv/bin/python -I "$analysis/distill_cost.py" "${models[@]}"
for stage in update_2048 update_4096 half model
do
  .venv/bin/python -I "$analysis/distill_curve.py" --stage "$stage" "${models[@]}"
done
.venv/bin/python -I "$analysis/distill_curve.py" --stage update_11512 0169 0171
.venv/bin/python -I "$analysis/distill_learning.py" depth 0171 0157 0169
.venv/bin/python -I "$analysis/distill_learning.py" tiny 0155 0158 0159 0170
.venv/bin/python -I "$analysis/distill_probe.py" 0168 0169 0171
.venv/bin/python -I "$analysis/distill_paths.py" 0168 0169 0171
.venv/bin/python -I "$analysis/distill_summary.py" --detail "${models[@]}"
.venv/bin/python -I "$analysis/distill_summary.py" --compare 0160 0148 0161 0162 0163 0168
.venv/bin/python -I "$analysis/distill_summary.py" --compare 0157 0171 0169
.venv/bin/python -I "$analysis/distill_summary.py" --compare 0159 0170
.venv/bin/python -I "$analysis/distill_summary.py"
)
```

For the matched depth comparison reuse 0157's 15-minute checkpoint
at exactly 11,512 steps. Compare to the corresponding snapshots
of 0169 and 0171. Check the logged rates at that point. All three
decoders should still be on the initial plateau at steps 2,048
and 4,096. Recompute the final scores before interpreting early
checkpoints. The independent replays must agree to 1e−5.
The CPU tile test uses two of the saved Steppe predictions. It
traces support for an aligned 256² core and checks the effect of
shifting the tile origin by half a window.

```bash
analysis=scripts/analysis/ar09_vae
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I "$analysis/distill_depth.py" --check 0157
.venv/bin/python -I "$analysis/distill_depth.py" --smoke 0157
for name in 0171 0157 0169
do
  .venv/bin/python -I "$analysis/distill_depth.py" "$name"
done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=9 .venv/bin/python -I "$analysis/distill_tiles.py" \
  0133 0154 0157 0159 0160 0162 0168 0169 0170 0171
```

For uncertainty on paired photo comparisons, extract native
patch features and use the same twenty omissions as for the
upscaler. The depth test saves the three endpoint feature files
directly. The photo experiment uses a separate exact replay.
These estimates quantify image sampling at fixed weights.
The 32-image residual analysis checks the official PNGs against
their per-image MSE and uses CPU crop records at both times.

```bash
analysis=scripts/analysis/ar09_vae
.venv/bin/python -I "$analysis/patch_effect.py" --extract 0164 0165 0166 0167
.venv/bin/python -I "$analysis/patch_effect.py" --extract 0160 0168 0162 0148
(
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
.venv/bin/python -I "$analysis/patch_effect.py" 0164 0165 0166 0167
.venv/bin/python -I "$analysis/patch_effect.py" 0160 0168 0162 0148
.venv/bin/python -I "$analysis/patch_effect.py" 0171 0157 0169
.venv/bin/python -I "$analysis/distill_targets.py" --half 0164 0165 0166 0167
)
```

### Same-card timing and local PNGs

First finish every benchmark, Axis jitter and live preview check
for 0133 and the 24 students. Time all raw decoder forwards
in shuffled order on a single idle GPU. Keep this separate
from the unchanged benchmark's timing.

```bash
analysis=scripts/analysis/ar09_vae
models=(0133 01{48..71})
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$analysis/distill_timing.py" --smoke smoke 0133 0152 0155
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I "$analysis/distill_timing.py" release "${models[@]}"
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -I "$analysis/distill_timing.py" crosscheck 0133 0154 0159 0162 0168 0170
(
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=9
decoders=(0133 0168 0154 0170)
.venv/bin/python -I "$analysis/distill_supervision.py"
.venv/bin/python -I "$analysis/distill_depth_plot.py"
.venv/bin/python -I "$analysis/distill_options.py" release "${decoders[@]}"
.venv/bin/python -I "$analysis/distill_panels.py" release "${decoders[@]}"
.venv/bin/python -I "$analysis/distill_live.py" release "${decoders[@]}"
.venv/bin/python -I "$analysis/distill_grid.py" --render 0 --tag release "${decoders[@]}"
)
```

Local plots go to `dev/ar09_vae/images/distill/`. The full
measurement table and verification hashes live in
`outputs/analysis/ar09_vae/distill/release-options.csv`.
The label `release` identifies the comparison. No release
artifacts or checkpoints are published by these commands.
After the source caches are released, rebuild them with
the preceding commands before rerunning training or any
diagnostic that needs them.
