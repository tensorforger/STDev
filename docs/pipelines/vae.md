# Local VAE production training

Use the repository Python environment and run from the root with `-I`. Install as in
[setup](../setup.md). The reference host has four RTX 5090s and CUDA 13.0.
The recipe comes from [AR9](../../research/ar09_vae/log.md#reference-training-recipe)
and [AR10](../../research/ar10_rgba/handoff.md). Current measurements live in
[the production report](../../reports/vaes/production.md).

## Use the trained V1 models

With the package installed and R2 credentials configured, run the command for
the desired model. Each command verifies the downloaded file and its manifest
and writes them to `outputs/exports/`. For a model already on disk, go directly
to [inference](#inference). Training data is unnecessary for these commands.

```bash
.venv/bin/python -I scripts/pipelines/vae/export.py --restore
.venv/bin/python -I scripts/pipelines/vae/export.py --restore --joint-run vae_wit_v1
.venv/bin/python -I scripts/pipelines/vae/export.py --restore --joint-run vae_preview_v1 --decoder-only
```

The first command restores the independent teacher pair. The second restores
both encoders and the main joint WiT. The third downloads only the preview
decoder, which accepts the same 48-channel codes. To obtain the preview with
its encoders, omit `--decoder-only`. To switch decoders without duplicating
encoders, also use `--decoder-only` for the WiT.

Use the teacher to evaluate generators and to edit opacity independently.
The WiT is the fast final decoder. The preview is useful for composition,
but loses thin strokes. See the [side-by-side measurements](../../reports/vaes/production.md#2026-12-14--which-decoder-to-use).
All three accept the same raw coordinates, in RGB then opacity order.

## What survives a machine change

| Goal | Required artifacts |
|---|---|
| Inference | One restored bf16 bundle, plus the standalone preview if needed |
| New decoder training on the V1 teachers | Restore both FP32 selections, then use the existing pair cache or prepare a new one |
| Resume an interrupted run | Full training checkpoint, same launch arguments, parent selections and data for that stage |
| Reproduce historical DiT comparisons | Local AR9 0133 for RGB and AR10 0042 for layers, plus the two held-out datasets and corresponding training views |
| Rebuild a student bundle from FP32 weights | Selected components plus either the restored teacher bundle or the matching layer DiT training statistics |

Use the following commands to get the FP32 parent weights and their
verified selection records for another distillation.

```bash
.venv/bin/python -I scripts/pipelines/vae/pin_checkpoint.py --run-name vae_rgb_v1 --restore
.venv/bin/python -I scripts/pipelines/vae/pin_checkpoint.py --run-name vae_alpha_v1 --restore
```

In particular, the RGB parent uses raw step 72,592. The final optimizer
checkpoint is eight updates later. The R2 model prefixes contain the
production weights and training checkpoints. The research controls,
TensorBoard events, DiT trajectories and training data are local. A new
online data sample can change the pair manifest. Keep the original pairs
to resume a joint run, or assign a fresh pair and training run name.

To package a joint decoder on a machine without the original layer DiT
run, use the matching teacher's channel statistics. After restoring the
two FP32 parents above, the following commands reproduce the V1 WiT.
For another student, replace `vae_wit_v1` with its selected run name.

```bash
.venv/bin/python -I scripts/pipelines/vae/export.py --restore
.venv/bin/python -I scripts/pipelines/vae/pin_checkpoint.py --run-name vae_wit_v1 --restore
.venv/bin/python -I scripts/pipelines/vae/export.py --joint-run vae_wit_v1 --statistics-from-teacher
```

The exporter verifies the bf16 teacher against its manifest, including
the identity of both FP32 parents. The default source for new teacher
training remains the layer probe's `benchmarks/production_910/metrics.json`.

## Inputs and checks

Keep the KVAE-2D-3.0 config and weights, FLUX.2 full reference, cached VGG16 and Inception,
the [AR9 calibration](../../research/ar09_vae/instruction.md#reproduction-on-a-fresh-machine),
the packed Axis mirror, Imagenette and the [AR10 split](../../research/ar10_rgba/instruction.md#reproduction-on-a-fresh-machine).
The production trainer verifies the SHA-256 of both the upstream KVAE and the calibration.
The old 49,691-row RGB cache can be removed after calibration for production.
Retain `data/training/rgb_4klsdb_49k/manifest.json` for the distillation photo
audit. Rebuild the packed arrays with the AR9 setup commands before running
the old research samplers or recalibrating KVAE. The AR10 setup also prepares
the distinct `rgba_generation_v1` splits for the 48-channel DiT.

```bash
.venv/bin/python -I scripts/setup/preflight.py --group flux2 --group ar09 --s3 --data \
    models/KVAE-2D-3.0 data/training/ar09_kvae_calibration data/cache/benchmarks/axis_v1_1k_flux2_2x \
    data/training/ar09_imagenette_128 data/benchmarks/ar09_imagenette_128 \
    data/training/rgba_layers_v1 data/benchmarks/rgba_layers_v1 \
    data/training/rgba_generation_v1 data/benchmarks/rgba_generation_v1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/benchmarks/vae_roundtrip.py --vae flux2 --speed --name production_v1_flux2
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/benchmarks/vae_roundtrip.py --vae kvae_image_3_0 --speed --name production_v1_kvae_image_3_0
```

With the archived 0133 file still on disk, also compare distributed evaluation to the
original AR9 result. Use the same command prefix for `scripts/pipelines/vae/profile_steps.py`.

```bash
export NCCL_CUMEM_HOST_ENABLE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
.venv/bin/python -I -m torch.distributed.run --standalone --nproc-per-node=4 --no-python \
    .venv/bin/python -I scripts/pipelines/vae/check_axis.py --record-patches
```

## Input stream and smoke tests

Set `HF_TOKEN` and the S3 variables in the repository `.env`. Use a token with access to
ReLAION high resolution. The launcher starts three independent CPU producers and waits
for data from each. Each writes only completed NumPy shards to the cache. Initial disk
budgets are 40, 24 and 16 GiB respectively for 4KLSDB, ReLAION and Danbooru. Allow
additional space for staging, checkpoints, logs and distillation pairs. The preflight
data run can become the production cache.

```bash
for source in 4klsdb relaion danbooru; do
    .venv/bin/python -I -m stdev.pipelines.vae.producer --source "$source" --max-seconds 300 &
done
wait
.venv/bin/python -I scripts/pipelines/vae/profile_steps.py --tiny
.venv/bin/python -I -m torch.distributed.run --standalone --nproc-per-node=4 --no-python \
    .venv/bin/python -I scripts/pipelines/vae/profile_steps.py --tiny
.venv/bin/python -I scripts/pipelines/vae/launch.py --offline --run-name vae_tiny_smoke --tiny --max-steps 300 --no-upload
.venv/bin/python -I scripts/pipelines/vae/profile_steps.py --steps 300
.venv/bin/python -I scripts/pipelines/vae/launch.py --offline --run-name vae_rgb_smoke --max-steps 300 --no-upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --run-name vae_rgb_smoke --max-steps 332 --no-upload --evaluate
```

Each update draws one of eight shapes for all ranks. One GPU sees four 256² crops
(40%), four 192×320 or 320×192 crops (10% each), two 320×384 or 384×320 (10% each),
two 256×512 or 512×256 (6% each), or a single 512² crop (8%). An update thus covers
3,840 to 4,096 latent cells per GPU. Each rank independently draws images and crop
origins. The global KVAE anchor attends to the entire rectangle. Only the local model
uses fixed 8×8 latent windows.

The trainer captures one CUDA graph per shape, including DDP, clipping, fused AdamW
and rank-zero EMA. It warms at zero rate and clears optimizer moments. Resume copies
optimizer state into the captured tensors. Replacing them invalidates the pointers
recorded in the graphs. Reset all graphs before destroying the process group or NCCL
shutdown can hang. The tiny test uses the same family of blocks with 343,675 parameters
and skips VGG. It checks every parameter for an update and compares all ranks exactly.

## Run controls

The launcher writes child logs under `outputs/training/<run>/logs`. It restarts failed
children and reports exceptions, silence or exit. Run the launcher in a background
terminal and redirect its own output to `logs/launcher.log`. The online cache is
`data/cache/online/vae_data_v1`. Its per-source counters live under `statistics/`.
Only a subset of downloaded images survive filtering. Counters track accepted rows,
invalid images and potential Axis overlaps.

Touch `control/stop` under the training run to save and exit. Rerun the same command
to resume. The optional `control/decay` file contains the requested number of hours
for manual decay. Normal operation uses the raw, full Axis validation result every
ten minutes. Six successive checks without a strictly lower patch FID start a one-hour
linear decay to 1% of the peak. The shared clock includes validation during the run
and excludes graph capture, downtime and the terminal evaluation. R2 uploads use
`checkpoints/<run>/checkpoint_<step>.pt`. Each includes model, EMA, optimizer,
CUDA RNG state per rank, schedule and data counts. Remote sizes and ETags go into
`uploads.jsonl`. The trainer records the transfer step before saving. On a
local restart it retries an interrupted transfer if the journal has no
confirmation for that step. Checkpoints resume the sampler at the next update.
Online inputs can change across a restart.

## Measured RGB preflight on 2026-12-14

All four 32 GiB RTX 5090s used the same eight buckets. The production profiler
tests every parameter for a nonzero change and the complete flattened state for
bitwise agreement across workers. Throughput below counts latent spatial cells per
second per GPU. The tiny tests used 400 steps and the full four-GPU tests used 300.

| Model | GPUs | Gradient reduction | Cells/s/GPU | Host ms/step | Peak allocated GiB |
|---|---:|---|---:|---:|---:|
| Tiny | 1 | — | 400,282 | 0.224 | — |
| Tiny | 4 | bf16 | 379,383 | 0.286 | — |
| Full | 1 | — | 30,578 | — | 8.30 |
| Full | 4 | FP32 | 22,120 | — | 8.93 |
| Full | 4 | bf16 | 26,864 | 0.780 | 8.77 |

Set `VAE_BF16_REDUCE=0` to reproduce the FP32 communication test. The final choice
keeps FP32 parameters and optimizer states, casts gradient buckets to bf16 for
reduction, and delivered 87.9% of the single-GPU rate on each GPU. Mean rank
imbalance was 1.002. The FP32 smoke run resumed at step 300, reached step 332 with
all Adam counters equal, and produced a complete Axis result. Each worker retained
its own CUDA RNG state. All 356 model tensors and their EMA copies changed.

## Choosing an RGB checkpoint and measuring learnability

```bash
.venv/bin/python -I scripts/pipelines/vae/launch.py --run-name vae_rgb_v1
.venv/bin/python -I scripts/pipelines/vae/pin_checkpoint.py --run-name vae_rgb_v1 --upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage rgb-dit --rgb-run vae_rgb_v1 \
    --run-name vae_rgb_dit_smoke --smoke
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage rgb-dit --rgb-run vae_rgb_v1 \
    --run-name vae_rgb_dit_v1
```

The selection step compares the strongest periodic raw checkpoint and the final
raw and EMA weights by patch FID. It writes one FP32 safetensors file under
`outputs/exports`, checks each tensor against the snapshot and records its SHA-256
in `selected.json` in the run directory. Subsequent stages verify the pin.
With `--upload` the same file goes next to the training checkpoints in R2.
The uploader streams it back, checks SHA-256, then stores and reads back
`selected.json`. To restore a selection on another machine run
`pin_checkpoint.py --run-name <run> --restore`. To resume training use the
full optimizer checkpoint with `scripts/storage/download_checkpoint.py`.

The [probe](../../scripts/pipelines/vae/learnability.py) trains one independent
class-conditional flow transformer on each GPU. Two use archived 0133 and two
use the pinned RGB model. Each adjacent pair shares a training seed, 910 or 911.
The AR9 implementation fits per-channel scaling to training views only. All workers
exchange an elapsed time after every 16 updates and check initial hashes and random
draws within each pair. The six five-minute segments exclude encoding and scoring
time. The same trajectory also supplies the short AR9 test at 15,136 updates.
The `--smoke` command uses repeated subsets, shortened segments and a separate run name.
Final EMA weights, generated raw codes and paired comparisons live under
`outputs/training/vae_rgb_dit_v1/benchmarks`. The held-out 3,925 Imagenette classes
are permuted with seed 710. Sampling uses seed 810 and 24 uniform Euler steps with
no guidance or HFF.

For the [comparison with original FLUX.2 and KVAE](../../reports/vaes/production.md#2026-12-14--rgb-generation-against-flux2-and-kvae),
retain the AR9 seed-910 short scores and the seed-911
[four-way comparison](../../research/ar09_vae/learnability/README.md#repeating-the-30-minute-comparison)
including `generation_reference.json` for both reference models.
The following CPU check matches the saved seeds and training draws, replays
the local Inception features against photos and each model's reconstructions,
and reads held-out velocity errors. Its JSON goes to
`outputs/benchmarks/steppe_vae/vae_rgb_dit_v1_references.json`.

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
    .venv/bin/python -I scripts/analysis/production_vae/rgb_references.py --rgb-probe vae_rgb_dit_v1
```

### Frozen RGB classification on Imagenette at 256²

Use the [image roundtrip roster](../../scripts/benchmarks/vae_roundtrip.py)
with all three V1 bundles including encoders. Place the extracted Imagenette
320 px release under `data/sources/imagenette2-320/{train,val}/<class>/*.JPEG`.
Run both commands from the repository root on a CUDA machine.

```bash
.venv/bin/python -I scripts/benchmarks/encode_imagenette.py
.venv/bin/python -I scripts/benchmarks/imagenette_linear_probe.py
```

The first command resizes each complete image to 256². It writes
`data/cache/benchmarks/imagenette2_320_vae_rgb_256/<vae>/{train,val}.safetensors`
with FP32 `latents` in NCHW order and int64 `labels`. The cache root holds
`manifest.json` with class order, paths, labels and resized RGB hashes.
Rerunning resumes at split boundaries. Move a row aside before changing
its weights or encoder code, since the cache keys use the roster names.

The second command only needs the cache. It writes `summary.md`, `results.json`
and each row's validation labels and ten-way scores under
`outputs/benchmarks/imagenette2_320_vae_rgb_256/`.
See the [probe comparison](../../reports/vaes/imagenette_linear_probe.md)
for feature definitions and differences from the 128² AR09 evaluation.

### Matched DiT comparison

Use the RGB cache above. For a quick test of all four channel widths,
pass `--smoke` to both DiT commands. Smoke outputs go to
`dev/imagenette_dit_smoke/`. The evaluator needs the source photos for its
first Inception reference and all corresponding VAE decoders.

```bash
.venv/bin/python -I scripts/benchmarks/imagenette_linear_probe.py --patchify
.venv/bin/python -I scripts/benchmarks/imagenette_dit.py
.venv/bin/python -I scripts/benchmarks/imagenette_dit_eval.py
.venv/bin/python -I scripts/analysis/imagenette_dit/compare.py
```

The first command writes a second set of probe scores in `grid16/`.
The second trains one DiT per distinct RGB cache sequentially on one GPU
with the same fixed update count. The third samples the EMA weights and
scores all 15 decoder rows. The fourth verifies the saved results and writes
`summary.md` and `comparison.png` with the first draw per class. See the [comparison](../../reports/vaes/imagenette_dit.md).

Keep the directory `outputs/benchmarks/imagenette2_320_vae_dit_256/` for
reuse. Each trained row contains `train.json`, `ema.safetensors` (including
channel center and scale), `generated.safetensors` and `flow.json`. Decoder
rows have `metrics.json`, Inception features and RGB sample sheets.
Use `<row>/control/stop` to interrupt training at a reporting boundary,
then remove it before restarting. Reruns skip completed rows, restarting
an interrupted DiT from its initial seed. Move the output directory aside
before changing data, weights, training or sampling settings.

### Matched Steppe 2× on Imagenette

Start from the 256² RGB cache above and the matched DiT results for the
comparison table. The first command verifies the RGB manifest and encodes
the 128² low-resolution views once into `bilinear_128/` inside that cache.
The remaining commands use the same environment and one CUDA GPU.

```bash
.venv/bin/python -I scripts/benchmarks/imagenette_steppe_cache.py
.venv/bin/python -I scripts/benchmarks/imagenette_steppe.py flux2 --smoke
for name in steppe_teacher flux2 minimax_h3_image qwen_image_2_1 kvae_image_3_0 \
    steppe_wit steppe_preview qwen_image_2_1_texture_fix flux2_small taef2 \
    sd_3_5 flux_1 sdxl ming_image wan_2_1; do
    .venv/bin/python -I -u scripts/benchmarks/imagenette_steppe.py "$name" || break
done
.venv/bin/python -I scripts/analysis/imagenette_steppe/compare.py --paired
.venv/bin/python -I scripts/analysis/imagenette_steppe/compare.py
.venv/bin/python -I scripts/analysis/imagenette_steppe/examples.py
```

Results live in `outputs/benchmarks/imagenette_steppe_128_256/<name>/`.
Each unique training row saves raw weights, native normalization statistics,
the training curve and upscaled validation codes. Identical encoder pairs
share predictions after an equality check on both splits and resolutions.
Each decoder has separate metrics, features and a sample grid. Stop a run
with `<name>/control/stop`. Remove that file to rerun. A completed training
row is reused, an interrupted training row restarts from seed zero.
Move previous outputs aside before changing the experiment. The paired
check needs only the teacher and FLUX.2 full results. See the
[Steppe report](../../reports/vaes/imagenette_steppe.md).

## Independent opacity VAE

The [calibration](../../scripts/pipelines/vae/calibrate.py) takes about 3½ minutes
on 14 EPYC 7642 CPU threads and can run during the RGB DiT test. It verifies
both AR10 splits, takes 64 training subjects from each of six groups, includes
32 flat controls and fits the uncentered second moment on 425,984 sites.
The basis directory is keyed by the SHA-256 digests of the selected RGB file
and the training manifest. The fitted basis has its own checksum.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 NCCL_CUMEM_HOST_ENABLE=0
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/check_state.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/calibrate.py --rgb-run 0133
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/check_alpha.py --check-initial
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/calibrate.py --rgb-run vae_rgb_v1
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/check_alpha.py --rgb-run vae_rgb_v1
.venv/bin/python -I -m torch.distributed.run --standalone --nproc-per-node=4 --no-python \
    .venv/bin/python -I -u scripts/pipelines/vae/check_native.py
```

The two 0133/0042 checks need the archived research weights. The first reproduced
the old projection, marginal variance offsets and retained energy exactly. The
second compared all 370 initial opacity tensors and then checked exact FP32
encoding and decoding against 0042 at 128², 104×176 and 256×192. Changing RGB
left opacity means unchanged. The state test covers a restart during a plateau,
a later improvement during decay, snapshot selection, and an in-memory backup
and restore with an intentional file corruption.

Use the same profiler sequence as RGB, adding `--stage alpha --rgb-run vae_rgb_v1`
to each call. The launcher starts the in-memory opacity sampler automatically
for this stage. No additional RGB producer is needed.

```bash
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage alpha --run-name vae_alpha_tiny_smoke \
    --tiny --max-steps 300 --no-upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage alpha --run-name vae_alpha_smoke \
    --max-steps 300 --no-upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage alpha --run-name vae_alpha_smoke \
    --max-steps 332 --no-upload --evaluate
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage alpha --run-name vae_alpha_v1
.venv/bin/python -I scripts/pipelines/vae/pin_checkpoint.py --run-name vae_alpha_v1 --upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage alpha-dit --rgb-run vae_rgb_v1 \
    --alpha-run vae_alpha_v1 --run-name vae_alpha_dit_smoke --smoke
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage alpha-dit --rgb-run vae_rgb_v1 \
    --alpha-run vae_alpha_v1 --run-name vae_alpha_dit_v1
```

The [opacity model](../../src/stdev/pipelines/vae/alpha.py) copies the RGB weights
once, adds the 32→16 and 16→32 projections and trains the entire opacity copy.
The optimizer cannot touch the RGB parent. The input curve has a join at 1/32.
Opacity stays continuous through encoding and decoding. The loss is signed
grayscale L1 plus 0.0001 times the summed channel KL divided by 32.
A step picks 256² (70%), 192×256, 256×192 or 192² (10% each). Half the inputs
are all opaque. The [sampler](../../src/stdev/pipelines/vae/alpha_training.py)
uses AR10's text, art, cutout, soft, effect and fur proportions on the other half.

Every ten minutes, evaluate the full Axis 1k RGB model and the real code of the
constant opaque input shared by every Axis photo. Check the RGB model against
the pinned score. Use native composite patch FID for the one-hour plateau and
one-hour decay. [Layer evaluation](../../src/stdev/pipelines/vae/layer_evaluation.py)
reuses the AR10 two views of each of 1,024 held-out native subjects, rendered
over black, white, color and photographic backgrounds. It expects exactly
8,192 Inception activations per evaluation. The [layer DiT test](../../scripts/pipelines/vae/layer_learnability.py)
compares both 48-channel pairs at 15,136 updates, five minutes and 30 minutes per seed.
It uses only the training split to standardize the codes. Each seed has 2,368
generated alpha planes and a subset with trusted color for composite scoring.

### Measured opacity preflight on 2026-12-14

The four buckets used the same batch sizes and shapes in all tests. The
343,825-parameter test used 400 steps. The full copy has 85,576,243 trainable
parameters and used 300 steps. For DDP, gradients were reduced in bf16, with
FP32 updates. The full model retained 88.3% of the single-card rate. Every
parameter changed and all four ranks finished with identical weights.

| Model | GPUs | Cells/s/GPU | Host ms/step | Mean rank imbalance | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Tiny | 1 | 449,439 | .214 | — | .36 |
| Tiny | 4 | 365,855 | .210 | 1.0003 | .36 |
| Full | 1 | 38,270 | .453 | — | 7.00 |
| Full | 4 | 33,799 | .344 | 1.0013 | 7.51 |

The full trainer resumed at 300 and saved at 332. Every one of the 370
parameters and its EMA changed across the restart. All Adam counters reached
332. The training ranks kept distinct RNG states. The frozen RGB model
reproduced the five selected Axis scores exactly during the combined check.

## Joint decoder distillation

First check the archived WiT and preview implementations where the checkpoints
are available. Keep the 1024² 4KLSDB sources for rows 0 through 8,255 and the
original filename manifest. The photo audit checks centered 32² luminance
correlation against both orientations of Axis and takes the first 8,192
unique RGB hashes with correlation at most 0.975.

On a fresh host, the AR9 parquet packer creates the filename manifest
and NumPy arrays directly. If `data/sources/4klsdb_1024` is missing, the
following command prepares the PNGs from the first 14 source files.

```bash
.venv/bin/python -I scripts/data/download_flux2_sources.py 4klsdb --num-files 14
```

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/check_decoders.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/check_photos.py
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage pairs --run-name vae_pairs_smoke --smoke
.venv/bin/python -I scripts/pipelines/vae/cache_pairs.py --pair-run vae_pairs_smoke --audit-only
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage pairs --run-name vae_pairs_v1
.venv/bin/python -I scripts/pipelines/vae/cache_pairs.py --pair-run vae_pairs_v1 --audit-only
```

Build pairs once the RGB producers have stopped. The frozen plan selects
whole shards with unique RGB bytes across ReLAION and Danbooru. It records
their SHA-256 digests, so replacing a file in the rolling cache invalidates
the plan. The [builder](../../scripts/pipelines/vae/cache_pairs.py)
splits full frames among the GPUs and commits each shard with hashes of its input
and output arrays. An interrupted launch verifies completed shards before reuse.
The training manifest appears after all 1,150 data shards and two opaque templates
have been committed. Allow 77 GiB for these pairs, in addition to the rolling cache.

| Training source | Rows | Context | Stored targets |
|---|---:|---|---|
| 4KLSDB | 8,192 | 1024² | Teacher RGB bytes |
| ReLAION | 4,928 | 640² | Teacher RGB bytes |
| General Danbooru | 3,264 | 640² | Teacher RGB bytes |
| AR10 layers | 81,556 | 256² | Teacher RGB bytes and continuous signed gray |

The [pair sampler](../../src/stdev/pipelines/vae/pairs.py) crops raw FP16 posterior
means and teacher outputs together, with origins aligned to 64 pixels. Each set
of four examples has two opaque photos, one intact layer and one independently
paired photo and real opacity plane. The all-opaque code includes the true borders
of its source frame. The raw zero vector has no special meaning.

Only the joint decoder is in the optimizer. Its single output head predicts three
signed RGB planes and one signed gray plane. The inverse curve produces opacity.
The [objective](../../src/stdev/pipelines/vae/distillation.py) is RGB L1, 0.25
times VGG LPIPS plus the weighted normalized Gram distance inside that factor,
and signed gray L1. Gram is 0.6 for WiT and 1.2 for preview. AdamW warms up
over 400 steps, peaks at 0.0003 and decays linearly through the last half
to 1%. The clock for `--training-minutes` counts active updates. Benchmarks
and R2 uploads use wall time. Checkpoint selection uses the geometric mean
of RGB patch FID and native composite patch FID to weight proportional
improvements equally. The two constituent scores remain separate in the logs.

For each profile use the same commands as the RGB preflight with
`--stage joint --pair-run vae_pairs_v1 --preset wit --batch 4`. The shape test
uses `--tiny` and the real profiler checks all decoder parameter gradients and
bitwise agreement across training ranks. A four-GPU batch of four per rank gives
the 16 global examples used by 0165. The corresponding preview model has
five convolutions with three successive 2× shuffles.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/pipelines/vae/check_crops.py
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage joint --pair-run vae_pairs_smoke \
    --run-name vae_joint_tiny_smoke --tiny --max-steps 300 --no-upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage joint --pair-run vae_pairs_v1 --batch 8 \
    --run-name vae_joint_smoke --max-steps 300 --no-upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage joint --pair-run vae_pairs_v1 --batch 8 \
    --run-name vae_joint_smoke --max-steps 332 --no-upload --evaluate
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage joint --preset wit --batch 8 --run-name vae_wit_v1
.venv/bin/python -I scripts/pipelines/vae/pin_checkpoint.py --run-name vae_wit_v1 --upload
.venv/bin/python -I scripts/pipelines/vae/launch.py --stage joint --preset preview --run-name vae_preview_v1
.venv/bin/python -I scripts/pipelines/vae/pin_checkpoint.py --run-name vae_preview_v1 --upload
```

| Preset | Trunk | 2× / 4× widths | Decoder parameters |
|---|---|---:|---:|
| `wit` | 4 × 384 | 192 / 96 | 10,173,712 |
| `small` | 2 × 192 | 96 / 48 | 1,822,096 |
| `large` | 9 × 512 | 224 / 112 | 30,024,912 |
| `preview` | 128-channel convolutions | 64 / 32 | 576,656 |

V1 trained and exported `wit` and `preview`. The two additional WiT
presets have architecture checks only. They have no V1 checkpoints or
measured quality. Use a new run name for either preset.

### Measured joint decoder preflight on 2026-12-14

The 213,136-parameter shape test used 400 steps. The full WiT profiles used
300 steps and included VGG, the optimizer and EMA. All four ranks ended with
bitwise equal weights and every parameter changed. At four examples per GPU,
the extra time per distributed step was 4.89 ms. At eight it was 4.69 ms.
Increasing the batch raised total throughput from 719 to 865 crops/s and
per-GPU efficiency from 78.0% to 87.3%. Use eight per rank for `vae_wit_v1`,
or 32 total. Keep the 0.0003 peak rate and 400-update warmup.

| Model | GPUs | Batch per GPU | Cells/s/GPU | Host ms/step | Mean rank imbalance | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Tiny | 1 | 4 | 1,072,351 | 3.605 | — | .15 |
| Tiny | 4 | 4 | 965,487 | 3.364 | 1.0032 | .15 |
| WiT | 1 | 4 | 235,808 | .374 | — | 1.54 |
| WiT | 4 | 4 | 183,969 | .289 | 1.0023 | 1.63 |
| WiT | 1 | 8 | 253,528 | .272 | — | 2.75 |
| WiT | 4 | 8 | 221,389 | .464 | 1.0065 | 2.85 |
| Preview shape test | 1 | 4 | 1,012,084 | 3.881 | — | .03 |
| Preview shape test | 4 | 4 | 884,486 | 4.448 | 1.0027 | .03 |
| Preview | 1 | 4 | 386,211 | 2.745 | — | .86 |
| Preview | 4 | 4 | 354,490 | 1.221 | 1.0004 | .86 |

The full trainer processed 874.4 crops/s over the last 292 of 300 updates.
After restoring update 300 it reached 332, repeated the full Axis and native
evaluations and saved both sets of results. All 82 decoder tensors and all
82 EMA tensors changed across the restart. The two encoder checkpoints do
not appear in the optimizer or the training graphs.

The preview shape test used 159,312 parameters. The full 576,656-parameter
preview retained 91.8% of its single-card speed at four samples per rank.
It processed 1,426.6 crops/s in the last 292 steps of its trainer test.
Use `--preset preview --batch 4` for both the profile and training commands.
The same restart test at 300 and 332 updates passed for the preview. All ten
decoder tensors and their EMA copies changed, and both full evaluations ran.

## Recovery, checks and export

Use [the run audit](../../scripts/analysis/production_vae/audit_run.py) to compare
every recorded benchmark against TensorBoard, the sampling counts against the
checkpoint, and each Adam counter against the saved step. Add `--live` for a run
still in progress. `--remote` checks the stored sizes and ETags. `--download` also
downloads the latest saved R2 checkpoint into temporary storage, verifies SHA-256
against the local copy, and reads the training state with the weights-only loader.
Use the latter while that checkpoint is among the three most recent on disk.
The verification history is in `restores.json`, keyed by R2 object name and ETag.
The audit writes `audit.json` and `evaluation_history.csv`. The
[plotter](../../scripts/analysis/production_vae/curves.py) reads the audited rows
and TensorBoard events to produce `evaluation_history.png` in the same directory.
The shaded area shows the learning rate decay window.

```bash
.venv/bin/python -I scripts/analysis/production_vae/audit_run.py --run-name vae_rgb_v1 --download
.venv/bin/python -I scripts/analysis/production_vae/curves.py --run-name vae_rgb_v1
.venv/bin/python -I scripts/pipelines/vae/export.py --upload
.venv/bin/python -I scripts/pipelines/vae/export.py --joint-run vae_wit_v1 --upload
.venv/bin/python -I scripts/pipelines/vae/export.py --joint-run vae_preview_v1 --upload
.venv/bin/python -I -m torch.distributed.run --standalone --nproc-per-node=4 --no-python \
    .venv/bin/python -I -u scripts/analysis/production_vae/validate_bundle.py \
    --bundle steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors \
    --tasks controls axis native rgb layers speed fades responses tiles preview
.venv/bin/python -I -m torch.distributed.run --standalone --nproc-per-node=4 --no-python \
    .venv/bin/python -I -u scripts/analysis/production_vae/validate_bundle.py \
    --bundle steppe_rgba_vae_wit_v1_bf16.safetensors
.venv/bin/python -I -m torch.distributed.run --standalone --nproc-per-node=4 --no-python \
    .venv/bin/python -I -u scripts/analysis/production_vae/validate_bundle.py \
    --bundle steppe_rgba_vae_preview_v1_bf16.safetensors
```

Each full VAE bundle under `outputs/exports` includes the same two encoders
and either the original pair of decoders or one joint decoder.
`--fp32` retains training precision. The selected `steppe_<run>_*.safetensors`
files are individual FP32 components. Joint exports also produce a standalone
`steppe_rgba_decoder_<run>_bf16.safetensors` with the same decoder, channel
statistics and parent IDs. The export checks every decoder tensor and compares
both raw and standardized outputs with the full package. The standalone
preview loads 576,656 parameters without allocating either encoder.

The `--upload` option backs up the whole VAE, including the training statistics,
with a JSON manifest. It verifies the SHA-256 from the R2 bytes before recording
that manifest. The teacher lives under `checkpoints/vae_alpha_v1/`. The students
live under their own run prefixes. To load one on a fresh host with R2 access,
replace `--upload` by `--restore` in the corresponding command. Restore checks
the embedded metadata, owner, size and digest. Only the package environment
and R2 credentials are required. No training data or auxiliary checkpoints are
needed for inference. Both full and standalone files are uploaded for joint
models. To fetch just the preview, use

```bash
.venv/bin/python -I scripts/pipelines/vae/export.py --restore --decoder-only --joint-run vae_preview_v1
```

[The validation script](../../scripts/analysis/production_vae/validate_bundle.py)
can first repeat the native evaluation with one branch held fixed in each
teacher. The optional `controls` task needs the archived 0133 and 0042.
It pairs the new RGB model with 0042 opacity and with source opacity, then
evaluates the new opacity model with 0133. The shared Axis run uses the
serialized weights, checking the result
against the selected checkpoint and recording the exact patch features.
Then four independent workers replay both RGB and RGBA DiTs on their saved
raw predictions. The script also checks
full AR10 transparency, thin structures, weak fades, changes to hidden color,
10% Gaussian perturbations, full-frame vs tiled output and 1024² batch-one
latency. The per-bundle files are in `outputs/benchmarks/steppe_vae`.
The original unadjusted results in `endpoints.json` are under `recorded`.
The remaining modes there are diagnostics only. The `cues.json` comparison
keeps 384 lettering masks fixed while extending, replacing or flattening RGB.

Run the teacher's `preview` task before validating a student. The
[preview check](../../scripts/analysis/production_vae/preview.py) repeats the
30-minute seed-910 RGBA DiT sampling and verifies all 2,368 endpoints. It caches
the clean estimates from the first 128 chains at Euler steps 1, 5, 12 and 24.
It also caches 1024² posterior means and 256² teacher thumbnails for 64 Axis
photos and 64 mosaics covering all 1,024 native subjects. The standalone
decoder is checked against its full bundle on the GPU. Its previews are
compared to the teacher after premultiplication and 4× area reduction for
the 1024² inputs. Generation uses the original 128² size. Both checks use
black and white composites. Timing includes decoding, 4× area reduction,
RGBA8 conversion and copying the premultiplied thumbnail to CPU RAM.

After validating all requested decoders, run the
[comparison](../../scripts/analysis/production_vae/compare.py). It compares
every encoder tensor to the teacher, checks the packaged scores against the
selected training evaluations and matches each generator's prediction hashes.
It writes `outputs/benchmarks/steppe_vae/comparison.csv` with the teacher first.
The three generation FIDs average seeds 910 and 911. The two reconstruction
patch FIDs keep their own scales.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I scripts/analysis/production_vae/compare.py --students \
    steppe_rgba_vae_wit_v1_bf16.safetensors steppe_rgba_vae_preview_v1_bf16.safetensors
```

Use [paired scores](../../scripts/analysis/production_vae/paired_scores.py)
to estimate sampling uncertainty on CPU. Score the final DiT generations by
seed with 25 omissions of 157 Imagenette photographs or 16 groups of AR10
subjects. Keep all views of each foreground together. Each probe audit also
compares TensorBoard with the score files, checks DiT and prediction tensors
for nonfinite entries and records their SHA-256 digests in
`benchmarks/paired_uncertainty.json` in the probe run. A bundle comparison
uses the native reconstruction test, including all eight renders per
foreground, and all 16 patches of each Axis photo in 20 groups. Repeat
`check_axis.py --record-patches` if the reference arrays are missing.
The default baselines are AR10 0042 and AR9 0133 respectively. A teacher bundle
can also serve as `--baseline`. These standard errors describe variation
across held-out examples and sampling draws. Report the two training seeds
separately.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10
.venv/bin/python -I scripts/analysis/production_vae/paired_scores.py --rgb-probe vae_rgb_dit_v1
.venv/bin/python -I scripts/analysis/production_vae/paired_scores.py --layer-probe vae_alpha_dit_v1
.venv/bin/python -I scripts/analysis/production_vae/paired_scores.py \
    --bundle steppe_rgba_vae_wit_v1_bf16.safetensors \
    --baseline steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors
unset CUDA_VISIBLE_DEVICES
```

### Inference

```python
import torch

from stdev.paths import EXPORTS_DIRECTORY
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

vae = SteppeRGBAVAE(EXPORTS_DIRECTORY / "steppe_rgba_vae_wit_v1_bf16.safetensors")
image = torch.ones(1, 4, 512, 768, device="cuda")
raw = vae.encode_raw(image)
rgb, opacity = raw.split([32, 16], dim=1)
pixels = vae.decode_raw(torch.cat((rgb, opacity), dim=1)).clamp(0, 1)
```

Images are straight RGBA floats in [0,1] and both spatial dimensions must be
multiples of eight. Display requires RGB clipping. Raw means have shape
`[B,48,1,H/8,W/8]`. Use `with_opaque_alpha(rgb)` on raw 32-channel image codes
to append the correct opacity code. The repository-standard `encode` and
`decode` methods instead use per-channel normalization from the 37,888 AR10
training views. Keep each generator's training statistics with it. The separate
RGB-only Imagenette DiT has its own normalization. Its saved generated codes
already have that transform inverted.

For a live preview, load the standalone decoder once. Pass it the same raw
48-channel codes as the full VAE. It also accepts standardized codes via
`decode` when the generator uses the bundle's own scaling.

```python
from stdev.vaes.steppe_rgba_vae import SteppeRGBADecoder

preview = SteppeRGBADecoder(EXPORTS_DIRECTORY / "steppe_rgba_decoder_vae_preview_v1_bf16.safetensors")
preview_pixels = preview.decode_raw(raw).clamp(0, 1)
```

The standardized `encode_tiled` and `decode_tiled` methods take an output core
size in pixel units, a multiple of 64. Tile origins for the attention models
must preserve the full image's 8×8 latent window grid. For each separate
operation, the encoder and teacher decoder use 24 latent cells of context on
each side. The WiTs use 16, 24 or 40 cells for 2, 4 or 9 blocks. The convolutional
preview uses four. At true edges the input is clipped to the original frame.

The [rectangular input check](../../scripts/pipelines/vae/check_inference.py)
uses the local AR10 holdout and two images per batch. It exercises seven
sizes from 8×8 to 1024×640 including partial 384² tiles, the opaque helper,
both normalization conventions and the standalone decoders. Use one GPU
or split the file list across ranks with `torch.distributed.run`.

```bash
.venv/bin/python -I scripts/pipelines/vae/check_inference.py \
    steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors \
    steppe_rgba_vae_wit_v1_bf16.safetensors steppe_rgba_vae_preview_v1_bf16.safetensors
```
