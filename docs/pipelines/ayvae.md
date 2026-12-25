# Steppe–AyVAE base pipeline

For the 48-hour run, see [Production pretrain](#production-pretrain).

## Sizing runs

These commands reproduce the eight independent, one-hour experiments on a
fresh eight-GPU machine. The launcher ends after the sizing run. Production
training, distillation and translator tuning are separate jobs.

## Environment and inputs

Use the [machine setup](../setup.md) with R2 and Hub credentials. Run at the
repository root. The teacher export verifies both the manifest and the model.
The RGB-only Axis preparation provides the same reference images as AR11.

```bash
bash scripts/setup/bootstrap.sh
source .venv/bin/activate
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_XET=1
export TORCHINDUCTOR_COMPILE_THREADS=8 TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT=50000
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DOWNLOAD_TIMEOUT=90
ulimit -n 65536
study=scripts/analysis/ayvae_scaling
python -I scripts/pipelines/vae/export.py --restore
python -I scripts/setup/download_models.py --name fid_inception
python -I -c 'from stdev.storage.environment import load_env_file; load_env_file(); from huggingface_hub import snapshot_download; from stdev.paths import SOURCES_DIRECTORY; snapshot_download("refine-axis/axis-v1_1k",repo_type="dataset",local_dir=SOURCES_DIRECTORY/"axis-v1_1k")'
python -I scripts/data/encode_ar11.py prepare
python -I scripts/data/encode_ar11.py ay --axis
python -I research/ar11_ayvae/benchmark.py --reference oracle
python -I research/ar11_ayvae/benchmark.py --reference pixel_bicubic
```

The two patch FIDs should round to 0.2945 and 7.6734. Keep filenames, the
eight-image evaluation batch, RGB teacher, and null HFF fixed.

## Streaming into the fixed cache

The [fetcher](../../scripts/analysis/ayvae_scaling/fetch.py) uses the pinned
production VAE repositories for 4KLSDB, ReLAION and curated Danbooru, plus
the [PrismLayersPro revision](../../src/stdev/pipelines/ayvae/sources.py).
It keeps the existing ReLAION filters and public-address socket check, and
the general-rated Danbooru filter. The ReLAION downloader can exhaust a
1,024-descriptor soft limit. Raise it before launch. Each successful image is
keyed by its content digest. Live URLs and arrival order vary across machines.

For example, stage a pilot, then encode it on one device. Use a fresh cache
for another experiment. The four source names are lowercase.

```bash
for dataset in 4klsdb relaion danbooru prism; do
    python -I "$study/fetch.py" "$dataset" 512 &
done
wait
CUDA_VISIBLE_DEVICES=0 python -I "$study/encode.py" 0 1 256
CUDA_VISIBLE_DEVICES=0 python -I "$study/check_data.py" --pilot
python -I scripts/setup/preflight.py --s3 --data data/training/ayvae_scaling data/benchmarks/axis_v1_1k_ayvae/manifest.json
CUDA_VISIBLE_DEVICES=0 python -I "$study/profile_steps.py" 0 400
CUDA_VISIBLE_DEVICES=0 python -I "$study/train.py" 0 --smoke 300 --label pilot
CUDA_VISIBLE_DEVICES=0 python -I "$study/train.py" 0 --smoke 302 --label pilot --resume
CUDA_VISIBLE_DEVICES=0 python -I "$study/validate.py" 0 --smoke dev/pilot/0
CUDA_VISIBLE_DEVICES=0 python -I "$study/axis.py" 0 --smoke dev/pilot/0
CUDA_VISIBLE_DEVICES=0 python -I "$study/profile_steps.py" 7 400
python -I "$study/launch.py" smoke
```

The smoke launcher creates fresh jobs in `dev/all_smoke`. Its 300 updates
per size include shape setup. Estimate steady throughput from the second
pass over the pilot. Check the [compiled preflight](../compiled_training_preflight.md)
before changing shapes or hardware. The timed launcher warms every distinct
target geometry and waits at a host barrier before starting the eight clocks.
With torch 2.14.1, mixed-order reduction fusion specialized the 896-wide
model at 5,242,880 elements. The AyVAE blocks disable that optimization and
leave spatial convolution outside the dynamic graph. At four megapixels the
270.87M profile peaked at 20.37 GiB with activation checkpointing.

Increase the per-source count in stages. On a 512 GiB disk, avoid retaining
all the original 4KLSDB files. The optional `--remove` discards each staged
payload only after its pair has been written. It leaves the digest and latent
cache. For example, one tranche can run as follows.

```bash
for dataset in 4klsdb relaion danbooru prism; do
    python -I "$study/fetch.py" "$dataset" 11000 &
done
wait
for rank in {0..7}; do
    CUDA_VISIBLE_DEVICES=$rank python -I "$study/encode.py" "$rank" 8 10000 --remove \
        >"dev/tranche${rank}.log" 2>&1 &
done
wait
python -I "$study/check_data.py" --inventory
```

Keep the pilot payloads for the direct check. Encoders skip pairs already cached.
Both counts are cumulative. Allow extra source rows for rejects and uneven
hash partitions. A rank with too few inputs exits after its available rows.
For a top-up, raise the fetch limit, rerun the encoders, or run a single rank
with world size one. Optional arguments after the fetch limit are a Python
slice of the shuffled shard list. Use disjoint slices for parallel readers
of one dataset. Run only one writer per hash partition. The inventory caches
fingerprints for immutable pairs. If replacing existing pairs in place,
rebuild the inventory. Raw BF16 means use the teacher's RGBA ordering.
Identical opaque alpha tensors are shared by exact shape, including borders.

## Split, train and evaluate

The study used an equal count from each source. The allocation below
allows headroom over the measured first-quarter demand. Stage at least
57,120 distinct usable pairs per source including the pilot. On this
machine the pilot ranged from 57.07 images/s at 0.91M to 5.11 at 270.87M.
Adjust the eight pool capacities on other hardware. Whole-range warmup
runs before the clock. The trainer freezes its unique subset after 900
training seconds and reshuffles on each subsequent epoch.

```bash
python -I "$study/check_data.py" --inventory
python -I "$study/split.py" 60000 44800 35200 26400 21200 14400 8800 5400
python -I "$study/check_data.py"
python -I scripts/setup/preflight.py --s3 --data data/training/ayvae_scaling/stats.safetensors
python -I "$study/launch.py" train
python -I "$study/launch.py" validate
python -I "$study/launch.py" axis
```

Launch long jobs in a background terminal. The launcher writes individual
logs below `outputs/training/ayvae_scaling_v1/logs` and reports failures,
recompiles during training, silence and exit. Each worker has a private
visible GPU. Gloo is used only for the start barrier. No gradients or
examples are shared. The study checkpoints are local. Subdirectories 0–7
contain the subset manifest, time and token curve, raw snapshots, and a
resumable state with raw, EMA, AdamW and CUDA generator state. Clocks
exclude snapshot writes. To interrupt one job, touch its `control/stop`.
After removing the file, resume that worker alone with
`CUDA_VISIBLE_DEVICES=3 python -I "$study/train.py" 3 --resume` for index 3.
Resume all with `launch.py train --resume` when all eight states exist.
A stopped trial must reach 3,600 seconds before scoring its endpoint.

The first 1,024 held-out pairs are used for the time curves. Another 2,048
are kept separate for the endpoint check. No generation or decoding enters
the velocity loss. The Axis command decodes the RGB channels for all 1,000
images using the [AR11 four-call settings](../../reports/ayvae/ar11_recipe.md).

## Throughput for the projection

For the encoder benchmark keep logs from a final substantial tranche. The
example below assumes one file per GPU in `dev/`. The measured rate covers
from locally staged payloads through crop, HFF, corruption, encoding and
cache writes. Network fetch is separate. `recheck.py` uses four pilot
images per source and compares the saved means to full RGBA encodes.
Run the summary after both evaluations.

```bash
python -I "$study/recheck.py"
python -I "$study/producer_rate.py" dev/tranche?.log
python -I "$study/summarize.py"
```

For DDP bandwidth and memory, use seven GPUs, the same model,
activation-checkpoint rules, optimizer and EMA. The throughput script
generates tensors on the device with the calibration set's resolution
distribution. It groups ranks by similar target area at each microstep,
warms all 32 groups, then times 32 updates with one image and 32 with two
images per rank. It discards the weights. Indices 15 and 13 correspond
to 502.30M and 374.86M parameters in the
[model configurations](../../src/stdev/pipelines/ayvae/scaling.py).

```bash
CUDA_VISIBLE_DEVICES=0 python -I "$study/profile_steps.py" 15 20
for index in 15 13; do
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 NCCL_CUMEM_HOST_ENABLE=0 \
        python -I -m torch.distributed.run --standalone \
        --nproc-per-node=7 --no-python "$VIRTUAL_ENV/bin/python" -I \
        "$study/distributed_rate.py" "$index" --steps 32
done
```

The 502M single-device stress run reached 18.90 GiB allocated at peak,
including 2048² and 1024 × 4096 targets. PyTorch warns about depthwise
convolution gradient strides on the size-one channel dimension under DDP.
The measured timings include any bucket copies. The short probe is for
capacity planning. Before pretraining, test the real producer, the shard
queue and all-rank memory at maximum area together.

## Calculate the size

Use the encoder rate from the same source mix. The study measured
308,741 target tokens/s per encoder on staged files. The fit weights
the aggregate DDP rates 40% and 60% by time. It calibrates the smooth
single-GPU curve with the geometric mean of the two measured rate ratios.
The candidate comparison substitutes each directly measured rate where
available. Use `--efficiency` instead of `--probes` to test a fixed
multiplier. The sensitivity script needs the original per-image scores.

```bash
run=outputs/training/ayvae_scaling_v1
python -I "$study/fit.py" --encoder-rate 308741 \
    --probes "$run/ddp_7_13.json" "$run/ddp_7_15.json"
python -I "$study/project.py"
python -I "$study/sensitivity.py"
python -I "$study/plot.py"
```

To repeat the fit and compare the candidate sizes on a new machine
using the [report data](../../reports/ayvae/scaling.md), only the
environment and the repository are needed.

```bash
study=scripts/analysis/ayvae_scaling
archive=reports/ayvae/scaling
python -I "$study/fit.py" --curves "$archive/curves.csv" --encoder-rate 308741 \
    --probes "$archive/ddp_7_13.json" "$archive/ddp_7_15.json"
python -I "$study/project.py"
python -I "$study/plot.py"
```

Outputs appear in `outputs/analysis/ayvae_scaling/`. The archived curves
and endpoint scores suffice to compare the eight one-hour trials.

## Production pretrain

Run `ayvae_pretrain_v1` trains the 502,302,560-parameter base selected in the
[sizing study](../../reports/ayvae/scaling.md). The upscaler has 24 blocks,
width 1152, 18 attention heads, 640-wide source features and a 512-wide
conditioning vector. The source and target contain 32 RGB channels and
16 opacity channels from the frozen teacher. It trains from random weights.
The two startup windows reuse encoded training pairs from the sizing study.
The scaling validation, test and calibration examples stay out of training.

### Launch and recover

Follow the environment, teacher, Axis and FID setup at the top of this guide.
Run the following from the repository root. This machine has eight 32 GiB
RTX 5090s. GPU 3 negotiated a slower PCIe link under load, so devices
0, 1, 2, 4, 5, 6 and 7 train and device 3 encodes and evaluates. The mapping
lives in [config.py](../../src/stdev/pipelines/ayvae/pretrain/config.py).
Keep the seven-rank world size across restarts.

```bash
run=ayvae_pretrain_v1
root=outputs/training/$run
mkdir -p "$root/logs"
tmux new-session -d -s "$run" -c "$PWD" \
    "exec .venv/bin/python -I -u scripts/pipelines/ayvae/pretrain.py --run-name $run >>$root/logs/launcher.log 2>&1"
.venv/bin/python -I scripts/pipelines/ayvae/control.py status
```

The [launcher](../../scripts/pipelines/ayvae/pretrain.py) acquires locks
on the training and data runs. Reuse the launch command after a controlled
stop. For a fresh run with no checkpoint, keep the common
`data/training/ayvae_scaling/stats.safetensors` from the sizing study.
The seed windows are optional on a machine without the eight training pools.
The launcher starts the online encoder, evaluator, uploader and torchrun.
The integrated watcher writes crashes, trainer heartbeat failures and exit to
`logs/alerts.log` and sends messages to tmux. It restarts failed workers and
can restart the trainer four times. The latest state is in `status.json`,
`services.json` and, on termination, `exit.json`.

If a large Hub shard repeatedly stalls, compare `logs/producer.log` with
`producer_state.json` in the data run. A timeout restarts only the encoder
and reloads the last committed source cursors. On restart the producer
retains source files needed to replay an open window until the next
window and its source cursors have been committed. This can cost an
additional window of Parquet files. To use Xet for Hub transfers on the
next producer start, run
`touch data/cache/online/ayvae_pretrain_v1/control/use_xet`.
This needs `hf-xet` in the environment. The worker timeout for the next
pair is 420 seconds for plain HTTP and 1,200 seconds in Xet mode. A slow
4 GB shard can take more than seven minutes over a congested link. Check for
`Using Xet for Hub shard downloads` in the producer log. Removing that
marker restores the launcher's HTTP default on the following start.
The marker leaves a running worker alone and preserves the pinned revisions,
shard order and data quotas. Check that the next window commits before
the trainer exhausts its cache.

For recovery on a new machine, install the dependencies, restore the
teacher and benchmark inputs, then append `--restore-r2` to the launcher's
Python command **once** with an empty local checkpoint directory.
It downloads the latest object under `checkpoints/ayvae_pretrain_v1/`
and verifies its SHA-256 before use. The checkpoint includes calibration,
the online source cursors, the training clock, image cursor, optimizer,
FP32 raw and EMA weights and all seven CUDA random states. With the local
cache present the restored step resumes the same deterministic pair order.
The R2 files omit the rolling image cache. A new machine starts the missing
window with fresh crops from the saved producer cursors. This changes the
exact data sequence. Live URL responses can also change.

### Active time and schedule

Seven training ranks take one variable-size pair per microstep. Within each
update gradients are weighted by the global target token count. Training
time advances by the slowest rank's elapsed update time, including data
loading and gradient exchange. Compilation, explicit pauses, waiting for
unavailable windows, checkpoint I/O and checks run outside the clock.
Allow for that overhead in wall time. The last step can cross 48 hours by
one update. The run directory contains `schedule.json` with all milestones.

| Active time | Global batch | Learning rate |
|---|---:|---|
| 0 to 2 h 24 min | 7 | Linear warmup from a floor of 8e-7 to 8e-4 |
| 2 h 24 min to 19 h 12 min | 7 | 8e-4 |
| 19 h 12 min to 24 h | 14 | Two microsteps per rank, 8e-4 × √2 |
| 24 h to 48 h | 14 | Linear decay to zero |

The schedule preserves the fractions from the sizing runs. Its batch
and LR choices were common to all sizes. They were not swept independently.
AdamW uses betas 0.9 and 0.95, weight decay 0.05, gradient clipping at
1.0, BF16 autocast and BF16 gradient exchange. EMA uses decay 0.995 after
100 updates of warmup. HFF is estimated from the clean high image and
dropped independently on 10% of presentations. The conditioning source
uses bilinear downscaling on 80%, JPEG on 6%, nearest and antialiased bilinear filtering
on 4% each, bicubic and Lanczos on 3% each. JPEG affects RGB only.
The default corruption strength is drawn per new pair. The flow time,
noise and HFF mask are resampled on each presentation.

### Data coverage

The [producer](../../src/stdev/pipelines/ayvae/pretrain/producer.py)
builds rolling windows of 3,584 pairs and stays up to three windows ahead.
The first two windows reference existing files under the scaling directory.
Keep those inputs in place. Subsequent windows use pinned source shards and
the H3 image crop and target-size functions. Each committed window has
896 pairs each from ReLAION, 4KLSDB, curated-danbooru-2026 and PrismLayersPro.
Prism supplies nontrivial straight alpha. Smaller valid layers with a short
side of 300–511 px are enlarged to a 512 px short side before cropping.
Opaque images use the encoder's true all-opaque posterior at that shape.

Each of eight logarithmic area bands from 512² through 2048² has 448 pairs
after rounding. Sides are multiples of 64 between 512 and 4096. Aspect draws
mix jitter around the source aspect with log-uniform draws from 1:4 to 4:1.
Fitting the source and rounding change the realized aspect distribution.
The quota table assigns more large crops to 4KLSDB and ReLAION. Equal image
counts therefore give different shares of the training tokens. The initial
10,752 pairs contained 1,138 shapes, 44.45% landscape, 48.46% portrait,
7.10% square and 16.21% with an aspect of at least 2:1 in either direction.

Each window is shuffled four times. The seven images in a microstep have
similar target areas to limit synchronization stalls. Payload digests are
unique within a window. A source image can recur with a new crop in later
windows. Four presentations apply to each encoded pair, with a partial
last window at the time limit. The online cache retains the windows needed
by the last two local checkpoints.

### Pause, inspect and resume

The [control command](../../scripts/pipelines/ayvae/control.py) uses the
production run by default. All live checks also work while training is active.
Adding `--wait` blocks until the action finishes. Without it, the request
is queued. A hot pause saves a local checkpoint and both sets of inference
weights at an update boundary. The training ranks stay resident and serve
requests. The training clock stays fixed.

```bash
control=scripts/pipelines/ayvae/control.py
.venv/bin/python -I "$control" status
.venv/bin/python -I "$control" pause --wait
.venv/bin/python -I "$control" visual --weights both --wait
.venv/bin/python -I "$control" axis --weights raw --wait
.venv/bin/python -I "$control" resume --wait
```

To request an extra R2 checkpoint, use
`.venv/bin/python -I "$control" checkpoint --wait`.
To release all devices use `.venv/bin/python -I "$control" stop --wait`.
This saves state, uploads to R2 and drains pending jobs. Relaunch to
continue. The file controls are `control/pause` (remove to resume),
`control/checkpoint` and `control/stop`.

Run an evaluation on a retained snapshot even after stopping.

```bash
.venv/bin/python -I "$control" axis --snapshot hour_12 --weights ema --wait
```

This uses the running evaluation worker when available. Offline it runs
the queued checks in the foreground and defaults to GPU 3. A snapshot
name can also be a saved `step_NNNNNNNNN` stem. The two latest step
snapshots and the hour 1, 12, 24 and 48 snapshots are retained. Jobs pin
their own immutable weights while pending.

When comparing saved snapshots, queue them in increasing step order.
The TensorBoard server can hide later points when an older evaluation
writes to the same tags. The original event files and benchmark JSON
remain intact. To restore a hidden step, append its original summary
events in step order to `tensorboard/evaluation/` with `EventFileWriter`,
preserving steps and wall times. Verify both steps in the scalar and
image views.

### Evaluation, logs and storage

The [production measurements](../../reports/ayvae/pretrain.md) include
the full checks and references. Run
`CUDA_VISIBLE_DEVICES=3 .venv/bin/python -I scripts/pipelines/ayvae/visual_references.py`
once to score the Ay oracle and decoded-low bicubic on precisely the 30
inspection cases. This writes separate `benchmarks/references/` and
`tensorboard/references/` results. Use the encoder device between full checks.

The [30 fixed Axis images](../../src/stdev/pipelines/ayvae/pretrain/selection.py)
cover all eight categories. The selection includes small storefront lettering,
chip labels, distant and close faces, foliage, fur and wet surfaces.
`benchmarks/selection.json` identifies the source, detail and crop center.
Every completed hour evaluates raw weights on these images. Each result
directory `benchmarks/hour_XX/visual/raw/` holds 30 full-resolution PNGs in
`samples/`, 30 comparisons in `details/`, `images.json` and `metrics.json`.
The panels show bicubic upsampling of the low RGB image, prediction and
ground truth from left to right. To build a portable HTML file with all 30 panels and their individual scores, run
`.venv/bin/python -I scripts/pipelines/ayvae/gallery.py hour_01`.
Pass a different check label and optionally `--weights ema` for another snapshot.
The file `inspection.html` in that visual result directory includes the PNGs and works offline.

The hourly pass measures PSNR, low-resolution roundtrip MSE and chroma CIEDE2000. It skips feature extraction.

Hours 1, 12, 24 and 48 also run full Axis v1 1k with raw weights. Hour 48
adds EMA. Look for `benchmarks/hour_XX/axis/raw/metrics.json` and `done.json`
at the hour directory after all components finish. Full evaluations include
FID and native 256 px patch FID. Both checks use the clean opaque RGB task
512² → 1024² with the Ay teacher, seed 0, null HFF and four corrected Euler
calls at shift 1.25 and correction 0.55. The hourly checks reuse each image's
canonical noise slot from the full batches of eight. The [reference rows](../../reports/ayvae/scaling.md#decoded-check)
are 0.2945 patch FID for the high Ay oracle and 7.6734 for decoded Ay plus
bicubic. For opacity, inspect the training loss broken down by channel and
source. Axis is an RGB benchmark.

For an independent full Axis sampler check, select an idle GPU and a
retained snapshot. The [sampler benchmark](../../scripts/analysis/ayvae_scaling/sampler_axis.py)
uses the production decoder, seed, noise slots and HFF setting. A zero
correction selects plain Euler. For example, reproduce the 30-call
reference after pretraining with

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/ayvae_scaling/sampler_axis.py \
    --snapshot outputs/training/ayvae_pretrain_v1/snapshots/hour_48.safetensors \
    --weights ema --calls 30 --shift 2 --correction 0
```

Results go to `outputs/analysis/ayvae_pretrain_v1/sampler_<step>/`.
Distinct settings can run in parallel once the standard evaluation has
populated both FID reference caches. The command preserves existing
results and leaves the scheduled four-call evaluation unchanged.

To compare the production loss with the sizing fit, use raw snapshots,
the original 1,024-pair scaling validation cache, `7/linear.npy` from
`ayvae_scaling_v1`, and `fit.json` from the sizing analysis. Run between
Axis jobs with enough committed data ahead of the trainer.

```bash
study=scripts/analysis/ayvae_scaling
root=outputs/training/ayvae_pretrain_v1
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -I "$study/pretrain_loss.py" \
    "$root/snapshots/hour_01.safetensors" "$root/snapshots/hour_12.safetensors"
.venv/bin/python -I "$study/plot_pretrain_loss.py"
```

Append later snapshots to the first command in step order. The
[validation script](../../scripts/analysis/ayvae_scaling/pretrain_loss.py)
checks the calibration vectors and exactly replays the linear reference
for each partition before scoring the network. It writes per-image
scores, token-weighted means and paired differences to
`outputs/analysis/ayvae_pretrain_v1/validation/` and scalars to
`tensorboard/validation/`. The
[plot](../../scripts/analysis/ayvae_scaling/plot_pretrain_loss.py)
uses a continuous metrics log through the latest scored snapshot.
It keeps online training and fixed validation losses on separate axes.

Open the existing TensorBoard service on the machine and filter runs by
`ayvae_pretrain_v1`. It reads `tensorboard/` for training and
`tensorboard/evaluation/` for comparisons, class metrics and full Axis
scores. Training scalars are written at most 50 updates or about 30 active
seconds apart. `logs/metrics.jsonl` records the same values. Monitor
token-weighted losses, RGB and alpha, LR, gradients and clipping, batch
size, active time, coverage, throughput per GPU, imbalance, cache
lead, queue lengths, memory, disk and restarts. The trainer saves a full
local checkpoint every half hour and retains two. Every third hour,
including hour 48, the uploader pins a checkpoint, transfers it to R2 and
checks remote size and SHA-256 metadata. The 16 scheduled objects remain
on R2, about 129 GB in total. Look under `uploads/` for receipts.

### Bring-up on 2026-12-16

The compiled 502M model reached 33,247 target tokens/s in a 400-step
single-device shape sweep. A second single-device pass with the real
crop stream gave 31,117 tokens/s with one image per update and 32,023
with two. Retain the dynamic block compile and the eager depthwise
convolution in [model.py](../../src/stdev/pipelines/ayvae/model.py).
The shift and convolution graph variants compiled during warmup.
No further recompiles appeared during the 300-step production-layout test.
The test included the optimizer, rank-local EMA, loader, all-reduced clock
and metrics. These rates are global target tokens per active second.

| Seven training devices | Activation budget | Batch 7 | Batch 14 | 40/60 weighted | Peak GiB |
|---|---:|---:|---:|---:|---:|
| 0 through 6 | 9 GiB | 166,860 | 189,999 | 180,743 | 22.98 |
| 0, 1, 2, 4, 5, 6, 7 | 12 GiB | 196,245 | 206,579 | 202,445 | 24.70 |

Both the device placement and the activation budget changed between
measurements. Their separate effects were not measured. For the second
run the largest interval mean rank area imbalance was 1.010 and the
maximum interval mean loader wait was 0.923 ms per update. A separate
activation test with two maximum-size crops in succession covered 2048²,
1024 × 4096 and 4096 × 1024 targets. Its peak over all shapes was 22.59 GiB.

One complete online window, including fresh downloads and initialization,
took 443.6 seconds for 3,584 pairs across 817 shapes, or 173,856 encoded
target tokens/s. Four presentations per pair cover the measured training
demand with headroom on that window. A 30-image visual check on the
502M test snapshot took 30.0 seconds and peaked at 8.17 GiB.
The full Axis path was exercised separately on the tiny trainer. The
preflight also covered requests during pause, draining, reloading a
seven-rank checkpoint and restoring a full 8,037,488,598-byte test file
from R2 with a matching SHA-256. The 48-hour schedule simulation triggered
96 local checkpoints, 16 upload requests and 48 visual jobs.

## Fixed-grid fine-tuning after pretraining

The [30-minute experiment](../../reports/ayvae/grid_finetune.md) uses
the completed FP32 raw checkpoint at step 165351. It reads committed
latent windows 116–118 from the original data run. Preserve them to
repeat this exact experiment. The final snapshot on R2 is sufficient
for inference and evaluation without the training cache.

From the repository root, set the same distributed environment as for
the base. Use a fresh output run name. The smoke test writes a separate
run with a `_smoke` suffix. These commands run on all eight GPUs.

```bash
export NCCL_CUMEM_HOST_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
trainer=scripts/pipelines/ayvae/finetune_grid.py
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$trainer" --run-name ayvae_grid_v2 --smoke
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$trainer" --run-name ayvae_grid_v2
```

To evaluate the saved original run with four calls, run the following
command on a machine with the 1,000-pair Axis cache and Ay teacher.
The other sampler configurations are listed in the report.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/ayvae_scaling/sampler_axis.py \
    --run-name ayvae_grid_v1 --weights raw --calls 4 --shift 1.25 --correction 0.55 --visual
.venv/bin/python -I scripts/pipelines/ayvae/gallery.py final_raw_4_1.25_0.55 \
    --run-name ayvae_grid_v1 --weights raw
```

The sampler reads `snapshots/final.safetensors` from the named run.
It preserves existing full results. The optional visual check saves
predictions, fixed details and scores for 30 examples in the named
run's benchmarks directory. The gallery command also works on existing
visual outputs.

### Matched noise distribution comparison

Add `--compare` to both eight-rank commands above and choose a fresh
prefix such as `--run-name ayvae_noise_v2`. Suffixes `_continuous`,
`_plateau`, `_endpoint` and `_grid` identify the four output runs.
Each pair of GPUs accumulates four examples per rank. The eight ranks
share the elapsed time used for learning rate and stopping. Gradients
are exchanged only within each pair. The smoke test adds `_smoke`
after each distribution name. Check matching data digests, token and
update counts in the four `finished.json` files. The per-example times
appear in `logs/metrics.jsonl` as `levels`.

Use the sampler command above with each suffixed run name. For the
optional q006 diagnostic, run
`.venv/bin/python -I scripts/analysis/ayvae_scaling/noise_probe.py ayvae_noise_v2_plateau`
with the q006 pair cache available. The output `noise_probe.json` in
the run's analysis directory gives per-image velocity MSE at 11 times
in overall, RGB, alpha order.

### One-hour endpoint fine-tune

The [edge trainer](../../scripts/pipelines/ayvae/finetune_edge.py) uses the same
FP32 raw base and cached RGBA windows as the four-arm comparison. Each update
uses eight GPUs, two examples at pure noise and six standard logit-normal draws.
It initializes a fresh AdamW and EMA. The base EMA parameters are 0.995 decay
and 100 warmup updates. Use the distributed environment from the grid example.

```bash
trainer=scripts/pipelines/ayvae/finetune_edge.py
run=ayvae_edge_v2
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$trainer" --run-name "$run" --smoke
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$trainer" --run-name "$run" --smoke
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$trainer" --run-name "$run"
```

The first smoke command stops at step two and the second resumes through
step four. Use a fresh run name for a new experiment. Repeating the normal
command resumes an interrupted run from its latest checkpoint. The original
cache order, all eight ranks and the same code version are required for
recovery. Checkpoints include both FP32 networks, optimizer, RNG states and
active training time. The two most recent recovery files are retained.
Snapshots contain both BF16 networks and FP32 calibration. Use the existing
sampler command with the edge run name and either raw or ema weights.

During training create `control/pause` in the run directory to save and
pause. Remove it to continue. Create `control/checkpoint` to save and
continue, or `control/stop` to save and exit. Remove any remaining pause
file before relaunching. Automatic saves occur every 15 active minutes.
The final snapshot is `snapshots/final.safetensors`. Upload and evaluation
are separate from the trainer. The original run's local orchestration uses
`dev/edge/run.sh` to invoke both on successful completion.

### One-step RF with guidance

Use the distributed environment from the grid fine-tune. The Edge final dual snapshot and FP32 step 4201 checkpoint must be present locally, plus pretrain windows 116–118. For a fresh run use a new RUN constant in `src/stdev/pipelines/ayvae/rf.py` for both the pair and training directories. Keep at least 35 GiB free. Launch in a background terminal with logs under the training run.

```bash
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 scripts/pipelines/ayvae/rf_pairs.py
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 scripts/pipelines/ayvae/rf_train.py
```

Generation shuffles area-matched batches and stratifies 20 batches at a time. The first 47 blocks are reserved for null conditions to allow reuse of the original run's 376 null pairs. On a clean run leave prior seconds at zero. For interrupted generation use `--prior-seconds` to account for work already done before completion. Never reuse the cache across teacher or schedule changes. Training reads the remaining seconds from complete.json, takes a midpoint snapshot, and writes a final FP32 recovery file and dual BF16 snapshot. Controls are the same pause, stop and checkpoint files as for Edge. Upload the final files separately. The base teacher and student share the sampler. The loader detects guidance projection keys. Set calls to one, shift to one and correction to zero for the student.

```bash
.venv/bin/python -I scripts/analysis/ayvae_scaling/sampler_axis.py --run-name ayvae_rf_v1 --weights ema --calls 1 --shift 1 --correction 0 --visual
.venv/bin/python -I scripts/analysis/ayvae_scaling/sampler_axis.py --run-name ayvae_rf_v1 --weights ema --calls 1 --shift 1 --correction 0 --target-hff --guidance 1.5 --visual
.venv/bin/python -I scripts/analysis/ayvae_scaling/rf_speed.py
```

For Edge comparisons use six calls, shift 1.25 and correction 0.55. Target HFF reads the high-resolution reference. For deployment pass a desired HFF scalar or vector to sample, or omit HFF with guidance 1. The student accepts guidance as conditioning and always takes a single forward pass.

### Pruned 102.56M and 20.28M one-call students

Use eight 32 GiB GPUs with the 216,200 scaling pool inputs, Edge and RF
dual snapshots and the RF FP32 recovery checkpoint at step 2810. The
[producer](../../src/stdev/pipelines/ayvae/compact.py) uses the original
scaling train split. Reserve 60 GiB of shared memory for a rolling set of
three streams of 40 shards of 160 examples. Reserve 30 GiB local disk
for checkpoints and diagnostics. Use a fresh run namespace for a new
trial, including the student names, shared memory path and launch scripts.
The first run uses `ayvae_compact_v1`, `ayvae_s100m_v1` and `ayvae_s20m_v1`.

For a fresh smoke test run the producer with `--produce 0 --smoke` on
GPU 0 and simultaneously repeat for 1 and 2 on their own GPUs. The
entry point is `.venv/bin/python -I scripts/pipelines/ayvae/compact.py`.
Then run the student.sh invocations below twice each. The first invocation
stops after two updates and the second restores and saves after four.

```bash
dir=scripts/pipelines/ayvae/compact_run
bash "$dir/student.sh" 100 --smoke
bash "$dir/student.sh" 20 --smoke
.venv/bin/python -I "$dir/check.py" 100 final smoke
.venv/bin/python -I "$dir/check.py" 20 final smoke
```

The [launcher](../../scripts/pipelines/ayvae/compact_run/start.sh) runs
from the repository root in a background terminal. Use
`bash scripts/pipelines/ayvae/compact_run/start.sh` and one
`.venv/bin/python -I scripts/pipelines/ayvae/compact_run/watch.py` to get
an error or exit notification. The shared run logs contain producer,
evaluation and upload logs. Individual training logs and control
directories belong to each student. Both students use batch eight,
pure-noise paired RF, and separate clocks. A producer writes a new shard
and atomically advances its ready file. The [trainer](../../scripts/pipelines/ayvae/compact.py)
reshuffles the latest ten shards per stream at each local epoch. Only
committed shards are sampled. The cache is temporary. It can be recreated
from the source data, teacher weights and deterministic plans. Do not
resume an epoch against a different source split.

Use `control/checkpoint` for a manual save. Pause under `control/pause`
and remove to resume. A long pause can outlive the memory cache.
Stop all workers together for an extended suspension. To restore a stopped
student on this host, run its student.sh command without the smoke flag.
The latest local recovery file restores the model, optimizer, EMA, clock
and epoch position. If the old shard cursor is too stale on restart the
trainer begins a fresh epoch from the latest available shards. Check for
stale supervisor or job receipts before restarting orchestration. The
pre-decay checkpoint remains as `before_decay.pt` and final raw and EMA
inference weights are together in `snapshots/final.safetensors`.

### Matched compact DMD trials

Use the original five-hour student FP32 checkpoints, the continuous
pretrain FP32 checkpoint at step 165351 and the paired RF cache. Run
the [DMD training script](../../scripts/pipelines/ayvae/dmd.py) in a
background terminal with eight ranks. Use a fresh tag for a repeat.

```bash
source scripts/pipelines/ayvae/compact_run/env
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    scripts/pipelines/ayvae/dmd.py --smoke --tag v3
.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    scripts/pipelines/ayvae/dmd.py --seconds 2460 --tag v3
```

Ranks 0–3 refine the larger model and ranks 4–7 the smaller one.
Within each group the runs are paired, half, equal and double.
Use the one-call RF benchmark command with the new run names,
for example `ayvae_dmd_20_double_v3`. The comparison gallery expects
the original v1 evaluation directories.

## FLUX.2 RGB translator pilot

Use the [timing report](../../reports/ayvae/flux_translator.md) for parents and results. These commands assume a fresh run directory, eight cards, the scaling source cache, the same Axis RGB and Ay arrays as pretraining, and the parent weights. Reserve 45 GiB for disposable pairs and intermediate EMA files. A RAM-backed symlink at `data/cache/pairs/ayvae_flux_v1` works. Preserve the final weights under outputs. The first command downloads the gated small decoder including its encoder.

```bash
source scripts/pipelines/ayvae/compact_run/env
.venv/bin/python -I scripts/setup/download_models.py --name flux2_small_decoder
mkdir -p data/cache/pairs/ayvae_flux_v1
launch_translator() {
  local devices="$1" workers="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="$devices" .venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node="$workers" "$@"
}
launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_pairs.py"
.venv/bin/python -I -c 'from stdev.pipelines.ayvae.translator import fit; fit()'
launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_train.py" flow 3600
launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_rf.py"
launch_translator 0,1,2,3 4 "$P/translator_train.py" rf 720 &
launch_translator 4,5,6 3 "$P/translator_train.py" 100 720 &
launch_translator 7 1 "$P/translator_train.py" 20 720 &
wait
devices=(flow flow_2100 rf 100 20 flux ay ridge)
for device in "${!devices[@]}"; do
  CUDA_VISIBLE_DEVICES="$device" .venv/bin/python -I "$P/translator_axis.py" "${devices[device]}" &
done
wait
.venv/bin/python -I scripts/analysis/ayvae_scaling/translator_gallery.py
```

The 35-minute comparison requires a run longer than 35 minutes. Time is broadcast in floating point on every rank. Changing the receiver to an integer breaks rank synchronization. Each new run needs a fresh curve log. Use `stdev.pipelines.ayvae.translator.restore` on the EMA file. Given normalized unpatchified FLUX.2 codes, call `align`, then `sample`, and return `(base + stats["std"] * residual) * stats["scale"] + stats["center"]` to the Ay RGB decoder. Use unit Gaussian noise and false HFF mask for the default benchmark.

### Quality refinement

Using the same environment and launcher, run `launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_train.py" flow 1800 --refine`. This initializes from the pilot flow EMA with a fresh optimizer. Both the EMA export and `raw.safetensors` land under `outputs/training/ayvae_flux_v1_quality/`. Benchmark with `.venv/bin/python -I scripts/pipelines/ayvae/translator_axis.py quality --noise 0.4 --calls 4`, adding `--raw` for the matched raw run. Noise scales the initial Gaussian only. Render the selectable crop gallery with `.venv/bin/python -I scripts/analysis/ayvae_scaling/translator_quality.py` after the pilot gallery and quality sweep.

### Direct compact comparison (q012)

With the original pilot pair cache, ridge calibration, source files and pre-DMD raw 100M upscaler available, use the launcher above for `launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_pairs.py" --extra`. Allow 16 GiB of additional RAM-backed cache for new crops and about 7 GiB for timed EMA exports. In a background terminal run `bash scripts/pipelines/ayvae/translator_round.sh all` on a fresh set of run directories. Stages `smoke`, `train`, and `axis` also work separately. The four trials bypass RF sampling entirely. Labels beginning with `q012` identify the compact trials. The regression export predicts negative residual at unit time, so pass zero noise with one call. Flow exports support one or more calls. Use `.venv/bin/python -I scripts/analysis/ayvae_scaling/translator_quality.py --compact` after the pilot and compact benchmarks to generate the selectable comparison.

### One-hour multiresolution compact refinement

Use the FLUX.2 pilot cache, the original image and parquet sources, and the q012 warm flow EMA. Reserve an additional 50 GiB of pair cache plus 4 GiB for atomic recovery writes. The following commands reuse the environment and launcher from the pilot.

```bash
.venv/bin/python -I "$P/translator_multires.py" --stage
launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_multires.py"
launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --smoke
launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --smoke --resume
launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py"
```

Launch the job in a background terminal. Each shard with a completed HFF sidecar is reused, so preserve its original plan and source order. If changing the cache or augmentation, use a fresh cache. The trainer reads `control/{pause,stop,checkpoint}` relative to `outputs/training/ayvae_flux_v1_production`. Remove pause to continue. Use `--resume` after an interruption with the same assets, layout and world size. The clock includes periodic validation and checkpoint overhead. EMA snapshots and rolling optimizer state are in `checkpoints/`. The pilot machine used RAM-backed storage for this directory and the pair cache. Back up the recovery file as well as both final exports before releasing the machine.

For evaluation use `.venv/bin/python -I "$P/translator_axis.py" production --noise 0 --calls 2`. Repeat with 1 and 4 calls, and separately at two calls with `--raw`, `--medium`, `--target-hff`, and `--target-hff --guidance 1.5`. The last two need reference pixels. The medium run uses the WiT joint decoder and a cached opaque alpha code. Run `scripts/analysis/ayvae_scaling/translator_shapes.py` for the held-out size probe and `scripts/analysis/ayvae_scaling/translator_quality.py --production` for the crop comparison after the pilot, q012 and production evaluations.

### Qwen Image 2.1 to AyVAE RGBA

The Qwen compact flow starts from the raw pre-DMD 100M Ay upscaler. It uses Qwen's normalized 64-channel posterior modes at stride 16, with an explicit input alpha channel even on opaque examples. The output is raw Ay 32 RGB plus 16 alpha channels at stride 8. Use `restore`, `align` and `sample` from `stdev.pipelines.ayvae.translator`. Pass the normalized Qwen codes without the singleton time dimension to align and sample. Initial residual noise has the shape of the aligned base. Decode `((base + stats["std"] * residual) * stats["scale"] + stats["center"])[:, :, None]` using `SteppeRGBAVAE(TEACHER).decode_raw`. The current window implementation requires image dimensions divisible by 64.

Use the pilot launcher function and environment above. Staging needs the original scaling cache, Prism layer binaries, the pilot inputs.txt, the multiresolution FLUX source plan with staged Danbooru files, Axis, the Ay calibration file and the pre-DMD 100M upscaler. Only the input manifests and image sources are shared with FLUX.2. The Qwen pairs are encoded independently. Reserve about 74 GiB for pairs, including fixed validation and Axis, plus space for recovery and temporary snapshots. This machine used a RAM-backed symlink at `data/cache/pairs/ayvae_qwen_v1` and for each run's checkpoints directory. Source paths are absolute in the plan. Keep it paired with its shards.

```bash
.venv/bin/python -I scripts/setup/download_models.py --name qwen_image_2_1_vae
mkdir -p data/cache/pairs/ayvae_qwen_v1
.venv/bin/python -I "$P/qwen_pairs.py" --plan
launch_translator 0,1,2,3,4,5,6,7 8 "$P/qwen_pairs.py"
.venv/bin/python -I "$P/qwen_calibrate.py"
for stage in square multi; do
  launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --qwen "$stage" --smoke
  launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --qwen "$stage" --smoke --resume
  launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --qwen "$stage"
done
```

Run stages in a background terminal with exit notification. The square stage takes 45 minutes and publishes `ayvae_qwen_v1_square`. The multi stage takes 75 minutes, initializes from square EMA and publishes `ayvae_qwen_v1`. The recovery and control protocol is the one documented above. Each cache record stores Qwen codes rearranged with pixel shuffle to 16 full-grid channels next to 48 Ay channels. The trainer reverses this storage transform before applying the projection.

Run `.venv/bin/python -I scripts/pipelines/ayvae/qwen_axis.py` with each of `--native`, `--calls 1`, `--calls 2`, `--calls 4`, `--calls 2 --raw`, `--calls 2 --noise 1`, `--calls 4 --noise 1`, and `--calls 2 --target-hff` on separate devices. Each also measures 64 transparent and 64 opaque held-out examples. Render the comparison with `.venv/bin/python -I scripts/analysis/ayvae_scaling/qwen_gallery.py`. The transparent PNGs preserve straight alpha. The held-out layer split is file-disjoint, without a guarantee of separation by originating artwork.

The optional RGB noise comparison runs `qwen_axis.py` at 2 and 4 calls with `--noise 0.5`, then with `--zero-alpha-noise` at noise scales 0.5, 0.75 and 1. This sets only the last 16 channels of the initial residual noise to zero. The Ay alpha output is still predicted. Rebuild the gallery after generating all scores.

### Ming Image 0.2 Design to Ay RGBA

Use the same four-source plan, holdouts, two stages and evaluation procedure as Qwen above. Keep a separate pair directory and fit the projection from Ming codes. The Ming wrapper uses its own channel statistics. For inference use `encode_source` from `stdev.pipelines.ayvae.rgba_source` or apply `pixel_unshuffle(codes[:, :, 0], 2)` to the normalized 16-channel stride-8 posterior mode. This packs each 2×2 neighborhood into 64 channels at stride 16. Native decode reverses the packing. Use the Ming calibration and model with the Ay reconstruction formula above.

```bash
.venv/bin/python -I scripts/setup/download_models.py --name ming_image_vae
mkdir -p data/cache/pairs/ayvae_ming_v1
.venv/bin/python -I "$P/qwen_pairs.py" --ming --plan
launch_translator 0,1,2,3,4,5,6,7 8 "$P/qwen_pairs.py" --ming
.venv/bin/python -I "$P/qwen_calibrate.py" --ming
for stage in square multi; do
  launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --ming "$stage" --smoke
  launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --ming "$stage" --smoke --resume
  launch_translator 0,1,2,3,4,5,6,7 8 "$P/translator_production.py" --ming "$stage"
done
```

Append `--ming` to each Axis and gallery command above. The run names are `ayvae_ming_v1_square` and `ayvae_ming_v1`. Preserve the calibration, plans, Axis and validation slices when reclaiming pair storage. Regenerate full training shards before resuming if they were evicted.

### Compact RGB translator series

Launch one eight-GPU job at a time from the same source files as Ming above. Each run builds its own matched dataset, projection, square and multiresolution training runs. The source format is the normalized image-mode posterior without a time dimension. Use `encode_rgb` in `stdev.pipelines.ayvae.rgb_source` to pack stride-8 inputs with 2×2 pixel unshuffle. Stride-16 inputs are already packed. All sources use 32 raw Ay RGB target channels on the stride-8 grid. Use `restore`, `align`, `sample` and the same reconstruction formula as Qwen, then the Ay High RGB branch as in the [Axis evaluator](../../scripts/pipelines/ayvae/qwen_axis.py). Use `--rgb <source>` for the evaluator, pair preparation and calibration. The trainer takes `--rgb <source> square` or `--rgb <source> multi`.

```bash
source scripts/pipelines/ayvae/compact_run/env
uv pip install --python .venv/bin/python --no-deps timm==1.0.26
.venv/bin/python -I scripts/setup/download_models.py --name wan2_1_vae h3_vae sdxl_vae flux1_vae sd15_vae sd3_5_vae kvae_2d_3_0 dinac3_96
.venv/bin/python -I -u "$P/translator_series.py" --scratch /dev/shm/series \
  --sources wan21 h3image sdxl flux1 sd15 sd35 kvae30 dinac3
```

Run in a detached terminal with exit notification. The launcher uses 45 + 75 minutes for the first four and 22.5 + 37.5 minutes for the last four. Encoding, smoke, resume, Axis and backup are extra. Wan uses image mode. H3 uses the image model with its released tiling defaults. SD 1.5 uses the same diffusers KL adapter as SDXL with its own weights and scaling. dinac3 uses whitened codes from [v2.0](https://huggingface.co/data-archetype/dinac3_96/tree/ff24b300475030e703c82aca054b4e78184281e8), with the local Python source checked against a digest and compilation disabled.

Reserve 76 GiB of free scratch and 26 GiB of free disk for the sequence after installing weights and staging inputs. Scratch backs a symlink under the pair cache for each source. Free space is checked before preparing pairs and before both stages. Each stage saves raw and EMA safetensors with calibration embedded. The launcher uploads both and the full recovery file to the checkpoints bucket, checks remote sizes and clears local recovery and smoke snapshots. It runs native and seven translated Axis variants immediately after the second stage and retains scores, crops and encoded Axis inputs. Training pairs are evicted after successful evaluation and uploads. Regenerate the pairs to resume a completed run.

Job logs and success receipts are under `outputs/training/ayvae_<source>_v1/logs` and the corresponding `_square/logs`. To continue after interruption, correct the issue and repeat the launcher command in the same workspace. It skips successful commands and resumes incomplete timed training from the latest local recovery file if present. A control stop ends the series. Remove the stop file before continuing. For a temporary break use the active stage's `control/pause`.

### Qwen Image 2.1 paired speed and quality checks

From the Qwen workspace with the final EMA and the encoded Axis and validation slices, run each of these eight jobs on a separate GPU. For the second wave append `--fresh` to each command, including native. Use `--paired-speed` in both waves. The paired flag uses the BF16 channels-last translator and saves to a separate analysis directory. The fresh flag sets channels-last convolution weights on the native baseline and uses a new Gaussian draw per image, with a generator seeded at 917 after timing. Zero alpha noise still predicts all 16 opacity channels.

```bash
source scripts/pipelines/ayvae/compact_run/env
qwen_wave() {
  local gpu=0 args pid
  local -a pids=() flags=()
  for args in "$@"; do
    read -r -a flags <<<"$args"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I "$P/qwen_axis.py" --paired-speed "${flags[@]}" &
    pids+=($!)
    gpu=$((gpu+1))
  done
  local failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}
qwen_wave '--native' '--calls 1' '--medium --calls 1' '--medium --calls 2' \
  '--medium --calls 3' '--medium --calls 4' \
  '--medium --calls 2 --noise 0.5 --zero-alpha-noise' \
  '--medium --calls 4 --noise 0.5 --zero-alpha-noise'
options=('--native --fresh')
for pair in '1 0.5' '1 1' '2 0.5' '2 0.75' '2 1' '4 0.75' '4 1'; do
  options+=("--fresh --medium --calls ${pair% *} --noise ${pair#* } --zero-alpha-noise")
done
qwen_wave "${options[@]}"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/analysis/ayvae_scaling/qwen_speed.py
.venv/bin/python -I scripts/analysis/ayvae_scaling/qwen_gallery.py --paired-speed
```

The isolated speed check expects the retained `27_0.holdout.npy` from the square shard. Use the first 16 examples of `27_0.npy` if the full cache is still present. The gallery uses both completed waves. Results are in `outputs/analysis/ayvae_qwen_v1_speed`.

### Qwen four-step to one-step self-distillation

Start with the Qwen EMA, source files and paired-speed evaluation above. The generator uses the retained validation slices and re-encodes the first 2,048 square training examples. It stores four-call standardized residual targets and source codes in roughly 4.25 GiB under the Qwen pair cache. The smoke and timed run write separate exports, leaving the teacher untouched. The short experiment uses a fixed endpoint loss and saves at completion.

```bash
source scripts/pipelines/ayvae/compact_run/env
rf=(.venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 "$P/qwen_rf.py")
"${rf[@]}" --generate
"${rf[@]}" --seconds 4
"${rf[@]}" --seconds 600
cases=()
for option in '--medium --noise 1' '--medium --noise 0.75' '--medium --noise 0.5' '--medium --noise 0' '--medium --noise 1 --raw' '--medium --noise 0.5 --raw' '--noise 1' '--noise 0.5'; do
  cases+=("--rf4 --fresh --calls 1 --zero-alpha-noise $option")
done
qwen_wave "${cases[@]}"
.venv/bin/python -I scripts/analysis/ayvae_scaling/qwen_gallery.py --rf4
```

Use the `qwen_wave` function above. The student lives under `ayvae_qwen_v1_rf4`. Restore its weights with the translator loader and explicitly pass `calls=1` to `sample`. Use null HFF, guidance 1 and zero initial noise in the 16 alpha channels. The gallery writes `rf4.html` beside the paired speed results.

### Compact four-step and one-step release pairs

The [RF training entry point](../../scripts/pipelines/ayvae/qwen_rf.py) accepts a source and a monotonic deadline. Run each job in a background terminal on eight GPUs. Start with the Qwen RF pair above, all compact base exports, the original image sources and plans, the preserved validation slices for Qwen and Ming, the encoded Axis inputs and the source VAEs. The release pass used the 102M FLUX.2 production base, named `production`. Its four-source RF inputs come from the Qwen plan. RGB sources composite layers before encoding. Only Qwen and Ming predict alpha. The all-opaque code is precomputed once for RGB Medium decoding.

```bash
set -e
source scripts/pipelines/ayvae/compact_run/env
for name in ming wan21 h3image sdxl flux1 sd15 sd35 kvae30 dinac3 production; do
  run="ayvae_${name}_v1_rf4"
  pairs="data/cache/pairs/ayvae_${name}_v1/rf4"
  if [[ "$name" == production ]]; then
    run=ayvae_flux_v1_production_rf4
    pairs=data/cache/pairs/ayvae_flux_v1/rf4
  fi
  logs="outputs/training/$run/logs"
  mkdir -p "$logs"
  df -h . /dev/shm
  deadline=$(.venv/bin/python -I -c 'import time; print(time.monotonic()+594)')
  .venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$P/qwen_rf.py" --source "$name" --deadline "$deadline" >"$logs/train.log" 2>&1
  pids=()
  for file in final.safetensors raw.safetensors; do
    .venv/bin/python -I scripts/storage/upload_checkpoint.py "outputs/training/$run/$file" \
      --bucket checkpoints --key "$run/$file" >"$logs/$file.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  rm -f "$pairs"/{0..7}.npy
  touch "$logs/complete"
done
.venv/bin/python -I -u "$P/translator_release.py"
.venv/bin/python -I scripts/analysis/ayvae_scaling/translator_gallery.py --release
```

The six-second reserve allows for exports and teardown. Upload time is additional. Only the current source's RF shards are needed. Each source has 2,048 training and 128 held-out examples. Completed runs refuse to overwrite the final export. Remove completed names from the loop when resuming. The [release evaluator](../../scripts/pipelines/ayvae/translator_release.py) checks both raw and EMA on R2, then schedules 44 Axis jobs on eight workers. It reuses completed scores. Use a fresh results directory for a new weight set. The gallery also requires the earlier native crops and the ground-truth crops from the Ming gallery.

The R2 object list is in `outputs/analysis/ayvae_release/checkpoints.json`. Select the EMA entries for release. Use the original source wrapper and packing for both checkpoints. For the latent sampling call, supply `calls=4` for the base and `calls=1` for the RF student. The sampler defaults to four. Both use null HFF and guidance 1. The comparison uses new unit-scale Gaussian RGB noise and zero alpha noise. The student is specialized to this endpoint.

### Restoring the 2026-12-20 translator candidates

For inference skip the training caches. Start at the repository root with [machine setup](../setup.md), including R2 credentials. Use the [checkpoint manifest](../../reports/ayvae/translator_checkpoints.csv) to restore only the desired files. The following example selects both Qwen EMA models. Remove the source filter to restore all 22 EMA files. This places each file directly under its training run, where the evaluator looks for it. The generic download CLI puts it one directory deeper under `checkpoints/`. The local SHA-256 values were computed from the evaluated exports. This check also catches an incorrect existing file of equal size.

```bash
.venv/bin/python -I scripts/pipelines/vae/export.py --restore
.venv/bin/python -I scripts/pipelines/vae/export.py --restore --joint-run vae_wit_v1
.venv/bin/python -I - <<'PY'
import csv
import hashlib
from pathlib import Path
from stdev.paths import TRAINING_RUNS_DIRECTORY
from stdev.storage.checkpoints import download_checkpoint

manifest = Path("reports/ayvae/translator_checkpoints.csv")
for row in csv.DictReader(manifest.open()):
    if row["weights"] != "ema" or row["source"] != "qwen":
        continue
    run, file = row["r2"].removeprefix("s3://checkpoints/").split("/")
    path = download_checkpoint(run, file, TRAINING_RUNS_DIRECTORY / run / file)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Check local file and R2 object for {path}")
    print(row["calls"], path)
PY
```

Use the [evaluation implementation](../../scripts/pipelines/ayvae/qwen_axis.py) for the exact decode path. Source codes must match the wrappers' normalization. Remove the singleton time dimension. Pack stride-8 sources by 2×2 pixel unshuffle **except FLUX.2**, which takes its normalized 32-channel stride-8 tensor directly. The FLUX.2 translator packs internally and fits the ridge on the original grid. H3 Image, Qwen 2.1 and dinac3 already use stride 16. The manifest calls FLUX.2 `flux2` while the evaluator uses `--release production`. Each translator export embeds the ridge kernel, bias, residual standard deviation, center and scale. No separate calibration download is needed.

To reproduce full evaluations on another machine, rebuild the Axis caches and the RGBA validation pairs with the source preparation commands above. Preserve or restage the original image files for exact training replication. The output gallery also expects prior native and reference crops. Training pair arrays, local TensorBoard logs, comparison PNGs and scratch-backed symlinks are outside the checkpoint backup. Use the [archived scores](../../reports/ayvae/translator_metrics.csv) for comparisons without rerunning models.

### AR13 frozen AyVAE fine-tuning

See the [AR13 protocol](../../research/ar13_recursive/instruction.md) and
[round log](../../research/ar13_recursive/log.md). Use the same Axis RGB order as AR11. The dataset builders
read the screened AR12 mix and AR12 holdout. Set up the existing AyVAE teacher, VGG and DINO weights as in AR12,
then restore the 22 translator EMAs and four upscaler snapshots.

```bash
source .venv/bin/activate
python -I scripts/analysis/ar13_recursive/restore.py
python -I scripts/setup/download_models.py --group ar13 --name clip_large_14
python -I scripts/analysis/ar13_recursive/runtime.py
python -I scripts/analysis/ar13_recursive/package.py --stock
python -I scripts/analysis/ar13_recursive/parity.py
python -I scripts/setup/preflight.py --group ar13 --s3 --data data/training/recursive_mix data/benchmarks/axis_v1_1k_recursive
python -I scripts/analysis/ar13_recursive/viewer.py
```

Use the existing native VAE download commands above before preparing the input caches. The registry pins
dinac3 v2.0. A previous unpinned download can leave extra Python files in the model folder. Move that old
folder aside and download again into an empty folder so the adapter can verify the audited digest.

- The RF4 translator uses a one-call flow network. Read the call count from the checkpoint header. The
  upscaler student has a guidance projection. Use null HFF and guidance 1 for the primary comparisons.
- Transformer context keeps full-frame group statistics, with aligned crops before the final local stages.
  The enlarged additive baseline interpolates FP32 source codes. The network condition interpolates BF16 source
  codes. Run frozen upscaler inference outside autocast. The parity script checks both full and cropped paths
  against the library samplers. Prewarm every training shape before recording time.
- The benchmark renderer uses CUDA noise and raw intermediate codes. For actual delivery, run
  `python -I scripts/analysis/ar13_recursive/deployment.py --cases h3image:100:2:control flux2:200:2:native`.
  This uses the pinned public loader, CPU sampling and public opacity conventions. Pass `--smoke` for a
  two-image check. The research viewer lives at `outputs/analysis/ar13_recursive/recursive.html`.
- For a saved selection, give `package.py --selection` a JSON mapping such as
  `{"flux2_1":{"run":0,"weights":"ema"}}`. Keys use source and call count for translators and
  `ay_20`, `ay_100` or `ay_500` for one-step upscalers. Output is separate from the originals.
  Use a different `--directory` for an alternative selection. Pass it to the deployment evaluator as
  `--release` and use `candidate` instead of `control` for the tuned models.

#### Enlargements, corruption and base photos

Keep the original AR12 `taiga_mix`, `taiga_4klsdb_20k` and `rgb_4klsdb_20k` directories. Check the
targets of the RGB symlinks before cleaning any staging cache. A complete phase needs the original
AR12 Axis and holdout inputs and the native means in the [phase protocol](../../research/ar13_recursive/instruction.md).
All training caches index only the screened training rows.

```bash
python -I scripts/data/audit_recursive.py
python -I scripts/data/recursive_coverage.py --sources qwen ming sdxl flux1 sd15 sd35 kvae30 dinac3
python -I scripts/data/recursive_cycles.py --sources h3image flux2 wan21 --profiles noisy cycle double mixture
python -I scripts/data/recursive_blind.py --sources h3image flux2 wan21 --modes mild jpeg
python -I scripts/data/cache_ar13_translations.py --prefix stock --routes h3image:1 flux2:1 wan21:1 --modes clean quarter cycled
python -I scripts/data/cache_ar13_translations.py --prefix stock --routes qwen:1 ming:1 --modes clean alpha
python -I scripts/data/ar13_photos.py --prepare --full h3image flux2
python -I scripts/data/ar13_photos.py --sources h3image flux2 wan21 ay
```

The last two commands materialize aligned arrays under `data/training/recursive_mix/photos`. Plan for
about 61 GiB before translated copies. The working directory can be backed by a large temporary filesystem.
The AR12 19,957-image index and the matching 1024² shards are required to rebuild these inputs.
To encode H3 on four cards, run the last command with `--sources h3image --parts 4 --part N` for each
N from 0 through 3 on its own device, then `--sources h3image --parts 4` to reassemble and verify.
Never use a partial shard as a training input.

The translation cache arguments are `source:calls[:run[:weights]]`. Omit the run number for stock.
For example, to train on the first alternating translator candidates, use the two commands below.
The upper limit for the second call includes every approved base photo.

```bash
python -I scripts/data/cache_ar13_translations.py --prefix pilot --routes h3image:1:14 flux2:1:10 wan21:1 --modes clean quarter
python -I scripts/data/cache_ar13_translations.py --prefix pilot --routes h3image:1:14 flux2:1:10 wan21:1 --modes clean quarter --photos --limit 19957
```

Use a separate prefix whenever the source checkpoint changes. `--modes cycled` consumes the mixture
from `recursive_cycles.py`. Do not add the stress tests or generated examples to the input mixture.
Use the `--holdout` flag with the evaluation script for independent 4klsdb confirmation.

To reproduce the additional RF1 pilots and the round 6 upscaler inputs, first encode the
supplementary 512² photo means and quarter-size training views. Restore the translator runs
listed below before building their corresponding caches. Each route can run on its own device.

```bash
extra="dinac3 flux1 kvae30 sd35 sd15 sdxl ming qwen"
python -I scripts/data/ar13_photos.py --sources $extra --sides 512
python -I scripts/data/recursive_coverage.py --stages training --sources $extra
python -I scripts/data/cache_ar13_translations.py --prefix wide --limit 2048 --extended --routes h3image:1:29 flux2:1:25 wan21:1:38 dinac3:1:40 flux1:1:41 kvae30:1:42 sd35:1:43 sd15:1:44 sdxl:1:45 ming:1:46 qwen:1:47
python -I scripts/data/cache_ar13_translations.py --prefix wide --photos --limit 12288 --routes h3image:1:29 flux2:1:25 wan21:1:38
python -I scripts/data/audit_translations.py --prefix wide --expected 74 --runs 29 25 38 {40..47}
```

The last check verifies 165,888 translated inputs against the actual training checkpoint
hashes and the ordered source arrays. These count materialized views at different resolutions,
including repeated images. The outputs and their digests live on the local training machine.

#### AR13 comparisons

```bash
python -I research/ar13_recursive/evaluate.py --count 192 --routes h3image:2:1:100 h3image:4:1:100
python -I research/ar13_recursive/evaluate.py --features --samples --routes flux2:2:1:100
python -I research/ar13_recursive/evaluate.py --features --samples --folder confirmation --routes flux2:2:1:100:3:3
python -I scripts/analysis/ar13_recursive/paired.py outputs/analysis/ar13_recursive/confirmation/axis_v1_1k_recursive/1000/flux2_2x_t1-3_u100-3_s917.json
python -I scripts/analysis/ar13_recursive/scores.py flux2 h3image --count 1000 --sizes 100
python -I scripts/analysis/ar13_recursive/alpha.py --cases qwen:1:0 ming:1:100 ay:0:500
```

Pairing requires both the stock and the new 1k replay with `--features` and the matching AR12 real feature
array. Request features on the first evaluation. An existing result is reused as written. Use the same
variant and seed in a control and its candidate. A dash selects the original translator or upscaler in
an explicit route. To inspect a stress input, for example, add `:-:-:_noisy` after the model size.
`scores.py` ranks paired translated 2× and 4× results by their geometric mean patch FID ratio.
The `table.py` and `cohort.py` scripts format the individual and multi-source round tables respectively.

The gallery takes real text-to-image outputs from the AR12 generation check. Prepare
`outputs/analysis/ar12_taiga/generated/{flux,h3}/latents` and `generated/selected` as in
[the generation study](../../reports/vaes/taiga_generated.md). Run `generated.py` from
`scripts/analysis/ar13_recursive` with `--cases h3image:100:2:control h3image:100:2:candidate`
and add other scales, sizes and sources in the same form. Run `gallery.py`, then `viewer.py`.
Use `--label` to distinguish successive candidate sets. The gallery checks the original scene and hashes,
then uses the public runtime on the exact same generator latent.

#### AR13 input and control diagnostics

`panel.py` resolves a matched control at the same scale, size, seed and split. For example, to
collect a comparison of the round 2 candidates, run the commands below. `--controls` prints
missing stock routes for the evaluation script. Use `--missing` for missing predictions instead.
An explicit pair is `source:calls:size:translator:upscaler[:weights]`. It also accepts
`--selection` with the same mapping as the package exporter.

```bash
python -I scripts/analysis/ar13_recursive/panel.py --pairs flux2:1:100:9:9 flux2:1:100:10:- h3image:1:100:13:13 h3image:1:100:14:-
python -I scripts/analysis/ar13_recursive/panel.py --sources wan21 flux2 h3image --sizes 20 100 500 --controls
python -I scripts/analysis/ar13_recursive/shift.py --sources h3image flux2
python -I scripts/analysis/ar13_recursive/controls.py --cases ay:100:2:control flux2:100:2:control
```

The shift diagnostic uses real generator outputs and synthetic perturbations only at evaluation time.
It compares the native code to the native re-encoding of its decoded RGB image. The controls diagnostic
varies HFF and guidance on evenly spaced Axis examples with paired random starts and strict public
checkpoint loading. HFF estimates describe texture and noise together.

To simulate exporting an intermediate image, prepare the quarter-size anchors first. A relay case
starts with stock translation and one enlargement, makes the 8-bit RGB image, then re-encodes using
the original native VAE. Use 20M as the first upscaler for training examples and 100M for tests.
The benchmark suffix `_relay` measures a 2× task on this saved intermediate, giving 4× in total.
Include the cost of the first enlargement and re-encoding separately if reporting end-to-end latency.

```bash
python -I scripts/data/recursive_relay.py --split train --sources h3image flux2 wan21 --freeze
python -I scripts/data/recursive_relay.py --split axis --sources h3image flux2 wan21
python -I research/ar13_recursive/evaluate.py --count 192 --routes h3image:2:1:100:-:-:_relay
```

For a separate test of three complete doublings, prepare the 128² inputs with
`python -I scripts/data/recursive_coverage.py --stages axis8 --sources h3image flux2 wan21 ay`.
Use `holdout8` for 4klsdb. With the same decoder and CPU seed settings, an example is
`python -I scripts/analysis/ar13_recursive/deployment.py --cases flux2:100:8:control`.
This leaves the primary 1×, 2× and 4× comparisons unchanged.

#### Choose shared checkpoints

Use `scripts/analysis/ar13_recursive/family.py` to compare complete sets of EMA weights. Supply a
JSON file mapping each translator and upscaler to an array of run numbers. JSON null denotes a
released control. The example below tests several translators with a shared released upscaler.

```json
{"flux2_1":[null,0,3],"ay_100":[null]}
```

For a grid saved at `dev/ar13_recursive/grid.json`, list required controls and candidate
measurements, then run the comparison. The printed routes are arguments to the unmodified
`research/ar13_recursive/evaluate.py --count 192 --routes`. Use its default folder for controls
and `--folder cross` for candidate combinations. Run different routes on each GPU.

```bash
python -I scripts/analysis/ar13_recursive/family.py dev/ar13_recursive/grid.json --missing stock
python -I scripts/analysis/ar13_recursive/family.py dev/ar13_recursive/grid.json --missing trial
python -I scripts/analysis/ar13_recursive/family.py dev/ar13_recursive/grid.json --count 192
```

The ranking enumerates choices of one shared upscaler per size. For each choice a translator
must serve every tested size. Each native source and call count has equal weight, as does each
enlargement. Only complete comparison grids are ranked. Report 1× changes and average differences
in PSNR and LPIPS separately. To handle statistical ties, `--tie P` permits a translator within P
percent of the best paired result to win on 1× patch FID, followed by LPIPS. Leave it at zero to
get the exact empirical minimizer. The script can write a new package mapping via `--output`
when all selections are tuned. Use `--count 1000` for full confirmation.

#### Interpret AR13 swaps and generated inputs

For a two-component swap table, run the following on the same split as the training screen.

```bash
python -I scripts/analysis/ar13_recursive/factorial.py --pairs flux2:1:100:3:3 h3image:1:100:7:7
```

Interaction is the measured joint patch FID ratio divided by the product of the two individual
ratios, minus one. A negative result indicates an extra improvement from pairing the weights.
The last two columns split the total log ratio by averaging each stage's contribution when
it comes first and when it comes second. Supply `--missing trial` or `--missing stock` to
list required routes. In a two-translator run, use `peer_ema` in the weights field for the
second source. Its upscaler is a hard link to the same shared checkpoint.

```bash
python -I scripts/analysis/ar13_recursive/examples.py outputs/analysis/ar13_recursive/confirmation/axis_v1_1k_recursive/1000/h3image_2x_t1-14_u100-stock_s917.json
python -I scripts/analysis/ar13_recursive/compare.py
python -I scripts/analysis/ar13_recursive/stability.py --prepare h3image flux2 --cases h3image:100:2:control flux2:100:2:control
python -I scripts/analysis/ar13_recursive/stability.py --cases h3image:100:2:candidate flux2:100:2:candidate
python -I scripts/analysis/ar13_recursive/viewer.py
```

`examples.py` backfills the twelve stored examples for a measured route. It checks the per-image
PSNR against the original score before accepting each image. `compare.py` indexes them in the
synchronized crop viewer. The stability check takes the 16 AR12 generator latents at 1024² per
source and pairs each with the native re-encoding of its own byte RGB reconstruction. Repeat the
test with `--release` and `--label` for a different candidate. Keep the original seed for both
calls. The excess is measured after downsampling to the input size and subtracting the decoded
native RGB change. Treat this as a sensitivity check. Neither branch has a high-resolution target.

#### Check a family on the same 1,000 images

Use `--features --samples` for both the reference and candidate when running
`research/ar13_recursive/evaluate.py`. Saving the per-image features costs about 125 MiB per
route. `paired_panel.py` accepts the same selection file and route spelling as `panel.py`.
It can reuse the image influences cached by `paired.py`.

```bash
python -I scripts/analysis/ar13_recursive/paired_panel.py --pairs h3image:1:100:29:35 flux2:1:100:25:35
sources="h3image flux2 wan21 dinac3 flux1 kvae30 sd35 sd15 sdxl ming qwen ay"
python -I scripts/analysis/ar13_recursive/paired_panel.py --selection outputs/analysis/ar13_recursive/selection.json --sources $sources --stock-translators --factors 2 4 --sizes 20 100 500 --output outputs/analysis/ar13_recursive/family_axis.json
```

The baseline is the corresponding released checkpoint at each size and call count. Supply a
second selection with `--against` to compare two tuned families. The combined 2× and 4× number
is the geometric mean of the per-route patch FID ratios. The script averages the derivatives
of their logarithms for each image before computing a standard error. This keeps shared scenes,
patches, calls, sizes and seeds paired. The result is a local sensitivity to image composition
in percentage points. It excludes training variability and selection effects. The LPIPS tail
count uses the per-image average difference across the selected routes. Inspect an individual
case with `examples.py --indices` and regenerate `compare.html`.

For additional 4× restoration tests, the following commands prepare 256² observations from the
same reserved images. The relay uses one released 2× upscaler on a translated 128² input, byte
RGB export and native re-encoding. The subsequent two passes share the candidate upscaler.
The other tests use a mild correlated latent perturbation or JPEG quality 72.

```bash
python -I scripts/data/recursive_coverage.py --sources h3image flux2 --stages axis8
python -I scripts/data/recursive_relay.py --split axis --test-sides 256 --sources h3image flux2
python -I scripts/data/recursive_blind.py --sides 256 --sources h3image flux2
```

#### Diagnose artifacts and check the exported model family

For the noisy native round trip at 4×, prepare 256² from the same test set. Compare
a clean checkpoint to each restoration candidate on matched inputs, including the
original undamaged version. For example, the following commands compare RF1 to
the early translator fine-tunes at 2× with released U100.

```bash
python -I scripts/data/recursive_cycles.py --profiles noisy --test-sides 256 --sources h3image flux2
python -I scripts/analysis/ar13_recursive/stress_panel.py --factors 2 --variants mild noisy --changes H3:h3image:1:100:-:-:29:- FLUX:flux2:1:100:-:-:25:-
```

Each entry supplies group, source, calls, size, reference T/U and candidate T/U.
Use the same group for a geometric mean across sources. The adjusted patch FID
column divides the candidate-to-reference ratio on damaged observations by the
corresponding ratio on clean ones. Negative values indicate a larger relative
gain on damaged inputs. PSNR and LPIPS use differences of differences.

For 4× transparency tests, encode the reserved 128² inputs and run a second pass
without replacing the predicted opacity channels. The second command below only
precomputes inputs from the training pool. It is useful for reproducing a run with
explicit supervision on translated transparent inputs at 4×.

```bash
python -I scripts/data/recursive_coverage.py --sources ming qwen ay --stages alpha4
python -I scripts/data/cache_ar13_translations.py --prefix quarter --modes alpha4 --routes ming:1:46 qwen:1:47
python -I scripts/analysis/ar13_recursive/alpha.py --recursive --cases ay:0:100 ming:1:100 qwen:1:100 ming:1:100:46:35 qwen:1:100:47:35
```

Use the diagnostic files saved next to a benchmark result to separate periodic bias
from edge alignment. The P2, P4, P8 and P16 columns are RMS byte levels after removing
all shorter periods and the constant component. Their squares sum to the total squared
RMS of the mean pattern. The debiased estimate removes the contribution of an image
paired with itself and clips negative variance estimates at zero.

```bash
python -I scripts/analysis/ar13_recursive/synthesis_grid.py outputs/analysis/ar13_recursive/trial5/axis_v1_1k_recursive/h3image_100_2_*.safetensors
python -I scripts/analysis/ar13_recursive/check_release.py --family upscalers --output outputs/analysis/ar13_recursive/weights.json
```

For the second check, first create the 25-file stock control with `package.py --stock`.
The check compares model configuration, conditioning projection, calibration, architecture,
source file hash, keys, shapes and precision against that control, and reports the relative
L2 change in exported parameters. With a manual-detail calibration, the exporter checks each
tensor against the uncalibrated upscaler and records a hash of the parameters used by the
default path. The verifier accepts only the declared changes inside the masked HFF projection.
For the separate translator package use `--release outputs/exports/Steppe-Translators-AR13 --family translators`.
Use `--partial` for a smaller experiment.

#### Attribute a change and trace a public prediction

`factorial.py` compares each joint pair with its two single-component swaps. The default
reference is the matched Steppe 2.0 release. To measure what an additional joint
training pass achieved after separate fine-tuning, supply the starting selection
to `--against`. Use the same inputs, seed, call count, weights and upscaler size
for all four cells. A peer translator shares one upscaler with the primary
translator. For the peer swap against a separately trained upscaler, add the
corresponding hard link to that upscaler's EMA, just as the coupled trainer does.

```bash
base=outputs/research/ar13_recursive/run_0070/checkpoints
test "$base/upscaler_ema.safetensors" -ef "$base/upscaler_peer_ema.safetensors" || ln "$base/upscaler_ema.safetensors" "$base/upscaler_peer_ema.safetensors"
mkdir -p dev/ar13_recursive
echo '{"h3image_1":{"run":29},"flux2_1":{"run":25},"ay_100":{"run":70}}' > dev/ar13_recursive/starting9.json
python -I scripts/analysis/ar13_recursive/factorial.py --against dev/ar13_recursive/starting9.json --pairs h3image:1:100:81:81 flux2:1:100:81:81:peer_ema --missing trial
```

Pass the missing routes to `research/ar13_recursive/evaluate.py --count 192 --folder cross --routes`,
then drop `--missing trial`. Every marginal change is relative to the other component
already being in place. The interaction compares the joint ratio with the product
of the individual ratios. The last two columns split the total log change by
averaging over the two possible orders.

Use `deployment.py --features` for public comparisons. The paired analysis needs
the 16 ordered patch feature vectors for every image. To recover missing vectors,
repeat a case under `--folder checks/deployment`. The analysis checks the original
model digests and scores before using these vectors. Supply explicit candidate
cases when only some sources have a legacy route. Native refers to Steppe 1.x
including H3 via FLUX.2. Drop `--native` for the matched Steppe 2.0 control.

```bash
out=outputs/analysis/ar13_recursive
python -I scripts/analysis/ar13_recursive/public_deltas.py --folder trial6 --release "$out/package_trial6" --native
python -I scripts/analysis/ar13_recursive/trace_public.py "$out/trial6/axis_v1_1k_recursive/h3image_500_4_candidate.json" --indices 323 --box 484 192 708 416 --release "$out/package_trial6"
python -I scripts/analysis/ar13_recursive/compare.py
```

The trace decodes the native input, the translated latent and every intermediate
upscale. It verifies the final PSNR against the original per-image result before
saving the diagnostic. Boxes use 1024² output pixels.

For seed sensitivity, first run the projection preparation described above with
`stability.py --prepare h3image flux2`. On each of 16 square generated latents,
`resampling.py` adds 73000 to only the translator seed, first pass seed or second
pass seed. It compares two final decodes of the same input, including the size of
the change after returning to the input resolution. Values are RMS byte levels.
Small changes can indicate a more repeatable model or simply less generated detail.
Review them alongside the fixed-seed gallery and the reconstruction scores.

```bash
python -I scripts/analysis/ar13_recursive/resampling.py --label trial6 --release "$out/package_trial6" --cases h3image:500:4:control h3image:500:4:candidate flux2:500:4:control flux2:500:4:candidate
```

#### Evaluate both splits with frozen translation

For the upscaler-only selection, name the sources explicitly. A manifest
containing only the three Ay students otherwise selects only Ay inputs.
Use these commands to prepare the exact full-size matrix. The two route
lists use separate folders. If a list is empty, skip its rendering command.
Use the same `--holdout` setting for both discovery and rendering.

```bash
out=outputs/analysis/ar13_recursive
analysis=scripts/analysis/ar13_recursive
sources="h3image flux2 wan21 dinac3 flux1 kvae30 sd35 sd15 sdxl ming qwen ay"
matrix=(--count 1000 --sources $sources --sizes 500 100 20 --calls 1 4 --factors 2 4)
for split in axis holdout
do
    extra=()
    if [[ "$split" == holdout ]]; then extra=(--holdout); fi
    python -I "$analysis/panel.py" "${matrix[@]}" "${extra[@]}" --controls > "$out/stock_$split.txt"
    python -I "$analysis/panel.py" "${matrix[@]}" "${extra[@]}" --selection "$out/selection.json" --stock-translators --missing > "$out/chosen_$split.txt"
    for kind in stock chosen
    do
        mapfile -t routes < "$out/${kind}_$split.txt"
        folder=references
        if [[ "$kind" == chosen ]]; then folder=confirmation; fi
        if (( ${#routes[@]} )); then
            python -I research/ar13_recursive/evaluate.py "${extra[@]}" --count 1000 --features --samples --folder "$folder" --routes "${routes[@]}"
        fi
    done
done
```

This serial example evaluates every missing route. On multiple GPUs,
partition each route list first. The expected set is 138 release and
138 student results per split, counting direct Ay once per size and
scale. For restoration use H3 and FLUX.2 only, one translator call,
and `--variants mild noisy jpeg relay` on Axis. Use mild and JPEG on
the 4klsdb holdout with the 100M model. On clean Axis inputs repeat
H3 and FLUX.2 with `--seeds 1279 3017` for sensitivity to the
Gaussian draws. The primary seed is 917.

#### Check the saved deployment package

After the export and weight audit, pass each checkpoint through the same pinned
runtime. A default run checks all 22 translators with each upscaler, plus the
three direct Ay routes. It uses cropped latent regions to force non-square,
non-window-aligned boundaries. It tests both BCHW and BC1HW translation inputs,
two consecutive enlargements, all decoder efforts and explicit 512-pixel tiles.
Ming and Qwen use a held-out transparent Prism layer. File inspection proves
the precise identity of all three components. This exercise checks inference,
opacity variance and absolute RGB differences under tiling. It does not assign
a benchmark score. Use `--sources` to partition work between GPUs and
`--control` to run the same checks on the stock export.

```bash
python -I scripts/analysis/ar13_recursive/integration.py --label final --stock-translators
python -I scripts/analysis/ar13_recursive/integration.py --label reference --control
```

To reproduce the compact results from the recorded model selection, use
`release_matrix.py`. It requires both the released and the exact selected
checkpoints for each combination and stops if an endpoint is missing.
Use `--selection` with a selection file or an exported manifest during the
search. Use `--stock-translators` for the upscaler-only study. For joint training, drop that flag and supply a combined selection. The joint CSV also includes the 1× changes.
For a checkout with the final repository tables but no local artifacts, use
`--archive` with the same options.

```bash
python -I scripts/analysis/ar13_recursive/release_matrix.py --stock-translators --csv outputs/analysis/ar13_recursive/axis.csv
python -I scripts/analysis/ar13_recursive/release_matrix.py --stock-translators --holdout --csv outputs/analysis/ar13_recursive/holdout.csv
```

#### Extend the training pools for artifact and standalone tests

Run these after preparing the training round trips, RGB relays and screened
photos above. The extra high-resolution means are the first 6,144 photos per
source, in the same order as the 19,957 lower-resolution means. The script
checks the index digest and compares the resized bytes of each full image
against its cached half-size counterpart. Use separate source lists to run
in parallel. Avoid two jobs producing the same destination.

```bash
more="wan21 dinac3 flux1 kvae30 sd35 sd15 sdxl ming qwen"
python -I scripts/data/recursive_high.py --sources $more --limit 6144
python -I scripts/data/ar13_photos.py --sources $more --sides 256
python -I scripts/data/recursive_drift.py --sources h3image flux2 --limit 1280
python -I scripts/data/cache_ar13_translations.py --prefix damage --modes cycled relay --limit 2048 --routes h3image:1:29 flux2:1:25 wan21:1:38
python -I scripts/data/cache_ar13_translations.py --prefix damage --modes drift --limit 1280 --routes h3image:1:29 flux2:1:25
python -I scripts/data/audit_translations.py --prefix damage --expected 24 --runs 29 25 38
python -I scripts/data/audit_translations.py --prefix quarter --expected 2 --runs 46 47
```

The drift generator projects out the part of a random perturbation that
survives a native encode-decode cycle. It uses training images only. The
`damage` inputs contain translated cycles and relays for three sources and
translated drift for H3 and FLUX.2. Other sources still contribute undamaged,
mixed-scale examples in the same training runs. The held-out mild and JPEG
stress rows stay separate, as do actual generated codes.

#### Compare continuations with the same training draws

Runs 0086, 0087 and 0083 begin from warmed EMA weights. The matching studies
use the same 4,800 updates, training scenes, seeds, augmentation, replay and
initial model states. `ablation_v17.py` changes which networks receive a
gradient. Use the following check on the machine with the original training
outputs and 1,000-image feature arrays.

```bash
python -I scripts/analysis/ar13_recursive/continuations.py --missing --count 192
python -I scripts/analysis/ar13_recursive/continuations.py --missing
python -I scripts/analysis/ar13_recursive/continuations.py --paired
```

Feed any missing paths to the regular `evaluate.py --routes` job with
the matching count. Include `--features` for the 1,000-image set. The
comparison checks model fingerprints, schedule, source draws and bucket
counts before reporting 1× and the two enlargement scales. Separate means
combining the two independent single-component updates at inference. Stop
blocks the path from the enlargement losses into T while preserving direct
translation supervision. A paired standard error estimates sensitivity to
the chosen images at fixed training and inference seeds.

For the restoration comparison in `recursive.html`, use the Test dropdown to
fix the source, split, size, scale and call count. Select a translator and
upscaler row as a reference. The clean, mild, severe, JPEG and previous-upscale
columns now show the same change against that row. Switch from patch FID to
PSNR or LPIPS to inspect what happens to fidelity. A dash is missing evidence.

#### Inspect a virtual 16× crop

After preparing Axis 1024² FLUX.2 means and the public exports, use
the following check. Each command uses its own destination label. Preserve
earlier labels if the weights change.

```bash
python -I scripts/analysis/ar13_recursive/zoom.py --cases native:native:200 stock:control:100
python -I scripts/analysis/ar13_recursive/zoom.py --cases final100:upscaler:100 final500:upscaler:500 final20:upscaler:20
python -I scripts/analysis/ar13_recursive/zoom_viewer.py
python -I scripts/analysis/ar13_recursive/viewer.py
```

The default scene is Axis 0720. The data live in
`outputs/analysis/ar13_recursive/zoom/flux2/0720/<label>/`, with the input
one folder up and the comparison at `outputs/analysis/ar13_recursive/zoom.html`.
The older `joint` path uses T0083 peer EMA and U0083 EMA. The `pilot500`
path uses T0025 and U0037. Pass an appropriate `--release` directory to
`zoom.py` when testing pilots. Use the same four upscaler seeds, context
and input hash for a visual comparison. Each call keeps at most a 2048²
input region in latent space. It doubles the resolution, decodes up to the
inner 2048² and keeps the central 1024² as a PNG. Subsequent enlargements
reuse latents directly. The image comparison reports the RGB RMS difference
from the clean input over the central 1024 / scale pixels after averaging
down. This checks drift, while the actual high-resolution detail remains
unknown. Cropping before a pass can change the result compared with
upscaling the whole image. The CLI also accepts an alternate `--context`
or seed `--offset` under an independent label.

#### Reproduce the frozen-translator inputs

The experiments from 0128 use the published one-step translators.
The clean, native round-trip, previous-upscale and drift inputs share
source rows with the earlier caches. Each input carries the translator hash,
ordered row hash and intended noise seed. Do this after the multiscale
means, additional photos, alpha and damaged native inputs above.

```bash
all="h3image:1 flux2:1 wan21:1 dinac3:1 flux1:1 kvae30:1 sd35:1 sd15:1 sdxl:1 ming:1 qwen:1"
anchors="h3image:1 flux2:1 wan21:1"
python -I scripts/data/cache_ar13_translations.py --prefix base --seed 31317 --extended --limit 2048 --modes clean alpha alpha4 quarter --routes $all
python -I scripts/data/cache_ar13_translations.py --prefix base --seed 31317 --photos --limit 12288 --modes clean quarter --routes $anchors
python -I scripts/data/cache_ar13_translations.py --prefix base --seed 31317 --limit 2048 --modes cycled relay drift --routes h3image:1 flux2:1
python -I scripts/data/cache_ar13_translations.py --prefix base --seed 31317 --limit 2048 --modes cycled relay --routes wan21:1
python -I scripts/data/audit_translations.py --prefix base --stock 1 --expected 100
python -I scripts/data/cache_ar13_translations.py --prefix basealpha --limit 4096 --modes alpha4 --routes ming:1 qwen:1
python -I scripts/data/audit_translations.py --prefix basealpha --stock 1 --expected 2
```

On the smaller sides the cache script halves the requested limit. The
larger `basealpha` prefix keeps all 2,048 Prism training layers available
on the second pass. It leaves the 256 held-out alpha images untouched.

#### Train on real compression between native passes

The compression variant requires the first 1,536 rows of the 1024²
training pool and the first 1,024 rows of each smaller pool. Use
posterior means at half and quarter resolution. The clean arrays
and target images stay intact. The generator decodes with the native
codec, rounds to bytes, applies a JPEG export, re-encodes and
translates with the released one-call model. With probability .5
it shifts the JPEG grid by 0 through 15 pixels on each axis. The
qualities are 45, 54, 62, 68, 77, 84, 90 and 96.

```bash
for source in h3image flux2 wan21
do
    python -I scripts/data/recursive_compression.py --source "$source" --smoke
    python -I scripts/data/recursive_compression.py --source "$source"
done
python -I scripts/data/audit_translations.py --prefix repair --expected 18 --stock 1
```

Split each source with `--sizes 1024` and `--sizes 768 512` to use
six GPUs. Run the audit after every job succeeds. The 18 translated
arrays contain 21,504 observations. Each row points to the original
target for the loss. Use the `repair_` sources in
[0162](../../research/ar13_recursive/runs/run_0162.py) for the first
and second pass only. Report JPEG quality 72 as an untrained strength
of a trained corruption family for this variant.

#### Add observed 8× and 16× tests

Use repeated 2× bilinear reductions of the existing 256² views.
Every scale keeps the original 1024² target. Preparing and encoding
these extra views leaves the original 2× and 4× inputs unchanged.

```bash
python -I scripts/data/recursive_depth.py --prepare
python -I scripts/data/recursive_depth.py --splits axis holdout --sources h3image flux2 wan21 ay
python -I scripts/data/recursive_depth.py --splits training photos --sources h3image flux2 wan21 ay
python -I scripts/data/audit_translations.py --prefix deep --stock 1 --expected 12
python -I scripts/analysis/ar13_recursive/depth.py --smoke --routes flux2:4:1:100 flux2:8:1:100 flux2:16:1:100
```

The 4× smoke case requires identical latents to the phase renderer. Use
`depth.py --count 1000 --features --samples --routes ...` for the longer
chains with paired uncertainty and image examples. Use
`depth_panel.py --runs stock 117 --size 100 --missing` to list missing
screening paths. Supply any missing 2× and 4× entries to the phase
evaluator. Use `depth.py` for 8× and 16× entries. Drop `--missing` to
print a paired table. These tests start with 128² and 64² inputs.
The separate virtual zoom starts with a full 1024² image.

#### Measure error over four virtual enlargements

Start with the full-size Axis posterior means and the saved AR12 generated
latents. Each source contributes 32 equally spaced Axis rows and the 16
square 1024² generated rows. The photo reference is the original RGB
image. For a generated latent use its native decode. Only the original
latent enters the translator. Each enlargement reuses the preceding
output codes directly. Run the commands below after building the
upscaler exports and restoring the published Steppe 2.0 and 1.x weights.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
for source in h3image flux2; do
    python -I "$analysis/zoom_panel.py" --label reference --cases "$source:200:native" "$source:20:native" "$source:500:control" "$source:100:control" "$source:20:control"
    python -I "$analysis/zoom_panel.py" --label final --cases "$source:500:upscaler" "$source:100:upscaler" "$source:20:upscaler"
done
python -I "$analysis/zoom_summary.py" --output "$out/zoom_summary.json"
python -I "$analysis/zoom_viewer.py"
python -I "$analysis/viewer.py"
```

Each model saves five center crops on eight scenes per source. The other
scenes retain all measurements. The viewer includes completed comparisons
and the original city scene. Use the scene selector and arrow keys to
inspect the same part of a scene across models and stages. The summary
checks source hashes, random draws and context before pairing results.
It reports the median RGB RMS relative to the original, to the first
translation and to the preceding pass after area reduction. A small
difference alone cannot establish that added detail is realistic.

#### Exchange early and late upscaler weights

The following public-loader experiment isolates the contribution of the
last enlargement. S uses the released student and R uses its recursive
replacement. Use the same released one-call translator and 100M student
size throughout. The script checks both pure paths for exact agreement
with the public API before evaluating a mixed schedule. Run one source
at a time, or distribute sources across devices.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
for source in h3image flux2; do
    python -I "$analysis/deployment.py" --features --folder deployment --cases "$source:100:4:control" "$source:100:16:control"
    python -I "$analysis/deployment.py" --features --folder final --cases "$source:100:4:upscaler" "$source:100:16:upscaler"
    python -I "$analysis/handoff.py" --cases "$source:100:SR" "$source:100:RS" "$source:100:SSSR" "$source:100:RRRS"
done
python -I "$analysis/handoff_table.py" --cases h3image:100:4 flux2:100:4 h3image:100:16 flux2:100:16 --output "$out/handoff_axis.json"
python -I "$analysis/viewer.py"
```

If an old deployment replay lacks patch features, use the same public
command with `--folder checks/deployment` and `--features`. The analysis
checks the scores before reusing these features. For a held-out comparison
pass `--holdout` to every replay and the table command and use a distinct
output such as `handoff_holdout.json`. A negative interaction means that
changing both parts lowers patch FID more than adding the two separate
effects would predict.

#### Train and verify higher resolution views of the same scenes

Keep the original `ayvae_scaling/4klsdb/images` payloads, the screened AR13
1024² rows with all four native means, and the two 4klsdb holdout parquet
shards. Run the depth preparation and the following wider translation
cache before making the 2048² targets.

```bash
anchors="h3image:1 flux2:1 wan21:1"
python -I scripts/data/cache_ar13_translations.py --prefix broad --seed 31317 --limit 8192 --extended --modes clean quarter --routes $anchors
python -I scripts/data/audit_translations.py --prefix broad --expected 18 --stock 1
python -I scripts/data/recursive_detail.py --training
python -I scripts/data/recursive_detail.py --holdout
python -I scripts/data/recursive_detail.py --translate h3image flux2 wan21
python -I scripts/data/audit_translations.py --prefix large --stock 1 --expected 3
```

The training command recovers the same random crop as the multi-source
cache and requires an exact match at 1024². Only accept sources with
enough real pixels to downsample to 2048². It preserves the original
image and source model digests, skips similar benchmark thumbnails
and selects 512 eligible views from the existing 2,048-row prefix. The
holdout command writes to `data/benchmarks/recursive_detail_4klsdb` and
takes the first 256 eligible rows of the original held-out order. No
training command samples this directory.

The `detail_v25` trainer uses `detail_views` to redirect a specified
fraction of photo examples at each training depth to their registered
higher-resolution targets. Weights for all depths, the 512² final
crop and the full-frame input convention stay fixed. These examples
use 1024², 512², 256² or 128² native observations. Only the 1024²
translated observations require new inference. They are frozen RF1
predictions stored under the `large` prefix.

The 2048² check is separate from both normal 1,000-image comparisons.
It requires the public exports. Use `--prepare` once, followed by one or
more cases per GPU. The example below compares one chain. Include the
entire desired case list on the summary command for the live viewer.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
python -I "$analysis/detail.py" --prepare
python -I "$analysis/detail.py" --smoke --cases flux2:100:4:control
python -I "$analysis/detail.py" --label reference --cases flux2:100:4:control
python -I "$analysis/detail.py" --label final --cases flux2:100:4:upscaler
python -I "$analysis/detail.py" --label final --cases flux2:100:4:upscaler --summary "$out/detail_pairs.json"
python -I "$analysis/compare.py"
python -I "$analysis/viewer.py"
```

Each replay uses 64 native 256² patches per full image, all 256 paired
images for the local standard error, and the original holdout row as the
first upscaler seed. The saved high-frequency measurements remove each
2×2 block's mean from its RGB values. Compare the cosine of those residuals
with the strength ratio and RMS error together. A model that invents more
local contrast may move the ratio closer to one without recovering the
measured pattern.

The scale in each row of the 2048² table opens the same photo, scale,
source and model size in `compare.html`. Fit or move all three images
together. The files in `detail/real` are registered originals. The four
example indices are positions among the 256 eligible images. The
identity record stores their original 1k row numbers.

#### Additional input mixtures for long runs

The `four` prefix uses the released four-call translator for each
opaque half-size and quarter-size training input. Prepare and verify
all sources. For distributed preparation split the route list across
GPUs and audit once they have all finished.

```bash
routes="h3image:4 flux2:4 wan21:4 dinac3:4 flux1:4 kvae30:4 sd35:4 sd15:4 sdxl:4 ming:4 qwen:4"
python -I scripts/data/cache_ar13_translations.py --prefix four --seed 31317 --limit 1536 --extended --modes clean quarter --routes $routes
python -I scripts/data/audit_translations.py --prefix four --expected 66 --stock 4
```

Use the plan's `sources` and mode overrides for the exact weights. The
custom 4klsdb photo pool and the transparent Prism pool have their own
source weights. The share of four-call translations within the general
translated pool is higher than its share of all training examples.

#### Measure sensitivity through four passes

Use the same public sampler, frozen one-call translator and center
geometry as for the ordinary zoom panel. Change a seed by 73,000 at
translation or the first enlargement, then keep every other draw fixed.
On the shared first pass the released upscaler produces both inputs for
both consumers. On the own first pass each consumer supplies its own.
The summary checks that the two projected RGB inputs at each shared
intervention are byte-for-byte identical across consumers.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
python -I "$analysis/propagation.py" --label reference --cases h3image:100:control flux2:100:control
python -I "$analysis/propagation.py" --label final --cases h3image:100:upscaler flux2:100:upscaler
python -I "$analysis/propagation.py" --label final --cases h3image:100:upscaler flux2:100:upscaler --summary "$out/propagation_pairs.json"
python -I "$analysis/viewer.py"
```

The experiment uses 16 Axis photos and 16 generated 1024² inputs per
source. At each scale crop the pixels corresponding to the same final
field of view, then area-average back to 64². The final-to-initial ratio
uses the RGB RMS between the two trajectories. A ratio above one
indicates more variation at the scale of the original image. A random
draw can change image content in a useful way. Evaluate fidelity and
detail separately.

#### Compare effects at matched resolution

After the full 1k evaluations with per-image features and the selection
file are ready, calculate differences in relative patch FID effects,
preserving image pairing between models, sources and scales.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
python -I "$analysis/interactions.py" --selection "$out/selection.json" --output "$out/interactions_axis.json"
python -I "$analysis/interactions.py" --selection "$out/selection.json" --holdout --output "$out/interactions_holdout.json"
python -I "$analysis/interactions.py" --selection "$out/selection.json" --sources h3image flux2 wan21 --calls 1 --factors 2 4 8 16 --output "$out/interactions_depth.json"
```

Each interaction is a ratio of candidate-to-stock patch FID ratios.
A negative percentage indicates a larger improvement in the first
named condition. Fidelity interactions are differences of changes.
Direct Ay and translation start from the same source pixels but
different codecs. The 4× and 2× conditions have different input
resolutions. Use the separate handoff test to isolate the influence
of changing one stage's weights with a shared input.

#### Inspect single-image failures

`strata.py` pairs saved per-image errors with the same released
translator, upscaler size, seed, input and magnification. To see one
image's average result across three sources, use a single invocation
with `--pool-sources`. The threshold for the adverse group is a .02
increase in AlexNet LPIPS, after averaging sources.

```bash
analysis=scripts/analysis/ar13_recursive
scores=outputs/analysis/ar13_recursive/confirmation/axis_v1_1k_recursive/1000
paths=("$scores"/{h3image,flux2,wan21}_4x_t1-stock_u20-167_s917.json)
python -I "$analysis/strata.py" --pool-sources --frequency "${paths[@]}"
python -I "$analysis/strata.py" --pool-sources --examples --limit 3 "${paths[@]}"
```

The last invocation prints a command for `examples.py`. Run that
command and regenerate `compare.html` with `compare.py`. Every new
example is checked against the original score. The default groups
rank the 1,000 references by target gradient. `--frequency` adds
deciles ranked by the ratio of raw Immerkaer estimates in the 1024²
reference and its 512² or 256² input, adding .1 byte levels to both
terms. This signal measures the relative amount of fine structure.
Its value also depends on resampling and noise. Cache the reference
estimates under `texture_profiles` and check the RGB digests on reuse.

#### Inspect the alignment of fine texture

Use `local_texture.py` on the same saved Axis images from both endpoints.
It checks each file against the stored per-image PSNR. If a record lacks
the default examples, run `examples.py` with that record as its argument
to re-render just those frames. The following panels use released RF1
translation with no HFF label.

```bash
out=outputs/analysis/ar13_recursive
split=axis_v1_1k_recursive/1000
python -I scripts/analysis/ar13_recursive/local_texture.py \
    "$out"/references/$split/{h3image,flux2}_4x_t1-stock_u{20,100,500}-stock_s917.json \
    "$out"/confirmation/$split/{h3image,flux2,wan21}_{2,4}x_t1-stock_u{20-158,100-155,500-154}_s917.json \
    --output "$out/texture18_initial.json"
```

Each 32² tile covers the same original pixels at all three scales.
Compute the RMS of luma minus its 3×3 mean at native resolution and
after one and two box reductions. Select the busiest and quietest
quartiles by the original image at each scale. Compare the ratio of
mean contrast in busy tiles, cosine agreement of the corresponding
high-frequency samples, absolute local contrast error across all
tiles and the strength of texture in quiet tiles. The 12 saved
frames form a small visual diagnostic. Use all registered 2048²
photos in `detail.py` and `--texture` with `recovery.py` for larger
tests. The primary patch FID protocol stays the same.

#### Attribute the error that survives one more pass

Use the [recovery comparison](../../scripts/analysis/ar13_recursive/recovery.py)
after packaging an upscaler. It supplies paired **512²** observations
to both consumers, with released RF1 translation and High throughout.
The common reference input is a direct Ay encoding. The alternatives
are a translated 512² observation and two enlargements from 256²,
one produced by each model. When starting with Ay there is no
translation. Every final step receives the same noise with seed
100,000 plus the image index. On a 4× path these draws match the
public deployment replay. The isolated replacement with translation
uses that same final draw so every 512² input has a common control.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
cases="h3image:100 flux2:100 ay:100"
python -I "$analysis/recovery.py" --texture --smoke --cases $cases
python -I "$analysis/recovery.py" --texture --cases $cases
python -I "$analysis/recovery.py" --texture --cases $cases --summary "$out/recovery_final_axis_1000.json"
python -I "$analysis/viewer.py"
```

Distribute individual cases across devices for the rendering step.
Use the same `--label`, `--release`, `--count` and optional `--holdout`
on the summary command. Use separate summary paths per split and
label. The summary checks per-image 4× PSNR wherever the corresponding
public replay or mixed schedule exists. The `verified` field gives
the number of these paths. Inputs are evenly spaced in the original
order for `--count 100` or `--count 200`. Use the default 1,000 for
the primary result.

For each model, the gap is the change in its result relative to its
own clean path. Average the final output over 2×2 blocks to measure
this gap at 512². The error column compares to that same downsampling
of the true original. The high decile ranks the **decoded input**
gap before either final enlargement. Report detail error at 1024²
and PSNR as well, since a model can reduce sensitivity by removing
texture.

#### Recover calibration parents

The upscaler export in `outputs/exports/Steppe-AyVAE-Recursive`
records the SHA-256 of the native training checkpoint. A model
calibrated with `calibration_v22` also records the parent run, weight
label, SHA-256 and the HFF projection tensors that may change.
`artifacts.py` includes both native checkpoints in the research
copy so the null-HFF identity check can be repeated after restoration.
Use `--only exports` for inference or omit it to recover both forms.
Use the exact manifest digest and checkpoint prefix from the matching
result report. Do not mix translator and upscaler export directories.

#### Verify the selected AR13 weights

The [upscaler report](../../reports/ayvae/recursive.md) lists the pinned
R2 prefixes and SHA-256 digests. Restore the calibrated inference files
to `outputs/exports/Steppe-AyVAE-Recursive/` and the pre-calibration
copies to `outputs/exports/Steppe-AyVAE-Recursive-R19/`. Use the
[component report](../../reports/ayvae/recursive_components.md) for
the optional translators. The recommended path keeps released translation.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
python -I "$analysis/check_release.py" --family upscalers --output "$out/weights.json"
python -I "$analysis/bundle.py"
python -I "$analysis/integration.py" --control --label reference
python -I "$analysis/integration.py" --stock-translators --label final
```

The bundle contains three weights, the manifest, a usage example and
SHA-256 sums. The integration test runs the public loader with all
22 one-call and four-call translators plus direct Ay, two doublings
and all three decoder efforts on rectangular inputs. Use the Axis
and reserved Prism caches. Compare full decoding to 512-pixel tiles.

For a repeat of the slider checks, first render the references and
the calibrated candidates. The label convention during the search
was `manual` plus the calibration run number. A new render can use
one shared label for the selected family.

```bash
for size in 500 100 20; do
    for source in ay h3image flux2; do
        for scale in 2 4; do
            test_case="$source:$size:$scale"
            python -I "$analysis/controls.py" --label reference --cases "$test_case:control"
            python -I "$analysis/controls.py" --label final --cases "$test_case:upscaler"
        done
    done
done
python -I "$analysis/qualification.py" --parts controls integration --control-label final
```

On the original training machine, `qualification.py` also has the
two per-image evaluation files per calibration and its parent.
Use the following command to check the serializations, both aggregate
FIDs, PSNR, LPIPS and every array of per-image measurements. It reads
the original per-run slider labels unless `--control-label` is supplied.

```bash
python -I "$analysis/qualification.py" --output "$out/qualification.json"
```

#### Inspect the selected models without retraining

The repository archives training summaries, evaluation rows and
diagnostics. The full 1,000-image quality results use the automatic
path of 0162, 0165 and 0167. The calibrated weights are linked by
the hashes of their shared default parameters. The viewer and
comparison tools prefer `selection_r19.json` for these measurements.
Use `selection.json` for the calibrated inference exports.

```bash
analysis=scripts/analysis/ar13_recursive
python -I "$analysis/ledger.py" --archive
python -I "$analysis/viewer.py" --archive
python -I "$analysis/release_matrix.py" --archive --stock-translators \
    --calls 1 --sources h3image flux2 wan21 ay
python -I "$analysis/release_matrix.py" --archive --stock-translators --count 192 --calls 1
python -I "$analysis/release_matrix.py" --archive --stock-translators --count 192 \
    --calls 4 --sources h3image flux2 wan21
```

Open `outputs/analysis/ar13_recursive/archived.html` for the numeric
dashboard. Rebuilding the images requires the original examples or
another render. The original machine also provides a separate ZIP
with the viewer and selected images. Extract it as a directory and
open `recursive.html`. The image subset contains Axis rows 0000,
0323, 0713 and 0995 for each included path. In Research mode,
FLUX.2 4× also includes rows 0263, 0437 and 0572 when the extra
renders are available. They reproduce the three largest per-image
LPIPS regressions for 20M across the three sources. The 16× center zoom
uses FLUX.2 row 0720, starting at 1024² and preserving 2048² of
working context. A generated image is eligible when both output
sides are at most 4096 pixels. With the AR12 samples that gives 40
scenes per generator at 2× and 16 at 4×.

```bash
out=outputs/analysis/ar13_recursive
for source in h3image flux2; do
    python -I "$analysis/generated.py" --cases "$source:100:2:control" "$source:100:4:control"
    python -I "$analysis/generated.py" --label final --cases "$source:100:2:upscaler" "$source:100:4:upscaler"
done
python -I "$analysis/generated_pairs.py" --output "$out/generated_pairs.json" \
    --cases h3image:100:2 h3image:100:4 flux2:100:2 flux2:100:4
python -I "$analysis/zoom.py" --cases native:native:200 stock:control:100 stock20:control:20 stock500:control:500 \
    final500:upscaler:500 final100:upscaler:100 final20:upscaler:20
python -I "$analysis/zoom_viewer.py"
python -I "$analysis/gallery.py"
python -I "$analysis/compare.py"
python -I "$analysis/viewer.py"
python -I "$analysis/review.py"
```

The final review command expects the full-resolution benchmark PNGs
for the selected and reference routes. Generate them with `--samples`
on the original research evaluation or rerender the missing rows
with `examples.py`. The review command checks the ZIP inventory
and CRCs. It writes `outputs/exports/ar13_recursive_review.zip`.
To add the texture examples before running the viewer commands, use

```bash
split=axis_v1_1k_recursive/1000
python -I "$analysis/examples.py" \
    "$out/references/$split"/flux2_4x_t1-stock_u{20,100,500}-stock_s917.json \
    "$out/confirmation/$split"/flux2_4x_t1-stock_u{20-167,100-165,500-162}_s917.json \
    --indices 263 572 437
```

#### Reproduce the final AR13 public sampling comparisons

Restore the selected upscalers and prepare the released translator,
upscaler and native controls as above. Use the Axis and disjoint 4klsdb
caches. The public sampler uses CPU noise. To compare with the frozen
research results, use the matching stock row within each sampler.

```bash
analysis=scripts/analysis/ar13_recursive
out=outputs/analysis/ar13_recursive
release=outputs/exports/Steppe-AyVAE-Recursive
for source in h3image flux2; do
    python -I "$analysis/deployment.py" --features --release "$release" --cases \
        "$source":200:{2,4}:native "$source":100:{2,4}:control
    python -I "$analysis/deployment.py" --features --folder final --release "$release" \
        --cases "$source":100:{2,4}:upscaler
done
python -I "$analysis/deployment.py" --features --release "$release" --cases flux2:500:{2,4}:control
python -I "$analysis/deployment.py" --features --folder final --release "$release" --cases flux2:500:{2,4}:upscaler
python -I "$analysis/public_panel.py" --native
python -I "$analysis/public_deltas.py" --output "$out/final_sensitivity.json"
python -I "$analysis/public_deltas.py" --native --output "$out/final_legacy.json"
python -I "$analysis/deployment.py" --features --holdout --release "$release" --cases flux2:100:4:control
python -I "$analysis/deployment.py" --features --holdout --folder final --release "$release" --cases flux2:100:4:upscaler
python -I "$analysis/public_panel.py" --holdout
python -I "$analysis/public_deltas.py" --holdout --output "$out/final_holdout_sensitivity.json"
```

Existing destinations are reused. If earlier controls omitted features,
repeat those cases with `--folder checks/deployment --features`. The
sensitivity script checks the paired rerun against the original before
using its features.
