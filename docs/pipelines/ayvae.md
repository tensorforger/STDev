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
