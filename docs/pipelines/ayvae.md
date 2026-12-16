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

### Evaluation, logs and storage

The [30 fixed Axis images](../../src/stdev/pipelines/ayvae/pretrain/selection.py)
cover all eight categories. The selection includes small storefront lettering,
chip labels, distant and close faces, foliage, fur and wet surfaces.
`benchmarks/selection.json` identifies the source, detail and crop center.
Every completed hour evaluates raw weights on these images. Each result
directory `benchmarks/hour_XX/visual/raw/` holds 30 full-resolution PNGs in
`samples/`, 30 comparisons in `details/`, `images.json` and `metrics.json`.
The panels show bicubic upsampling of the low RGB image, prediction and
ground truth from left to right. The hourly pass measures PSNR, low-resolution
roundtrip MSE and chroma CIEDE2000. It skips feature extraction.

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
