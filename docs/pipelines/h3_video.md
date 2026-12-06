# MiniMax-H3 video upscaler pipeline (2x space and / or 2x frame rate)

Pretrain pipeline of the H3 video latent upscaler (2026-12-04, 8x RTX 5090): AR8 recipe (`research/ar08_h3_video/log.md`,
run_0016) + pretrain features (hff with null dropout, input corruption, multi-resolution / multi-length data).
General workflow: `docs/training_pipeline.md`. Results: `reports/h3_video/`.

| Stage | Command | Output |
|---|---|---|
| pretrain (5 train + 3 encode GPUs, fixed 24 h) | `python scripts/pipelines/h3_video/pretrain.py --run-name h3_video_pretrain_v1 --data-run-name h3_video_data --model-size s259m` | `outputs/training/h3_video_pretrain_v1`, data run `data/cache/online/h3_video_data` |
| producer only (cache prefill) | `python -m stdev.pipelines.h3_video.pretrain.producer --run-name h3_video_data --encoder-gpus 2 3 4 5 6 7` | rolling cache |
| visual benchmark set (10 clips) | `python -m stdev.pipelines.h3_video.pretrain.benchmark --build --data-run-name h3_video_data` | `data/cache/online/h3_video_data/benchmark_set` |
| visual benchmark of one snapshot | `python -m stdev.pipelines.h3_video.pretrain.benchmark --snapshot <snapshot.safetensors> --data-run-name h3_video_data` | `outputs/training/<run>/benchmarks/<snapshot>/` |
| AR8 square benchmark of a snapshot (1000 clips, 2× space and frame rate) | `.venv/bin/python -I scripts/pipelines/h3_video/evaluate_ar8.py --snapshot <snapshot.safetensors> --weights raw` (repeat with `ema`) | `outputs/training/<run>/evaluations/<snapshot>/vk50k_1k_h3_video/<weights>/` |
| size comparison on a frozen cache | launcher with `--no-producer --no-watcher --training-gpus 0 1 2 3 --training-hours 1.5 --master-port <p>` | |

Build the square AR8 set once with `.venv/bin/python -I scripts/data/encode_h3_video_datasets.py --main-only`.
Then run `.venv/bin/python -I scripts/pipelines/h3_video/evaluate_ar8.py --prepare-cache` once for the shared ground-truth
frame, patch and video statistics. Raw and EMA can run on separate GPUs with `CUDA_VISIBLE_DEVICES`. Each evaluation
saves ten example videos, quality metrics on all 1,000 clips, motion metrics on the original top 200, and batch-one
inference timings. Both weights use null HFF and the AR8 seed, sample batch size and 30-step sampler.

Code: `src/stdev/pipelines/h3_video/` (`model.py`; `pretrain/` config, clips, producer, trainer, benchmark), launcher
`scripts/pipelines/h3_video/pretrain.py`, fast encoder `src/stdev/vaes/minimax_h3_video_fast_encoder.py`.

## Upscale modes

One model, three modes (like Wan2.1), inferred from the input / output shapes (`upscale_mode_index` in `model.py`):

| mode | input | output | training share |
|---|---|---|---|
| spatiotemporal | half size, 12 fps (T_s = source_latent_frames_for(T)) | 2x space, 24 fps | 50% |
| spatial | half size, 24 fps (T_s = T) | 2x space | 25% |
| temporal | full size, 12 fps | 24 fps | 25% |

- A mode embedding is added to the conditioning (sigma + hff + mode); residual mean / std tables per mode (config
  `RESIDUAL_*`, measured with `scripts/pipelines/h3_video/tools/residual_statistics.py`).
- `align_source` / `SourceEncoder` skip the 2x upsample (temporal) or the time interpolation (spatial); the skipped
  parameters get zero gradients so DDP needs no `find_unused_parameters`.
- Inference: `upscale(model, latents_source, target_frames, sampler, spatial=...)`: `target_frames == T_s` gives the
  spatial mode, `spatial=False` the temporal mode.
- Producer: the mode is drawn per clip (`UPSCALE_MODE_SHARES`); temporal clips use no resize corruption variants (no
  downscale happens). Shards hold one shape, so one mode; shards from before the modes are spatiotemporal. The
  compiled transformer blocks only see target tokens, so the modes add no compiled graphs (the source encoder is eager).
- Visual benchmark: 6 spatiotemporal, 2 spatial, 2 temporal clips; metrics also per mode (`by_mode`, tensorboard
  `visual_<weights>_<mode>/`). The trilinear reference follows the mode.

## Data

- vk-50k (R2 bucket `vk-50k`, 50k clips 1024x1024 x 129 frames at 24 fps). The first 1000 keys of the AR8 selection
  (sorted, shuffled with seed 8) are held out (benchmark + off-size sets); 49k training clips.
- Per clip: a target shape (80% of windows 39 frames, 20% 73 frames; area log-uniform 256^2...1024^2, aspect 0.4...2.5,
  sides multiples of 128 px) and a crop (scale >= 1, skewed to the largest crop) in pixels. The target is encoded
  once (frames 0..123, 37 latents); the 12 fps input as two phase sequences (frames 0, 2, ..., 110 and 17, 19, ...,
  127; 17 latents each). Chunk-aligned latent windows are cut from them (bit exact): 6 x 39 or 4 x 73 frames per clip
  (windows overlap). Spatial crops must happen in pixels (latent crops differ by ~17%).
- Input corruption per phase sequence (target and hff clean): clean 66%, JPEG 6%, other resize filters 10%, H.264
  (libx264 CRF 26-45, 12 fps) 12%, taeh3 pixel round trip 3%, taeh3 latents as input 3%.
- Shards hold windows of one shape (= micro-batches of at most 48k target tokens) in the directory of their token
  class (8 classes, equal log ranges of tokens per window). All ranks train on the same class per micro-step.

## Pitfalls hit

1. **Dynamic compile recompiled every shape** (minutes per shape): duck shaping gave B*T and H the same symbol when they
   were equal in the first shape, and the inductor lowering of the depthwise convolution backward specializes the
   spatial sizes. Fix: `torch.fx.experimental._config.use_duck_shape = False` (model module), the MLP depthwise conv
   runs outside the compiled graph (`eager_convolution`), the convolutional source encoder stays eager. The first
   compile of a block is still static and the second dynamic (warm_compile runs both); the 3D attention block gets an
   extra batch-1 graph. Fresh compile of all graphs: ~10.5 min.
2. **Inductor FX graph / autograd cache crash** (`KeyError: 'tokens'` in `evaluate_guards_expression` when a cached
   entry is looked up, fatal on restart): both caches are disabled in `compile_blocks`; every (re)start compiles again.
3. **Fast encoder recompiles per piece count**: the last call of each piece shape is padded to `pieces_per_call`.
4. The compiled H3 encoder keeps ~28 GB of allocator cache per GPU: the encoder on the watcher GPU is limited to
   `SHARED_GPU_ENCODER_MEMORY_FRACTION`.
5. **Mid-training recompiles looked like slow DDP** (smoke: 51k tokens/s on 2 ranks vs 80k standalone per GPU). Not
   communication: `num_frames` is static in the 3D attention block (RoPE coordinates), so each frame count needs a
   batch-1 and a batch > 1 graph; warm_compile only had batch 1 at 22 frames, and the first such micro-batch recompiled
   for ~2-4 min (all ranks wait). warm_compile now covers batch 1 / > 1 at both frame counts and 16 x 16 (cases <= 17k
   tokens: they also run without checkpointing). Check with `scripts/pipelines/h3_video/tools/profile_steps.py` under
   `TORCH_LOGS=recompiles`: no recompile after "compiled in", 78k tokens/s wall on 1 GPU incl. first-seen shapes.
6. **Rank 0 OOM** (s432m, 29.9 GB at step 50): the first CHECKPOINTED_BLOCKS came from a standalone script without
   AdamW state and the rank 0 EMA. Lowered by hand for the A/B; re-derive with
   `scripts/pipelines/h3_video/tools/memory_thresholds.py`.
7. **Data loader fork deadlock**: a worker forked during compile hung in an import (one rank waits forever); the
   loaders are now created before compile.
8. **Host overhead**: `micro_step_probabilities()` recomputed a Monte Carlo every micro-step (0.64 s; GPUs idle ~60%,
   23k instead of 66k tokens/s per GPU); now cached.
9. One unexplained ~4 min recompile at step 150 of the s259m A/B; recompile logging is now always on in the trainer.

Bring-up procedure for next time: `docs/compiled_training_preflight.md` (smoke model `--model-size s1m`, 0.84M).

## Measured numbers (RTX 5090)

| what | number |
|---|---|
| producer, per encoder GPU (bf16 compiled fast encoder, mixed shapes) | ~0.85 windows/s (warm) |
| clip CPU preparation (download, decode 129 x 1024^2, crop / resize, corruption) | ~2 s per clip and process |
| s259m (768 x 16) training, compiled blocks, 8 / 16 checkpointed blocks at 49k tokens | 80k / 72k tokens/s, 24 / 7.8 GB |
| s432m (1024 x 16), 8 blocks at 35k tokens / 16 blocks at 49k | 51k / 45k tokens/s, 24.8 / 11.3 GB |

## Handoff: launching pretrain v1 (state 2026-12-04, after the upscale modes)

Decisions: s259m (A/B on a frozen cache, 1.5 h each: s259m raw patch_fid 10.91 / fvd 43.1 vs s432m 12.35 / 47.6;
raw beat EMA), fixed 24 h with automatic decay, 5 training + 3 encoder GPUs (launcher defaults), mode shares
50 / 25 / 25. Preflight of the mode code: see "Measured numbers" below.

1. Stop the prefill producer if it still runs (started by hand on GPUs 2-7; PID in
   `data/cache/online/h3_video_data/logs/prefill_modes.pid`): `kill <pid>`, wait until it writes "producer: stopped"
   (it saves its key position; the launcher's producer resumes from it).
2. Check that GPUs are free (`nvidia-smi`) and the benchmark set has 10 mode clips
   (`data/cache/online/h3_video_data/benchmark_set/manifest.json`, field `upscale_mode`).
3. Launch in the background:
   `.venv/bin/python scripts/pipelines/h3_video/pretrain.py --run-name h3_video_pretrain_v1 --data-run-name
   h3_video_data --model-size s259m > outputs/training/h3_video_pretrain_v1/logs/launcher.log 2>&1` (create the logs
   directory first).
4. Watchers: errors (`CRASHED|HUNG|FAILED|Traceback|OutOfMemory|NCCL error|Killed`) in the launcher / trainer logs,
   "Recompiling" lines in the trainer log after "compiled in" (warm_compile itself prints recompiles), trainer log
   silence > 3 log intervals. First check after the first log lines: per-GPU tokens/s (~66-75k for s259m).
5. Known risk: data reuse. 3 encoder GPUs give ~2.5 windows/s (less with temporal clips: full size phase sequences),
   5 s259m GPUs consume ~19 windows/s: each window is seen ~8x over 24 h. The cache starts with ~45k spatiotemporal
   windows from before the modes, so spatial / temporal are under-represented at first (by count of windows in the
   cache; check `loss_by_mode/*` and the producer `mode_*` counters); the mix moves toward 50 / 25 / 25 as new shards
   arrive and the oldest are evicted (150 GB cap).

## One trainer and one encoder (24 trainer-GPU-hours)

Use GPU 0 for s259m and GPU 1 for the encoder and visual watcher. The production data source, three mode shares,
spatial distribution and source variants are the same as in the eight-GPU handoff. Set
`H3_VIDEO_LONG_WINDOW_SHARE` in the shell for the producer, trainer and any stand-alone prefill or profiling process.
It specifies the 73-frame fraction **of windows**. Its default is 0.20. The 0.10 setting uses the same eight cache
class boundaries as 0.20, so the initial prefill can be reused. The producer releases the full VAE decoder after
loading the encoder. The snapshot watcher loads its own decoder.

```bash
export H3_VIDEO_LONG_WINDOW_SHARE=0.10
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=3
.venv/bin/python -I scripts/pipelines/h3_video/pretrain.py \
  --run-name h3_video_pretrain_1gpu_v1 --data-run-name h3_video_data --model-size s259m \
  --training-gpus 0 --encoder-gpus 1 --clip-workers 5 --warmup-samples 2000 \
  --training-hours 24 --warmup-tokens 40000000 --learning-rate 0.0008 --decay-fraction 0.50 \
  --snapshot-interval-seconds 7200
```

The single trainer starts after 2,000 produced windows and at least four shards per token class.
Use the background launch and errors-only watcher described above. Keep the token-based warmup and the 1 to 2
micro-batch accumulation ramp. At roughly 40k tokens per micro-batch, this warmup takes about 1,000 single-rank
updates. The two-hour visual interval leaves more encoder time for new training examples. The launcher still
checkpoints every 30 minutes and attempts an R2 upload every three hours. The allocation decision and its
measurements are in [the single-trainer research question](../../research/questions/q001_h3_video_single_trainer.md).

On one s259m training rank, even batches are split into two forward/backward passes if each half fits under
the 24,576-token zero-checkpointing limit and the full batch exceeds that limit. The optimizer still steps once
per accumulation group. The three equal-token mode checks saved 15.1–15.4% of forward/backward time on eligible
batches. Large single-window batches use checkpointed blocks. Every rank of a multi-rank run keeps its packed
micro-batch for gradient synchronization.

When handing GPU 0 from a smoke test to its resume or to the production launcher, wait for the old torchrun process
to exit. The trainer prints its final checkpoint and snapshot before its workers and CUDA context have finished
tearing down. Starting a second trainer in that interval can exhaust memory during optimizer-state loading.

For the 2026-12-05 launch, the step-1,200 smoke checkpoint was promoted to the production checkpoints directory
before launch. Resume preserves its 549.55 training seconds, optimizer, EMA and first scheduled snapshot at hour 1.
A fresh launch without a checkpoint starts from random weights.

The final single-rank 400-iteration profile on the warm cache measured 84.4k target tokens/s wall and 86.8k
forward/backward, with 0.8 ms of host time per iteration and zero post-warmup recompiles. The real resumed
900-step smoke measured 84k tokens/s median across log intervals, 27.0 GiB peak allocation.

## One-step distillation on two GPUs

Run `.venv/bin/python -I -u scripts/pipelines/h3_video/distill.py --run-name h3_video_distill_1gpu_v1`
in the background. GPU 1 generates pairs continuously. GPU 0 waits ten minutes from the first published pair,
then trains for thirty wall-clock minutes. The launcher writes both worker logs and their PIDs under the run's
`logs/`. A planned stop uses `control/stop` and saves a resumable checkpoint.

Both models load the raw fp32 parameters and per-mode residual statistics from pretrain checkpoint 105670.
The student adds a guidance projection with zero initial output. The teacher takes 30 Euler steps with shift 2
and unit noise. Teacher inputs come from the frozen pretrain cache. The first 45 draws cover its 45 spatial
sizes. Later draws use the pretrain area and aspect sampler. Blocks of 40 generated pairs target 20 joint,
10 spatial and 10 temporal examples, with 36 short and four long windows. The generator preserves input
corruptions and applies the pretrain crop-and-pad augmentation. Following FLUX.2 distillation, the teacher uses
null, random or source-recorded target HFF, and guidance in [1,2] for half the non-null examples.

Pairs in `data/cache/pairs/<run>/` store the source, fixed noise seed, fp16 teacher endpoint in normalized
residual space, valid area and conditions. The student replays them with replacement as the cache grows.
One prediction at sigma 1 fits the velocity from the saved noise to that endpoint. AdamW uses four windows
per update, peak LR 3e-4, 50 warmup steps, linear decay over the last 30%, and EMA 0.995.
The eager trainer checkpoints half its blocks above 8,192 target tokens and all blocks above 16,384.
These limits were checked with AdamW and EMA resident. The largest temporal-only shape (73 frames at 1024²)
peaked at 17.1 GiB in the backward smoke test.

The final snapshot includes raw and EMA weights and identifies the one-step architecture in its JSON sidecar.
The visual and AR8 snapshot evaluators select the one-step sampler automatically. The trainer saves local
checkpoints every ten minutes and uploads the final checkpoint to R2.

### Timestep-conditioned student for 1–4 steps

Use `.venv/bin/python -I -u scripts/pipelines/h3_video/distill.py --multistep`. This starts a separate run
named `h3_video_multistep_distill_1gpu_v1` with the same raw pretrain initialization, 30-step shift-2 teacher,
ten-minute pair prefill and thirty-minute student budget. The sigma embedding from pretraining remains trainable.
For a teacher endpoint `r`, paired noise `z` and sampled sigma `t`, the model takes
`(1-t)*r + t*z` and predicts `z-r` in normalized residual space. Half the draws use `t=1`.
For the other half, the trainer selects 2, 3 or 4 steps with equal probability and draws one of that
grid's interior nodes uniformly. The resulting training sigmas are 1, 3/4, 2/3, 1/2, 1/3 and 1/4.

At inference choose 1, 2, 3 or 4 uniform Euler steps with shift 1 and unit noise. Pass `--steps N`
to `scripts/pipelines/h3_video/evaluate_ar8.py` for a multistep snapshot. Each step count writes a separate
results directory. The training distribution follows the [earlier FLUX few-step study](../../reports/legacy/flux_sft_rf_distillation.md).
