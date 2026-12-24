# Training pipeline (pretrain -> 1-step distillation -> small student)

How a recipe from autoresearch becomes released weights on an 8 GPU machine. Per-model code maps, commands, measured
throughputs and pitfalls: `docs/pipelines/<model>.md` (FLUX.2 is the reference: `docs/pipelines/flux2.md`). Skill:
`.agents/skills/train-pipeline`.

For the [Steppe RGBA VAE](pipelines/vae.md), use the four-GPU training
and export commands in its own guide. It trains RGB and opacity separately,
then freezes both encoders for WiT and preview distillation.
The [V1 report](../reports/vaes/production.md) covers reconstruction,
generation and decoder latency.

The [Steppe–AyVAE production guide](pipelines/ayvae.md#production-pretrain) covers
the 48-hour RGBA base, hourly Axis panels, pause controls, R2 recovery and TensorBoard.

For a frozen image encoder with three new RGB decoders, follow
[Taiga](pipelines/taiga.md). It uses full-frame native posterior means,
supervised regions, independent effort levels and a shared tiled inference API.

## Stages

| Stage | Wall time (8x RTX 5090) | GPU split | Launcher | Output |
|---|---|---|---|---|
| 0. setup + preflight | 10-30 min | - | `scripts/setup/bootstrap.sh <group>` | `docs/setup.md` |
| 1. benchmark sets + references | 5-30 min | 1 | encode scripts / benchmark CLIs | `data/benchmarks/`, `outputs/benchmarks/<set>/reference_*` |
| 2. smoke tests | ~1.5 h | all | see below | residual table, throughputs |
| 3. pretrain | 6-24 h | 6-7 train + 1-2 encode | `scripts/pipelines/<model>/pretrain.py` | `outputs/training/<model>_pretrain_v<N>` |
| 4. 1-step distillation | 30-45 min | 7 generate + 1 train | `scripts/pipelines/<model>/distill.py` | `outputs/training/<model>_distill_v<N>` |
| 5. small student | 6-9 h | 4 + 4 (FLUX.2) / 2 + 6 (Wan) | `scripts/pipelines/<model>/small_student.py` | `outputs/training/<model>_small_<size>` |
| 6. full benchmark + comparison | 20 min - 2 h | 1-8 | `scripts/pipelines/<model>/comparison_benchmark.py`, `full_benchmark.py` | `outputs/benchmarks/` |
| 7. export + report | - | - | `scripts/storage/export_checkpoint.py` | `outputs/exports/`, `reports/<model>/` |

Every stage is a separate launcher that supervises its own processes: producer (online data) and benchmark watcher
are restarted on crash, the trainer is restarted from its latest checkpoint (up to `MAX_TRAINER_RESTARTS`). A rerun of
the same command resumes.

## Architecture of a pretrain

```
producer (ENCODER_GPUS)                         trainer (TRAINING_GPUS, DDP)
  download / stream sources (ReLAION, 4KLSDB)     same pair type on all ranks per micro step
  crop, corrupt, resize per pair type              time based schedule (all-reduced clock)
  compiled VAE encoder                -> shards ->  EMA, snapshots, checkpoints every 30 min
  rolling cache with eviction          data/cache/online/<data_run>/cache   R2 upload every few hours
watcher (first encoder GPU): visual benchmark of every snapshot (raw + EMA)
```

Shared pieces: `src/stdev/data/shard_cache.py` (shards, eviction, endless reader), `src/stdev/data/corruption.py`,
`src/stdev/training/{run_paths,ema}.py`, `src/stdev/storage/checkpoints.py`, `src/stdev/benchmark/`. Model specific
pieces (copied per model, they diverge): `src/stdev/pipelines/<model>/{model.py,pretrain,distill}`.

## Porting to a new model

1. Copy `src/stdev/pipelines/flux2/` and `scripts/pipelines/flux2/` to `<model>/`; change the VAE class, latent
   channels, spatial compression, input format (e.g. RGBA), pair types and batch sizes (tokens per GPU), GPU split.
2. Benchmark set + references (oracle, pixel bicubic) on the canonical Axis 1k set; the oracle must match the research
   phase numbers before anything is compared.
3. Smoke, in this order (each alone, then in the final layout):
   - producer `--max-seconds 300`: samples/s, full queues (= encoder bound), dataset / corruption shares in
     `producer_statistics.json`;
   - residual table from the smoke shards (`scripts/pipelines/flux2/tools/flux_pretrain_residual_std.py`); keep the
     smoke data run as the start of the real one;
   - trainer `--max-steps 100 --no-upload` on all training GPUs: units/s, peak memory, then a resume test;
   - watcher on a smoke snapshot, references reproduced.
4. Print the parameter count before launching (shapes reused from another VAE change it).

## Running long jobs (agent rules)

- Compiled trainers with many input shapes: bring-up order and failure catalogue in
  `docs/compiled_training_preflight.md` (tiny model first, memory thresholds on one GPU, then all GPUs).

- Launch in a background terminal with output redirected to a log, then wait for the exit notification. Never poll in
  a loop; at most one timer-based check if there is a reason (e.g. the first checkpoint after 30 min).
- One errors-only watcher that exits on the first problem:
  `tail -n0 -F <logs> | grep -E -m1 --line-buffered "CRASHED|HUNG|FAILED|Traceback|OutOfMemory|NCCL error|Killed"`
- Control files in `outputs/training/<run>/control/`: `touch stop` (checkpoint and exit; rerun resumes), `decay`
  (open ended schedules: start the LR decay, content = length), `encoder_pause` in the data run.
- Kill by PID, not `pkill -f` (it can kill the agent's own shell). Check `nvidia-smi` / `ps` for leftovers before a
  launch.
- Write the report while numbers are fresh: `reports/<model>/<stage>.md` (template in `reports/README.md`) and propose
  the `CONTEXT.md` state-table update.

## Lessons that hold for every model

- Any change of step structure (accumulation, end of training) must use the all-reduced training time, never a
  rank's own clock (DDP deadlock).
- Measure data throughput first: generator / producer input decoding was the bottleneck more often than the GPU.
- Use the raw weights after a decay unless the evaluation says otherwise; save raw and EMA in every snapshot.
- The LR decay gives most of the late gain (FLUX.2 -22% patch_fid); plateaus at constant LR are expected.
- Benchmarks on rebuilt sets are not comparable to old numbers unless the references reproduce.
- Disk: pretrain caches 150-250 GB, pair caches 40-120 GB, checkpoints ~3 GB each; set the cache limits to the disk.
