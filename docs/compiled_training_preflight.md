# Preflight for compiled multi-shape DDP training

How to bring up a `torch.compile`d trainer that sees many input shapes (multi-resolution, multi-length, token
classes) on several GPUs without losing hours to recompiles, host overhead, OOM or hangs. Written after the H3 video
pretrain bring-up (2026-12-04, 8x RTX 5090, `docs/pipelines/h3_video.md`), where each problem below cost 15 min to
2 h. Procedure in short: `.claude/skills/compiled-training-preflight/SKILL.md`.

Principle: **find every problem at the smallest scale that shows it.** A <1M parameter model has GPU time close to
zero and needs ~1 GB, so host overhead, recompiles, data stalls and DDP problems show up undiluted, and the check can
share GPUs with other jobs. It does **not** compile faster: dynamic-shape compile time is spent in symbolic shape
reasoning per graph, not per parameter (s1m warm_compile 701 s for 11 graphs vs ~615 s at s259m, H3 video). Measure
memory on one GPU, derive the checkpointing thresholds from the measurement, and only then run the full model on all
GPUs.

## What went wrong (H3 video, in order of discovery)

| # | symptom | cause | cost | fix |
|---|---|---|---|---|
| 1 | every new shape took minutes | dynamic compile specialized: duck shaping merged equal sizes, depthwise conv backward lowering specialized H/W | hours of compile | `use_duck_shape = False`, depthwise conv eager, conv source encoder eager |
| 2 | restart crashed with `KeyError: 'tokens'` in `evaluate_guards_expression` | inductor FX graph / AOT autograd cache bug with dynamic shapes | one crash loop | disable `fx_graph_cache` and `enable_autograd_cache` |
| 3 | smoke 51k tokens/s on 2 GPUs vs 80k standalone per GPU | two mid-training recompiles (135 s, 230 s) amortized over a 250-step smoke | wrong diagnosis ("DDP is slow") | warm_compile covers batch 1 and > 1 for every static int value (here `num_frames` 12 / 22) |
| 4 | warm_compile OOM | a new warm case (34k tokens) also ran at 0 checkpointed blocks | one restart | warm cases must fit the no-checkpointing setting (<= 17k tokens here) |
| 5 | rank 0 OOM at step 50 (29.9 GB of 31.4) | checkpointing thresholds from a standalone script without AdamW state (16 B/param) and the rank 0 fp32 EMA | one restart | `memory_thresholds.py` measures under trainer conditions, 3 GB margin |
| 6 | one rank waits forever in `next(iterator)`, others spin in NCCL | data loader worker forked while a compile thread held the import lock (deadlock in `from torch.utils.data import ...`) | 30 min | create data loaders (fork workers) before `compile` / warm_compile |
| 7 | all GPUs idle together ~60% of the time, 23k instead of 66k tokens/s per GPU | `micro_step_probabilities()` ran a 160k-draw Monte Carlo (0.64 s CPU) every micro-step | 1.5 h of a 4+4 GPU A/B | `functools.cache`; host work per step must be ~ms |
| 8 | trainer log "86k tokens/s" read as per GPU | the log line is global tokens/s | a wrong "healthy" call | log per GPU next to global |
| 9 | one rank 0% for 4 min after step 150 | an uncovered recompile (inductor / sympy stack), cause unknown: recompile logging was off | 4 min of a 90 min arm | `torch._logging.set_logs(recompiles=True)` in the trainer |

Not a problem: gradient communication. PCIe only, no P2P: NCCL uses SHM; 260M bf16 all-reduce on 4 GPUs = 40 ms
(19.5 GB/s bus), negligible against 0.5-1 s steps. Needs `NCCL_CUMEM_HOST_ENABLE=0` (cuMem host SHM failed across NUMA
nodes on the Wan machine).

## Rules for the code (check before any GPU time)

Host side of the training step:
- Nothing per step that is O(data) or O(Monte Carlo): no recomputed config tables, no directory walks, no file reads,
  no `.item()` beyond the one synchronized counter. Cache anything derived from the config (`functools.cache`).
- Data loaders and their workers are created **before** `torch.compile` / warm_compile (fork safety, rule 6).
- Every schedule decision (accumulation, LR decay, end) uses the all-reduced training clock (DDP deadlock otherwise).
- Log tokens/s **per GPU** (and global), peak memory per log interval, and enable recompile logging permanently
  (`torch._logging.set_logs(recompiles=True)`): each line is a stall of all ranks, so it must be visible.

Model code for `compile(dynamic=True)`:
- `torch.fx.experimental._config.use_duck_shape = False` (equal sizes in the first shape otherwise share a symbol).
- Keep ops whose inductor lowering specializes sizes (depthwise conv backward) outside the compiled region.
- Python ints that reach control flow or Python loops (`num_frames` building RoPE coordinates, `if self.shift`) are
  static: one graph per value. Keep the set of values small and warm every value.
- Batch size 1 is specialized (0/1 specialization): every graph needs a batch-1 and a batch > 1 warm case.
- Disable the FX graph and AOT autograd caches with dynamic shapes (rule 2); every start compiles fresh (~10-12 min for the
  H3 video block graphs at any model size; compile time scales with the number of graphs, so keep warm cases to
  what the coverage rule needs).
- warm_compile = {each static value} x {batch 1, batch > 1} x {each checkpointing setting}, two different H / W per
  group, all cases small enough for the no-checkpointing setting.

## Procedure (each step gates the next)

0. **Static review** of the rules above (trainer step loop, model, warm_compile, logging).
1. **Smoke model on 1 GPU** (`--model-size s1m`, 0.84M parameters, same block types and checkpointing switch points):
   `CUDA_VISIBLE_DEVICES=0 TORCH_LOGS=recompiles .venv/bin/python -m torch.distributed.run --nproc-per-node 1
   --master-port 29590 scripts/pipelines/h3_video/tools/profile_steps.py --data-run-name <data> --model-size s1m
   --steps 400` (needs a filled cache). Pass:
   - "graphs compiled after warm_compile: none" over 400 iterations covering all token classes;
   - host before forward < 20 ms per iteration, no iteration > 5 s;
   - wall / fwd-bwd >= 80% even at s1m (GPU time is tiny here, so this checks host overhead and data wait).
   Measured H3 video (2026-12-04, after the fixes): 0 graphs after warm-up, host 1.1 ms, optimizer 3 ms per
   iteration, wall 90% of fwd/bwd, ~1M tokens/s per GPU at s1m.
2. **Smoke model on 2-4 GPUs**: the same with `--nproc-per-node 4`, then the real trainer for 300 steps
   (`--model-size s1m --max-steps 300 --no-upload`, fresh run name). Pass: no recompile lines in the trainer log, host
   time and wall / fwd-bwd as on 1 GPU, rank imbalance mean <= ~1.2, `nvidia-smi dmon -s u` steady (no synchronous 0%
   flicker), no rank stuck (a stuck rank: SIGUSR1 to it dumps its stack via faulthandler; py-spy needs ptrace, not
   allowed in this container). Per-GPU scaling is NOT a criterion at s1m: its steps are milliseconds, so fixed DDP
   sync and rank imbalance dominate (H3 video s1m: 645k tokens/s per GPU on 4 GPUs vs 985k on 1, imbalance 1.17;
   the first iteration takes ~30 s for DDP / NCCL / data loader start). Scaling is checked at production size (step 5).
3. **Memory on 1 GPU, production size**: `scripts/pipelines/h3_video/tools/memory_thresholds.py --model-size <size>`
   (AdamW state, EMA, bucket-view grads, 3 GB margin). Put the proposed bounds into `CHECKPOINTED_BLOCKS`; check the
   largest single window fits at full checkpointing and the warm cases fit at 0.
4. **Production size on 1 GPU**: `profile_steps.py --model-size <size> --steps 400`. Pass: no graphs after warm-up,
   wall >= 90% of fwd/bwd, tokens/s per class close to `memory_thresholds.py`.
5. **Production size on all training GPUs, short**: the trainer for ~300 steps (or `profile_steps.py` with N ranks).
   Pass: per-GPU tokens/s >= ~85% of 1 GPU (rank imbalance from different shapes within a class), rank 0 peak memory
   inside the budget, no recompile lines.
6. **Long run**: launcher in the background; watchers: errors (`CRASHED|HUNG|FAILED|Traceback|OutOfMemory|NCCL
   error|Killed`) **and log silence** (> 2-3 log intervals without a trainer line = recompile or hang; the launcher's
   own hang limit is 40 min). After the first log lines: per-GPU tokens/s as in step 5, no "Recompiling" lines.

## Diagnosis by symptom

| symptom | first check | likely cause |
|---|---|---|
| all GPUs drop to 0% at the same time, every step | SIGUSR1 stack dumps of rank 0, several in a row | host-side work in the step loop (rule 7), data wait |
| one GPU 0% at low power, others "100%" at ~110 W | stack dump of the idle rank | inductor / sympy frames: recompile; `queue.get` in the data loader + a worker in `futex_wait`: fork deadlock |
| throughput fine in a long run, bad in a short smoke | `new_graphs` / slow iterations in `profile_steps.py` | recompiles amortized over too few steps |
| OOM only on rank 0 | rank 0 extras (EMA, snapshot copies) | thresholds measured without them |
| per-GPU tokens/s well below 1 GPU but no idle gaps | `profile_steps.py` rank imbalance | shapes within a token class differ too much; narrower classes or equal-token micro-batches |
| slow gradient sync suspected | `dev/h3_video_pretrain/allreduce_check.py` | rarely the cause on PCIe SHM at these sizes (40 ms for 260M bf16) |
