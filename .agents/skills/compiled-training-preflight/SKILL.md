---
name: compiled-training-preflight
description: Bring up a torch.compile'd multi-shape (multi-resolution / multi-length / token class) DDP trainer before a long run - tiny smoke model profiling, recompile and host overhead checks, memory thresholds on one GPU, then the full model on all GPUs. Use before launching any compiled multi-resolution pretrain or fine-tune, after changing the model / warm_compile / step loop, and when a trainer is slower than expected, GPUs flicker, a rank sits idle, or a rank OOMs.
---

# Compiled multi-shape training preflight

Read first: `docs/compiled_training_preflight.md` (failure catalogue, code rules, diagnosis table), the model's
`docs/pipelines/<model>.md` pitfalls. Tools (H3 video; copy them for a new pipeline): `scripts/pipelines/h3_video/tools/
profile_steps.py`, `memory_thresholds.py`, `dev/h3_video_pretrain/allreduce_check.py`.

Find each problem at the smallest scale that shows it. The tiny model makes host overhead, recompiles and data
stalls visible and needs ~1 GB (it can share a GPU with other jobs), but it compiles as slowly as the big one
(compile time is per dynamic graph): start it while other work runs. Do not start the next step before the current
one passes, and do not explain a gap with a hypothesis (e.g. "DDP is slow") before a measurement confirms it.

## Steps

0. **Static review** of the step loop, model and warm_compile against the rules in the doc: no per-step host work
   beyond ~ms (cache config-derived tables), data loaders created before compile, all-reduced clock, per-GPU tokens/s
   in the log, `torch._logging.set_logs(recompiles=True)`, warm cases = each static int value x {batch 1, > 1} x each
   checkpointing setting and small enough for 0 checkpointed blocks.
1. **Tiny model, 1 GPU** (< 1M parameters, same block types and checkpointing switch points; H3 video: `s1m`), with
   `TORCH_LOGS=recompiles`, `profile_steps.py --steps 400`. Pass: no graph compiled after warm_compile, host < 20 ms per
   iteration, wall >= 80% of fwd/bwd, no iteration > 5 s.
2. **Tiny model, 2-4 GPUs**: `profile_steps.py` with N ranks, then the real trainer for 300 steps (`--max-steps 300
   --no-upload`, fresh run name). Pass: no "Recompiling" lines, host time and wall / fwd-bwd as on 1 GPU, rank
   imbalance mean <= ~1.2, `nvidia-smi dmon -s u` steady, no stuck rank. Not per-GPU scaling: tiny steps make fixed
   DDP overhead dominate (scaling is checked in step 5).
3. **Memory, production size, 1 GPU**: `memory_thresholds.py --model-size <size>` (AdamW state, rank 0 EMA, 3 GB margin);
   write the proposed bounds into `CHECKPOINTED_BLOCKS`.
4. **Production size, 1 GPU**: `profile_steps.py --model-size <size>`. Pass: no recompiles, wall >= 90% of fwd/bwd.
5. **Production size, all training GPUs, ~300 steps** of the real trainer. Pass: per-GPU tokens/s >= ~85% of step 4,
   rank 0 peak memory in budget, no "Recompiling" lines.
6. **Long run** (train-pipeline skill): watchers for errors and for trainer log silence (> 2-3 log intervals). Check
   the first log lines against step 5.

Record measured numbers and any new pitfall in `docs/pipelines/<model>.md` (and the catalogue in
`docs/compiled_training_preflight.md` when it is general).

## When something is off

- Read throughput per GPU, not the global number.
- Stuck or idle rank: `kill -USR1 <rank pid>` dumps its Python stacks into the trainer log (faulthandler); py-spy
  cannot attach in this container. Inductor / sympy frames = recompile; data loader `queue.get` + a worker in
  `futex_wait` = fork deadlock; all ranks idle together = host-side work in the step loop.
- Kill a hung run by explicit PIDs (launcher, then `kill -- -<torchrun pgid>`, then leftover ranks); never `pkill -f`
  or `pgrep -f | kill` with a pattern that also matches your own shell.
