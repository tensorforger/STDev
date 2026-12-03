# Wan 2.1 upscaler pipeline (images 2x, videos 2x in time)

The first production pipeline (2026-11-16 / 20). Results and run histories: `reports/wan2_1/`. It differs from the
FLUX.2 pipeline (`docs/pipelines/flux2.md`, the reference for new models) in video support, an open ended schedule
and an offline pair stage for the large student.

| Stage | Command | Output |
|---|---|---|
| pretrain (6 train + 2 encode GPUs, open ended) | `python scripts/pipelines/wan2_1/pretrain.py --run-name wan_pretrain_v1 --data-run-name wan_data` | `outputs/training/wan_pretrain_v1`, data run `data/cache/online/wan_data` |
| start the LR decay | `echo <steps> > outputs/training/<run>/control/decay` (empty = 30% of the steps done) | |
| distillation pairs (offline, all GPUs) | `torchrun --standalone --nproc-per-node 8 scripts/pipelines/wan2_1/distill_pairs.py --total-samples N` (`--measure` first) | `data/cache/pairs/wan_distill_pairs` |
| large 1-step student | `torchrun --standalone --nproc-per-node 8 -m stdev.pipelines.wan2_1.distill.trainer --run-name wan_distill_v1` | `outputs/training/wan_distill_v1` |
| small student ladder (2 generate + 6 train) | `python scripts/pipelines/wan2_1/small_student.py [--students s20m s2m]` | `outputs/training/wan_small_<size>` |
| comparison benchmark | `python scripts/pipelines/wan2_1/comparison_benchmark.py`, plot `plot_comparison.py` | `outputs/benchmarks/upscale_benchmark_axis_v1_1k` |

Code: `src/stdev/pipelines/wan2_1/` (`model.py`; `pretrain/` config, cache, producer, trainer, benchmark; `distill/`
pairs, teacher, student, data, evaluation, trainer, small_config, online_pairs, small_trainer; `comparison/`).

Wan specifics:
- Images use the full VAE, videos (vk-50k clips streamed from R2) the tiny `taew2_1` encoder; pair types include
  17 -> 33 frames at 512 and rare 1024 / combined temporal + spatial pairs; per pair type residual tables.
- Causal frame alignment: target frame j <- source frame ceil(j / 2), frame 0 identical.
- The 100-image hourly watcher benchmark is biased; evaluate on the fixed `data/cache/online/wan_eval_1000` set only
  (rebuilt sets are not comparable).
- Weight decay 0.01 was too weak (steady weight norm growth); FLUX.2 uses 0.05.
