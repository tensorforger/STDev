# H3 -> FLUX.2 translator pipeline

The FLUX.2 pipeline (`docs/pipelines/flux2.md`) with the H3-Image encoder as the source (2026-11-28 / 30). Results:
`reports/h3_translator/` (`pretrain.md`, `multires_finetune.md`, glitch investigation reports).

| Stage | Command | Output |
|---|---|---|
| pretrain (6 train + 2 encode GPUs, open ended) | `python scripts/pipelines/h3_translator/pretrain.py --run-name h3_translator_v1 --data-run-name h3_data` | `outputs/training/h3_translator_v1` |
| start the LR decay | `echo <hours> > outputs/training/<run>/control/decay` (empty = 40% of the time so far) | |
| multi-resolution fine-tune | `python scripts/pipelines/h3_translator/pretrain.py --run-name h3_translator_v1_multires --data-run-name h3_multires_data --multires --init-checkpoint <ckpt> --learning-rate 3e-4 --accumulation 3 --decay-start-hours 1.2 --decay-hours 0.8` | `outputs/training/h3_translator_v1_multires` |
| 1-step distillation (7 generate + 1 train) | `python scripts/pipelines/h3_translator/distill.py --run-name h3_distill_multires --multires --training-minutes 30 --decay-fraction 1.0` | `outputs/training/h3_distill_multires` |
| full benchmark on all GPUs | `python scripts/pipelines/h3_translator/full_benchmark.py --checkpoint <ckpt> --settings raw_null ema_null` | `outputs/benchmarks/axis_v1_1k_h3_flux2/` |
| 30 min fine-tune variants | `python -m stdev.pipelines.h3_translator.pretrain.finetune` (see its docstring) | `outputs/training/h3_ft_<variant>` |

Code: `src/stdev/pipelines/h3_translator/` (`model.py`; `pretrain/` config, corruption, producer, trainer,
benchmark, finetune; `distill/`), encoder `src/stdev/vaes/minimax_h3_image_fast_encoder.py`, benchmark
`src/stdev/benchmark/latent_translation.py`, glitch analysis `scripts/analysis/h3_glitches/`.

H3 specifics:
- The H3 encoder must run tiled (256 px tiles); the fast encoder batches all tiles in one compiled call and runs the
  causal 3D convolutions as 2D (exact, 4.7x faster); bf16 costs 1.7% latent error.
- Initialization from Steppe-Flux.2 200M (`models/Steppe-Flux.2`), source input conv replaced; linear 3x3 H3 -> FLUX.2
  residual base and residual statistics are stored as model buffers (exported with the weights).
- Train multi-resolution (whole images up to ~4 MP): square-crop-only training produced colour glitches at other
  resolutions (`reports/h3_translator/finetune_glitch_check.md`).
- Quality decoder: `FLUX.2-small-decoder`; null hff at inference.
