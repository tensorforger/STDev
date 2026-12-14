# Storage layout

Everything large lives in three gitignored directories at the repository root; code takes the paths from
`src/stdev/paths.py` (never hard-code `Path("...")` roots in new code). Machines are not persistent: anything that must
survive goes to the R2 `checkpoints` bucket (`src/stdev/storage/`), Hugging Face, or into a report as numbers.

```
data/                                  inputs, rebuildable from sources
  sources/<dataset>                    raw downloads: axis-v1_1k, 4klsdb_subset, relaion_high_resolution_subset, vk-50k, ...
  training/<vae>_<source>_<count>      fixed encoded training sets of research phases, e.g. flux2_4klsdb_20k
  benchmarks/<set>                     fixed benchmark sets, e.g. axis_v1_1k_flux2_2x (<source>_<count>_<vae>_<task>)
  cache/benchmarks/<set>               FID statistics and other caches derived from a benchmark set (same name)
  cache/online/<data_run>              rolling latent caches of pretrain producers (data runs), e.g. flux_data
  cache/pairs/<name>                   distillation pair caches, e.g. wan_distill_pairs
models/<local_name>                    third-party weights, read only (registry: src/stdev/weights.py)
outputs/                               results, everything written by runs
  research/<phase>/<run>/              one research run: checkpoints/ tensorboard/ logs/ benchmark/
  training/<run>/                      pretrain / fine-tune / distillation run (layout below)
  benchmarks/<benchmark>/<row>/        standalone benchmark results: references, comparisons, VAE roundtrips
  analysis/<topic>/                    one-off analysis outputs (border_errors, h3_glitches, ...)
  exports/                             converted checkpoints for ComfyUI / Hugging Face (<vae>_<run>_<weights>_step<N>.safetensors)
  archive/                             legacy outputs kept for reference, safe to delete
dev/                                   scratch (gitignored): experiments, smoke outputs; nothing else may depend on it
```

## Where to save what

| What | Where | Name |
|---|---|---|
| research run weights | `outputs/research/<phase>/run_<ID>/checkpoints/` | run decides the files |
| research run loss curves | `outputs/research/<phase>/run_<ID>/tensorboard/` | scalar `train/loss` |
| round logs | `outputs/research/<phase>/run_<ID>/logs/{train,benchmark}.log` | written by `research/infra/start_round.sh` |
| benchmark of a research run | `outputs/research/<phase>/run_<ID>/benchmark/metrics.json` (+ `images/`) | written by the phase benchmark |
| benchmark references (oracle, bicubic, native decoder) | `outputs/benchmarks/<set>/reference_<name>/metrics.json` | |
| comparison benchmarks (ours vs others) | `outputs/benchmarks/<benchmark>/<solution>/` + `results.json` | e.g. `flux_upscale_benchmark_axis_v1_1k` |
| pretrain / distillation run | `outputs/training/<run>/` | `<model>_pretrain_v<N>`, `<model>_distill_v<N>`, `<model>_small_<size>`, `<model>_ft_<variant>` |
| pipeline evaluations | `outputs/training/<run>/evaluations/<snapshot>_<setting>/metrics.json` | |
| data run of a producer | `data/cache/online/<data_run>/` | `<model>_data`, `<model>_<variant>_data` |
| FID statistics | `data/cache/benchmarks/<set>/{fid,patch_fid}_stats_<count>.pt` | |
| scratch experiments | `dev/<topic>/` | promote a script to `scripts/analysis/<topic>/` if a report depends on it |
| numbers worth keeping | `reports/<subject>/<topic>.md` or the research log | see `reports/README.md` |

Run names are lower case with underscores, the model prefix first (`flux`, `wan`, `h3`), a version suffix (`_v1`)
for runs that may be repeated. Research runs are always `run_<4 digit ID>` inside their phase.

## Training run layout (`stdev.training.run_paths.RunPaths`)

```
outputs/training/<run>/
  checkpoints/      full training state (model, EMA, optimizer, step), latest K kept; uploaded to R2 checkpoints/<run>/
  snapshots/        weights-only snapshots (raw + EMA) for watchers and evaluations
  benchmarks/       visual benchmark watcher results per snapshot
  evaluations/      full benchmark results per snapshot + summary.md
  tensorboard/
  logs/
  control/          files the agent touches: stop (checkpoint and exit), decay (start LR decay; content = length)
  training_done
data/cache/online/<data_run>/
  cache/<pair_type>/*.vz.safetensors    rolling shards (src/stdev/data/shard_cache.py), evicted at the size limit
  benchmark_set/    visual benchmark set built once
  producer_state.json, producer_statistics.json, warmup_done, control/encoder_pause
```

R2 (S3 compatible, credentials in `.env`): bucket `checkpoints`, key `<run>/<checkpoint file>`; the newest
`kept_uploads` checkpoints per run are kept. Download: `stdev.storage.checkpoints.download_checkpoint`, export for
ComfyUI: `scripts/storage/export_checkpoint.py --run <run> --weights raw|ema`.

For the [Steppe RGBA VAE](pipelines/vae.md#use-the-trained-v1-models),
the same bucket also holds each selected FP32 component and its
`selected.json` under the run prefix. The independent teacher bundle is
under `vae_alpha_v1`. The joint and standalone decoder bundles live under
`vae_wit_v1` and `vae_preview_v1`. Use the VAE exporter to restore these
files and their manifests. The [artifact table](../reports/vaes/production.md#artifacts-and-recovery)
lists the exact object names, hashes and resumable training steps.

## Old paths

Logs and reports written before 2026-12 use the old layout:

| Old | New |
|---|---|
| `datasets/` | `data/sources/` |
| `train_datasets/` | `data/training/` |
| `benchmark_datasets/` | `data/benchmarks/` |
| `benchmark_cache/` | `data/cache/benchmarks/` (`axis_v1_1k_flux2_2x_upscale` -> `axis_v1_1k_flux2_2x`) |
| `precomputes/` | removed (multi-VAE experiment) |
| `raw_results/<phase>/run_<ID>/`, `trained_models/...`, `tensorboard/...`, `train_logs/...` | `outputs/research/<phase>/run_<ID>/{benchmark,checkpoints,tensorboard,logs}/` |
| `raw_results/<comparison>/` | `outputs/benchmarks/<comparison>/` |
| `pretrain_runs/<run>`, `distill_runs/`, `finetune_runs/` | `outputs/training/<run>` or `data/cache/online/<data_run>` |
| `models/latent_upscale_models/` | `outputs/exports/` |
| `autoresearch_N/`, `autoresearch/` | `research/arNN_<topic>/` (`log.md` = `experiment_logs.md`) |
| `src/stdev/<x>_upscalers/run_<ID>.py`, `src/stdev/h3_translators/`, `src/stdev/ar7/runs/` | `research/arNN_<topic>/runs/` |
| `<x>_infra/start_round.sh` | `research/infra/start_round.sh <phase>` |
| `src/stdev/{wan,flux,h3}_pretrain`, `*_distill`, `*_benchmark` | `src/stdev/pipelines/<model>/{pretrain,distill,comparison}`, `src/stdev/benchmark/` |
| `src/stdev/utils/`, `upscale_benchmark/`, `s3_tools/` | `src/stdev/{data,benchmark,training}/`, `src/stdev/storage/` |

Code removed in the restructure (AR1 benchmark, SFT, multi-VAE, three-stage pretrain, old pipelines) is in the git tag
`pre-restructure`.
