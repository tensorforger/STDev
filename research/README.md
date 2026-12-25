# Research

Every model decision in this project is made by **autoresearch** first: short, parallel, benchmarked training runs
(30-45 min each, one GPU per run) driven by an agent that keeps a log. Production training (`docs/training_pipeline.md`)
only starts from a recipe that a research phase recommended.

Two kinds of research:

- **Phase** (`research/arNN_<topic>/`): multi-round search with run files, a fixed benchmark and a launcher. Use it
  for "find the best recipe for X".
- **Question** (`research/questions/qNNN_<slug>.md`): a bounded question ("would X work better than Y here?")
  answered with existing results, a few dev experiments in `dev/`, or a 1-2 round mini phase. Use it when a full
  phase is overkill.

Skills: `.agents/skills/autoresearch` (run a phase), `.agents/skills/research-question` (answer a question).

## Phases

| Phase | Topic | Status | Outcome |
|---|---|---|---|
| `ar01_flux2_unet` | FLUX.2 2x upscaler, direct HR latent generation, UNet + window blocks | archived, launcher not ported (its benchmark was removed) | UNet recipe, superseded by ar02/ar03 |
| `ar02_wan2_1` | Wan 2.1 image + video 2x upscaler, residual generation | done (17 rounds) | production recommendation (log end) |
| `ar03_flux2` | FLUX.2 512 -> 1024 upscaler | done | **FLUX.2 pretrain recipe** (run_0016, log end) |
| `ar04_qwen_image_2_1` | Qwen-Image 2.1 upscaler, low precision, PTQ | done | VAE problematic, no recipe |
| `ar05_ming_image` | Ming-Image VAE upscaler | 1 exploratory round | recipe transfers, 60% of the gap |
| `ar06_h3_translator` | MiniMax-H3 latents -> FLUX.2 latents | done (2 rounds) | "still useful" tier; handed to the H3 translator pipeline |
| `ar07_mean_bases` | learned mean models as flow bases | done (4 rounds) | no gain for strong generators; upscaler mean base -0.18 patch_fid (log FINAL SUMMARY). Run files were never committed, configs are described in the log |
| `ar09_vae` | RGB VAE, stride 8, 32 channels, local decode | paused after 43 rounds | [Joint training](ar09_vae/log.md#final-recipe-and-open-questions) · [Frozen encoders](../reports/vaes/ar09_frozen_decoders.md) · [Unfreezing and decoder transfer](../reports/vaes/ar09_responses.md) · [Decoder distillation](../reports/vaes/ar09_distillation.md) |
| `ar10_rgba` | Local RGB and alpha VAEs | done (7 rounds) | [Production handoff](ar10_rgba/handoff.md) · [Final recipe](ar10_rgba/log.md#ar10-summary-after-seven-rounds) · [Benchmarks](../reports/vaes/ar10_rgba.md#2026-12-14--ar10-summary-after-seven-rounds) |
| `ar11_ayvae` | AyVAE upscalers, compression and source translation | done (15 rounds) | [Training recipe](../reports/ayvae/ar11_recipe.md) · [Final results](ar11_ayvae/log.md#final-recipe) · [Protocol](ar11_ayvae/instruction.md) |
| `ar12_taiga` | Taiga · frozen H3 Image and FLUX.2 decoders | done (216 runs) | [Final recipe](ar12_taiga/log.md#final-recipe) · [Selected decoders](../reports/vaes/taiga.md) · [Training](../reports/vaes/taiga_recipe.md) · [Protocol](ar12_taiga/instruction.md) |
| `ar13_recursive` | Steppe 2.0 translator and recursive upscaler fine-tuning with frozen AyVAE | done (180 runs) | [Final recipe](ar13_recursive/log.md#final-recipe) · [Upscalers](../reports/ayvae/recursive.md) · [Translators](../reports/ayvae/recursive_components.md) · [Protocol](ar13_recursive/instruction.md) |

Older logs (ar01-ar05) mention the previous layout (`autoresearch_N`, `trained_models/`, `raw_results/`,
`src/stdev/<x>_upscalers/`); map them with `docs/storage.md` ("Old paths").

## Phase layout

```
research/arNN_<topic>/
  instruction.md   setup, budget, dataset, benchmark, rules, key questions (written by the user or with the user)
  log.md           status, key findings (kept updated), round sections, final recipe (written by the agent)
  interface.py     abstract run class (Upscaler / Translator: train(smoke_mode), get_name(), inference methods)
  phase.sh         launcher hooks: DEFAULT_TRAINING_TIME_LIMIT, phase_benchmark, optional phase_prepare / phase_train
  runs/run_NNNN.py one self-contained file per run, imports only `interface` and third-party packages
  benchmark.py     only when the phase needs its own benchmark (otherwise scripts/benchmarks/*)
```

Outputs of run `run_NNNN` live in `outputs/research/arNN_<topic>/run_NNNN/{checkpoints,tensorboard,logs,benchmark}`
(`stdev.paths.research_run_directory`). Scratch experiments: `dev/arNN_<topic>/`.

## Launching a round

```bash
research/infra/start_round.sh ar03_flux2 0020 0021 0022+0023 --smoke   # quick check, no logs
research/infra/start_round.sh ar03_flux2 0020 0021 0022+0023           # slot i on GPU i, "+" = sequential on one GPU
```

Run it in a background terminal and wait for its exit notification; never poll. Every run trains under
`timeout $TRAINING_TIME_LIMIT`, then `phase_benchmark` writes `benchmark/metrics.json`. The round ends with a summary
(`ok`, `training FAILED`, `TIMEOUT`, `benchmark FAILED`) and a non-zero exit if any run failed.

## Protocol

1. **Setup (round 0)**: copy `templates/instruction.md`, fill budget, data, benchmark, questions; get it confirmed by
   the user. Build data and benchmark sets with `scripts/data/*`, fill references (`scripts/benchmarks/*
   --reference ...`), write `interface.py`, `phase.sh` and a baseline `run_0000.py`, smoke it.
2. **Rounds**: per round pick N runs that answer the open questions (one change per run against a named parent, plus
   a replicate when differences are near seed noise). Smoke, launch, wait, read `metrics.json`, write the round section
   in `log.md` and update "Key findings" at the top. Previous run files are read-only: a change is a new run file.
3. **Close**: write the final recipe section (architecture, size, data, training, sampling, what did not matter) and
   ask the user whether to add a block to `CONTEXT.md` / a report in `reports/`.

Rules that hold for every phase: never modify the benchmark, datasets or infra during a phase; measure training time
inside the run (compile before the clock); treat differences below the measured seed noise as ties; record every
number you base a decision on in the log.
