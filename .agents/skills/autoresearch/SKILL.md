---
name: autoresearch
description: Run or continue an autoresearch phase in research/arNN_<topic>/ - parallel short training runs on a fixed benchmark, driven by a log, to find the best recipe for a model / VAE / task. Use before any production training and when asked to "start autoresearch", "run round N", or "continue phase arNN".
---

# Autoresearch

Read first: `research/README.md` (protocol, launcher), the phase `instruction.md` and `log.md` (status, key
findings), `CONTEXT.md` sections 2-5 (current state, default recipe, negatives, VAE facts).

## New phase

1. Pick the next number: `research/arNN_<topic>/` (two digits, topic in snake case).
2. Copy `research/templates/instruction.md` and `log.md`; fill budget (GPUs, minutes per run, rounds), data,
   benchmark, main metric, key questions. Confirm the instruction with the user before round 1.
3. Data: training set via `scripts/data/encode_<vae>_datasets.py` (or a new script there) into
   `data/training/<vae>_<source>_<count>`; benchmark set into `data/benchmarks/<set>`.
4. Benchmark: reuse `scripts/benchmarks/latent_upscale.py --suite` / `latent_translation.py` when the task fits (add a
   suite in `src/stdev/benchmark/latent_upscale.py`), otherwise a phase-local `benchmark.py`. Fill references
   (`--reference oracle|pixel_bicubic|...`) and record them in the instruction.
5. `interface.py` (copy the closest phase's), `phase.sh` (hooks, see `research/infra/start_round.sh`), baseline
   `runs/run_0000.py` starting from the default recipe (`CONTEXT.md` section 3) or the closest earlier run file.
6. `python scripts/setup/preflight.py --group <group> --data <paths>`, then smoke:
   `research/infra/start_round.sh arNN_<topic> 0000 --smoke`.

## A round

1. Re-read "Key findings" and the last round in `log.md`. Choose N runs (N = GPUs) that answer open questions:
   one change per run against a named parent; add a replicate when the expected effect is near seed noise.
2. Write new run files (`runs/run_<next ID>.py`); never edit earlier ones. Runs import only `interface` and
   third-party packages; checkpoints / tensorboard go to `outputs/research/<phase>/run_<ID>/` via
   `REPOSITORY_ROOT / "outputs" / "research" / ...` paths inside the run.
3. Smoke all of them in one call (`--smoke`), fix, then launch the round in a background terminal:
   `research/infra/start_round.sh arNN_<topic> 0012 0013 0014+0015`. Wait for the exit notification; do not poll.
4. Read `outputs/research/<phase>/run_<ID>/benchmark/metrics.json` (and `logs/` for failures).
5. Write the round section in `log.md` (table: run, parent, change, main metric, secondary, latency, notes;
   conclusions; next plan) and update "Status" and "Key findings" at the top.

## Closing

Write the final recipe section (architecture, size, data, schedule, sampler, what did not matter, open questions).
Then use the `update-knowledge` skill: report in `reports/` if the phase produced reusable numbers, and ask the user
whether to add a `CONTEXT.md` history block.

## Rules

- Never change the benchmark, datasets, interface or infra during a phase (it invalidates earlier rounds).
- Differences below the measured seed noise are ties; say so in the log.
- Scratch experiments (no training rounds) go to `dev/arNN_<topic>/`; record their result in the log.
- Keep the run time honest: compile and warm up before the run's clock starts.
