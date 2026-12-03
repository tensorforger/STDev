# Autoresearch NN: <topic>

<!-- One paragraph: what is optimized, why, which earlier phases are read-only references. -->

Log: `research/arNN_<topic>/log.md` (long-term memory, update every round).

## Budget

- GPUs: N runs per round, one GPU each (<GPU type>, <VRAM> GB); runs see one GPU via `CUDA_VISIBLE_DEVICES`.
- Training time per run: T min measured by the run itself (compile before the clock); launcher timeout T + 5 min.
- Rounds: about R rounds, ~N*R runs.
- Limits: <parameter count, sampling steps, attention restrictions, ...>.

## Data

`data/training/<set>`: <source, count, resolution, file format, keys and shapes>. Built by `scripts/data/<script>.py`.

## Benchmark

`data/benchmarks/<set>`: <content>. Command: `<scripts/benchmarks/... --run RUN_FILE>`. Main metric: <metric>,
secondary: <metrics>. References (`outputs/benchmarks/<set>/reference_*`):

| Reference | main metric | ... |
|---|---|---|

## Rules

- One self-contained run file per run: `research/arNN_<topic>/runs/run_<ID>.py` (4 digit ID, continue from the
  highest), implementing `<Class>` from `interface.py`; no other project imports. Previous run files are read-only.
- Checkpoints -> `outputs/research/arNN_<topic>/run_<ID>/checkpoints/`, tensorboard `train/loss` ->
  `.../tensorboard/` (not in smoke mode).
- Launch: `research/infra/start_round.sh arNN_<topic> 0000 0001 ...` (`--smoke` first), in the background; wait for the
  exit notification, do not poll.
- Do not modify the benchmark, infrastructure or datasets. Scratch work: `dev/arNN_<topic>/`.

## Key questions

1. <question, with the expected decision it drives>

Final deliverable: <e.g. a "RECOMMENDED RECIPE" section at the end of the log>.
