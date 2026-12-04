---
name: train-pipeline
description: Set up a fresh multi-GPU machine and run, monitor, resume or evaluate the production pipeline (pretrain, 1-step rectified flow distillation, small student, full benchmarks, export) for a model whose recipe came from autoresearch. Use when asked to "train", "pretrain", "distill", "resume", "set up the machine", or "port the pipeline to VAE X".
---

# Training pipeline

Read first: `docs/setup.md`, `docs/training_pipeline.md`, `docs/pipelines/<model>.md` (FLUX.2 is the reference),
`docs/storage.md`, `CONTEXT.md` sections 2-3, the recipe section of the research phase log.

## Fresh machine (target < 30 min to a running job)

1. `scripts/setup/bootstrap.sh <group>` (venv, torch, package, weights) - `.env` must hold `HF_TOKEN` and `S3_*`.
2. Data: Axis (`hf download refine-axis/axis-v1_1k --repo-type dataset --local-dir data/sources/axis-v1_1k`); pretrain
   producers stream 4KLSDB / ReLAION themselves.
3. Resume artifacts from R2 if needed: `python scripts/storage/download_checkpoint.py --run <run> [--list]`.
4. `python scripts/setup/preflight.py --group <group> --s3 --data <paths>`; fix every FAIL.

## Running a stage

0. Compiled trainer with many input shapes (multi-resolution / multi-length): run the `compiled-training-preflight`
   skill first (tiny model profiling, memory thresholds on one GPU, then the full model on all GPUs).
1. Smoke the stage first (producer `--max-seconds 300`, trainer `--max-steps 100 --no-upload`, a resume test,
   evaluation on one snapshot); check throughputs against `docs/pipelines/<model>.md`.
2. Launch the stage launcher (`scripts/pipelines/<model>/<stage>.py --run-name <model>_<stage>_v<N> ...`) in a
   background terminal with output to a log in `outputs/training/<run>/logs/`.
3. Start one errors-only watcher (`docs/training_pipeline.md`), then wait for notifications. No polling loops; at
   most one timer check when there is a reason.
4. Control: `touch outputs/training/<run>/control/stop` (checkpoint and exit, relaunch resumes);
   `echo <length> > .../control/decay` for open ended schedules.
5. After the stage: full evaluation (raw and EMA), numbers into a report (`reports/<model>/<stage>.md`, template in
   `reports/README.md`), checkpoint on R2, export with `scripts/storage/export_checkpoint.py`.

## Porting to a new model / VAE

Follow "Porting to a new model" in `docs/training_pipeline.md`: copy `src/stdev/pipelines/flux2` and
`scripts/pipelines/flux2` to `<model>`, change the VAE-specific parts (checklist in `docs/pipelines/flux2.md` section
4), add the model's weights to `src/stdev/weights.py`, write `docs/pipelines/<model>.md` as you go (commands,
throughputs, pitfalls).

## Done means

Report written, R2 checkpoint uploaded, `CONTEXT.md` section 2 row updated (rules under the table), user told the
results and the next command.
