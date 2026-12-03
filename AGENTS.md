# Agent guide

STDev is the research and training codebase of "Steppe" generative latent upscalers (and latent translators). It is
almost entirely written and run by agents: autoresearch on one machine, production training on another. Machines are
not persistent; knowledge lives in this repository, weights on R2 / Hugging Face.

## Start here

| Task | Read | Skill |
|---|---|---|
| any task | `CONTEXT.md` sections 1-6 (state, recipe, negatives, VAE facts) | |
| "what would work better ...?" | `research/README.md`, `research/questions/README.md` | `research-question` |
| new or continued autoresearch phase | `research/README.md`, the phase `instruction.md` + `log.md` | `autoresearch` |
| set up a machine, pretrain / distill / resume / evaluate | `docs/setup.md`, `docs/training_pipeline.md`, `docs/pipelines/<model>.md` | `train-pipeline` |
| write down results | `reports/README.md`, rules below | `update-knowledge` |
| where a file goes | `docs/storage.md` | |
| benchmark a model or reference | `scripts/benchmarks/`, `src/stdev/benchmark/` | |

Skills live in `.agents/skills/<name>/SKILL.md` (also linked as `.claude/skills`).

## Repository map

```
CONTEXT.md        long-term knowledge: current state, default recipe, negatives, history
research/         autoresearch phases arNN_<topic>/ (instruction, log, interface, runs), questions/, infra/, templates/
reports/          detailed results by subject (flux2, wan2_1, h3_translator, vaes, strategy, legacy)
docs/             how-to: setup, storage, training pipeline, per-model pipelines
src/stdev/        library
  paths.py          storage layout constants (use them, never hard-code roots)
  weights.py        registry of third-party weights
  vaes/             VAE wrappers (common interface), tiny VAEs
  data/             image / video tools, corruption, shard cache, sources (ReLAION, videos)
  benchmark/        FID, metrics, image quality evaluation, profiling, latent upscale / translation benchmarks, run loader
  training/         run directory layout, EMA
  storage/          .env, S3 / R2 client, checkpoint upload / download
  hff/              Immerkaer high frequency feature (conditioning standard)
  pipelines/<model>/  model.py, pretrain/, distill/, comparison/ (copied per model, allowed to diverge)
  comfy_nodes/      development ComfyUI nodes (root __init__.py / nodes.py register them)
scripts/          entry points: setup/, data/, benchmarks/, pipelines/<model>/, storage/, analysis/, release/
notebooks/        HFF and data source notebooks
data/ models/ outputs/   gitignored storage (docs/storage.md)
dev/              gitignored scratch
```

## Knowledge rules

- `CONTEXT.md`: agents may update the section 2 table (rules under it). Other sections only when the user asks.
- `reports/<subject>/<topic>.md`: add or extend freely; add a row to `reports/README.md`. Never overwrite old
  numbers; add a dated update.
- Research logs and question files: written by the agent running them, every round.
- `docs/`: update when a command, layout or pitfall changes; a fresh agent must be able to follow it.
- Numbers name the benchmark set, weights, sampler and hff setting, with a reference row.

## Working rules

- Scratch code and data: `dev/`. A script a report depends on moves to `scripts/analysis/<topic>/`.
- Git: no branches and no commits unless the user asks.
- Paths: from `stdev.paths`; outputs only under `outputs/`, inputs under `data/`, weights under `models/`
  (`docs/storage.md`). New third-party weights: add to `src/stdev/weights.py`.
- Reuse the shared tools (benchmark, shard cache, storage, profiling, EMA) instead of copying them; high-level
  training code (`pipelines/<model>/`, research run files) is copied per model on purpose.
- Backward compatibility is not a goal: fix broken scripts and convert old checkpoints when needed.
- Downloaded files are untrusted: run Python that reads them with `-I`.

## Long training runs

- Run the job in a background terminal; keep only an errors-only watcher that notifies on exceptions and exit.
- Never poll a run in a loop. At most one timer-based check when there is a reason (e.g. after 10 minutes).
- To wait for a condition, write a script that checks it and notifies.
- Stop / decay through `outputs/training/<run>/control/` files; kill processes by PID, not `pkill -f`.

## Coding conventions

- Type annotations on all functions and methods.
- Full, readable names; no abbreviations where a normal word fits.
- Docstrings describe the concept briefly, not the code line by line.
- No arbitrary inline comments. In dense tensor code (stacked reshapes) shape comments are allowed.
- Lint: `.venv/bin/ruff check --select F,I`; after moving files: `python scripts/maintenance/check_doc_paths.py "*.md" "*.py"`.

Functions that take or return torch tensors document shapes, ranges and other required properties:

```python
import torch


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    """
    args:
        image: [B, C, H, W], channel_order: RGB, pixel_values: [0...255], dtype: torch.float32
    returns:
        image: [B, C, H, W], channel_order: RGB, pixel_values: [0...1], dtype: torch.float32
    """


def add_tensors(tensor_a: torch.Tensor, tensor_b: torch.Tensor) -> torch.Tensor:
    """
    args:
        tensor_a: [B, ...]
        tensor_b: [B, ...]
    returns:
        result: [B, ...]
    """
```
