# STDev

**"Steppe"** is an experimental *generative latent upscaler*: a small generative model trained explicitly to upscale
VAE latents. It sits between *generative models as upscalers* (a large pretrained diffusion model refines the image)
and *latent upscale adapters* (deterministic single-pass latent mapping models). The same approach also translates
latents between VAEs (MiniMax-H3-Image -> FLUX.2).

> [!NOTE]
> ### Steppe is released 🌾
> This repository is the development (research and training) codebase. The production release:
> - **ComfyUI node:** [TensorForger/ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe) (also in ComfyUI-Manager: search for "Steppe")
> - **Models:** [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1), [TensorForger/Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2) on Hugging Face
> - **Demo:** [TensorForger/Steppe](https://huggingface.co/spaces/TensorForger/Steppe) Space on Hugging Face

## How this repository works

Almost all code and documents here are written by AI agents. Two kinds of sessions:

- **Autoresearch** (`research/`): short parallel training runs on a fixed benchmark, driven by an agent's log, to find
  what works for a model / VAE / question. Every training decision starts here.
- **Production training** (`docs/training_pipeline.md`): pretrain -> 1-step distillation -> small student on an 8 GPU
  machine, from the recipe a research phase recommended.

What is known so far: [`CONTEXT.md`](CONTEXT.md) (current state, default recipe, what does not work, history).
Detailed results: [`reports/`](reports/README.md). Research phases and questions: [`research/`](research/README.md).
Agent instructions: [`AGENTS.md`](AGENTS.md).

## Quick start

```bash
scripts/setup/bootstrap.sh flux2          # venv, torch, stdev, FLUX.2 weights, preflight (docs/setup.md)
python scripts/setup/download_models.py --list
python scripts/benchmarks/latent_upscale.py --suite flux2 --reference oracle --smoke
```

`.env` at the repository root (gitignored) holds `HF_TOKEN` and the R2 credentials `S3_ENDPOINT_URL`,
`S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`.

## Layout

| Path | Content |
|---|---|
| `research/` | autoresearch phases `arNN_<topic>/`, research questions, round launcher |
| `reports/` | results by subject |
| `docs/` | setup, storage layout, training pipeline, per-model pipelines |
| `src/stdev/` | library: VAE wrappers, data tools, benchmarks, training / storage utilities, per-model pipelines, ComfyUI dev nodes |
| `scripts/` | entry points: setup, data, benchmarks, pipelines, storage, analysis, release cards |
| `data/`, `models/`, `outputs/` | gitignored storage, see [`docs/storage.md`](docs/storage.md) |

The repository root is also a ComfyUI custom node pack for testing development checkpoints: clone it into
`custom_nodes/`, export checkpoints with `scripts/storage/export_checkpoint.py` (they land in `outputs/exports/`) and copy them
into ComfyUI's `models/latent_upscale_models/`.

## License

See [LICENSE](LICENSE). Datasets and model weights are subject to their own licenses.
