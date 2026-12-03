# Fresh machine setup

Target: a rented multi-GPU Linux machine (RTX 5090 class, CUDA 13), nothing persistent except the git remote, R2 and
Hugging Face. Budget: ~10 min for environment + weights, data depends on the task.

## 1. Environment and credentials

```bash
git clone <remote> STDev && cd STDev
cp /path/to/.env .env            # or create it, keys below
scripts/setup/bootstrap.sh flux2 # venv + torch + stdev + weights of the listed groups + preflight
```

`bootstrap.sh` installs torch from `TORCH_INDEX_URL` (default CUDA 13.0 wheels; set it to the driver's CUDA) and the
project with `uv pip install -e ".[dev]"`. Without uv: `python -m venv .venv`, then the same pip commands.

`.env` (gitignored, never commit it):

| Key | Needed for |
|---|---|
| `HF_TOKEN` | gated weights (FLUX.2, SD 3.5) and datasets (`laion/relaion-high-resolution`), uploads to HF |
| `S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` | R2 checkpoint upload / download (`src/stdev/storage/`), vk-50k video clips |

## 2. Third-party weights

Registry: `src/stdev/weights.py` (name, HF repo, files, local directory, groups). Groups: `flux2`, `wan2_1`, `h3`,
`qwen_image_2_1`, `ming_image`, `vae_benchmark`.

```bash
python scripts/setup/download_models.py --list            # what is present / missing
python scripts/setup/download_models.py --group h3        # everything a task needs
python scripts/setup/download_models.py --name taef2      # single weights
```

A new third-party model: add a `WeightSource` to the registry instead of a manual `hf download`.

## 3. Data

| Data | How to get it | Used by |
|---|---|---|
| `data/sources/axis-v1_1k` (benchmark ground truth) | `hf download refine-axis/axis-v1_1k --repo-type dataset --local-dir data/sources/axis-v1_1k` | every benchmark set |
| 4KLSDB 1024 crops | `scripts/data/download_flux2_sources.py 4klsdb` (pretrain producers stream it from the Hub instead) | research training sets |
| ReLAION high resolution | `scripts/data/download_flux2_sources.py relaion`, `notebooks/download_relaion_high_resolution_subset.ipynb`; producers download urls online (`src/stdev/data/sources/relaion.py`) | research sets, pretrain |
| vk-50k video clips | R2 bucket `vk-50k` (streamed by the Wan producer), `src/stdev/data/sources/videos/` | Wan pretrain |
| research training sets `data/training/*` | `scripts/data/encode_<vae>_datasets.py` (see the phase `instruction.md`) | research rounds |
| benchmark sets `data/benchmarks/*` | built by the same encode scripts / benchmark CLIs when missing | benchmarks |
| FID statistics `data/cache/benchmarks/*` | `--prepare-cache` of the benchmark CLI | benchmarks |

Downloaded files are untrusted: run Python that reads them with `-I` and keep scripts outside the download directory.

## 4. Preflight

```bash
python scripts/setup/preflight.py --group flux2 --s3 --data data/benchmarks/axis_v1_1k_flux2_2x
```

Checks GPUs, torch / CUDA, `.env` keys, weights of the groups, the listed data paths and free disk (>= 100 GB).
Run it before any long job; fix every `FAIL` first.

## 5. Checkpoints from earlier machines

```bash
python scripts/storage/download_checkpoint.py --run flux_pretrain_v1 [--file checkpoint_000129590.pt] [--list]
python scripts/storage/export_checkpoint.py --run flux_distill_v1 --weights raw   # ComfyUI safetensors in outputs/exports
```

R2 run names of the released models are listed in `CONTEXT.md` section 2.
