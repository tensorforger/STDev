"""
Storage layout of the repository. Every script and pipeline takes its paths from here; the layout and the naming
rules are documented in `docs/storage.md`.

    data/sources/<dataset>                raw downloaded datasets (images, videos, metadata)
    data/training/<vae>_<source>_<count>  fixed encoded training sets (research phases)
    data/benchmarks/<set>_<vae>_<task>    fixed benchmark sets (inputs + ground truth)
    data/cache/benchmarks/<set>           FID statistics and other derived benchmark caches
    data/cache/online/<data_run>          rolling latent caches of online producers (pretrain data runs)
    data/cache/pairs/<name>               distillation pair caches
    models/<hf_repo_name>                 third party pretrained weights (read only)
    outputs/research/<phase>/<run>        research runs: checkpoints/, tensorboard/, logs/, benchmark/
    outputs/training/<run>                pretrain / fine-tune / distillation runs
    outputs/benchmarks/<benchmark>/<row>  standalone benchmark results (comparisons, references)
    outputs/analysis/<topic>              one-off analysis outputs
    outputs/exports                       converted checkpoints for ComfyUI / Hugging Face
"""

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

DATA_DIRECTORY = REPOSITORY_ROOT / "data"
SOURCES_DIRECTORY = DATA_DIRECTORY / "sources"
TRAINING_DATA_DIRECTORY = DATA_DIRECTORY / "training"
BENCHMARK_DATA_DIRECTORY = DATA_DIRECTORY / "benchmarks"
CACHE_DIRECTORY = DATA_DIRECTORY / "cache"
BENCHMARK_CACHE_DIRECTORY = CACHE_DIRECTORY / "benchmarks"
ONLINE_CACHE_DIRECTORY = CACHE_DIRECTORY / "online"
PAIR_CACHE_DIRECTORY = CACHE_DIRECTORY / "pairs"

MODELS_DIRECTORY = REPOSITORY_ROOT / "models"

OUTPUTS_DIRECTORY = REPOSITORY_ROOT / "outputs"
RESEARCH_OUTPUTS_DIRECTORY = OUTPUTS_DIRECTORY / "research"
TRAINING_RUNS_DIRECTORY = OUTPUTS_DIRECTORY / "training"
BENCHMARK_OUTPUTS_DIRECTORY = OUTPUTS_DIRECTORY / "benchmarks"
ANALYSIS_OUTPUTS_DIRECTORY = OUTPUTS_DIRECTORY / "analysis"
EXPORTS_DIRECTORY = OUTPUTS_DIRECTORY / "exports"

RESEARCH_DIRECTORY = REPOSITORY_ROOT / "research"
DEV_DIRECTORY = REPOSITORY_ROOT / "dev"
ENV_PATH = REPOSITORY_ROOT / ".env"


def research_run_directory(phase: str, run_name: str) -> Path:
    """
    Output directory of one research run, e.g. outputs/research/ar03_flux2/run_0016.
    """
    return RESEARCH_OUTPUTS_DIRECTORY / phase / run_name
