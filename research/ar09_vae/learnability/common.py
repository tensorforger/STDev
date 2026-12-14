"""Fixed protocol and storage for the AR09 class-conditional generation comparison."""

import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

DATASET = "ar09_imagenette_128"
TRAIN = TRAINING_DATA_DIRECTORY / DATASET
VALIDATION = BENCHMARK_DATA_DIRECTORY / DATASET
CACHE = BENCHMARK_CACHE_DIRECTORY / DATASET
RESULTS = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "learnability"
SCRATCH = DEV_DIRECTORY / "ar09_vae" / "learnability"
IMAGES = DEV_DIRECTORY / "ar09_vae" / "images"
VAE_NAMES = ("flux2", "0022", "0031", "0034")
DISPLAY = {
    "flux2": "FLUX.2 full",
    "kvae": "KVAE-2D-3.0",
    "0022": "0022 · DCT + dual path",
    "0031": "0031 · DINO",
    "0034": "0034 · Training noise",
}
MINUTES = (5, 10, 15, 20, 25, 30)
BATCH = 192
INFERENCE_BATCH = 128
STEPS = 24
SEED = 910
SAMPLES = 3925
NUM_TRAIN = 9469
VIEWS = 4
if os.environ.get("AR09_DIT_COMPARISON"):
    VAE_NAMES = tuple(os.environ["AR09_DIT_COMPARISON"].split(","))
    assert len(set(VAE_NAMES)) == len(VAE_NAMES) == 4
    assert all(
        re.fullmatch(r"flux2|kvae|initial(?:4|8|16|32)|[0-9]{4}", name) for name in VAE_NAMES
    )
    SEED = int(os.environ.get("AR09_DIT_SEED", "910"))
    assert 0 < SEED < 2**31
    COMPARISON = "-".join(VAE_NAMES) + f"-seed{SEED}"
    RESULTS = RESULTS / "comparisons" / COMPARISON
    IMAGES = IMAGES / "dit-comparisons" / COMPARISON
    SCRATCH = SCRATCH / "comparisons" / COMPARISON
    for name in VAE_NAMES:
        DISPLAY.setdefault(name, name)

torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))


def pack(latents: torch.Tensor) -> torch.Tensor:
    """[B,32,16,16] channel-standardized maps to [B,64,128] non-overlapping 2×2 tokens."""
    assert latents.shape[1:] == (32, 16, 16)
    return functional.pixel_unshuffle(latents, 2).flatten(2).transpose(1, 2).contiguous()


def unpack(tokens: torch.Tensor) -> torch.Tensor:
    """[B,64,128] tokens to [B,32,16,16] channel-standardized maps."""
    assert tokens.shape[1:] == (64, 128)
    return functional.pixel_shuffle(tokens.transpose(1, 2).reshape(-1, 128, 8, 8), 2)


def pixels(folder: Path) -> np.ndarray:
    """Open [views,N,128,128,3] RGB bytes in [0,255] as a memory map."""
    images = np.load(folder / "rgb.npy", mmap_mode="r")
    expected = (VIEWS, NUM_TRAIN) if folder == TRAIN else (1, SAMPLES)
    assert images.dtype == np.uint8 and images.shape == (*expected, 128, 128, 3)
    return images


def rgb(batch: np.ndarray) -> torch.Tensor:
    """[B,128,128,3] RGB bytes to CUDA channels-last float [B,3,128,128] in [0,1]."""
    return torch.from_numpy(np.array(batch, copy=True)).cuda().permute(0, 3, 1, 2).float() / 255


def labels(folder: Path) -> torch.Tensor:
    """Integer class labels [N] in [0,9] on CPU, ordered like the image cache."""
    return torch.from_numpy(np.load(folder / "labels.npy")).long()


def cache_file(name: str) -> Path:
    return TRAIN / "latents" / f"{name}.pt"


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False))
    temporary.replace(path)


def get_vae(name: str) -> torch.nn.Module:
    import sys

    from stdev.benchmark.run_files import load_run
    from stdev.paths import RESEARCH_DIRECTORY

    if name == "flux2":
        from stdev.vaes.flux_2_vae import Flux2VAE

        return Flux2VAE(
            str(MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"), device="cuda", dtype=torch.bfloat16
        )
    if name == "kvae":
        from stdev.vaes.kvae_image_3_0_vae import KVAEImage30VAE

        return KVAEImage30VAE(
            str(MODELS_DIRECTORY / "KVAE-2D-3.0"), device="cuda", dtype=torch.bfloat16
        )
    if name in ("initial4", "initial8", "initial16", "initial32"):
        run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0044.py")
        implementation = sys.modules[type(run).__module__]
        model = implementation.LocalFlux(pretrained=True)
        for side in (model.encoder, model.decoder):
            side.mid_block.attentions[0].window = int(name.removeprefix("initial"))
        return model.to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        ).eval()
    if name.startswith("late"):
        from continuation import model as continuation_model

        return continuation_model(name)
    assert len(name) == 4 and name.isdigit()
    return load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py").load(False)


def encode(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Float RGB [B,3,128,128] in [0,1] to raw wrapper posterior means [B,32,16,16]."""
    means = model.encode(images)[:, :, 0].float()
    assert means.shape[1:] == (32, 16, 16)
    return means


def decode(model: torch.nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Raw wrapper means [B,32,16,16] to clipped RGB [B,3,128,128] in [0,1]."""
    return model.decode(latents.unsqueeze(2)).float().clamp(0, 1)
