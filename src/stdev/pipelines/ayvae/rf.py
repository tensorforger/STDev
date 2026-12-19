"""Paired six-call teacher endpoints and deterministic Gaussian starts for one-call RF."""

import hashlib
import random
from pathlib import Path

import torch
from safetensors.torch import load_file

from stdev.paths import PAIR_CACHE_DIRECTORY
from stdev.pipelines.ayvae.cache import Row
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.flux2.distill.student import GuidedConditioningEncoder
from stdev.pipelines.flux2.model import ModelConfig

TEACHER_RUN = "ayvae_edge_v1"
RUN = "ayvae_rf_v1"
STEP = 4201
ROOT = PAIR_CACHE_DIRECTORY / RUN


class GuidedAyUpscaler(AyUpscaler):
    """Single-step student with the same guidance embedding used by the FLUX.2 student."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.conditioning = GuidedConditioningEncoder(config.condition_dim)

    def forward(
        self,
        noise: torch.Tensor,
        sigma: torch.Tensor,
        source: torch.Tensor,
        hff: torch.Tensor,
        mask: torch.Tensor,
        guidance: torch.Tensor,
    ) -> torch.Tensor:
        """Noise [B,48,2H,2W], normalized source [B,48,H,W], unit sigma, HFF [0,1], bool mask and guidance [1,2] each [B] to velocity shaped like noise."""
        return self.forward_with_condition(
            noise, self.conditioning(sigma, hff, mask, guidance), source
        )


def condition(row: Row, kind: str, guided: bool) -> tuple[float | None, float]:
    if kind == "null":
        return None, 1.0
    rng = random.Random("hff:" + row.digest)
    return (rng.random() if kind == "random" else row.hff), (
        rng.uniform(1.0, 2.0) if guided else 1.0
    )


def initial(row: Row) -> torch.Tensor:
    """Recreate the FP32 Gaussian [1,48,H/8,W/8] from the source digest, with separate RGB and alpha draws."""
    seed = int(hashlib.sha256(("rf_v1:" + row.digest).encode()).hexdigest()[:15], 16)
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.cat(
        [
            torch.randn(1, c, row.height // 8, row.width // 8, device="cuda", generator=g)
            for c in (32, 16)
        ],
        1,
    )


def groups(rows: list[Row], epoch: int) -> list[list[Row]]:
    """Randomize area bands and assignments across ranks each epoch."""
    rng = random.Random(6023 + epoch)
    items = rows.copy()
    rng.shuffle(items)
    items.sort(key=lambda r: r.tokens)
    blocks = []
    for start in range(0, len(items), 32):
        band = items[start : start + 32]
        rng.shuffle(band)
        blocks.extend(band[i : i + 8] for i in range(0, len(band), 8))
    rng.shuffle(blocks)
    return blocks


def objective(
    model: torch.nn.Module, row: Row, stats: dict[str, torch.Tensor], root: Path = ROOT
) -> torch.Tensor:
    """Use [1,48,1,1] FP32 calibration and the exact teacher noise to produce [3] total, RGB and alpha MSE."""
    pair = load_file(root / (row.digest + ".safetensors"))
    source = (pair["source"].cuda().float() - stats["center"]) / stats["scale"]
    noise = initial(row)
    hff, mask, guidance = pair["condition"].cuda().view(3, 1).unbind()
    one = torch.ones(1, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(noise, one, source, hff, mask.bool(), guidance)
    errors = (prediction.float() - (noise - pair["endpoint"].cuda().float())).square()
    return torch.stack(
        [errors.mean(), errors[:, :32].mean().detach(), errors[:, 32:].mean().detach()]
    )
