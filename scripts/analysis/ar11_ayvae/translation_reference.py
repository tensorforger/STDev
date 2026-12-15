"""Measure two matched-image-size paths to Ay latents without optimizing a translator."""

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
from encode_ar11 import codec

PHASE = "ar11_ayvae"


class Regression:
    """The training-only 3×3 residual base before any learned flow."""

    def __init__(self, source: str, device: str = "cuda") -> None:
        self.source = source
        path = TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k" / f"{source}.safetensors"
        state = load_file(path, device=device)
        self.kernel = state["kernel"]
        self.bias = state["bias"]
        self.parameters = self.kernel.numel() + self.bias.numel()

    @torch.no_grad()
    def __call__(self, inputs: torch.Tensor, steps: int) -> torch.Tensor:
        """FP32 Qwen [B,64,64,64] or FLUX [B,32,128,128] to raw Ay means [B,32,128,128]."""
        if steps != 1:
            raise ValueError(steps)
        base = functional.conv2d(inputs, self.kernel, self.bias, padding=1)
        return functional.pixel_shuffle(base, 2) if self.source == "qwen" else base


class ThroughRGB:
    """Decode the native VAE in full frames and use the Ay posterior mean."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.decoder = codec(source)
        self.encoder = codec("ay")
        components = [self.decoder.model.decoder, self.encoder.encoder]
        if getattr(self.decoder.model, "post_quant_conv", None) is not None:
            components.append(self.decoder.model.post_quant_conv)
        self.parameters = sum(p.numel() for module in components for p in module.parameters())

    @torch.no_grad()
    def __call__(self, inputs: torch.Tensor, steps: int) -> torch.Tensor:
        """FP32 Qwen [B,64,64,64] or FLUX [B,32,128,128] to raw Ay means [B,32,128,128]."""
        if steps != 1:
            raise ValueError(steps)
        batch = 1 if self.source == "qwen" else 4
        pixels = torch.cat(
            [self.decoder.decode(part.unsqueeze(2))[:, :3] for part in inputs.split(batch)]
        )
        return torch.cat(
            [self.encoder.encode(part.clamp(0, 1))[:, :, 0] for part in pixels.split(4)]
        )


class Probe:
    steps = 1
    shift = 1.0
    efforts = (1,)

    def __init__(self) -> None:
        self.source = os.environ["AR11_SOURCE"]
        self.method = os.environ["AR11_METHOD"]
        if self.source not in ("flux", "qwen") or self.method not in ("linear", "rgb"):
            raise ValueError((self.source, self.method))

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return (
            ANALYSIS_OUTPUTS_DIRECTORY
            / PHASE
            / "translation_reference"
            / self.source
            / self.method
            / ("smoke" if smoke else "full")
        )

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("The reference uses existing VAE and regression weights")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Regression | ThroughRGB:
        settings.update(sampler=self.method, temperature=0.0, seed=None, weights="frozen")
        if self.method == "linear":
            return Regression(self.source)
        return ThroughRGB(self.source)
