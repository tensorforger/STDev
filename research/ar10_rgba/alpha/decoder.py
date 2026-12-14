"""An opacity-only distilled decoder whose native input is relative to the opaque code."""

import re
import sys
from types import ModuleType

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))


class OpacityDecoder(nn.Module):
    """A bias-free residual decoder. Only the trained reconstruction layers are resident."""

    def __init__(self, layers: nn.Module, channels: int, teacher: str) -> None:
        super().__init__()
        self.layers = layers
        self.latent_channels = channels
        self.teacher = teacher
        self.eval().requires_grad_(False)
        if any(name.endswith(".bias") for name, _ in self.layers.named_parameters()):
            raise ValueError("The direct decoder must preserve zero without a bias")

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Opaque-relative [B,K,1,h,w] codes to FP32 opacity [B,1,8h,8w] in [0,1]."""
        if codes.ndim != 5 or codes.shape[1:3] != (self.latent_channels, 1):
            raise ValueError("Expected the independent opacity coordinates on a single frame")
        dtype = next(self.layers.parameters()).dtype
        z = codes[:, :, 0].to(dtype).contiguous(memory_format=torch.channels_last)
        signed = 1.0 + self.layers(z).float()
        return (signed * 0.5 + 0.5).clamp(0, 1)

    def decode_region(
        self, codes: torch.Tensor, top: int, left: int, height: int, width: int, halo: int = 32
    ) -> torch.Tensor:
        """Decode a [B,1,8*height,8*width] area of [B,K,1,h,w] shifted latents. Units are latent cells."""
        h, w = codes.shape[-2:]
        if (
            min(top, left, halo) < 0
            or min(height, width) < 1
            or top + height > h
            or left + width > w
        ):
            raise ValueError("Invalid opacity region")
        y0 = max(0, (top - halo) // 8 * 8)
        x0 = max(0, (left - halo) // 8 * 8)
        y1 = min(h, (top + height + halo + 7) // 8 * 8)
        x1 = min(w, (left + width + halo + 7) // 8 * 8)
        result = self.decode(codes[..., y0:y1, x0:x1])
        y = (top - y0) * 8
        x = (left - x0) * 8
        return result[:, :, y : y + height * 8, x : x + width * 8]


def from_state(config: ModuleType, state: dict[str, torch.Tensor]) -> OpacityDecoder:
    """Load only alpha.decoder.* parameters from a complete legacy state dictionary."""
    if not getattr(config, "ZERO_PRESERVING", False) or not getattr(config, "SHIFTED", False):
        raise ValueError(
            "This student was not trained on opaque-relative latents with an exact zero response"
        )
    network = config.student()
    tensors = {
        k.removeprefix("alpha.decoder."): v
        for k, v in state.items()
        if k.startswith("alpha.decoder.")
    }
    network.load_state_dict(tensors, strict=True)
    return OpacityDecoder(network, config.EXTRA, config.TEACHER)


def load_decoder(
    name: str, device: str = "cpu", dtype: torch.dtype = torch.float32, smoke: bool = False
) -> OpacityDecoder:
    """Map only opacity decoder weights into memory. Neither encoder is needed during rendering."""
    if not re.fullmatch(r"[0-9]{4}", name):
        raise ValueError(name)
    run = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(run).__module__]
    path = run.directory(smoke) / "checkpoints" / "model.pt"
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    result = from_state(config, state)
    return result.to(device=device, dtype=dtype, memory_format=torch.channels_last)
