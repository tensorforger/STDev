"""Evaluate the frozen transparency benchmark with only an associated-color 2× downsample as input."""

import sys
import time
from pathlib import Path

import torch
from torch import nn

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from backbone import create, sample
from fit import scales_for
from layers import cubic, reduce_rgba
from protocol import write_json

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
import transparent


class Resize(nn.Module):
    """Clean pixel-space baseline using associated-color bicubic interpolation."""

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Straight [B,4,256,256] in [0,1] to byte-rounded straight [B,4,128,128]."""
        return reduce_rgba(image)

    def decode(self, small: torch.Tensor) -> torch.Tensor:
        """Straight [B,4,128,128] to straight [B,4,256,256] in [0,1]."""
        return cubic(small)


class Upscale(nn.Module):
    """An AR10 VAE paired with a frozen resolution-conditioned AR03 sampler."""

    def __init__(self, vae: nn.Module, stats: dict, training: dict, checkpoint: Path) -> None:
        super().__init__()
        self.vae = vae
        self.module, self.run, model, control = create(stats["channels"], training["seed"])
        assert all(
            control[key] == training[key] for key in ("trunk", "initial", "parameters", "source")
        )
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model = model.eval().to(device="cuda", dtype=self.module.INFERENCE_DTYPE)
        self.center, self.spread, residual = scales_for(stats, "cuda")
        self.module.RESIDUAL_STD = tuple((residual / self.spread).flatten().tolist())
        self.run.model = self.model
        self.predictions = []

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Straight [B,4,256,256] in [0,1] to normalized LR [B,C,16,16] through 128² pixels only."""
        low = reduce_rgba(image)
        encoded = self.vae.encode(low.contiguous(memory_format=torch.channels_last))[:, :, 0]
        return (encoded - self.center) / self.spread

    def decode(self, low: torch.Tensor) -> torch.Tensor:
        """Normalized LR [B,C,16,16] to unclamped [B,4,256,256] in [0,1] units."""
        normalized = sample(self.module, self.model, low)
        if not self.predictions and low.size(1) == 32:
            torch.testing.assert_close(normalized, self.run.upscale(low), atol=0, rtol=0)
        raw = normalized * self.spread + self.center
        self.predictions.append(raw.cpu())
        return self.vae.decode(raw.unsqueeze(2)).float()


class Replay(nn.Module):
    """Feed fixed codes to a substitute decoder. Ignore the benchmark target tensor."""

    def __init__(self, vae: nn.Module, latents: torch.Tensor) -> None:
        """A compatible decoder and [N,C,32,32] raw, unmodified Steppe predictions in test order."""
        super().__init__()
        self.vae = vae
        self.values = latents
        self.cursor = 0

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Use only the count B of [B,4,H,W] to return the next B raw codes."""
        first = self.cursor
        self.cursor += len(image)
        return self.values[first : self.cursor].cuda()

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,C,32,32] to straight [B,4,256,256] in unclamped [0,1] units."""
        return self.vae.decode(latents.unsqueeze(2)).float()


@torch.no_grad()
def evaluate(model: nn.Module, destination: Path, metadata: dict, smoke: bool) -> dict:
    """Use exactly the two crop views, four backgrounds and quantization from AR10 reconstruction."""
    started = time.monotonic()
    report = transparent.evaluate(model, destination, smoke=smoke)
    if isinstance(model, Upscale):
        codes = torch.cat(model.predictions)
        assert len(codes) == report["assets"] * 2
        torch.save(codes, destination / "predictions.pt")
    if isinstance(model, Replay):
        assert model.cursor == len(model.values)
    results = dict(rgba=report, settings=metadata, seconds=time.monotonic() - started)
    write_json(destination / "metrics.json", results)
    metrics = report["metrics"]["native"]
    print(
        destination,
        round(results["seconds"], 2),
        {
            k: round(metrics[k], 6)
            for k in (
                "composite_patch_fid",
                "composite_psnr",
                "composite_lpips",
                "alpha_mae",
                "edge_mae",
            )
            if k in metrics
        },
        flush=True,
    )
    return results
