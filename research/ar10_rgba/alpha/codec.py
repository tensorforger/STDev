"""Separate frozen RGB and opacity VAEs. All-zero opacity codes represent fully opaque images."""

import json
import re
import sys
from collections import OrderedDict
from typing import NamedTuple

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY, research_run_directory

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
from interface import LocalKVAE


def padded_rgb(rgb: torch.Tensor, width: int) -> torch.Tensor:
    """[B,32,1,h,w] raw or pre-normalized RGB codes to [B,32+width,1,h,w] without running alpha."""
    if rgb.ndim != 5 or rgb.shape[1:3] != (32, 1) or width < 1:
        raise ValueError(
            "Expected 32 RGB codes on a single latent frame and positive opacity width"
        )
    return torch.cat((rgb, rgb.new_zeros((len(rgb), width, *rgb.shape[2:]))), dim=1)


class RGBVAE(nn.Module):
    """The independent AR09 0133 VAE. RGB-only examples never load an opacity checkpoint."""

    latent_channels = 32

    def __init__(self) -> None:
        super().__init__()
        self.model = LocalKVAE()
        path = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
        self.model.load_state_dict(
            torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        )
        self.eval().requires_grad_(False)

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Straight [B,3,H,W] RGB in [0,1] to raw FP32 means [B,32,1,H/8,W/8]."""
        dtype = next(self.model.parameters()).dtype
        signed = (image.float() * 2 - 1).to(dtype).contiguous(memory_format=torch.channels_last)
        return self.model.posterior(signed)[0].unsqueeze(2)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,32,1,h,w] raw means to straight FP32 [B,3,8h,8w] RGB, unclipped unit scale."""
        dtype = next(self.model.parameters()).dtype
        state = codes.squeeze(2).to(dtype).contiguous(memory_format=torch.channels_last)
        return (self.model.reconstruct(state).float() + 1) * 0.5


class Reference(NamedTuple):
    offset: torch.Tensor
    white: torch.Tensor
    black: torch.Tensor | None


class AlphaVAE(nn.Module):
    """Encode opacity relative to solid white and correct the decoder using fixed local reference responses."""

    def __init__(
        self,
        model: nn.Module,
        channels: int,
        weights: str,
        calibration: str = "white",
        cache_limit: int = 4,
    ) -> None:
        super().__init__()
        if calibration not in ("white", "both", "taper"):
            raise ValueError(calibration)
        if cache_limit <= 0:
            raise ValueError(cache_limit)
        self.model = model
        self.latent_channels = channels
        self.weights = weights
        self.calibration = calibration
        self.cache_limit = cache_limit
        self._templates: OrderedDict[tuple, Reference] = OrderedDict()
        self.eval().requires_grad_(False)

    def replicate_edges(self) -> None:
        """Extend zero-padded grayscale convolutions by the closest sample for a separate diagnostic."""
        self.clear_cache()
        replaced = 0
        for layer in self.model.modules():
            if (
                isinstance(layer, nn.Conv2d)
                and layer.padding != (0, 0)
                and layer.padding_mode == "zeros"
            ):
                layer.padding_mode = "replicate"
                replaced += 1
        if not replaced:
            raise ValueError("No zero-padded opacity convolution found")

    def clear_cache(self) -> None:
        """Release shape-specific references, including after any state replacement."""
        self._templates.clear()

    def legacy_encode(self, opacity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B,1,H,W] unit opacity to raw FP32 mean and log variance [B,K,H/8,W/8]."""
        dtype = next(self.model.parameters()).dtype
        signed = (opacity.float() * 2 - 1).to(dtype).contiguous(memory_format=torch.channels_last)
        return self.model.encode(signed)

    def legacy_decode(self, means: torch.Tensor) -> torch.Tensor:
        """Raw [B,K,h,w] means to clipped FP32 [B,1,8h,8w] opacity in [0,1]."""
        dtype = next(self.model.parameters()).dtype
        signed = self.model.decode(means.to(dtype).contiguous(memory_format=torch.channels_last))
        return (signed.float() * 0.5 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def prepare(self, batch: int, height: int, width: int) -> Reference:
        """Constant [1 or B,K,H/8,W/8] offsets and [1 or B,1,H,W] decoder references for this batch shape."""
        if min(batch, height, width) < 1 or height % 8 or width % 8:
            raise ValueError(
                "Batch must be positive and both dimensions must be positive multiples of eight"
            )
        parameter = next(self.model.parameters())
        device = parameter.device
        enabled = torch.is_autocast_enabled(device.type)
        precision = torch.get_autocast_dtype(device.type) if enabled else None
        key = (batch, height, width, device, parameter.dtype, precision, self.calibration)
        if key in self._templates:
            self._templates.move_to_end(key)
            return self._templates[key]
        plane = torch.ones(batch, 1, height, width, device=device)
        offset = self.legacy_encode(plane)[0]
        white = self.legacy_decode(offset)
        black = None
        if self.calibration == "both":
            black = self.legacy_decode(self.legacy_encode(torch.zeros_like(plane))[0])

        def compact(x: torch.Tensor) -> torch.Tensor:
            """Keep [1,C,H,W] for identical rows, or all [B,C,H,W] for row-dependent rounding."""
            if not torch.equal(x, x[:1].expand_as(x)):
                return x
            return x[:1].clone()

        item = Reference(compact(offset), compact(white), None if black is None else compact(black))
        floor = 0.0 if item.black is None else item.black
        if not bool(((item.white - floor) > 0.25).all()):
            raise ValueError("The opacity reference has insufficient range")
        self._templates[key] = item
        if len(self._templates) > self.cache_limit:
            self._templates.popitem(last=False)
        return item

    def posterior(self, opacity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Unit [B,1,H,W] to shifted FP32 means and unchanged log variances [B,K,H/8,W/8]."""
        if opacity.ndim != 4 or opacity.shape[1] != 1:
            raise ValueError("Expected one opacity plane per example")
        anchor = self.prepare(len(opacity), *opacity.shape[-2:])
        mean, logvar = self.legacy_encode(opacity)
        return mean.float() - anchor.offset, logvar

    def encode(self, opacity: torch.Tensor) -> torch.Tensor:
        """[B,1,H,W] opacity in [0,1] to FP32 means [B,K,1,H/8,W/8]. Opaque maps to zero."""
        return self.posterior(opacity)[0].unsqueeze(2)

    def recover(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,K,1,h,w] shifted means to original [B,K,h,w] decoder coordinates."""
        if codes.ndim != 5 or codes.shape[1:3] != (self.latent_channels, 1):
            raise ValueError("Expected only the opacity codes on one latent frame")
        anchor = self.prepare(len(codes), codes.shape[-2] * 8, codes.shape[-1] * 8)
        return codes[:, :, 0].float() + anchor.offset

    def correct(self, raw: torch.Tensor) -> torch.Tensor:
        """[B,1,H,W] legacy unit opacity to locally calibrated FP32 opacity in [0,1]."""
        anchor = self.prepare(len(raw), *raw.shape[-2:])
        return self._correct(raw, anchor)

    def _correct(self, raw: torch.Tensor, anchor: Reference) -> torch.Tensor:
        """Correct [B,1,H,W] unit opacity with a same-size white reference and optional black field."""
        if self.calibration == "taper":
            t = ((raw - anchor.white + 1 / 32) * 32).clamp(0, 1)
            return torch.where(
                t > 0, (raw + (1 - anchor.white) * t.square() * (3 - 2 * t)).clamp_max(1), raw
            )
        black = 0.0 if anchor.black is None else anchor.black
        return (1 - (anchor.white - raw) / (anchor.white - black)).clamp(0, 1)

    def decode_region(
        self, codes: torch.Tensor, top: int, left: int, height: int, width: int, halo: int = 32
    ) -> torch.Tensor:
        """Decode a [B,1,8*height,8*width] area of a full [B,K,1,h,w] tensor. Indices are in code cells."""
        if codes.ndim != 5 or codes.shape[1:3] != (self.latent_channels, 1):
            raise ValueError("Expected complete shifted opacity codes")
        h, w = codes.shape[-2:]
        if (
            min(top, left, halo) < 0
            or min(height, width) < 1
            or top + height > h
            or left + width > w
        ):
            raise ValueError("Invalid opacity crop")
        rows = slice(max(0, (top - halo) // 8 * 8), min(h, (top + height + halo + 7) // 8 * 8))
        cols = slice(max(0, (left - halo) // 8 * 8), min(w, (left + width + halo + 7) // 8 * 8))
        box = codes[:, :, 0, rows, cols]
        if box.shape[-2:] == (h, w):
            prediction = self.decode(codes)
        else:
            anchor = self.prepare(len(codes), h * 8, w * 8)
            offset = (
                anchor.offset[:, :, rows, cols]
                .expand(len(codes), -1, -1, -1)
                .contiguous(memory_format=torch.channels_last)
            )
            raw = self.legacy_decode(box.float() + offset)
            white = self.legacy_decode(offset)
            black = None
            if self.calibration == "both":
                zero = codes.new_zeros((len(codes), 1, h * 8, w * 8))
                low = self.legacy_encode(zero)[0]
                black = self.legacy_decode(low[:, :, rows, cols])
            prediction = self._correct(raw, Reference(offset, white, black))
        y = (top - rows.start) * 8
        x = (left - cols.start) * 8
        return prediction[:, :, y : y + height * 8, x : x + width * 8]

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,K,1,h,w] shifted means to unit [B,1,8h,8w] FP32 opacity. Zero maps to opaque."""
        return self.correct(self.legacy_decode(self.recover(codes)))


def load_alpha(
    name: str, device: str = "cpu", dtype: torch.dtype = torch.float32, calibration: str = "white"
) -> AlphaVAE:
    """Load only the grayscale branch of a frozen independent AR10 teacher."""
    if not re.fullmatch(r"[0-9]{4}", name):
        raise ValueError(name)
    run = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(run).__module__]
    if not (
        config.FROZEN
        and config.ENCODER_FLOW == config.DECODER_FLOW == "none"
        and hasattr(config, "AlphaCodec")
    ):
        raise ValueError("The alpha weights must define an independent grayscale VAE")
    directory = run.directory()
    settings = json.loads((directory / "benchmark" / "metrics.json").read_text())["settings"]
    path = directory / "checkpoints" / "model.pt"
    saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    module = config.AlphaCodec() if name == "0028" else config.AlphaCodec(pretrained=False)
    if hasattr(config, "TEACHER"):
        module.decoder = config.student()
    state = {k.removeprefix("alpha."): v for k, v in saved.items() if k.startswith("alpha.")}
    module.load_state_dict(state, strict=True)
    model = AlphaVAE(module, config.EXTRA, settings["weights"], calibration)
    return model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
